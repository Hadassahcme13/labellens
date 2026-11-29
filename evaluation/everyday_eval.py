"""
everyday_eval.py - case study 2: does the AI help on everyday images and new label sets?

Data: COCO128 (128 everyday photos with ground truth for 80 object types; Ultralytics,
images and labels from COCO). Nothing is trained: the labels are typed, exactly as a
user would type them in LabelLens, and the app's own vision.py is used.

Experiments
  1. 80 labels   - every COCO object type typed as a label (zero-shot YOLOE)
  2. 12 labels   - person, car, bus, truck, bicycle, motorcycle, traffic light,
                   stop sign, bird, dog, cat, horse
  3. find all    - prompt-free YOLOE, no labels at all (localisation + its own names)
  4. AI click    - click the centre of 150 random objects -> box (detector, else SAM)

Run (CPU is fine, ~10-15 min):
  python evaluation/everyday_eval.py --data <folder that contains coco128/>
  (download: https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip)
Writes evaluation/results/everyday_*.{json,csv,md,png}
"""
import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "backend"))
from eval_lib import evaluate_map, greedy_match, iou_matrix  # noqa: E402
from app import vision  # noqa: E402

COCO = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant',
        'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe',
        'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat',
        'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
        'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
        'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
        'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush']
TWELVE = ['person', 'car', 'bus', 'truck', 'bicycle', 'motorcycle', 'traffic light', 'stop sign', 'bird', 'dog', 'cat', 'horse']
PROJECT = {"model_type": "open_vocab", "custom_model": None, "tiled": 0, "tile_size": 640, "sam_box_scale": 1.0}


def load(data: Path):
    imgs = []
    for f in sorted((data / "coco128/images/train2017").glob("*.jpg")):
        img = vision.read_image(f); h, w = img.shape[:2]
        lab = data / "coco128/labels/train2017" / (f.stem + ".txt")
        gt = []
        if lab.exists():
            for line in lab.read_text().split("\n"):
                if line.strip():
                    c, cx, cy, bw, bh = map(float, line.split())
                    gt.append((int(c), [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]))
        imgs.append({"name": f.stem, "img": img, "gt": gt})
    return imgs


def run_labels(imgs, names):
    labels = [{"id": i, "name": n, "prompt": n} for i, n in enumerate(names)]
    out, t0 = [], time.time()
    for im in imgs:
        p = vision.detect(PROJECT, labels, im["img"], Path("."), conf=0.01)
        out.append({"gt": [(names.index(COCO[c]), b) for c, b in im["gt"] if COCO[c] in names],
                    "pred": [(x["label_id"], x["conf"], [x["x1"], x["y1"], x["x2"], x["y2"]]) for x in p]})
    return out, (time.time() - t0) / len(imgs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--quick", type=int, default=0)
    ap.add_argument("--only-click", action="store_true", help="re-run only experiment 4, keep the other results")
    a = ap.parse_args()
    imgs = load(Path(a.data))[: a.quick or None]
    print(len(imgs), "images,", sum(len(i["gt"]) for i in imgs), "objects")
    res, out = {"images": len(imgs), "objects": sum(len(i["gt"]) for i in imgs)}, HERE / "results"
    out.mkdir(exist_ok=True)
    if a.only_click:
        res = json.load(open(out / "everyday_results.json"))
    for key, names in ([] if a.only_click else  [("labels_80", COCO), ("labels_12", TWELVE)]):
        preds, spi = run_labels(imgs, names)
        m = evaluate_map(preds, names=names)
        per = {n: m[f"AP50_{n}"] for n in names if not np.isnan(m[f"AP50_{n}"])}
        res[key] = {"mAP50": m["mAP50"], "mAP50_95": m["mAP50_95"], "classes_present": len(per),
                    "seconds_per_image_cpu": spi, "AP50_per_class": per,
                    # what the user sees at the default threshold 0.25
                    **counts_at(preds, 0.25)}
        print(key, {k: round(v, 3) if isinstance(v, float) else v for k, v in res[key].items() if k != "AP50_per_class"})

    # 3. find all objects (no labels): localisation of any object + how often its own name is the COCO name
    t0, pf = time.time(), []
    imgs_pf = [] if a.only_click else imgs
    syn = {"man": "person", "woman": "person", "boy": "person", "girl": "person", "child": "person", "people": "person",
           "automobile": "car", "taxi": "car", "puppy": "dog", "kitten": "cat", "pony": "horse", "motorbike": "motorcycle",
           "bike": "bicycle", "pickup truck": "truck", "television": "tv", "mobile phone": "cell phone", "sofa": "couch"}
    named_ok = named_tot = 0
    for im in imgs_pf:
        d = vision.discover(PROJECT, [], im["img"], conf=0.01)
        pf.append({"gt": [(0, b) for _, b in im["gt"]], "pred": [(0, x["conf"], [x["x1"], x["y1"], x["x2"], x["y2"]]) for x in d]})
        shown = [x for x in d if x["conf"] >= 0.25]
        m = greedy_match([[x["x1"], x["y1"], x["x2"], x["y2"]] for x in shown], [x["conf"] for x in shown], [b for _, b in im["gt"]], 0.5)
        for i, j, _ in m:
            named_tot += 1
            h = shown[i]["hint"].lower()
            named_ok += syn.get(h, h) == COCO[im["gt"][j][0]]
    if not a.only_click:
        res["find_all"] = {"agnostic_AP50": evaluate_map(pf, class_agnostic=True)["mAP50"],
                           "seconds_per_image_cpu": (time.time() - t0) / len(imgs),
                           "name_equals_coco_name": named_ok / max(named_tot, 1), "matched_boxes": named_tot, **counts_at(pf, 0.25)}
    print("find_all", res["find_all"])

    # 4. AI click on 150 random objects (labels = the 80 COCO names); as in the app, the user has
    #    selected the object's label (keys 1-9) before clicking
    rnd = random.Random(42)
    objs = rnd.sample([(k, c, b) for k, im in enumerate(imgs) for c, b in im["gt"] if (b[2] - b[0]) * (b[3] - b[1]) > 32 * 32],
                      min(150, sum(len(i["gt"]) for i in imgs)))
    labels = [{"id": i, "name": n, "prompt": n} for i, n in enumerate(COCO)]
    clicks = []
    for k, c, b in objs:
        r = vision.click_to_box(PROJECT, labels, imgs[k]["img"], (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, c, Path("."))
        clicks.append({"method": r["method"], "iou": float(iou_matrix(np.array([[r["x1"], r["y1"], r["x2"], r["y2"]]]), np.array([b]))[0, 0]),
                       "label_ok": r.get("label_id") == c})
    res["ai_click"] = {"n": len(clicks), "mean_iou": float(np.mean([x["iou"] for x in clicks])),
                       "iou_ge_05": float(np.mean([x["iou"] >= 0.5 for x in clicks])),
                       "label_correct_when_detector": float(np.mean([x["label_ok"] for x in clicks if x["method"] == "detector"] or [0])),
                       "methods": dict(Counter(x["method"] for x in clicks))}
    print("ai_click", res["ai_click"])

    json.dump(res, open(out / "everyday_results.json", "w"), indent=1)
    rows = sorted(res["labels_80"]["AP50_per_class"].items(), key=lambda x: -x[1])
    (out / "everyday_per_class_ap50.csv").write_text("class,AP50\n" + "\n".join(f"{n},{v:.3f}" for n, v in rows))
    md = [f"COCO128: {res['images']} everyday photos, {res['objects']} objects. Zero-shot (no training).", "",
          "| Setting | mAP50 | mAP50-95 | precision @0.25 | recall @0.25 |", "|---|---|---|---|---|"]
    for k, lab in [("labels_80", "80 typed labels"), ("labels_12", "12 typed labels (street & animals)")]:
        r = res[k]; md.append(f"| {lab} | {r['mAP50']:.3f} | {r['mAP50_95']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} |")
    f = res["find_all"]
    md.append(f"| Find all objects (no labels), any object | {f['agnostic_AP50']:.3f} | – | {f['precision']:.3f} | {f['recall']:.3f} |")
    c = res["ai_click"]
    md.append(f"\nAI click on {c['n']} objects: mean IoU {c['mean_iou']:.3f}, IoU>=0.5 for {c['iou_ge_05']:.0%}; methods {c['methods']}.")
    (out / "everyday_results.md").write_text("\n".join(md)); print("\n".join(md))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.2))
    names12 = sorted([n for n in TWELVE if n in res["labels_12"]["AP50_per_class"]], key=lambda n: res["labels_12"]["AP50_per_class"][n])
    vals = [res["labels_12"]["AP50_per_class"][n] for n in names12]
    ax.barh(names12, vals, color="#2f6f4f")
    for y, v in enumerate(vals):
        ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.1); ax.set_xlabel("AP50 (zero-shot, label typed by the user, no training)")
    ax.set_title(f"Everyday objects: mAP50 {res['labels_12']['mAP50']:.2f} with 12 typed labels", loc="left", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    plt.tight_layout(); plt.savefig(out / "everyday_per_class.png", dpi=150)


def counts_at(preds, thr, iou=0.5):
    tp = P = G = 0
    for im in preds:
        p = [(k, s, b) for k, s, b in im["pred"] if s >= thr]
        m = greedy_match([b for *_, b in p], [s for _, s, _ in p], [b for _, b in im["gt"]], iou)
        tp += sum(p[i][0] == im["gt"][j][0] for i, j, _ in m); P += len(p); G += len(im["gt"])
    return {"precision": tp / max(P, 1), "recall": tp / max(G, 1)}


if __name__ == "__main__":
    main()
