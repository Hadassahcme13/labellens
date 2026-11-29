"""
user_study.py - manual vs AI-assisted annotation, measured in the app.

Inputs (all in evaluation/user_study/):
  stats.json        - GET /api/stats from the app after the session (time + action log per image)
  annotations.json  - the COCO export of the session (the labels the annotator produced)
Ground truth: the dataset's Pascal VOC files (pass the folder with --gt).

Run:  python evaluation/user_study.py --gt <yellow-sticky-traps-dataset>/annotations
Writes evaluation/results/user_study.md, user_study.json and user_study.png.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_lib import CLASSES, greedy_match  # noqa: E402
from sticky_utils import parse_voc  # noqa: E402

PROJECT = "Greenhouse sticky traps"
MATCHED_ASSISTED = {"1207", "1242", "1169", "1220", "1004"}   # same kind of traps as the 5 manual ones


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="folder with the dataset's VOC .xml files")
    ap.add_argument("--iou", type=float, default=0.3)
    a = ap.parse_args()
    stats = next(p for p in json.load(open(HERE / "user_study/stats.json")).values() if p["project"] == PROJECT)["images"]
    coco = json.load(open(HERE / "user_study/annotations.json"))
    cat = {c["id"]: CLASSES.index(c["name"]) for c in coco["categories"]}

    rows = []
    for s in stats:
        if s["status"] != "done":
            continue
        stem = Path(s["filename"]).stem
        img = next(i for i in coco["images"] if re.search(rf"_{stem}\.", i["file_name"]))
        pred = [(cat[x["category_id"]], [x["bbox"][0], x["bbox"][1], x["bbox"][0] + x["bbox"][2], x["bbox"][1] + x["bbox"][3]])
                for x in coco["annotations"] if x["image_id"] == img["id"]]
        gt = [(b["cls"], [b["x1"], b["y1"], b["x2"], b["y2"]]) for b in parse_voc(Path(a.gt) / f"{stem}.xml")]
        m = greedy_match([b for _, b in pred], [1.0] * len(pred), [b for _, b in gt], a.iou)
        act = s["actions"]
        rows.append({"image": stem, "mode": s["mode"], "matched_set": s["mode"] == "manual" or stem in MATCHED_ASSISTED,
                     "seconds": s["work_seconds"], "insects": len(gt), "boxes": len(pred), "tp": len(m),
                     "species_ok": sum(pred[i][0] == gt[j][0] for i, j, _ in m),
                     "drawn": act.get("add_manual", 0) + act.get("add_sam", 0), "actions": s["n_actions"]})

    def summary(R):
        T, G, P, TP = (sum(r[k] for r in R) for k in ("seconds", "insects", "boxes", "tp"))
        return {"images": len(R), "insects": G, "minutes": T / 60, "s_per_insect": T / G,
                "precision": TP / P, "recall": TP / G, "f1": 2 * TP / (P + G),
                "species_accuracy": sum(r["species_ok"] for r in R) / TP,
                "share_drawn_by_hand": sum(r["drawn"] for r in R) / G}
    man = [r for r in rows if r["mode"] == "manual"]
    res = {"manual": summary(man),
           "assisted_matched": summary([r for r in rows if r["mode"] == "assisted" and r["matched_set"]]),
           "assisted_all": summary([r for r in rows if r["mode"] == "assisted"])}
    res["speedup_matched"] = res["manual"]["s_per_insect"] / res["assisted_matched"]["s_per_insect"]
    res["speedup_all"] = res["manual"]["s_per_insect"] / res["assisted_all"]["s_per_insect"]
    # time model for the simulated annotator (used by the threshold study):
    # t_draw = manual seconds per hand-drawn box; t_review = the rest of the assisted time per reviewed suggestion
    t_draw = sum(r["seconds"] for r in man) / sum(r["drawn"] for r in man)
    ass = [r for r in rows if r["mode"] == "assisted"]
    t_review = (sum(r["seconds"] for r in ass) - t_draw * sum(r["drawn"] for r in ass)) / sum(r["actions"] - r["drawn"] for r in ass)
    res["time_model"] = {"t_draw_s": t_draw, "t_review_s": t_review}
    res["per_image"] = rows

    out = HERE / "results"; out.mkdir(exist_ok=True)
    json.dump(res, open(out / "user_study.json", "w"), indent=1)
    lines = ["| | Manual | AI-assisted (matched) | AI-assisted (all) |", "|---|---|---|---|"]
    for k, lab, f in [("images", "Images", "{:.0f}"), ("insects", "Insects (ground truth)", "{:.0f}"), ("minutes", "Active time (min)", "{:.1f}"),
                      ("s_per_insect", "Seconds per insect", "{:.2f}"), ("share_drawn_by_hand", "Boxes drawn by hand / insect", "{:.0%}"),
                      ("precision", "Precision", "{:.3f}"), ("recall", "Recall", "{:.3f}"), ("f1", "F1", "{:.3f}"),
                      ("species_accuracy", "Species correct (matched boxes)", "{:.1%}")]:
        lines.append(f"| {lab} | " + " | ".join(f.format(res[g][k]) for g in ("manual", "assisted_matched", "assisted_all")) + " |")
    lines.append(f"\nSpeed-up per insect: {res['speedup_matched']:.2f}x (matched), {res['speedup_all']:.2f}x (all). "
                 f"Matching at IoU >= {a.iou}. Time model: draw {t_draw:.1f} s, review {t_review:.1f} s.")
    (out / "user_study.md").write_text("\n".join(lines))
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for r in rows:
        ax[0].scatter(r["insects"], r["seconds"] / 60, c="#d7263d" if r["mode"] == "manual" else "#2f6f4f", s=40)
    xs = np.linspace(0, max(r["insects"] for r in rows), 50)
    ax[0].plot(xs, xs * res["manual"]["s_per_insect"] / 60, c="#d7263d", ls="--", lw=1, label=f"manual ({res['manual']['s_per_insect']:.1f} s/insect)")
    ax[0].plot(xs, xs * res["assisted_all"]["s_per_insect"] / 60, c="#2f6f4f", ls="--", lw=1, label=f"AI-assisted ({res['assisted_all']['s_per_insect']:.1f} s/insect)")
    ax[0].set_xlabel("insects on the trap"); ax[0].set_ylabel("active annotation time (min)"); ax[0].legend(frameon=False)
    ax[0].set_title("Time per trap")
    g = ["manual", "assisted_matched", "assisted_all"]; lbl = ["Manual", "AI (matched)", "AI (all)"]
    ax[1].bar(lbl, [res[k]["s_per_insect"] for k in g], color=["#d7263d", "#2f6f4f", "#2f6f4f"])
    for i, k in enumerate(g):
        ax[1].text(i, res[k]["s_per_insect"] + 0.1, f"{res[k]['s_per_insect']:.1f} s\nF1 {res[k]['f1']:.2f}", ha="center", va="bottom", fontsize=9)
    ax[1].set_ylabel("seconds per insect"); ax[1].set_title("Effort per insect (lower is better)")
    ax[1].set_ylim(0, res["manual"]["s_per_insect"] * 1.35)
    for s in ("top", "right"):
        ax[0].spines[s].set_visible(False); ax[1].spines[s].set_visible(False)
    plt.tight_layout(); plt.savefig(out / "user_study.png", dpi=150)


if __name__ == "__main__":
    main()
