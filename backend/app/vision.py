"""
vision.py - all computer-vision code of the platform (domain independent).

Three AI helpers, all from the Ultralytics library:

  * YOLOE (open-vocabulary detector, Wang et al. 2025). It detects objects
    described by TEXT, so it works with whatever labels the user creates
    ("car", "pothole", "cardboard box", ...) without any training. This is the
    default pre-labeller for every new project.
  * Custom detector (optional, per project). A user can upload a YOLO model
    trained on their own exported annotations - e.g. the sticky-trap insect
    detector of the case study. Its class names are matched to the project's
    labels by name.
  * MobileSAM (Segment Anything). Class-agnostic: the user clicks an object
    and SAM returns its outline, whatever the domain.

Tiled inference: for large photos with tiny objects (e.g. 18-MP trap photos
with 50 px insects) a project can switch on tiling. The photo is cut into
overlapping tiles at full resolution, each tile is detected separately and
duplicate boxes are merged with non-maximum suppression (NMS).
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import cv2
import numpy as np

OPEN_VOCAB_WEIGHTS = os.getenv("OPEN_VOCAB_WEIGHTS", "yoloe-11s-seg.pt")
DISCOVER_WEIGHTS = os.getenv("DISCOVER_WEIGHTS", "yoloe-11s-seg-pf.pt")   # prompt-free YOLOE, ~4,600 object types
SAM_WEIGHTS = os.getenv("SAM_WEIGHTS", "mobile_sam.pt")
WHOLE_IMGSZ = 1024        # input size when a photo is processed in one piece

_lock = threading.RLock()   # one inference at a time (set_classes changes model state)
_cache: dict = {}


# ----------------------------------------------------------------------------
# Image helpers
# ----------------------------------------------------------------------------
def read_image(path) -> np.ndarray:
    """BGR uint8, EXIF rotation ignored so pixel coordinates match stored boxes."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise FileNotFoundError(path)
    return img


def tile_starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] + tile < length:
        starts.append(length - tile)
    return starts


def tile_grid(w: int, h: int, tile: int = 640, overlap: float = 0.2) -> list[tuple[int, int]]:
    stride = int(tile * (1 - overlap))
    return [(x, y) for y in tile_starts(h, tile, stride) for x in tile_starts(w, tile, stride)]


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0]); yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2]); yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        a = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        b = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
        order = order[1:][inter / (a + b - inter + 1e-9) < iou_thr]
    return np.array(keep, dtype=int)


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def open_vocab(prompts: list[str]):
    """YOLOE with its vocabulary set to `prompts` (text embeddings are cached)."""
    from ultralytics import YOLOE
    with _lock:
        if "yoloe" not in _cache:
            _cache["yoloe"] = YOLOE(OPEN_VOCAB_WEIGHTS)
            _cache["yoloe_vocab"] = None
        m = _cache["yoloe"]
        if _cache["yoloe_vocab"] != tuple(prompts):
            m.set_classes(list(prompts), m.model.get_text_pe(list(prompts), cache_clip_model=True))
            _cache["yoloe_vocab"] = tuple(prompts)
        return m


def custom_model(path: str):
    from ultralytics import YOLO
    key = ("custom", path, os.path.getmtime(path))
    with _lock:
        if key not in _cache:
            _cache[key] = YOLO(path)
        return _cache[key]


def model_class_names(path: str) -> list[str]:
    """Class names stored inside an uploaded YOLO .pt file (validates the file)."""
    m = custom_model(path)
    names = m.names
    return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)


def discover_model():
    from ultralytics import YOLOE
    with _lock:
        if "pf" not in _cache:
            _cache["pf"] = YOLOE(DISCOVER_WEIGHTS)
        return _cache["pf"]


def sam():
    from ultralytics import SAM
    with _lock:
        if "sam" not in _cache:
            _cache["sam"] = SAM(SAM_WEIGHTS)
        return _cache["sam"]


# ----------------------------------------------------------------------------
# Detection
# ----------------------------------------------------------------------------
def _run(model, img: np.ndarray, conf: float, tiled: bool, tile: int, overlap: float = 0.2, max_box_frac: float | None = None,
         batch: int = 16):
    """Run a detector on a full image -> (xyxy, scores, class_index) arrays.
    max_box_frac: drop boxes covering more than this fraction of the image or tile they
    were found in (used by 'find all objects' to skip whole-scene tags such as "studio shot")."""
    h, w = img.shape[:2]
    if tiled:
        crops = [(x, y) for x, y in tile_grid(w, h, tile, overlap)]
        imgsz = tile
    else:
        crops = [(0, 0)]
        imgsz = WHOLE_IMGSZ
    xyxy, sc, cl = [], [], []
    for i in range(0, len(crops), batch):
        chunk = crops[i:i + batch]
        ims = [np.ascontiguousarray(img[y:y + tile, x:x + tile]) if tiled else img for x, y in chunk]
        for (x0, y0), r in zip(chunk, model.predict(ims, imgsz=imgsz, conf=conf, verbose=False)):
            if r.boxes is None or not len(r.boxes):
                continue
            b = r.boxes.xyxy.cpu().numpy().copy()
            s_, c_ = r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
            if max_box_frac is not None:
                ch, cw = r.orig_shape
                bw, bh = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
                keep = (bw * bh <= max_box_frac * cw * ch) & (bw <= 0.9 * cw) & (bh <= 0.9 * ch)   # not a scene / strip
                b, s_, c_ = b[keep], s_[keep], c_[keep]
            b[:, [0, 2]] += x0; b[:, [1, 3]] += y0
            xyxy.append(b); sc.append(s_); cl.append(c_)
    if not xyxy:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    xyxy, sc, cl = np.concatenate(xyxy), np.concatenate(sc), np.concatenate(cl)
    if tiled:   # overlapping tiles see the same object twice
        keep = nms(xyxy, sc, 0.5)
        xyxy, sc, cl = xyxy[keep], sc[keep], cl[keep]
    return xyxy, sc, cl


def detector_for(project: dict, labels: list[dict], models_dir: Path):
    """Pick the project's detector and a mapping model-class-index -> label id."""
    if project["model_type"] == "custom" and project.get("custom_model"):
        path = models_dir / project["custom_model"]
        if path.exists():
            names = model_class_names(str(path))
            by_name = {l["name"].strip().lower(): l["id"] for l in labels}
            mapping = {i: by_name.get(n.strip().lower()) for i, n in enumerate(names)}
            return custom_model(str(path)), mapping
    if not labels:
        return None, {}
    prompts = [(l.get("prompt") or l["name"]).strip() for l in labels]
    return open_vocab(prompts), {i: l["id"] for i, l in enumerate(labels)}


def detect(project: dict, labels: list[dict], img: np.ndarray, models_dir: Path, conf: float = 0.05) -> list[dict]:
    """Pre-labels for one image in the project's label space."""
    with _lock:
        model, mapping = detector_for(project, labels, models_dir)
        if model is None:
            return []
        xyxy, sc, cl = _run(model, img, conf, bool(project["tiled"]), int(project["tile_size"]))
    out = []
    for b, s, c in zip(xyxy, sc, cl):
        lid = mapping.get(int(c))
        if lid is None:          # custom model class that has no matching project label
            continue
        out.append({"label_id": lid, "conf": float(s), "x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]), "y2": float(b[3])})
    return out


def discover(project: dict, labels: list[dict], img: np.ndarray, conf: float = 0.25) -> list[dict]:
    """'Find all objects': prompt-free YOLOE boxes every object it recognises
    (a vocabulary of ~4,600 everyday object types), without the user typing any
    label. Each box keeps the model's own name as a HINT. If the hint equals a
    project label's name or prompt, the box gets that label; otherwise it stays
    unlabelled until the user assigns a label (or creates one from the hint)."""
    h, w = img.shape[:2]
    with _lock:
        m = discover_model()
        tiled = bool(project["tiled"])
        # a box filling most of its tile/photo is a scene tag ("studio shot", "night"), not an object
        # batch=2: this model scores every box against ~4,600 object types, so a large batch needs several GB of memory
        xyxy, sc, cl = _run(m, img, conf, tiled, int(project["tile_size"]), max_box_frac=0.25 if tiled else 0.8, batch=2)
        names = m.names
    by_word = {}
    for l in labels:
        by_word.setdefault(l["name"].strip().lower(), l["id"])
        if (l.get("prompt") or "").strip():
            by_word.setdefault(l["prompt"].strip().lower(), l["id"])
    out = []
    for b, s_, c in zip(xyxy, sc, cl):
        hint = str(names[int(c)])
        out.append({"label_id": by_word.get(hint.lower()), "hint": hint, "conf": float(s_),
                    "x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]), "y2": float(b[3])})
    return out


def click_to_box(project: dict, labels: list[dict], img: np.ndarray, x: float, y: float,
                 label_id: int | None, models_dir: Path) -> dict:
    """The user clicked an object that has no box yet.

    1. Detector, very low threshold: the click confirms an object is there, so
       even a weak detection is useful; it also suggests the label.
    2. Segment Anything: outlines whatever is under the click, any domain.
       The SAM box can be scaled to match the project's labelling convention
       (project.sam_box_scale; 1.0 = tight box).
    3. Fallback: a small default box the user can resize."""
    H, W = img.shape[:2]
    tiled, tile = bool(project["tiled"]), int(project["tile_size"])
    with _lock:
        model, mapping = detector_for(project, labels, models_dir)
        if model is not None:
            if tiled:   # look only at one tile around the click
                x0 = int(min(max(x - tile / 2, 0), max(W - tile, 0))); y0 = int(min(max(y - tile / 2, 0), max(H - tile, 0)))
                r = model.predict(np.ascontiguousarray(img[y0:y0 + tile, x0:x0 + tile]), imgsz=tile, conf=0.02, verbose=False)[0]
            else:
                x0 = y0 = 0
                r = model.predict(img, imgsz=WHOLE_IMGSZ, conf=0.02, verbose=False)[0]
            best = None
            if r.boxes is not None:
                for b, s, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
                    X1, Y1, X2, Y2 = b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0
                    lid = mapping.get(int(c))
                    if lid is None or not (X1 <= x <= X2 and Y1 <= y <= Y2):
                        continue
                    area = (X2 - X1) * (Y2 - Y1)
                    # prefer the label the user has selected, then confident boxes,
                    # then among similar ones the smaller (more specific) one
                    score = float(s) + (1.0 if label_id is not None and lid == label_id else 0.0) - 1e-9 * area
                    if best is None or score > best[0]:
                        best = (score, X1, Y1, X2, Y2, float(s), lid)
            if best and best[5] >= 0.05:
                return {"x1": float(best[1]), "y1": float(best[2]), "x2": float(best[3]), "y2": float(best[4]), "label_id": int(best[6]),
                        "conf": round(best[5], 3), "method": "detector", "found": True}

        # --- SAM ---
        if tiled:
            win = 512
            x0 = int(min(max(x - win / 2, 0), max(W - win, 0))); y0 = int(min(max(y - win / 2, 0), max(H - win, 0)))
            crop, scale = np.ascontiguousarray(img[y0:y0 + win, x0:x0 + win]), 1.0
        else:   # whole photo, downscaled for speed
            x0 = y0 = 0
            scale = min(1.0, 1024 / max(H, W))
            crop = cv2.resize(img, (int(W * scale), int(H * scale))) if scale < 1 else img
        px, py = (x - x0) * scale, (y - y0) * scale
        res = sam()(crop, points=[[px, py]], labels=[1], verbose=False)[0]
    if res.masks is not None and len(res.masks.data):
        m = res.masks.data.cpu().numpy()[0] > 0.5
        if m.shape != crop.shape[:2]:
            m = cv2.resize(m.astype(np.uint8), (crop.shape[1], crop.shape[0])) > 0
        ys, xs = np.where(m)
        if len(xs):
            bw, bh = (xs.max() - xs.min() + 1), (ys.max() - ys.min() + 1)
            too_big = (max(bw, bh) > 0.6 * crop.shape[1]) if tiled else (bw * bh > 0.9 * crop.shape[0] * crop.shape[1])
            if not too_big:   # otherwise SAM selected the background
                f = float(project.get("sam_box_scale") or 1.0)
                cx, cy = x0 + (xs.min() + xs.max() + 1) / 2 / scale, y0 + (ys.min() + ys.max() + 1) / 2 / scale
                hw, hh = bw / scale * f / 2, bh / scale * f / 2
                return {"x1": float(cx - hw), "y1": float(cy - hh), "x2": float(cx + hw), "y2": float(cy + hh),
                        "label_id": label_id, "method": "sam", "found": True}
    half = 0.02 * max(W, H)
    return {"x1": x - half, "y1": y - half, "x2": x + half, "y2": y + half, "label_id": label_id,
            "method": "default", "found": False}
