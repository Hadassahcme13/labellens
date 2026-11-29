"""
sticky_utils.py - shared helpers for the Sticky-Trap Annotator project.

The same file is used in three places:
  1. the Colab training notebook (to build the tiled training set),
  2. the web app backend (to run the model on full-size trap photos),
  3. the evaluation scripts (to measure mAP and effort saved).
Keeping one copy guarantees that training, the app and the evaluation
all cut images into tiles in exactly the same way.

Why tiling?  A trap photo is 5184 x 3456 px, but a whitefly is only
~50 px wide. Shrinking the whole photo to the detector's 640 px input
would make a whitefly ~6 px wide (invisible). Instead we cut the photo
into overlapping 640 px tiles at full resolution, detect on each tile,
shift the boxes back to photo coordinates and merge duplicates with NMS.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------
# Order matters: index 0, 1, 2 are the class ids the model predicts.
CLASSES = ["whitefly", "macrolophus", "nesidiocoris"]
# Codes used in the dataset's Pascal VOC XML files.
VOC_CODES = {"WF": 0, "MR": 1, "NC": 2}
# Whitefly is the PEST; Macrolophus and Nesidiocoris are BENEFICIAL predators
# that growers release on purpose. The app colours them differently.
ROLE = {0: "pest", 1: "beneficial", 2: "beneficial"}


# ----------------------------------------------------------------------------
# Reading data
# ----------------------------------------------------------------------------
def read_image(path: str | Path) -> np.ndarray:
    """Read an image as BGR uint8, ignoring EXIF rotation flags so that
    pixel coordinates always match the annotation files."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise FileNotFoundError(path)
    return img


def parse_voc(xml_path: str | Path) -> list[dict]:
    """Parse one Pascal VOC XML file -> list of boxes
    [{'cls': int, 'x1':..,'y1':..,'x2':..,'y2':..}, ...]"""
    root = ET.parse(xml_path).getroot()
    boxes = []
    for obj in root.findall("object"):
        code = obj.find("name").text.strip().upper()
        if code not in VOC_CODES:
            print(f"[warn] unknown class '{code}' in {xml_path} - skipped")
            continue
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        boxes.append({"cls": VOC_CODES[code], "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return boxes


# ----------------------------------------------------------------------------
# Tiling
# ----------------------------------------------------------------------------
def tile_starts(length: int, tile: int, stride: int) -> list[int]:
    """Start positions so that tiles of size `tile` cover [0, length)
    completely; the last tile is pushed back to end exactly at the border."""
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] + tile < length:
        starts.append(length - tile)
    return starts


def tile_grid(width: int, height: int, tile: int = 640, overlap: float = 0.2) -> list[tuple[int, int]]:
    """All (x0, y0) top-left corners of the tiles covering an image."""
    stride = int(tile * (1 - overlap))
    return [(x, y) for y in tile_starts(height, tile, stride) for x in tile_starts(width, tile, stride)]


def boxes_in_tile(boxes: list[dict], x0: int, y0: int, tile: int, min_visible: float = 0.5) -> list[dict]:
    """Boxes that fall inside a tile, clipped and shifted to tile coordinates.
    A box is kept only if at least `min_visible` of its area lies in the tile
    (an insect cut in half at the tile edge is better left to the next tile,
    which - thanks to the overlap - sees it whole)."""
    out = []
    for b in boxes:
        cx1, cy1 = max(b["x1"], x0), max(b["y1"], y0)
        cx2, cy2 = min(b["x2"], x0 + tile), min(b["y2"], y0 + tile)
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        area = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
        if (cx2 - cx1) * (cy2 - cy1) / max(area, 1e-6) < min_visible:
            continue
        out.append({"cls": b["cls"], "x1": cx1 - x0, "y1": cy1 - y0, "x2": cx2 - x0, "y2": cy2 - y0})
    return out


def to_yolo_lines(boxes: list[dict], w: int, h: int) -> list[str]:
    """Pixel boxes -> YOLO txt lines 'cls cx cy bw bh' (normalised 0..1)."""
    lines = []
    for b in boxes:
        cx, cy = (b["x1"] + b["x2"]) / 2 / w, (b["y1"] + b["y2"]) / 2 / h
        bw, bh = (b["x2"] - b["x1"]) / w, (b["y2"] - b["y1"]) / h
        lines.append(f"{b['cls']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


# ----------------------------------------------------------------------------
# Full-image inference (used by the app and the evaluation)
# ----------------------------------------------------------------------------
def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Plain numpy non-maximum suppression; returns kept indices."""
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_o = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
        iou = inter / (area_i + area_o - inter + 1e-9)
        order = order[1:][iou < iou_thr]
    return np.array(keep, dtype=int)


def predict_tiled(model, img: np.ndarray, tile: int = 640, overlap: float = 0.2,
                  conf: float = 0.25, iou: float = 0.5, batch: int = 16, device=None) -> list[dict]:
    """Run an Ultralytics YOLO model on a full-size BGR image via tiling.

    Returns [{'cls','conf','x1','y1','x2','y2'}, ...] in full-image pixels.
    Duplicates from overlapping tiles are merged with class-agnostic NMS
    (one insect = one box, even if two tiles disagreed on its species)."""
    h, w = img.shape[:2]
    grid = tile_grid(w, h, tile, overlap)
    all_xyxy, all_conf, all_cls = [], [], []
    for i in range(0, len(grid), batch):
        chunk = grid[i:i + batch]
        crops = [img[y:y + tile, x:x + tile] for x, y in chunk]
        results = model.predict(crops, imgsz=tile, conf=conf, verbose=False, device=device)
        for (x0, y0), r in zip(chunk, results):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            xyxy[:, [0, 2]] += x0
            xyxy[:, [1, 3]] += y0
            all_xyxy.append(xyxy)
            all_conf.append(r.boxes.conf.cpu().numpy())
            all_cls.append(r.boxes.cls.cpu().numpy().astype(int))
    if not all_xyxy:
        return []
    xyxy, scores, cls = np.concatenate(all_xyxy), np.concatenate(all_conf), np.concatenate(all_cls)
    keep = nms(xyxy, scores, iou)
    return [{"cls": int(cls[k]), "conf": float(scores[k]),
             "x1": float(xyxy[k, 0]), "y1": float(xyxy[k, 1]),
             "x2": float(xyxy[k, 2]), "y2": float(xyxy[k, 3])} for k in keep]


def draw_boxes(img: np.ndarray, boxes: list[dict], thickness: int = 4) -> np.ndarray:
    """Draw boxes on a copy of a BGR image: red = pest, green = beneficial."""
    out = img.copy()
    for b in boxes:
        color = (0, 0, 255) if ROLE[b["cls"]] == "pest" else (0, 170, 0)
        cv2.rectangle(out, (int(b["x1"]), int(b["y1"])), (int(b["x2"]), int(b["y2"])), color, thickness)
    return out
