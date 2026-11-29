"""
eval_lib.py - evaluation helpers for the LabelLens case study (sticky traps).

Everything here is our own code (no pycocotools): box matching, COCO-style
average precision, the threshold sweep with a time model, and the click-to-box
evaluation. It is used by notebooks/02_evaluation.ipynb and evaluation/user_study.py.
"""
from __future__ import annotations

import numpy as np

CLASSES = ["whitefly", "macrolophus", "nesidiocoris"]


# ----------------------------------------------------------------------------
# Boxes
# ----------------------------------------------------------------------------
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box in a (N,4) and b (M,4), xyxy."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def greedy_match(pred_xyxy, pred_conf, gt_xyxy, thr):
    """Match predictions (highest confidence first) to ground truth at IoU >= thr.
    Returns list of (pred_index, gt_index, iou)."""
    if len(pred_xyxy) == 0 or len(gt_xyxy) == 0:
        return []
    M = iou_matrix(np.asarray(pred_xyxy, float), np.asarray(gt_xyxy, float))
    used, out = set(), []
    for i in np.argsort(-np.asarray(pred_conf)):
        j = int(np.argmax(np.where([k not in used for k in range(M.shape[1])], M[i], -1)))
        if M[i, j] >= thr and j not in used:
            used.add(j); out.append((int(i), j, float(M[i, j])))
    return out


# ----------------------------------------------------------------------------
# Average precision (COCO-style, 101-point interpolation)
# ----------------------------------------------------------------------------
def average_precision(dets: list[tuple], n_gt: int) -> float:
    """dets = [(conf, is_tp), ...] for one class over the whole test set."""
    if n_gt == 0:
        return float("nan")
    if not dets:
        return 0.0
    dets = sorted(dets, key=lambda d: -d[0])
    tp = np.cumsum([d[1] for d in dets]); fp = np.cumsum([not d[1] for d in dets])
    rec = tp / n_gt; prec = tp / np.maximum(tp + fp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1]            # precision envelope
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        idx = np.searchsorted(rec, r, side="left")
        ap += prec[idx] if idx < len(prec) else 0.0
    return ap / 101


def evaluate_map(images: list[dict], class_agnostic: bool = False, iou_thrs=None, names=None) -> dict:
    """images = [{'gt': [(cls, xyxy)], 'pred': [(cls, conf, xyxy)]}, ...]
    Returns AP per class at IoU 0.5, mAP50 and mAP50-95 (mean over classes present).
    names: class names (default: the sticky-trap classes)."""
    names = names or CLASSES
    iou_thrs = iou_thrs if iou_thrs is not None else np.arange(0.5, 0.96, 0.05)
    classes = [0] if class_agnostic else range(len(names))
    ap = {}                                          # (cls, thr) -> AP
    for c in classes:
        for t in iou_thrs:
            dets, n_gt = [], 0
            for im in images:
                g = [b for k, b in im["gt"] if class_agnostic or k == c]
                p = [(s, b) for k, s, b in im["pred"] if class_agnostic or k == c]
                n_gt += len(g)
                m = greedy_match([b for _, b in p], [s for s, _ in p], g, t)
                hit = {i for i, _, _ in m}
                dets += [(s, i in hit) for i, (s, _) in enumerate(p)]
            ap[(c, round(float(t), 2))] = average_precision(dets, n_gt)
    present = [c for c in classes if not np.isnan(ap[(c, 0.5)])]
    out = {"mAP50": float(np.mean([ap[(c, 0.5)] for c in present])),
           "mAP50_95": float(np.mean([np.mean([ap[(c, round(float(t), 2))] for t in iou_thrs]) for c in present]))}
    if not class_agnostic:
        out.update({f"AP50_{names[c]}": ap[(c, 0.5)] for c in classes})
    return out


# ----------------------------------------------------------------------------
# What the annotator has to do with a given set of suggestions
# ----------------------------------------------------------------------------
def correction_counts(gt, pred, conf_thr, iou_thr=0.3):
    """Simulated annotator: turn the suggestions shown at `conf_thr` into the
    ground truth. accept = right box, right class; reclass = right box, wrong
    class; delete = false box; draw = missed insect (drawn by hand)."""
    p = [(k, s, b) for k, s, b in pred if s >= conf_thr]
    m = greedy_match([b for *_, b in p], [s for _, s, _ in p], [b for _, b in gt], iou_thr)
    accept = sum(p[i][0] == gt[j][0] for i, j, _ in m)
    reclass = len(m) - accept
    return {"accept": accept, "reclass": reclass, "delete": len(p) - len(m), "draw": len(gt) - len(m)}


def simulated_seconds(c: dict, t_review: float, t_draw: float) -> float:
    """Time model calibrated on the real user study: every reviewed suggestion
    (accept / delete / reclass) costs t_review, every hand-drawn box t_draw."""
    return (c["accept"] + c["reclass"] + c["delete"]) * t_review + c["draw"] * t_draw
