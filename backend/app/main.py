"""
AI-assisted annotation platform - backend (FastAPI).

General-purpose: users create PROJECTS, each with its own LABEL SET (names,
colours and an optional AI prompt per label). Nothing about any dataset or
class list is hard-coded here.

Responsibilities
  * store projects, labels, uploaded images and boxes (SQLite, one file)
  * pre-label every uploaded image in a background thread
    (open-vocabulary YOLOE by default, or a project's own uploaded model)
  * click-to-box (detector at the click, else Segment Anything)
  * log every annotation action + active time (for the effort evaluation)
  * export a project as COCO JSON, YOLO txt or Pascal VOC XML (with images)
"""
from __future__ import annotations

import io
import json
import os
import queue
import re
import sqlite3
import threading
import time
import uuid
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import image_io, vision

# ----------------------------------------------------------------------------
# Paths & settings
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))
IMG_DIR, THUMB_DIR, ORIG_DIR = DATA_DIR / "images", DATA_DIR / "thumbs", DATA_DIR / "originals"
DB_PATH = DATA_DIR / "annotations.db"
PRELABEL_CONF = float(os.getenv("PRELABEL_CONF", "0.05"))   # store weak suggestions too; the UI slider filters
PALETTE = ["#d7263d", "#1f9d55", "#8a9a12", "#2b6cb0", "#dd6b20", "#805ad5", "#d53f8c", "#00a3c4", "#975a16", "#4a5568"]
for d in (IMG_DIR, THUMB_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Database
# ----------------------------------------------------------------------------
_db_lock = threading.RLock()
_db = sqlite3.connect(DB_PATH, check_same_thread=False)
_db.row_factory = sqlite3.Row


def q(sql: str, args=(), one=False):
    with _db_lock:
        cur = _db.execute(sql, args)
        _db.commit()
        rows = [dict(r) for r in cur.fetchall()]
    return (rows[0] if rows else None) if one else rows


def insert(sql: str, args=()) -> int:
    with _db_lock:
        cur = _db.execute(sql, args)
        _db.commit()
        return cur.lastrowid


SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, description TEXT DEFAULT '',
    model_type TEXT DEFAULT 'open_vocab',   -- 'open_vocab' (YOLOE, zero-shot) or 'custom' (uploaded YOLO .pt)
    custom_model TEXT,                      -- file name inside MODELS_DIR
    tiled INT DEFAULT 0, tile_size INT DEFAULT 640,
    sam_box_scale REAL DEFAULT 1.0,         -- scale SAM boxes to the project's labelling convention
    default_conf REAL DEFAULT 0.25,         -- initial position of the confidence slider
    created REAL);
CREATE TABLE IF NOT EXISTS labels (
    id INTEGER PRIMARY KEY AUTOINCREMENT, project_id INT, name TEXT, color TEXT,
    prompt TEXT DEFAULT '',                 -- text the AI searches for (defaults to the name)
    position INT);
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT, project_id INT,
    filename TEXT, stored TEXT, width INT, height INT,
    mode TEXT DEFAULT 'assisted',      -- 'assisted' (AI on) or 'manual' (baseline, AI off)
    status TEXT DEFAULT 'queued',      -- queued -> processing -> ready -> done
    ai_seconds REAL DEFAULT 0, work_seconds REAL DEFAULT 0, created REAL);
CREATE TABLE IF NOT EXISTS boxes (
    id TEXT PRIMARY KEY, image_id INT, label_id INT,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL,
    source TEXT,                       -- 'model', 'manual' or 'sam' (AI click)
    conf REAL, verified INT DEFAULT 0, edited INT DEFAULT 0,
    hint TEXT);                        -- object name from "find all objects" (prompt-free AI)
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, image_id INT, ts REAL, action TEXT, box_id TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def migrate():
    """Create tables; upgrade a version-1 database (single fixed project) if found."""
    with _db_lock:
        cols = {r[1] for r in _db.execute("PRAGMA table_info(images)")}
        old_v1 = bool(cols) and "project_id" not in cols
        if old_v1:
            _db.execute("ALTER TABLE images ADD COLUMN project_id INT")
            _db.execute("ALTER TABLE boxes RENAME COLUMN cls TO label_id")
        _db.executescript(SCHEMA)
        if "hint" not in {r[1] for r in _db.execute("PRAGMA table_info(boxes)")}:
            _db.execute("ALTER TABLE boxes ADD COLUMN hint TEXT")
        if old_v1:
            # version 1 only knew the sticky-trap case study: move it into its own project
            has_model = (MODELS_DIR / "sticky_detector.pt").exists()
            pid = _db.execute(
                "INSERT INTO projects (name, description, model_type, custom_model, tiled, tile_size, sam_box_scale, default_conf, created) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                ("Greenhouse sticky traps", "Case study: insects on yellow sticky traps (migrated from version 1)",
                 "custom" if has_model else "open_vocab", "sticky_detector.pt" if has_model else None,
                 1, 640, 1.64, 0.40, time.time())).lastrowid
            ids = []
            for pos, (name, color, prompt) in enumerate([("whitefly", "#d7263d", "insect"),
                                                         ("macrolophus", "#1f9d55", "green bug"),
                                                         ("nesidiocoris", "#8a9a12", "green bug")]):
                ids.append(_db.execute("INSERT INTO labels (project_id, name, color, prompt, position) VALUES (?,?,?,?,?)",
                                       (pid, name, color, prompt, pos)).lastrowid)
            _db.execute("UPDATE images SET project_id=?", (pid,))
            for old, new in enumerate(ids):   # old class index -> new label id (temporary negative to avoid clashes)
                _db.execute("UPDATE boxes SET label_id=? WHERE label_id=?", (-new, old))
            _db.execute("UPDATE boxes SET label_id=-label_id WHERE label_id<0")
            print(f"[migrate] version-1 data moved into project {pid}")
        _db.execute("INSERT OR REPLACE INTO meta VALUES ('schema_version', '2')")
        _db.commit()


migrate()


def project_or_404(pid: int) -> dict:
    p = q("SELECT * FROM projects WHERE id=?", (pid,), one=True)
    if not p:
        raise HTTPException(404, "project not found")
    return p


def labels_of(pid: int) -> list[dict]:
    return q("SELECT * FROM labels WHERE project_id=? ORDER BY position, id", (pid,))


def image_or_404(iid: int) -> dict:
    im = q("SELECT * FROM images WHERE id=?", (iid,), one=True)
    if not im:
        raise HTTPException(404, "image not found")
    return im


# ----------------------------------------------------------------------------
# Background pre-labelling worker
# ----------------------------------------------------------------------------
jobs: "queue.Queue[int]" = queue.Queue()


def worker():
    while True:
        iid = jobs.get()
        try:
            im = q("SELECT * FROM images WHERE id=?", (iid,), one=True)
            if not im:
                continue
            q("UPDATE images SET status='processing' WHERE id=?", (iid,))
            project, labels = project_or_404(im["project_id"]), labels_of(im["project_id"])
            t0 = time.time()
            img = vision.read_image(IMG_DIR / im["stored"])
            if labels:
                preds, src = vision.detect(project, labels, img, MODELS_DIR, PRELABEL_CONF), "model"
            else:   # no labels yet: find every object the AI knows; the user names them
                preds, src = vision.discover(project, labels, img), "discover"
            dt = time.time() - t0
            with _db_lock:
                # replace only suggestions the user has not touched
                _db.execute("DELETE FROM boxes WHERE image_id=? AND source IN ('model','discover') AND verified=0 AND edited=0", (iid,))
                _db.executemany("INSERT INTO boxes VALUES (?,?,?,?,?,?,?,?,?,0,0,?)",
                                [(uuid.uuid4().hex[:12], iid, p["label_id"], p["x1"], p["y1"], p["x2"], p["y2"], src, p["conf"], p.get("hint"))
                                 for p in preds])
                _db.execute("UPDATE images SET status=CASE WHEN status='done' THEN 'done' ELSE 'ready' END, ai_seconds=? WHERE id=?", (dt, iid))
                _db.commit()
            print(f"[ai] image {iid}: {len(preds)} suggestions in {dt:.1f}s")
        except Exception as e:
            print(f"[error] pre-labelling image {iid}: {e!r}")
            q("UPDATE images SET status='ready' WHERE id=? AND status!='done'", (iid,))
        finally:
            jobs.task_done()


threading.Thread(target=worker, daemon=True).start()
for r in q("SELECT id FROM images WHERE status IN ('queued','processing')"):
    jobs.put(r["id"])

app = FastAPI(title="AI-assisted annotation platform")


# ----------------------------------------------------------------------------
# Projects & labels
# ----------------------------------------------------------------------------
class LabelIn(BaseModel):
    name: str
    color: str | None = None
    prompt: str | None = None


class ProjectIn(BaseModel):
    name: str
    description: str = ""
    labels: list[LabelIn] = []
    tiled: bool = False


class ProjectPatch(BaseModel):
    name: str | None = None
    description: str | None = None
    model_type: str | None = None
    tiled: bool | None = None
    tile_size: int | None = None
    sam_box_scale: float | None = None
    default_conf: float | None = None


def project_summary(p: dict) -> dict:
    st = q("SELECT COUNT(*) n, SUM(status='done') done FROM images WHERE project_id=?", (p["id"],), one=True)
    thumb = q("SELECT id FROM images WHERE project_id=? ORDER BY id LIMIT 1", (p["id"],), one=True)
    return {**p, "labels": labels_of(p["id"]), "n_images": st["n"] or 0, "n_done": st["done"] or 0,
            "thumb_image": thumb["id"] if thumb else None}


@app.get("/api/projects")
def list_projects():
    return [project_summary(p) for p in q("SELECT * FROM projects ORDER BY id DESC")]


@app.post("/api/projects")
def create_project(p: ProjectIn):
    if not p.name.strip():
        raise HTTPException(400, "Project name is required")
    pid = insert("INSERT INTO projects (name, description, tiled, created) VALUES (?,?,?,?)",
                 (p.name.strip(), p.description, int(p.tiled), time.time()))
    for i, l in enumerate(p.labels):
        if l.name.strip():
            insert("INSERT INTO labels (project_id, name, color, prompt, position) VALUES (?,?,?,?,?)",
                   (pid, l.name.strip(), l.color or PALETTE[i % len(PALETTE)], (l.prompt or "").strip(), i))
    return project_summary(project_or_404(pid))


@app.get("/api/projects/{pid}")
def get_project(pid: int):
    return project_summary(project_or_404(pid))


@app.patch("/api/projects/{pid}")
def patch_project(pid: int, p: ProjectPatch):
    project_or_404(pid)
    upd = p.model_dump(exclude_none=True)
    if "model_type" in upd and upd["model_type"] not in ("open_vocab", "custom"):
        raise HTTPException(400, "model_type must be open_vocab or custom")
    if "tiled" in upd:
        upd["tiled"] = int(upd["tiled"])
    for k, v in upd.items():
        q(f"UPDATE projects SET {k}=? WHERE id=?", (v, pid))
    return project_summary(project_or_404(pid))


@app.delete("/api/projects/{pid}")
def delete_project(pid: int):
    for im in q("SELECT id FROM images WHERE project_id=?", (pid,)):
        delete_image(im["id"])
    q("DELETE FROM labels WHERE project_id=?", (pid,))
    q("DELETE FROM projects WHERE id=?", (pid,))
    return {"ok": True}


@app.post("/api/projects/{pid}/labels")
def add_label(pid: int, l: LabelIn):
    project_or_404(pid)
    if not l.name.strip():
        raise HTTPException(400, "Label name is required")
    if any(x["name"].lower() == l.name.strip().lower() for x in labels_of(pid)):
        raise HTTPException(400, f'This project already has a label "{l.name.strip()}"')
    pos = len(labels_of(pid))
    lid = insert("INSERT INTO labels (project_id, name, color, prompt, position) VALUES (?,?,?,?,?)",
                 (pid, l.name.strip(), l.color or PALETTE[pos % len(PALETTE)], (l.prompt or "").strip(), pos))
    return q("SELECT * FROM labels WHERE id=?", (lid,), one=True)


@app.patch("/api/labels/{lid}")
def patch_label(lid: int, l: LabelIn):
    if not q("SELECT id FROM labels WHERE id=?", (lid,), one=True):
        raise HTTPException(404)
    q("UPDATE labels SET name=?, color=COALESCE(?, color), prompt=COALESCE(?, prompt) WHERE id=?",
      (l.name.strip(), l.color, None if l.prompt is None else l.prompt.strip(), lid))
    return q("SELECT * FROM labels WHERE id=?", (lid,), one=True)


@app.delete("/api/labels/{lid}")
def delete_label(lid: int, force: bool = False):
    n = q("SELECT COUNT(*) n FROM boxes WHERE label_id=? AND (source!='model' OR verified=1 OR edited=1)", (lid,), one=True)["n"]
    if n and not force:
        raise HTTPException(400, f"{n} boxes use this label. Delete anyway?")
    q("DELETE FROM boxes WHERE label_id=?", (lid,))
    q("DELETE FROM labels WHERE id=?", (lid,))
    return {"ok": True}


@app.post("/api/projects/{pid}/model")
async def upload_model(pid: int, file: UploadFile = File(...)):
    """Plug in a project-specific YOLO model (e.g. trained in Colab on this project's export)."""
    project_or_404(pid)
    if not file.filename.endswith(".pt"):
        raise HTTPException(400, "Please upload an Ultralytics YOLO .pt file")
    name = f"project{pid}_{re.sub(r'[^A-Za-z0-9_.-]', '_', file.filename)}"
    path = MODELS_DIR / name
    path.write_bytes(await file.read())
    try:
        names = vision.model_class_names(str(path))
    except Exception as e:
        path.unlink(missing_ok=True)
        raise HTTPException(400, f"Could not load this model: {e}")
    q("UPDATE projects SET model_type='custom', custom_model=? WHERE id=?", (name, pid))
    return {"ok": True, **model_info(pid), "model_classes": names}


def model_info(pid: int) -> dict:
    p, labels = project_or_404(pid), labels_of(pid)
    info = {"model_type": p["model_type"], "custom_model": p["custom_model"], "model_classes": [], "unmatched_labels": []}
    if p["model_type"] == "custom" and p["custom_model"] and (MODELS_DIR / p["custom_model"]).exists():
        names = vision.model_class_names(str(MODELS_DIR / p["custom_model"]))
        info["model_classes"] = names
        lower = {n.lower() for n in names}
        info["unmatched_labels"] = [l["name"] for l in labels if l["name"].lower() not in lower]
    return info


@app.get("/api/projects/{pid}/model")
def get_model(pid: int):
    return model_info(pid)


@app.post("/api/projects/{pid}/prelabel")
def prelabel_project(pid: int):
    """Re-run the AI on all unfinished AI-assisted images (e.g. after editing labels or prompts)."""
    ids = [r["id"] for r in q("SELECT id FROM images WHERE project_id=? AND mode='assisted' AND status!='done'", (pid,))]
    for i in ids:
        q("UPDATE images SET status='queued' WHERE id=?", (i,))
        jobs.put(i)
    return {"queued": len(ids)}


# ----------------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------------
def counts_for(iid: int, min_conf: float) -> dict:
    rows = q("SELECT label_id, COUNT(*) n FROM boxes WHERE image_id=? AND label_id IS NOT NULL AND (source NOT IN ('model','discover') OR verified=1 OR edited=1 OR conf>=?) GROUP BY label_id",
             (iid, min_conf))
    return {str(r["label_id"]): r["n"] for r in rows}


@app.get("/api/projects/{pid}/images")
def list_images(pid: int):
    p = project_or_404(pid)
    rows = q("SELECT id, filename, width, height, mode, status, work_seconds FROM images WHERE project_id=? ORDER BY id", (pid,))
    for r in rows:
        r["counts"] = counts_for(r["id"], p["default_conf"])
    return rows


@app.post("/api/projects/{pid}/images")
async def upload(pid: int, files: list[UploadFile] = File(...), mode: str = Form("assisted")):
    project_or_404(pid)
    if mode not in ("assisted", "manual"):
        raise HTTPException(400, "mode must be 'assisted' or 'manual'")
    ids = []
    for f in files:
        data = await f.read()
        try:   # ordinary images, 16-bit images and DICOM (medical) files
            img, to_store, ext, _info = image_io.decode_upload(f.filename, data)
        except ValueError as e:
            raise HTTPException(400, str(e))
        name = Path(f.filename).name
        stored = f"{uuid.uuid4().hex[:10]}_{Path(name).stem + ext if ext else name}"
        (IMG_DIR / stored).write_bytes(to_store)
        if ext:   # converted (e.g. DICOM -> PNG): keep the original file too
            ORIG_DIR.mkdir(exist_ok=True)
            (ORIG_DIR / f"{Path(stored).stem}{Path(name).suffix or '.orig'}").write_bytes(data)
        h, w = img.shape[:2]
        iid = insert("INSERT INTO images (project_id, filename, stored, width, height, mode, status, created) VALUES (?,?,?,?,?,?,?,?)",
                     (pid, f.filename, stored, w, h, mode, "queued" if mode == "assisted" else "ready", time.time()))
        ids.append(iid)
        if mode == "assisted":
            jobs.put(iid)
    return {"ids": ids}


@app.get("/api/images/{iid}")
def get_image(iid: int):
    im = image_or_404(iid)
    im["boxes"] = q("SELECT * FROM boxes WHERE image_id=?", (iid,))
    im["project"] = project_summary(project_or_404(im["project_id"]))
    ids = [r["id"] for r in q("SELECT id FROM images WHERE project_id=? ORDER BY id", (im["project_id"],))]
    i = ids.index(iid)
    im["prev_id"] = ids[i - 1] if i > 0 else None
    im["next_id"] = ids[i + 1] if i + 1 < len(ids) else None
    return im


@app.get("/api/images/{iid}/file")
def image_file(iid: int):
    return FileResponse(IMG_DIR / image_or_404(iid)["stored"])


@app.get("/api/images/{iid}/thumb")
def thumb(iid: int):
    im = image_or_404(iid)
    t = THUMB_DIR / f"{iid}.jpg"
    if not t.exists():
        img = vision.read_image(IMG_DIR / im["stored"])
        h, w = img.shape[:2]
        cv2.imwrite(str(t), cv2.resize(img, (480, max(1, int(480 * h / w))), interpolation=cv2.INTER_AREA))
    return FileResponse(t)


class Box(BaseModel):
    id: str
    label_id: int | None = None      # None = found by "find all objects", not named yet
    x1: float
    y1: float
    x2: float
    y2: float
    source: str = "manual"
    conf: float | None = None
    verified: int = 0
    edited: int = 0
    hint: str | None = None


class Event(BaseModel):
    ts: float
    action: str
    box_id: str | None = None
    detail: str | None = None


class SavePayload(BaseModel):
    boxes: list[Box]
    events: list[Event] = []
    work_seconds: float | None = None
    status: str | None = None
    min_conf: float | None = None   # when marking done: drop untouched suggestions below this


@app.put("/api/images/{iid}")
def save(iid: int, p: SavePayload):
    image_or_404(iid)
    boxes = p.boxes
    if p.status == "done":
        # boxes that never got a label are not part of the final annotation
        boxes = [b for b in boxes if b.label_id is not None]
        if p.min_conf is not None:   # nor are hidden low-confidence suggestions nobody touched
            boxes = [b for b in boxes if b.source not in ("model", "discover") or b.verified or b.edited or (b.conf or 0) >= p.min_conf]
        # what is kept is now the final annotation: lock it, so re-opening the image later
        # with a higher confidence slider can never silently remove these boxes
        for b in boxes:
            b.verified = 1
    with _db_lock:
        _db.execute("DELETE FROM boxes WHERE image_id=?", (iid,))
        _db.executemany("INSERT INTO boxes VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        [(b.id, iid, b.label_id, b.x1, b.y1, b.x2, b.y2, b.source, b.conf, b.verified, b.edited, b.hint) for b in boxes])
        _db.executemany("INSERT INTO events (image_id, ts, action, box_id, detail) VALUES (?,?,?,?,?)",
                        [(iid, e.ts, e.action, e.box_id, e.detail) for e in p.events])
        if p.work_seconds is not None:
            _db.execute("UPDATE images SET work_seconds=? WHERE id=?", (p.work_seconds, iid))
        if p.status in ("ready", "done"):
            _db.execute("UPDATE images SET status=? WHERE id=?", (p.status, iid))
        _db.commit()
    return {"ok": True, "n_boxes": len(boxes)}


@app.post("/api/images/{iid}/prelabel")
def rerun(iid: int):
    q("UPDATE images SET status='queued', mode='assisted' WHERE id=?", (iid,))
    jobs.put(iid)
    return {"ok": True}


@app.delete("/api/images/{iid}")
def delete_image(iid: int):
    im = q("SELECT stored FROM images WHERE id=?", (iid,), one=True)
    if im:
        (IMG_DIR / im["stored"]).unlink(missing_ok=True)
        (THUMB_DIR / f"{iid}.jpg").unlink(missing_ok=True)
        for o in ORIG_DIR.glob(f"{Path(im['stored']).stem}.*") if ORIG_DIR.exists() else []:
            o.unlink(missing_ok=True)
    for t in ("boxes", "events"):
        q(f"DELETE FROM {t} WHERE image_id=?", (iid,))
    q("DELETE FROM images WHERE id=?", (iid,))
    return {"ok": True}


@app.post("/api/images/{iid}/discover")
def discover_objects(iid: int):
    """'Find all objects' on demand: prompt-free AI suggestions (with object-name hints)."""
    im = image_or_404(iid)
    if im["mode"] == "manual":
        raise HTTPException(400, "AI is switched off for manual-baseline images")
    t0 = time.time()
    preds = vision.discover(project_or_404(im["project_id"]), labels_of(im["project_id"]), vision.read_image(IMG_DIR / im["stored"]))
    boxes = [{"id": uuid.uuid4().hex[:12], "image_id": iid, "source": "discover", "verified": 0, "edited": 0, **p} for p in preds]
    return {"boxes": boxes, "seconds": round(time.time() - t0, 2)}


class Click(BaseModel):
    x: float
    y: float
    label_id: int | None = None


@app.post("/api/images/{iid}/click")
def click(iid: int, c: Click):
    im = image_or_404(iid)
    if im["mode"] == "manual":
        raise HTTPException(400, "AI is switched off for manual-baseline images")
    t0 = time.time()
    r = vision.click_to_box(project_or_404(im["project_id"]), labels_of(im["project_id"]),
                            vision.read_image(IMG_DIR / im["stored"]), c.x, c.y, c.label_id, MODELS_DIR)
    return {**r, "seconds": round(time.time() - t0, 2)}


# ----------------------------------------------------------------------------
# Effort statistics (used by the evaluation)
# ----------------------------------------------------------------------------
@app.get("/api/projects/{pid}/stats")
def stats(pid: int):
    out = []
    for r in q("SELECT id, filename, mode, status, work_seconds, ai_seconds FROM images WHERE project_id=? ORDER BY id", (pid,)):
        ev = q("SELECT action, COUNT(*) n FROM events WHERE image_id=? GROUP BY action", (r["id"],))
        r["actions"] = {e["action"]: e["n"] for e in ev}
        r["n_actions"] = sum(r["actions"].values())
        r["n_boxes"] = q("SELECT COUNT(*) n FROM boxes WHERE image_id=?", (r["id"],), one=True)["n"]
        out.append(r)
    return out


@app.get("/api/stats")
def all_stats():
    return {p["id"]: {"project": p["name"], "images": stats(p["id"])} for p in q("SELECT id, name FROM projects")}


# ----------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------
@app.get("/api/projects/{pid}/export")
def export(pid: int, format: str = "coco", only_done: bool = True):
    p = project_or_404(pid)
    if format not in ("coco", "yolo", "voc"):
        raise HTTPException(400, "format must be coco, yolo or voc")
    labels = labels_of(pid)
    idx = {l["id"]: i for i, l in enumerate(labels)}          # label id -> 0-based class index
    name_of = {l["id"]: l["name"] for l in labels}
    imgs = q("SELECT * FROM images WHERE project_id=?" + (" AND status='done'" if only_done else "") + " ORDER BY id", (pid,))
    if not imgs:
        raise HTTPException(400, "No finished images to export yet - mark images as done first.")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        coco = {"info": {"description": f"{p['name']} - exported from the AI-assisted annotation platform",
                         "date_created": time.strftime("%Y-%m-%d")},
                "categories": [{"id": i + 1, "name": l["name"]} for i, l in enumerate(labels)],
                "images": [], "annotations": []}
        aid = 1
        for im in imgs:
            # the exported picture keeps the stored format (a DICOM upload is exported as its PNG rendering)
            fname = f"{im['id']:05d}_{Path(im['filename']).stem}{Path(im['stored']).suffix}"
            z.write(IMG_DIR / im["stored"], f"images/{fname}", compress_type=zipfile.ZIP_STORED)   # JPEGs are already compressed
            boxes = [b for b in q("SELECT * FROM boxes WHERE image_id=?", (im["id"],)) if b["label_id"] in idx]
            W, H = im["width"], im["height"]
            if format == "coco":
                coco["images"].append({"id": im["id"], "file_name": fname, "width": W, "height": H})
                for b in boxes:
                    w, h = b["x2"] - b["x1"], b["y2"] - b["y1"]
                    coco["annotations"].append({"id": aid, "image_id": im["id"], "category_id": idx[b["label_id"]] + 1,
                                                "bbox": [round(b["x1"], 1), round(b["y1"], 1), round(w, 1), round(h, 1)],
                                                "area": round(w * h, 1), "iscrowd": 0})
                    aid += 1
            elif format == "yolo":
                z.writestr(f"labels/{Path(fname).stem}.txt", "\n".join(
                    f"{idx[b['label_id']]} {(b['x1'] + b['x2']) / 2 / W:.6f} {(b['y1'] + b['y2']) / 2 / H:.6f} "
                    f"{(b['x2'] - b['x1']) / W:.6f} {(b['y2'] - b['y1']) / H:.6f}" for b in boxes))
            else:
                a = ET.Element("annotation")
                ET.SubElement(a, "filename").text = fname
                s = ET.SubElement(a, "size")
                for k, v in (("width", W), ("height", H), ("depth", 3)):
                    ET.SubElement(s, k).text = str(v)
                for b in boxes:
                    o = ET.SubElement(a, "object")
                    ET.SubElement(o, "name").text = name_of[b["label_id"]]
                    ET.SubElement(o, "difficult").text = "0"
                    bb = ET.SubElement(o, "bndbox")
                    for k, t in (("x1", "xmin"), ("y1", "ymin"), ("x2", "xmax"), ("y2", "ymax")):
                        ET.SubElement(bb, t).text = str(int(round(b[k])))
                ET.indent(a)
                z.writestr(f"annotations/{Path(fname).stem}.xml", ET.tostring(a, encoding="unicode"))
        if format == "coco":
            z.writestr("annotations.json", json.dumps(coco, indent=1))
        if format == "yolo":
            z.writestr("data.yaml", "path: .\ntrain: images\nval: images\nnames:\n" + "".join(f"  {i}: {l['name']}\n" for i, l in enumerate(labels)))
        z.writestr("README.txt", f"Project: {p['name']}\n{len(imgs)} images, {format.upper()} format.\n"
                                 f"Labels: {', '.join(l['name'] for l in labels)}\n")
    buf.seek(0)
    slug = re.sub(r"[^a-z0-9]+", "_", p["name"].lower()).strip("_") or "project"
    return StreamingResponse(buf, media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="{slug}_{format}_{time.strftime("%Y%m%d_%H%M")}.zip"'})


@app.get("/api/config")
def config():
    return {"palette": PALETTE, "open_vocab_model": vision.OPEN_VOCAB_WEIGHTS, "prelabel_conf": PRELABEL_CONF}


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
