# LabelLens — AI-assisted image annotation platform

**A general-purpose web app for labelling images with bounding boxes, where AI does most of the work.**

Create a project, type the labels you need (e.g. `car`, `pothole`, `whitefly`), upload images from any domain, and you get
AI suggestions right away, with **no training needed**. You review them with the keyboard, fix the rest with a single click,
and export the dataset in COCO, YOLO or Pascal VOC format.

| AI assistance | What it does | Works for new domains / classes? |
|---|---|---|
| **Zero-shot pre-labelling** (YOLOE, open-vocabulary) | Detects objects described by each label's name or *AI prompt* | ✅ any text label |
| **Find all objects** (prompt-free YOLOE) | Boxes every object it recognises (~4,600 everyday types) and shows its name, even before you create labels | ✅ no labels needed |
| **AI click** (detector → Segment Anything) | Click an object without a box → tight box | ✅ class-agnostic |
| **Project-specific model** (optional) | Upload a YOLO model trained on the project's own export | ✅ closes the gap for niche domains |

**Case study:** insects on greenhouse yellow sticky traps. Tiny objects (≈50 px on 18-MP photos) and niche classes, the kind of
domain where zero-shot AI struggles. It shows the full loop: zero-shot → annotate → export → fine-tune in Colab → upload the model → much better suggestions.

---

## Quick start (one command)

Requirements: [Docker Desktop](https://www.docker.com/products/docker-desktop/).

```bash
git clone <this-repo-url>
cd labellens
docker compose up --build
```

Open **http://localhost:8000**. The first build takes about 10 minutes: it downloads PyTorch and the pretrained AI weights, which are about 1 GB in total.
Later starts take seconds: `docker compose up`.

Images, annotations and uploaded models are kept in Docker volumes (`labellens-data`, `labellens-models`), so they survive restarts on every operating system.
Get your labels out with the app's **Export** button. `docker compose down -v` deletes everything and starts fresh.

---

## How to use it

1. **Create a project**: *+ New project* → name → labels. Labels are optional: with none, the AI **finds all objects**
   and shows its own name on each grey box. Select one and click *Add "…" as a new label*, and every box with that name gets the label.
   Each label has a **name** (what gets exported) and an optional **AI prompt** (what the AI searches for, e.g. label `whitefly`, prompt `insect`).
   Tick *tiled detection* if the images are very large with small objects.
2. **Upload images** in *AI-assisted* mode. Each image is pre-labelled in the background.
   Supported: JPEG, PNG, BMP, WebP, TIFF (including 16-bit) and **DICOM** medical images (`.dcm`: X-ray, CT, MRI, ...).
   DICOM files are shown with the window/level stored in the file (as in a radiology viewer) and exported as PNG; the original file is kept.
3. **Review** (AI suggestions are **dashed**):
   - `Tab` jumps to the next suggestion, *least confident first*.
   - `A` accepts, `1`…`9` changes the label, `Del` deletes.
   - The **confidence slider** hides weak suggestions; *Accept all visible* confirms the rest.
4. **Fix what is missing**:
   - **Find all objects**: the AI boxes everything it recognises. Grey boxes are not labelled yet: press `1`…`9` or add the AI's name as a label.
     Boxes that are still unlabelled when you mark the image done are not exported.
   - **AI click** (`S`): click an object. The detector checks that spot; if it finds nothing, SAM outlines the object.
   - **Draw** (`B`): drag a box by hand.
   - Drag boxes to move them, drag corners to resize, `Ctrl+Z` to undo.
5. `Enter` marks the image as done → **Export finished** (COCO / YOLO / VOC zip including images).
6. *(Optional)* **Train a project model**: export as YOLO, train with `notebooks/01_data_and_training.ipynb` in Colab, then go to
   ⚙ Settings → *Project-specific model* → upload the `.pt`. Model classes are matched to labels by name.

*Manual (baseline)* mode switches all AI off. It is used to measure the effort the AI saves.

---

## Architecture

```
Browser (plain HTML + JS canvas)  ──REST/JSON──►  FastAPI backend ──► SQLite (projects, labels, images, boxes, action log)
                                                      │
                                                      ├─ background worker → pre-labels on upload
                                                      │     ├─ YOLOE open-vocabulary detector (text prompts from the project's labels)
                                                      │     ├─ prompt-free YOLOE when a project has no labels yet ("find all objects")
                                                      │     └─ or the project's own YOLO model
                                                      │     (optional tiled inference for huge images with tiny objects)
                                                      └─ /click → detector at the click, else MobileSAM → box
```

| Path | Contents |
|---|---|
| `backend/app/main.py` | API: projects, labels, upload, background pre-labelling, save, AI click, export, statistics, DB migration |
| `backend/app/vision.py` | All AI code: YOLOE, custom YOLO, MobileSAM, tiling and NMS (domain-independent) |
| `backend/app/image_io.py` | Reads any uploaded image: ordinary formats, 16-bit images and DICOM (modality/VOI LUT, MONOCHROME1, multi-frame) |
| `backend/app/static/` | Front-end (`index.html`, `app.js`, `style.css`) |
| `notebooks/` | Colab notebook: case-study data preparation and specialist detector training |
| `evaluation/` | Scripts that reproduce every number in the report |

No label names or dataset assumptions are hard-coded: labels live in the database per project.
Every annotation action and the active working time per image are logged (`GET /api/projects/{id}/stats`) for the effort evaluation.

---

## Results (summary)

| Case study | AI | Result |
|---|---|---|
| Sticky-trap insects (43 test traps) | Fine-tuned YOLO26-s (project model) | mAP50 0.84, mAP50-95 0.36 |
| Sticky-trap insects | Zero-shot YOLOE (typed labels only) | mAP50 0.03–0.05 |
| Everyday photos (COCO128, 929 objects) | Zero-shot YOLOE, 12 typed labels / 80 typed labels | mAP50 0.61 / 0.49 |
| Everyday photos | AI click (150 objects) | 73 % of boxes with IoU ≥ 0.5 |
| User study (16 traps, 615 insects) | Manual vs. AI-assisted | 7.7 s vs. 2.7 s per insect (1.9–2.9× faster) at equal quality (F1 0.89 vs 0.91) |
| Simulated annotator (43 test traps) | Best confidence threshold 0.35 | 59 % of annotation time saved |

## Reproducing the results

| Step | File | Where | Output |
|---|---|---|---|
| 1. Data preparation and fine-tuning | `notebooks/01_data_and_training.ipynb` | Colab, T4 GPU (about 2 h) | `sticky_detector.pt`, training curves |
| 2. Model evaluation: sticky traps (mAP, zero-shot vs. fine-tuned, threshold study, AI click, failure cases) | `notebooks/02_evaluation.ipynb` | Colab, T4 GPU (about 25 min) | `evaluation/results/model_*`, `threshold_study.png`, `failure_cases.png` |
| 3. Model evaluation: everyday images (COCO128) | `notebooks/03_everyday_evaluation.ipynb` or `python evaluation/everyday_eval.py --data <folder>` | Colab or any computer | `evaluation/results/everyday_*` |
| 4. User study: manual vs. AI-assisted | `python evaluation/user_study.py --gt <dataset>/annotations` | any computer | `evaluation/results/user_study.*` |

The raw user-study data (the app's action log and the exported labels) are in `evaluation/user_study/`.
All evaluation metrics (IoU matching, COCO-style AP, the simulated annotator) are implemented in `evaluation/eval_lib.py`.

---

## References

- **YOLOE**: Wang, A. et al. (2025). *YOLOE: Real-Time Seeing Anything.* ICCV 2025. arXiv:2503.07465 (via Ultralytics)
- **MobileCLIP** text encoder used by YOLOE: Vasu, P.K.A. et al. (2024). *MobileCLIP.* CVPR 2024
- **Segment Anything**: Kirillov, A. et al. (2023). ICCV. **MobileSAM**: Zhang, C. et al. (2023). arXiv:2306.14289
- **Ultralytics YOLO** (YOLO26 / YOLO11 / YOLOE implementations): Jocher, G. et al., https://github.com/ultralytics/ultralytics (AGPL-3.0)
- Case-study dataset: Nieuwenhuizen, A.T. et al. (2019), 4TU.ResearchData, https://doi.org/10.4121/uuid:8b8ba63a-1010-4de7-a7fb-6f9e3baf128e (CC0);
  relabelled version: Deserno, M. & Briassouli, A. (2021), IEEE MetroAgriFor, https://github.com/md-121/yellow-sticky-traps-dataset (CC0)
- **pydicom** (DICOM reading): Mason, D. (2011). *pydicom: an open source DICOM library.* Medical Physics 38, 3493; https://github.com/pydicom/pydicom (MIT);
  pylibjpeg for compressed DICOM (https://github.com/pydicom/pylibjpeg)
- Everyday-image test set: Lin, T.-Y. et al. (2014). *Microsoft COCO: Common Objects in Context.* ECCV.
  COCO128 subset: Ultralytics, https://github.com/ultralytics/assets (COCO images: Flickr terms of use; annotations CC BY 4.0)
- FastAPI, OpenCV, SQLite, NumPy, pandas, Matplotlib
