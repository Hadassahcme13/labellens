<div align="center">

# 🔎 LabelLens

*LabelLens = **Label** + **Lens**: the AI looks at every image first, so you only review and correct.*

**An AI-assisted image annotation platform that pre-labels any domain from the words you type.**

Create a project, type the labels you need (e.g. `car`, `pothole`, `whitefly`), upload images from any domain,
and start from AI suggestions on the very first image, with no training needed.
For niche domains, upload your own fine-tuned model and the suggestions become project-specific.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOE%20%7C%20YOLO%20%7C%20SAM-111F68)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-one%20command-2496ED?logo=docker&logoColor=white)
![Colab](https://img.shields.io/badge/Colab-notebooks-F9AB00?logo=googlecolab&logoColor=white)

[![Datasets](https://img.shields.io/badge/📦%20Datasets-v1.0%20release-2f6f4f)](https://github.com/Hadassahcme13/labellens/releases/tag/v1.0)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-labellens--annotated--datasets-FFD21E)](https://huggingface.co/datasets/Hadassah13/labellens-annotated-datasets)
[![Model](https://img.shields.io/badge/🤗%20Model-sticky--trap--detector-FFD21E)](https://huggingface.co/Hadassah13/labellens-sticky-trap-detector)
<img src="docs/screenshot_annotate.png" width="90%" alt="LabelLens annotation view with AI suggestions on a sticky trap">

</div>

---

## 📌 Contents

- [Highlights](#-highlights)
- [Results](#-results)
- [How it works](#️-how-it-works)
- [Quick start](#-quick-start)
- [Using LabelLens](#️-using-labellens)
- [Export formats](#-export-formats)
- [Annotated datasets](#-annotated-datasets)
- [Architecture](#️-architecture)
- [Evaluation](#-evaluation)
- [What is ours and what is used](#-what-is-ours-and-what-is-used)
- [Credits](#-credits)

---

## ✨ Highlights

| | Feature | What it does |
|---|---|---|
| 🎯 | **Zero-shot pre-labels** | YOLOE (open-vocabulary) is prompted with your label names or custom AI prompts, so suggestions appear for any domain with no training |
| 🌍 | **Find all objects** | Prompt-free YOLOE boxes and names about 4,600 everyday object types, even before you have defined a single label |
| 🖱️ | **AI click** | Click an object to get a box: the detector answers first, then MobileSAM outlines whatever is under the click |
| 🧩 | **Project-specific model** | Upload a YOLO model trained on your own exported annotations; its classes are matched to your labels by name |
| 🔬 | **Tiling for tiny objects** | Large photos are cut into overlapping 640 px tiles at full resolution and merged with NMS, so 50 px insects on 18 MP photos are still found |
| 🎚️ | **Confidence filter** | Adjust the threshold live to show only the suggestions worth reviewing |
| 🖼️ | **Common image formats** | JPEG, PNG, TIFF and WebP |
| 📦 | **Standard exports** | COCO, YOLO and Pascal VOC, ready for training |

Everything runs locally in our own code. No hosted AI APIs, no existing annotation tool underneath.

---

## 📈 Results

Evaluated on very different domains with the same app and the same `vision.py`:

| Domain | Dataset | Classes | Model | mAP50 |
|---|---|---|---|---|
| 🪰 Agriculture (greenhouse pest monitoring) | Yellow Sticky Traps, 43 test traps | whitefly, macrolophus, nesidiocoris | Project model: YOLO26-s, tiled | **0.84** |
| 🏙️ Everyday scenes | COCO128, 128 photos | person, car, bus, truck, bicycle, dog, cat, horse, etc. (12) | Zero-shot YOLOE, no training | **0.61** |
| 🌐 Everyday scenes, full vocabulary | COCO128, 128 photos | all 80 COCO object types | Zero-shot YOLOE, no training | **0.49** |

**One platform, two modes, any domain:**

| Mode | Best for | Shown by |
|---|---|---|
| 🎯 Zero-shot (type the labels) | Common objects, new projects, day-one suggestions | Everyday scenes: mAP50 0.61 with no training |
| 🧩 Project model (upload your own YOLO) | Niche domains and tiny objects | Sticky traps: mAP50 0.84, up from 0.03–0.05 zero-shot |

Zero-shot AI gives every new project a strong start, and the project-model loop takes specialised
domains to high accuracy. Because all vision code is domain-independent, the same pipeline works for
any new domain without code changes.

**Timed annotation study** (16 sticky traps, manual vs. AI-assisted):

| Metric | Manual | AI-assisted |
|---|---|---|
| ⏱️ Time per insect | 7.7 s | **4.0 s** (1.9× faster on matched traps, 2.8× on all assisted traps) |
| ✅ F1 vs. ground truth | 0.885 | 0.882 (same quality) |
| ✍️ Boxes drawn by hand | 98 % | **1 %** |
| 🤖 Simulated annotator (43 test traps) | – | **59 %** time saved at threshold 0.35 |

<p align="center">
  <img src="docs/model_comparison.png" width="48%" alt="Project model vs zero-shot AI on sticky traps">
  <img src="docs/threshold_study.png" width="48%" alt="Time saved per confidence threshold">
</p>

---

## ⚙️ How it works

```mermaid
flowchart LR
    A["📁 Create project<br/>+ type labels"] --> B["📤 Upload images"]
    B --> C["🎯 Zero-shot pre-labels<br/>YOLOE + label words"]
    B --> D["🌍 Find all objects<br/>prompt-free YOLOE"]
    C --> E["✍️ Review: accept, re-label,<br/>delete, draw or AI click"]
    D --> E
    E --> F["✅ Mark done"]
    F --> G["📦 Export COCO / YOLO / VOC"]
    G -.-> H["🏋️ Optional: fine-tune YOLO<br/>in Colab"]
    H -.-> I["⬆️ Upload model<br/>to the project"]
    I -.-> E
```

---

## 🚀 Quick start

**Requirement:** Docker Desktop (with Compose).

```bash
git clone https://github.com/Hadassahcme13/labellens.git
cd labellens
docker compose up --build
```

Open **http://localhost:8000**. That's it.

The first build takes about 10 minutes and downloads roughly 1 GB (PyTorch and the model weights).

| Option | Command |
|---|---|
| 📚 API docs | http://localhost:8000/docs |
| 🛑 Stop | `docker compose down` |
| 🧹 Wipe all data | `docker compose down -v` |

---

## 🖱️ Using LabelLens

1. **Create a project** and add labels, optionally with an AI prompt each (e.g. label `whitefly`, prompt `small white insect`).
2. **Upload images** by drag and drop (JPEG, PNG, TIFF, WebP).
3. **Review suggestions.** Select a label with keys `1`–`9`, filter by confidence, accept or fix boxes, and fill gaps by drawing or with AI click.
4. **Mark images done** and **export** the dataset from the project page.
5. **Optional:** train a project model in Colab on the export (`notebooks/01_data_and_training.ipynb`) and upload it back for better suggestions.

---

## 📦 Export formats

| Format | Best for |
|---|---|
| `coco` | Most detection frameworks and evaluation tools |
| `yolo` | Training Ultralytics YOLO models, including the project-model loop above |
| `voc` | Pascal VOC XML tools and older pipelines |

---

## 📦 Annotated datasets

Three datasets labelled with LabelLens are attached to the [v1.0 release](https://github.com/Hadassahcme13/labellens/releases/tag/v1.0) (COCO JSON with images):

| Project | Images | Boxes | AI used |
|---|---|---|---|
| 🪰 Greenhouse sticky traps | 16 | 572 | Project model (fine-tuned YOLO26-s) |
| 🌐 Multi domain | 20 | 95 | Zero-shot YOLOE |
| 🏙️ Everyday objects | 10 | 23 | Zero-shot YOLOE |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Browser["🌐 Browser"]
        UI["HTML + JavaScript<br/>annotation canvas"]
    end
    subgraph Backend["FastAPI container :8000"]
        API["REST API<br/>projects · labels · images · export"]
        OV["🎯 YOLOE<br/>open-vocabulary"]
        PF["🌍 YOLOE prompt-free<br/>find all objects"]
        CU["🧩 Custom YOLO<br/>project model"]
        SAM["🖱️ MobileSAM<br/>AI click"]
    end
    DB[("🗄️ SQLite<br/>projects, annotations")]
    VOL[("💾 data volume<br/>images, models")]

    UI --> API
    API --> OV
    API --> PF
    API --> CU
    API --> SAM
    API --> DB
    API --> VOL
```

- **Frontend:** plain HTML and JavaScript served by the backend, so there is no separate build step.
- **Backend:** FastAPI with all computer-vision code in one domain-independent module, `backend/app/vision.py`.
- **Models:** YOLOE, prompt-free YOLOE, custom YOLO and MobileSAM are loaded once and cached; text embeddings for label prompts are cached too, so changing labels stays fast.
- **Tiling:** one shared implementation of tile grid, per-tile detection and NMS merging is used by training, the app and the evaluation, so all three process images identically.

---

## 🔬 Evaluation

Every reported number can be reproduced from the notebooks and scripts in this repository.

| Notebook | What it does |
|---|---|
| `notebooks/01_data_and_training.ipynb` | Sticky-trap data preparation (split by image, 640 px tiles) and fine-tuning of the YOLO26-s detector |
| `notebooks/02_evaluation.ipynb` | Sticky-trap case study: project model vs. zero-shot vs. find all objects, confidence-threshold time study, count accuracy, AI click, failure cases |
| `notebooks/03_everyday_evaluation.ipynb` | Everyday case study on COCO128: 80 labels, 12 labels, find all objects, AI click |

| Script | What it does |
|---|---|
| `evaluation/eval_lib.py` | Our own metrics: IoU matching, COCO-style AP, simulated annotator and time model |
| `evaluation/everyday_eval.py` | The COCO128 experiments; run with `python evaluation/everyday_eval.py --data <folder containing coco128/>` |
| `evaluation/user_study.py` | Analysis of the manual vs. assisted user study |

Results are written to `evaluation/results/`.

---

## 🧩 What is ours and what is used

All application logic, the evaluation code and the model integration are written for this project. Libraries are used only as building blocks. No existing annotation tool is used, forked or wrapped, and no model is called through a hosted API.

| Built for this project | Used as a building block |
|---|---|
| Annotation UI: drawing, editing, label shortcuts, confidence filter | HTML, JavaScript |
| REST API, data model, image ingestion | FastAPI, SQLite, OpenCV, NumPy |
| COCO / YOLO / VOC exporters | Python standard library |
| Zero-shot integration: label prompts, cached text embeddings, label mapping | YOLOE (Ultralytics) |
| Find all objects: scene-tag filtering, hint names, matching hints to labels | Prompt-free YOLOE (Ultralytics) |
| AI click pipeline: detector at the click, SAM fallback, box scaling, default box | MobileSAM (Ultralytics) |
| Custom-model support: upload, validation, class-name matching | Ultralytics YOLO |
| Tiled inference: tile grid, batching, NMS merging | NumPy |
| Training pipeline: split by image, stratified by crowding, tiling, fine-tuning | Ultralytics YOLO26, scikit-learn |
| Evaluation: AP from scratch, simulated annotator, threshold time study, SAM calibration, failure galleries | NumPy, pandas, Matplotlib |

---

## 🙏 Credits

- **YOLOE**: Wang et al., 2025, open-vocabulary detection
- **Segment Anything** (Kirillov et al., 2023) and **MobileSAM**
- **Ultralytics** (AGPL-3.0)
- **COCO** (Lin et al., 2014) and the Ultralytics COCO128 subset
- **Yellow Sticky Traps dataset**: Nieuwenhuizen et al., 2019, corrected by Deserno & Briassouli, 2021 (CC0)

---

<div align="center">

Built by **Hadassah Mercy** for the AI Vision course, SRH University Heidelberg, 2026.

</div>
