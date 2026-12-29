# SafeSight — PPE Safety Detection

![CI](https://github.com/kamletanushka-cloud/safesight/actions/workflows/ci.yml/badge.svg)

YOLOv8n fine-tuned to detect PPE violations on construction sites.
**NO-Hardhat**, **NO-Safety Vest** and **NO-Mask** trigger red alerts, matched
per worker, with a violation log, saved inspections and a downloadable report.

**Live demo:** https://safesight-4g6g.onrender.com *(free tier — first load may take ~1 minute to wake)*

![Detector](screenshots/detector.png)

## Features

- **Photo detection** — upload, drag-and-drop, or one-click sample; confidence slider re-runs live
- **Video analysis** — upload a site video (≤120s); sampled frames produce a violation timeline with thumbnails
- **Live camera** — continuous detection (~2 checks/sec) with boxes overlay and checks/sec counter
- **Per-person compliance** — helmet/vest detections matched to each `Person` box by overlap + center containment: workers / compliant / with violations
- **Saved inspections** — visible list with thumbnails, counts, remove/clear (browser localStorage)
- **Evaluation page** — animated per-class mAP50 bars, training curves, confusion matrix, honest limitations
- **How It Works page** — dataset → transfer learning → evaluation → deployment, clickable steps
- **Violation report** download (.txt)

![Evaluation](screenshots/evaluation.png)
![How it works](screenshots/how-it-works.png)

## Model card

| | |
|---|---|
| Architecture | YOLOv8n (Ultralytics), transfer learning from COCO-pretrained weights |
| Dataset | Construction Site Safety (Roboflow Universe, CC BY 4.0) |
| Split | 2,605 train / 114 validation / 82 test images, 10 classes |
| Classes | Hardhat, Mask, NO-Hardhat, NO-Mask, NO-Safety Vest, Person, Safety Cone, Safety Vest, machinery, vehicle |
| Training | 50 epochs, batch 8, imgsz 640, AdamW, Apple M5 (MPS), 1.1 hours |
| Serving | ONNX export (12 MB) + ONNX Runtime; hand-written letterbox preprocessing, decoding and per-class NMS — no PyTorch in production |

### Validation metrics (114 held-out images)

| Metric | Value |
|---|---|
| mAP50 overall | **0.767** |
| Precision | 0.841 |
| Recall | 0.708 |
| NO-Hardhat mAP50 | **0.911** |
| Safety Vest mAP50 | 0.869 |
| Hardhat mAP50 | 0.853 |
| Person mAP50 | 0.805 |
| NO-Safety Vest mAP50 | 0.577 |
| Mask mAP50 | 0.545 |
| vehicle mAP50 | 0.320 |

### Limitations

- NO-Safety Vest (0.577), Mask (0.545) and vehicle (0.32) have few training examples and are the weak classes.
- Small or distant workers are harder to detect; recall (0.708) means some violations are missed.
- Per-person matching is geometric (overlap/center), not tracking — crowded scenes can mis-assign PPE.
- SafeSight flags *possible* violations for human review. It is **not** a certified safety system.

## Architecture

```
Photo / Video / Live camera
        │
        ▼
Flask API  ──  /api/detect · /api/detect-video · /api/health
        │
        ▼
ONNX Runtime (models/safesight.onnx)
  letterbox → inference → decode → per-class NMS
        │
        ▼
Compliance matching (logic.py) → boxes + worker summary + log
```

- `app.py` — Flask routes, upload validation, video frame sampling
- `detector.py` — ONNX inference pipeline
- `logic.py` — dependency-free violation + per-person compliance logic (unit-tested)
- `static/` — three pages, vanilla JS, occupational-safety editorial design

## Run locally

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
# open http://127.0.0.1:5002
```

## Tests

```bash
pip install pytest
python -m pytest tests/ -v
```

16 tests: violation logic, compliance matching (including missing-beats-worn and
multi-worker assignment), API validation with a mocked detector. CI also runs a
real ONNX smoke test on the sample image.

## Deploy (Render)

`render.yaml` is included: free web service, `pip install -r requirements.txt`,
start `gunicorn app:app`. ONNX Runtime keeps the service light enough for the
free tier (no PyTorch).

## Future work

- More NO-Safety Vest data + YOLOv8s retrain to push mAP50 past 0.80
- Video object tracking so the same worker is counted once across frames
- Alert webhook (email/Telegram) on violation
- Docker image

Built by [Tanushka Kamle](https://github.com/kamletanushka-cloud).
