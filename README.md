# 🛰️ Aerial Object Classification & Detection (Bird vs Drone)

Deep-learning system that classifies aerial images as **Bird** or **Drone**, optionally detects and localises
them with **YOLOv8**, and serves everything through a premium **Streamlit** mission-control dashboard.

**Use cases:** wildlife protection · security & defense surveillance · airport bird-strike prevention · environmental research.

## Features
| Area | What you get |
|---|---|
| Data | EDA, class-imbalance check + class weights, 224×224 resize, [0,1] normalisation, augmentation (rotation, flips, zoom, shift/crop, brightness, contrast) |
| Models | Custom CNN (conv/BN/pool/dropout) + transfer learning: ResNet50, MobileNetV2, EfficientNetB0 (frozen head → fine-tuning) |
| Training | EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, accuracy / precision / recall / AUC tracking |
| Evaluation | Confusion matrix, classification report, ROC, training curves, latency, generalisation gap |
| Comparison | Auto-ranked leaderboard (F1 → accuracy → speed); best model promoted to `models/best_model.keras` |
| Detection | YOLOv8 pipeline: `data.yaml`, train, validate (mAP), predict |
| App | Classification + confidence + alert threshold, batch upload, camera, occlusion-heatmap explainability, YOLO boxes, model arena, dataset explorer |

## Project structure
```
app.py                 Streamlit entry point
run_app.py             ▶ press Run in PyCharm to launch the dashboard
run_pipeline.py        ▶ EDA → train → evaluate → compare (one click)
run_yolo.py            YOLOv8: yaml | train | val | predict
setup_data.py          Extract dataset zip(s) into ./data
src/                   config, data_pipeline, model_builders, train, evaluate, compare, inference, yolo_pipeline
ui/                    theme (CSS), components, charts, data loaders, views/ (5 dashboard pages)
notebooks/             01 EDA & augmentation · 02 training/evaluation · 03 YOLOv8
models/  reports/      generated: weights, metrics, plots, comparison report
data/                  put datasets here (git-ignored)
```

## Setup (PyCharm)
1. **Open** the extracted folder in PyCharm → *Settings ▸ Project ▸ Python Interpreter ▸ Add ▸ New virtualenv* (Python **3.10–3.12**).
2. In the PyCharm terminal: `pip install -r requirements.txt`
   (YOLOv8 is optional: `pip install -r requirements-yolo.txt`)
3. **Dataset:** `python setup_data.py "C:\path\to\classification_dataset-...zip"`
   → creates `data/classification_dataset/{train,valid,test}/{bird,drone}`.
   (Detection data, optional: extract/pass the YOLOv8 dataset zip too → `data/object_detection_Dataset/`.)
4. **Smoke test (≈ minutes):** `python run_pipeline.py --quick`
5. **Real training:** `python run_pipeline.py` (CPU ≈ 1–2 h for all four models; a GPU is far faster).
   Train a subset: `python run_pipeline.py --models custom_cnn mobilenetv2`
6. **Dashboard:** open `run_app.py` ▸ Run (or `streamlit run app.py`).
7. **YOLOv8 (optional):** `python run_yolo.py train --epochs 50` → weights land in `models/yolov8_best.pt` and the *Detection Lab* page lights up.

## Notes
* Class index: `0 = bird`, `1 = drone`; the model outputs **P(drone)**. The alert threshold slider in the app moves this cut-off.
* All models take images in [0,1]; backbone-specific preprocessing is built into each model, so training and inference are identical.
* Transfer-learning models download ImageNet weights on first run (internet required once).
* Check the YOLO class order in your dataset's own `data.yaml` – the pipeline reads it automatically if present, otherwise assumes `0=bird, 1=drone` (edit `YOLO_DEFAULT_NAMES` in `src/config.py`).
* EDA finding: drone images are noticeably brighter on average than bird images (sky background), so the brightness/contrast augmentation matters to avoid the model keying on exposure alone.

## Deliverables checklist
Trained models ✔ · Streamlit app ✔ · scripts & notebooks ✔ · model comparison report (`reports/model_comparison.md`) ✔ · GitHub-ready repo ✔ · demo video (record the dashboard) ☐
