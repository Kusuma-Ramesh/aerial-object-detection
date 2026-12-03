"""Detection Lab - YOLOv8 bounding-box detection (optional part of the brief)."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src import config, data_pipeline as dp
from src.utils import load_json
from ui import charts, components as C, data as D


def render() -> None:
    C.hero("Detection <br>Lab",
           "YOLOv8 locates and labels every bird and drone in a scene with bounding boxes - "
           "the real-time layer on top of the classifier.",
           ["YOLOv8", "Bounding boxes", "Adjustable confidence / IoU", "mAP evaluation"],
           eyebrow="Object detection module", radar=False)

    model, status = D.get_yolo()
    if status == "no_ultralytics":
        C.empty_state("📦", "YOLOv8 is not installed",
                      "Detection is the optional part of the project. Install the extra requirements:",
                      ["pip install -r requirements-yolo.txt"])
        return
    if status == "no_weights":
        C.empty_state("🎯", "No trained detector yet",
                      "Put the object-detection dataset in ./data/object_detection_Dataset, then train:",
                      ["python run_yolo.py yaml", "python run_yolo.py train --epochs 50",
                       "(weights are saved to models/yolov8_best.pt)"])
        return

    m = load_json(config.YOLO_REPORT_DIR / "metrics.json")
    if m:
        C.kpi_row([("mAP@50", f"{m['map50']:.3f}", "validation", "var(--cyan)"),
                   ("mAP@50-95", f"{m['map50_95']:.3f}", "validation", "var(--violet)"),
                   ("Precision", f"{m['precision']:.3f}", "mean over classes", "var(--green)"),
                   ("Recall", f"{m['recall']:.3f}", "mean over classes", "var(--amber)")])

    c_in, c_out = st.columns([1, 1.7], gap="large")
    img = None
    with c_in:
        C.section("Input feed")
        up = st.file_uploader("Image", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
        if up:
            img = Image.open(up).convert("RGB")
        det_root = config.resolve_detection_dir()
        dirs = config._split_dirs(det_root, "test") if det_root else None
        if dirs and st.button("Random detection-test image", use_container_width=True):
            st.session_state["det_sample"] = str(random.choice(dp.list_images(dirs[0])))
        if not up and st.session_state.get("det_sample") and Path(st.session_state["det_sample"]).exists():
            img = Image.open(st.session_state["det_sample"]).convert("RGB")
        C.section("Controls")
        conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
        iou = st.slider("NMS IoU threshold", 0.1, 0.9, 0.45, 0.05)

    with c_out:
        C.section("Detections")
        if img is None:
            C.empty_state("🎯", "Awaiting imagery", "Upload an image to run YOLOv8.")
        else:
            with st.spinner("Running YOLOv8..."):
                res = model.predict(np.asarray(img), conf=conf, iou=iou, verbose=False)[0]
            annotated = res.plot()[..., ::-1]                        # BGR -> RGB
            t1, t2 = st.tabs(["Annotated", "Original"])
            t1.image(annotated, use_container_width=True)
            t2.image(img, use_container_width=True)
            names = res.names
            rows = [{"class": str(names[int(b.cls)]).lower(), "confidence": round(float(b.conf), 3),
                     "x1": int(b.xyxy[0][0]), "y1": int(b.xyxy[0][1]),
                     "x2": int(b.xyxy[0][2]), "y2": int(b.xyxy[0][3])} for b in res.boxes]
            n_drone = sum(r["class"] == "drone" for r in rows)
            n_bird = sum(r["class"] == "bird" for r in rows)
            C.kpi_row([("Objects", str(len(rows)), "total detections"),
                       ("Drones", str(n_drone), "airspace alerts" if n_drone else "all clear", "var(--red)"),
                       ("Birds", str(n_bird), "wildlife", "var(--green)")])
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            else:
                st.info("No objects above the confidence threshold - try lowering it.")

    curves_csv = config.YOLO_REPORT_DIR / "results.csv"
    if curves_csv.exists():
        C.section("Training progress")
        df = pd.read_csv(curves_csv)
        df.columns = [c.strip() for c in df.columns]
        st.plotly_chart(charts.yolo_curves(df), use_container_width=True, key="yolo_curves")