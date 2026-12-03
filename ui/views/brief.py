"""Mission Brief - project context, use cases, workflow and deliverables."""
from __future__ import annotations

import streamlit as st

from ui import components as C

USE_CASES = [
    ("🦅", "Wildlife protection", "Detect birds near wind farms and flight corridors to prevent collisions and protect species."),
    ("🛡️", "Security & defense", "Identify drones in restricted airspace for timely alerts and rapid response."),
    ("✈️", "Airport bird-strike prevention", "Monitor runway zones for bird activity and reduce strike risk."),
    ("🔬", "Environmental research", "Track bird populations from aerial footage without drone misclassification."),
]
STEPS = [
    ("Understand the dataset", "Folder structure, images per class, imbalance check, sample visualisation."),
    ("Pre-process", "Resize to 224x224 and normalise pixel values to [0, 1]."),
    ("Augment", "Rotation, flipping, zoom, brightness, cropping/shift and contrast."),
    ("Build models", "Custom CNN (conv + pooling + dropout + batch-norm) and ResNet50 / MobileNetV2 / EfficientNetB0 transfer learning."),
    ("Train", "EarlyStopping, ModelCheckpoint, LR scheduling, class weights; fine-tune the top backbone layers."),
    ("Evaluate", "Accuracy, precision, recall, F1, confusion matrix, ROC and training curves on the test set."),
    ("Compare & deploy", "Rank all models, promote the best to the Streamlit app. Optional YOLOv8 detection."),
]
STACK = ["Python", "TensorFlow / Keras", "YOLOv8 (Ultralytics)", "scikit-learn", "Plotly", "Streamlit", "Pillow", "NumPy / Pandas"]


def render() -> None:
    C.hero("Mission <br>Brief",
           "Deep-learning solution that classifies aerial images as <b>Bird</b> or <b>Drone</b> and optionally "
           "localises them with YOLOv8 - deployed as an interactive Streamlit app.",
           ["Aerial surveillance", "Wildlife monitoring", "Security & defense"], eyebrow="Project overview")

    C.section("Real-world use cases")
    cards = "".join(f'<div class="glass uc fx d{i + 1}"><div class="ico">{ic}</div><h4>{t}</h4><p>{d}</p></div>'
                    for i, (ic, t, d) in enumerate(USE_CASES))
    C.html(f'<div class="grid2">{cards}</div>')

    a, b = st.columns([1.4, 1], gap="large")
    with a:
        C.section("Project workflow")
        C.html("".join(f'<div class="step fx"><div class="n">{i + 1}</div><div><h5>{t}</h5><p>{d}</p></div></div>'
                       for i, (t, d) in enumerate(STEPS)))
    with b:
        C.section("Tech stack")
        C.html("".join(f'<span class="chip">{s}</span>' for s in STACK))
        C.section("Deliverables")
        C.html("""
        <div class="glass">
        <div class="row"><span>Trained models (CNN, transfer, YOLOv8)</span><b>✓</b></div><br>
        <div class="row"><span>Streamlit app</span><b>✓</b></div><br>
        <div class="row"><span>Scripts & notebooks</span><b>✓</b></div><br>
        <div class="row"><span>Model comparison report</span><b>✓</b></div><br>
        <div class="row"><span>GitHub-ready repo + docs</span><b>✓</b></div>
        </div>""")
