"""Aerial Object Classification & Detection - Streamlit dashboard.

Run from PyCharm: open run_app.py and press Run  (or:  streamlit run app.py)
"""
import streamlit as st

st.set_page_config(page_title="Aerial Object Intelligence", page_icon="🛰️", layout="wide",
                   initial_sidebar_state="expanded")

from src import config                                   # noqa: E402
from ui import components as C, data as D, theme          # noqa: E402
from ui.views import arena, brief, classify, dataset, detect   # noqa: E402

theme.inject()

PAGES = {
    "🛰️  Command Center": classify.render,
    "🎯  Detection Lab": detect.render,
    "🏟️  Model Arena": arena.render,
    "🗂️  Dataset Explorer": dataset.render,
    "📘  Mission Brief": brief.render,
}

with st.sidebar:
    C.html("""
    <div class="brand"><div class="logo">🛰️</div>
      <div><b>AERIAL INTEL</b><span>Bird - Drone AI</span></div></div>""")
    page = st.radio("Navigation", list(PAGES), label_visibility="collapsed")
    meta = D.best_meta()
    model_line = (f"<b>{meta['display_name'].split(' (')[0]}</b> - {meta['accuracy'] * 100:.1f}% acc"
                  if meta else "<b>not trained yet</b>")
    yolo_line = "<b>ready</b>" if config.YOLO_WEIGHTS.exists() else "<b>not trained</b>"
    C.html(f"""
    <div class="side-card">
      <span class="dot"></span>&nbsp; System status<br>
      Classifier: {model_line}<br>
      YOLOv8: {yolo_line}<br>
      Input: 224x224 RGB, [0, 1]
    </div>""")

PAGES[page]()
