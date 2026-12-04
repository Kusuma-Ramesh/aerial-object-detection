"""Command Center - bird vs drone classification with explainability."""
from __future__ import annotations

import random
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from src import config, data_pipeline as dp
from src.utils import overlay_heatmap
from ui import charts, components as C, data as D

UNCERTAIN_BELOW = 0.65      # confidence under this => "Uncertain" instead of a hard verdict


def _kpis(meta) -> None:
    if meta:
        C.kpi_row([
            ("Active model", meta["display_name"].split(" (")[0], "auto-selected best performer"),
            ("Test accuracy", f"{meta['accuracy'] * 100:.1f}%", "held-out test split", "var(--green)"),
            ("F1 score", f"{meta['f1']:.3f}", "positive class: drone", "var(--violet)"),
            ("Latency", f"{meta['latency_ms']:.0f} ms", "per image (batch inference)", "var(--amber)"),
        ])
    else:
        C.kpi_row([("Active model", "-", "train a model first"), ("Test accuracy", "-", ""),
                   ("F1 score", "-", ""), ("Latency", "-", "")])


def _gather_inputs() -> list[tuple[str, Image.Image]]:
    source = st.radio("Input source", ["Upload", "Camera", "Dataset sample"], horizontal=True,
                      label_visibility="collapsed")
    items: list[tuple[str, Image.Image]] = []
    if source == "Upload":
        files = st.file_uploader("Drop aerial images here", type=["jpg", "jpeg", "png", "webp"],
                                 accept_multiple_files=True, label_visibility="collapsed")
        for f in (files or [])[:12]:
            items.append((f.name, Image.open(f).convert("RGB")))
        if not files:
            st.caption("Drop one or many images - JPG / PNG / WEBP. Results appear instantly.")
    elif source == "Camera":
        shot = st.camera_input("Capture", label_visibility="collapsed")
        if shot:
            items.append(("camera_capture.jpg", Image.open(shot).convert("RGB")))
    else:
        root = config.resolve_classification_dir()
        if root is None:
            st.info("Dataset not found in ./data - see the Dataset Explorer page for setup.")
        else:
            c1, c2 = st.columns([1, 1])
            cls = c1.selectbox("Class", ["any", *config.CLASS_NAMES])
            if c2.button("Random test image", use_container_width=True) or "sample_path" not in st.session_state:
                pool = [(c, p) for c in (config.CLASS_NAMES if cls == "any" else [cls])
                        for p in dp.list_images(root / "test" / c)]
                if pool:
                    st.session_state["sample_path"] = str(random.choice(pool)[1])
            p = st.session_state.get("sample_path")
            if p and Path(p).exists():
                items.append((f"{Path(p).parent.name}/{Path(p).name}", Image.open(p).convert("RGB")))
    return items


def _render_result(clf, name: str, img: Image.Image, threshold: float, explain: bool) -> dict:
    res = clf.predict(img, threshold)
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        if explain:
            with st.spinner("Computing occlusion heatmap..."):
                heat = clf.explain(img)
            t1, t2 = st.tabs(["Original", "Explainability"])
            t1.image(img, use_container_width=True)
            t2.image(overlay_heatmap(img, heat), use_container_width=True,
                     caption="Bright regions drive the decision (occlusion sensitivity)")
        else:
            st.image(img, use_container_width=True)
        st.caption(f"{name} - {img.width}x{img.height}px")
    with right:
        uncertain = res["confidence"] < UNCERTAIN_BELOW
        C.verdict_card(res["label"], res["confidence"], res["latency_ms"], threshold, uncertain)
        st.plotly_chart(charts.gauge(res["p_drone"], threshold), use_container_width=True,
                        key=f"g_{name}_{id(img)}")
        C.confidence_bar("Bird", res["p_bird"], "#34D399", "#22D3EE")
        C.confidence_bar("Drone", res["p_drone"], "#F43F5E", "#F59E0B")
    return {"file": name, "prediction": res["label"], "confidence": round(res["confidence"], 4),
            "p_drone": round(res["p_drone"], 4), "status": "uncertain" if res["confidence"] < UNCERTAIN_BELOW else "confident", "latency_ms": round(res["latency_ms"], 1)}



def render() -> None:
    meta = D.best_meta()

    C.hero(
        "Aerial Object <br>Intelligence",
        "Distinguish birds from drones in real-world aerial imagery with a deep-learning classifier - "
        "built for airspace security, wildlife protection and airport safety.",
        ["Custom CNN", "Transfer learning", "Explainable AI", "Real-time inference"]
    )

    _kpis(meta)

    col_in, col_out = st.columns([1, 1.7], gap="large")

    # Step 1: Collect images without loading TensorFlow.
    with col_in:
        C.section("Input feed", "Upload, capture or pick a sample")

        images = _gather_inputs()

        C.section("Controls")

        threshold = st.slider(
            "Drone alert threshold",
            0.05, 0.95, 0.50, 0.05,
            help="Lower = more sensitive to drones (more false alarms)."
        )

        explain = st.toggle(
            "Explain prediction (occlusion heatmap)",
            value=False
        )

    # Step 2: Load the trained model only when images are available.
    with col_out:
        C.section(
            "Analysis",
            "Model verdict, confidence and class probabilities"
        )

        if not images:
            C.empty_state(
                "📡",
                "Awaiting imagery",
                "Provide an image on the left to run the classifier."
            )

        else:
            # TensorFlow and the trained model load only when needed.
            with st.spinner("Loading classification model..."):
                clf, err = D.get_classifier()

            if clf is None:
                if err == "no_model":
                    C.empty_state(
                        "🛰️",
                        "No trained model yet",
                        "Train the models once and the best one is promoted automatically.",
                        [
                            "python setup_data.py <path-to-dataset.zip>",
                            "python run_pipeline.py"
                        ]
                    )
                else:
                    st.error(f"Classifier loading failed: {err}")

            else:
                # Step 3: Run predictions.
                rows = []

                if len(images) == 1:
                    rows.append(
                        _render_result(
                            clf,
                            images[0][0],
                            images[0][1],
                            threshold,
                            explain
                        )
                    )

                else:
                    tabs = st.tabs([
                        f"{i + 1}. {name[:18]}"
                        for i, (name, _) in enumerate(images)
                    ])

                    for tab, (name, img) in zip(tabs, images):
                        with tab:
                            rows.append(
                                _render_result(
                                    clf,
                                    name,
                                    img,
                                    threshold,
                                    explain
                                )
                            )

                # Step 4: Prepare prediction results.
                df = pd.DataFrame(rows)

                log = D.history_log()

                for result in rows:
                    if not any(
                        item["file"] == result["file"]
                        and item["p_drone"] == result["p_drone"]
                        for item in log[-30:]
                    ):
                        log.append({
                            **result,
                            "time": time.strftime("%H:%M:%S")
                        })

                # Step 5: Display batch results and download option.
                if len(rows) > 1:
                    C.section("Batch summary")
                    st.dataframe(
                        df,
                        use_container_width=True,
                        hide_index=True
                    )

                st.download_button(
                    "Download results (CSV)",
                    df.to_csv(index=False).encode(),
                    "predictions.csv",
                    "text/csv"
                )

    # Step 6: Session analytics.
    log = D.history_log()

    if log:
        C.section(
            "Session analytics",
            "Everything scanned during this session"
        )

        a, b = st.columns([1, 2], gap="large")

        counts = pd.Series(
            [item["prediction"] for item in log]
        ).value_counts()

        a.plotly_chart(
            charts.donut(
                list(counts.index),
                list(counts.values),
                [charts.COLORS[i] for i in counts.index],
                height=260
            ),
            use_container_width=True,
            key="session_donut"
        )

        b.dataframe(
            pd.DataFrame(log[::-1]),
            use_container_width=True,
            hide_index=True,
            height=260
        )

        if st.button("Clear session log"):
            st.session_state["scan_log"] = []
            st.rerun()

    
    col_in, col_out = st.columns([1, 1.7], gap="large")
    with col_in:
        C.section("Input feed", "Upload, capture or pick a sample")
        images = _gather_inputs()
        C.section("Controls")
        threshold = st.slider("Drone alert threshold", 0.05, 0.95, 0.50, 0.05,
                              help="Lower = more sensitive to drones (more false alarms).")
        explain = st.toggle("Explain prediction (occlusion heatmap)", value=False)

    with col_out:
        C.section("Analysis", "Model verdict, confidence and class probabilities")
        if not images:
            C.empty_state("📡", "Awaiting imagery", "Provide an image on the left to run the classifier.")
        else:
            rows = []
            if len(images) == 1:
                rows.append(_render_result(clf, images[0][0], images[0][1], threshold, explain))
            else:
                tabs = st.tabs([f"{i + 1}. {n[:18]}" for i, (n, _) in enumerate(images)])
                for tab, (n, im) in zip(tabs, images):
                    with tab:
                        rows.append(_render_result(clf, n, im, threshold, explain))
            df = pd.DataFrame(rows)
            log = D.history_log()
            for r in rows:
                if not any(x["file"] == r["file"] and x["p_drone"] == r["p_drone"] for x in log[-30:]):
                    log.append({**r, "time": time.strftime("%H:%M:%S")})
            if len(rows) > 1:
                C.section("Batch summary")
                st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button("Download results (CSV)", df.to_csv(index=False).encode(),
                               "predictions.csv", "text/csv")

    log = D.history_log()
    if log:
        C.section("Session analytics", "Everything scanned during this session")
        a, b = st.columns([1, 2], gap="large")
        counts = pd.Series([x["prediction"] for x in log]).value_counts()
        a.plotly_chart(charts.donut(list(counts.index), list(counts.values),
                                    [charts.COLORS[i] for i in counts.index], height=260),
                       use_container_width=True, key="session_donut")
        b.dataframe(pd.DataFrame(log[::-1]), use_container_width=True, hide_index=True, height=260)
        if st.button("Clear session log"):
            st.session_state["scan_log"] = []
            st.rerun()

