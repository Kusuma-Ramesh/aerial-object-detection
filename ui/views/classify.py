"""Command Center - bird vs drone classification with explainability."""
from __future__ import annotations

import random
import time
import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from src import config, data_pipeline as dp
from src.utils import overlay_heatmap
from ui import charts, components as C, data as D

UNCERTAIN_BELOW = 0.65


def _kpis(meta) -> None:
    if meta:
        C.kpi_row([
            ("Active model", meta["display_name"].split(" (")[0], "auto-selected best performer"),
            ("Test accuracy", f"{meta['accuracy'] * 100:.1f}%", "held-out test split", "var(--green)"),
            ("F1 score", f"{meta['f1']:.3f}", "positive class: drone", "var(--violet)"),
            ("Latency", f"{meta['latency_ms']:.0f} ms", "per image (batch inference)", "var(--amber)"),
        ])
    else:
        C.kpi_row([
            ("Active model", "-", "train a model first"),
            ("Test accuracy", "-", ""),
            ("F1 score", "-", ""),
            ("Latency", "-", ""),
        ])


def _read_pil_image(file_obj, display_name: str):
    """Read an uploaded image safely and detach it from the upload stream."""
    try:
        return Image.open(file_obj).convert("RGB").copy()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        st.warning(f"Could not read image '{display_name}': {exc}")
        return None


def _gather_inputs() -> list[tuple[str, Image.Image]]:
    """Collect images from upload, camera, dataset, or demo-sample fallback."""
    source = st.radio(
        "Input source",
        ["Upload", "Camera", "Dataset sample"],
        horizontal=True,
        label_visibility="collapsed",
        key="classify_input_source",
    )

    items: list[tuple[str, Image.Image]] = []

    if source == "Upload":
        uploaded_files = st.file_uploader(
            "Drop aerial images here",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            key="classify_upload_files",
        )
        for uploaded_file in (uploaded_files or [])[:12]:
            image = _read_pil_image(uploaded_file, uploaded_file.name)
            if image is not None:
                items.append((uploaded_file.name, image))

        if not uploaded_files:
            st.caption("Drop one or many images - JPG / PNG / WEBP. Results appear instantly.")

    elif source == "Camera":
        shot = st.camera_input(
            "Capture",
            label_visibility="collapsed",
            key="classify_camera_capture",
        )
        if shot is not None:
            image = _read_pil_image(shot, "camera_capture.jpg")
            if image is not None:
                items.append(("camera_capture.jpg", image))

    else:
        # Prefer the complete test split when present; otherwise use demo_samples/.
        dataset_root = config.resolve_classification_dir()
        if dataset_root is not None:
            sample_root = Path(dataset_root) / "test"
            sample_description = "classification test split"
        else:
            sample_root = config.ROOT / "demo_samples"
            sample_description = "demo_samples/"

        if sample_root.is_dir():
            class_col, button_col = st.columns([1, 1])
            selected_class = class_col.selectbox(
                "Class",
                ["any", *config.CLASS_NAMES],
                key="classify_sample_class",
            )
            classes = config.CLASS_NAMES if selected_class == "any" else [selected_class]

            pool = [
                (class_name, image_path)
                for class_name in classes
                for image_path in dp.list_images(sample_root / class_name)
            ]

            sample_key = f"classify_sample_path_{selected_class}"
            choose_random = button_col.button(
                "Random test image",
                use_container_width=True,
                key="classify_random_sample",
            )

            if choose_random:
                st.session_state.pop(sample_key, None)

            if pool and sample_key not in st.session_state:
                st.session_state[sample_key] = str(random.choice(pool)[1])

            selected_path = st.session_state.get(sample_key)
            if selected_path and Path(selected_path).is_file():
                image_path = Path(selected_path)
                image = _read_pil_image(image_path, image_path.name)
                if image is not None:
                    items.append((f"{image_path.parent.name}/{image_path.name}", image))
            elif not pool:
                st.info(f"No images found for {selected_class} in {sample_description}.")
        else:
            st.info(
                "The full classification dataset is not stored in the cloud app. "
                "You can still test a sample image here, or add files under "
                "demo_samples/bird/ and demo_samples/drone/ in the GitHub repository."
            )
            sample_upload = st.file_uploader(
                "Choose a sample image",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=False,
                key="classify_sample_fallback_upload",
            )
            if sample_upload is not None:
                image = _read_pil_image(sample_upload, sample_upload.name)
                if image is not None:
                    items.append((sample_upload.name, image))

    return items


def _render_result(
    clf,
    name: str,
    img: Image.Image,
    threshold: float,
    explain: bool,
    widget_id: str,
) -> dict | None:
    """Run one prediction and show a visible diagnostic instead of crashing the page."""
    try:
        res = clf.predict(img, threshold)
    except Exception as exc:
        st.error(f"Prediction failed for '{name}'.")
        with st.expander("Technical error details", expanded=True):
            st.exception(exc)
        return None

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        if explain:
            try:
                with st.spinner("Computing occlusion heatmap..."):
                    heat = clf.explain(img)
                tab_original, tab_explain = st.tabs(["Original", "Explainability"])
                tab_original.image(img, use_container_width=True)
                tab_explain.image(
                    overlay_heatmap(img, heat),
                    use_container_width=True,
                    caption="Bright regions drive the decision (occlusion sensitivity)",
                )
            except Exception as exc:
                st.image(img, use_container_width=True)
                st.warning(f"Prediction succeeded, but explainability could not be generated: {exc}")
        else:
            st.image(img, use_container_width=True)

        st.caption(f"{name} - {img.width}x{img.height}px")

    with right:
        uncertain = res["confidence"] < UNCERTAIN_BELOW
        C.verdict_card(
            res["label"],
            res["confidence"],
            res["latency_ms"],
            threshold,
            uncertain,
        )
        st.plotly_chart(
            charts.gauge(res["p_drone"], threshold),
            use_container_width=True,
            key=f"classify_gauge_{widget_id}",
        )
        C.confidence_bar("Bird", res["p_bird"], "#34D399", "#22D3EE")
        C.confidence_bar("Drone", res["p_drone"], "#F43F5E", "#F59E0B")

    return {
        "file": name,
        "prediction": res["label"],
        "confidence": round(res["confidence"], 4),
        "p_drone": round(res["p_drone"], 4),
        "status": "uncertain" if uncertain else "confident",
        "latency_ms": round(res["latency_ms"], 1),
    }


def render() -> None:
    meta = D.best_meta()

    C.hero(
        "Aerial Object <br>Intelligence",
        "Distinguish birds from drones in real-world aerial imagery with a deep-learning classifier - "
        "built for airspace security, wildlife protection and airport safety.",
        ["Custom CNN", "Transfer learning", "Explainable AI", "Real-time inference"],
    )
    _kpis(meta)

    col_in, col_out = st.columns([1, 1.7], gap="large")

    with col_in:
        C.section("Input feed", "Upload, capture or pick a sample")
        images = _gather_inputs()

        C.section("Controls")
        threshold = st.slider(
            "Drone alert threshold",
            0.05,
            0.95,
            0.50,
            0.05,
            help="Lower = more sensitive to drones (more false alarms).",
            key="classify_drone_threshold",
        )
        explain = st.toggle(
            "Explain prediction (occlusion heatmap)",
            value=False,
            key="classify_explain_prediction",
        )

    with col_out:
        C.section("Analysis", "Model verdict, confidence and class probabilities")

        if not images:
            C.empty_state(
                "📡",
                "Awaiting imagery",
                "Upload an image, capture one, or select a dataset sample to begin.",
            )
        else:
            # Import and load TensorFlow only after the user supplies an image.
            with st.spinner("Loading classification model..."):
                clf, error_message = D.get_classifier()

            if clf is None:
                if error_message == "no_model":
                    C.empty_state(
                        "🛰️",
                        "No trained model found",
                        "The trained model file is missing from the repository.",
                        ["Expected file: models/best_model.keras"],
                    )
                else:
                    st.error("The classification model could not be loaded.")
                    st.code(str(error_message))
            else:
                results = []
                for index, (image_name, image) in enumerate(images):
                    widget_id = hashlib.sha1(
                        f"{index}:{image_name}".encode("utf-8")
                    ).hexdigest()[:12]

                    if len(images) > 1:
                        tab_label = f"{index + 1}. {image_name[:18]}"
                        # Each tab has a distinct label, even if files share names.
                        with st.container():
                            st.markdown(f"**{tab_label}**")
                            result = _render_result(
                                clf, image_name, image, threshold, explain, widget_id
                            )
                    else:
                        result = _render_result(
                            clf, image_name, image, threshold, explain, widget_id
                        )

                    if result is not None:
                        results.append(result)

                if results:
                    results_df = pd.DataFrame(results)

                    session_log = D.history_log()
                    for result in results:
                        duplicate = any(
                            old.get("file") == result["file"]
                            and old.get("p_drone") == result["p_drone"]
                            for old in session_log[-30:]
                        )
                        if not duplicate:
                            session_log.append({
                                **result,
                                "time": time.strftime("%H:%M:%S"),
                            })

                    if len(results) > 1:
                        C.section("Batch summary")
                        st.dataframe(
                            results_df,
                            use_container_width=True,
                            hide_index=True,
                        )

                    st.download_button(
                        "Download results (CSV)",
                        results_df.to_csv(index=False).encode("utf-8"),
                        "predictions.csv",
                        "text/csv",
                        key="classify_download_predictions",
                    )
                else:
                    st.warning("No image could be classified. Check the technical error details above.")

    session_log = D.history_log()
    if session_log:
        C.section("Session analytics", "Everything scanned during this session")
        chart_col, table_col = st.columns([1, 2], gap="large")
        counts = pd.Series(
            [entry["prediction"] for entry in session_log]
        ).value_counts()

        chart_col.plotly_chart(
            charts.donut(
                list(counts.index),
                list(counts.values),
                [charts.COLORS[label] for label in counts.index],
                height=260,
            ),
            use_container_width=True,
            key="classify_session_donut",
        )
        table_col.dataframe(
            pd.DataFrame(session_log[::-1]),
            use_container_width=True,
            hide_index=True,
            height=260,
        )

        if st.button("Clear session log", key="classify_clear_session_log"):
            st.session_state["scan_log"] = []
            st.rerun()
