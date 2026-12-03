"""Cached loaders shared by all dashboard views."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import config
from src.compare import build_table, collect_metrics
from src.utils import load_json


def _mtime(path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_resource(show_spinner="Loading classifier...")
def _load_classifier(path: str, mtime: float):
    from src.inference import Classifier
    return Classifier(path)


def get_classifier():
    """Returns (Classifier | None, error_message | None)."""
    if not config.BEST_MODEL_PATH.exists():
        return None, "no_model"
    try:
        return _load_classifier(str(config.BEST_MODEL_PATH), _mtime(config.BEST_MODEL_PATH)), None
    except ImportError as exc:
        return None, f"TensorFlow is not installed in this environment ({exc}). Run: pip install -r requirements.txt"
    except Exception as exc:                                    # corrupted / incompatible file
        return None, f"Could not load the model: {exc}"


@st.cache_resource(show_spinner="Loading YOLOv8...")
def _load_yolo(path: str, mtime: float):
    from ultralytics import YOLO
    return YOLO(path)


def get_yolo():
    """Returns (YOLO | None, status) where status in {'ok','no_weights','no_ultralytics'}."""
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        return None, "no_ultralytics"
    if not config.YOLO_WEIGHTS.exists():
        return None, "no_weights"
    return _load_yolo(str(config.YOLO_WEIGHTS), _mtime(config.YOLO_WEIGHTS)), "ok"


def best_meta() -> dict | None:
    return load_json(config.BEST_MODEL_META)


def comparison_table() -> pd.DataFrame | None:
    metrics = collect_metrics()
    return build_table(metrics) if metrics else None


def model_metrics(name: str) -> dict | None:
    return load_json(config.REPORTS_DIR / name / "metrics.json")


def model_history(name: str) -> dict | None:
    return load_json(config.REPORTS_DIR / name / "history.json")


@st.cache_data(show_spinner=False)
def dataset_stats(_token: float = 0.0):
    """Counts + sampled image statistics (cached)."""
    from src import data_pipeline as dp
    root = config.resolve_classification_dir()
    if root is None:
        return None
    summary = dp.dataset_summary(root)
    return {"root": str(root), "summary": summary, "df": dp.summary_dataframe(summary),
            "imbalance": dp.imbalance_report(summary), "stats": dp.image_stats(80, root=root)}


def history_log() -> list[dict]:
    return st.session_state.setdefault("scan_log", [])
