"""Inference wrapper used by the Streamlit dashboard (also usable from scripts/notebooks)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

from src import config


class Classifier:
    """Loads the promoted best model and serves predictions + occlusion explanations."""

    def __init__(self, model_path: Path | None = None):
        from tensorflow import keras
        from src import model_builders  # noqa: F401  (custom layer registration)

        self.path = Path(model_path or config.BEST_MODEL_PATH)
        if not self.path.exists():
            raise FileNotFoundError(f"{self.path} not found - train and compare models first.")
        self.model = keras.models.load_model(self.path, compile=False)
        self.class_names = config.CLASS_NAMES
        self.model(np.zeros((1, *config.INPUT_SHAPE), dtype="float32"), training=False)   # warm-up

    # -- pre-processing (identical to training: bilinear resize -> [0,1]) ---------
    @staticmethod
    def preprocess(image: Image.Image) -> np.ndarray:
        import tensorflow as tf
        arr = np.asarray(image.convert("RGB"), dtype=np.float32)
        arr = tf.image.resize(arr, config.IMG_SIZE, method="bilinear").numpy()
        return np.clip(arr / 255.0, 0.0, 1.0).astype("float32")

    def _p_drone(self, batch: np.ndarray) -> np.ndarray:
        return np.asarray(self.model(batch, training=False)).ravel()

    def predict(self, image: Image.Image, threshold: float = 0.5) -> dict:
        arr = self.preprocess(image)
        t0 = time.perf_counter()
        p_drone = float(self._p_drone(arr[None])[0])
        ms = (time.perf_counter() - t0) * 1000
        is_drone = p_drone >= threshold
        return {"label": "drone" if is_drone else "bird",
                "confidence": p_drone if is_drone else 1.0 - p_drone,
                "p_drone": p_drone, "p_bird": 1.0 - p_drone, "latency_ms": ms}

    def explain(self, image: Image.Image, grid: int = 8) -> np.ndarray:
        """Occlusion sensitivity: how much does the predicted-class probability drop when a patch
        of the image is hidden?  Returns a (grid x grid) array in [0, 1] (higher = more important)."""
        arr = self.preprocess(image)
        base = float(self._p_drone(arr[None])[0])
        drone = base >= 0.5
        h, w = arr.shape[:2]
        ch, cw = h / grid, w / grid
        fill = arr.mean(axis=(0, 1))
        batch = []
        for gy in range(grid):
            for gx in range(grid):
                occ = arr.copy()
                y0, y1 = int(max(0, (gy - 0.25) * ch)), int(min(h, (gy + 1.25) * ch))
                x0, x1 = int(max(0, (gx - 0.25) * cw)), int(min(w, (gx + 1.25) * cw))
                occ[y0:y1, x0:x1] = fill
                batch.append(occ)
        p = self._p_drone(np.stack(batch))
        cls_base = base if drone else 1 - base
        cls_occ = p if drone else 1 - p
        heat = np.clip(cls_base - cls_occ, 0, None).reshape(grid, grid)
        return heat / (heat.max() + 1e-8)
