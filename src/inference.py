"""Memory-conscious inference wrapper for the Streamlit dashboard."""
from __future__ import annotations

# These must be set before TensorFlow is imported.
import os

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import time
from pathlib import Path

import numpy as np
from PIL import Image

from src import config


class Classifier:
    """Load the trained classifier once and serve low-memory single-image inference."""

    def __init__(self, model_path: Path | None = None):
        import tensorflow as tf
        from tensorflow import keras
        from src import model_builders  # noqa: F401 - registers custom ResNet layer

        # Keep CPU thread pools small on constrained Streamlit Community Cloud instances.
        try:
            tf.config.threading.set_intra_op_parallelism_threads(1)
            tf.config.threading.set_inter_op_parallelism_threads(1)
        except RuntimeError:
            # TensorFlow may already have initialized its runtime.
            pass

        self.tf = tf
        self.path = Path(model_path or config.BEST_MODEL_PATH)
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Trained classifier not found: {self.path}. "
                "Expected models/best_model.keras in the GitHub repository."
            )

        self.model = keras.models.load_model(self.path, compile=False)
        self.class_names = config.CLASS_NAMES

        # Deliberately do not run a dummy warm-up inference here.
        # A warm-up forward pass allocates activations before the user asks for a prediction.

    @staticmethod
    def _to_rgb_array(image: Image.Image) -> np.ndarray:
        return np.asarray(image.convert("RGB"), dtype=np.float32)

    def preprocess(self, image: Image.Image) -> np.ndarray:
        """Match training preprocessing: bilinear resize to 224x224 and scale to [0,1]."""
        arr = self._to_rgb_array(image)
        arr = self.tf.image.resize(arr, config.IMG_SIZE, method="bilinear").numpy()
        return np.clip(arr / 255.0, 0.0, 1.0).astype("float32")

    def _p_drone(self, batch: np.ndarray) -> np.ndarray:
        # Call the model directly; avoid creating an additional tf.data prediction pipeline.
        output = self.model(batch, training=False)
        return np.asarray(output).reshape(-1)

    def predict(self, image: Image.Image, threshold: float = 0.5) -> dict:
        arr = self.preprocess(image)
        t0 = time.perf_counter()
        p_drone = float(self._p_drone(arr[None, ...])[0])
        latency_ms = (time.perf_counter() - t0) * 1000.0

        is_drone = p_drone >= threshold
        return {
            "label": "drone" if is_drone else "bird",
            "confidence": p_drone if is_drone else 1.0 - p_drone,
            "p_drone": p_drone,
            "p_bird": 1.0 - p_drone,
            "latency_ms": latency_ms,
        }

    def explain(self, image: Image.Image, grid: int = 8, batch_size: int = 2) -> np.ndarray:
        """Occlusion sensitivity in tiny batches to avoid holding all perturbed images in RAM."""
        arr = self.preprocess(image)
        base = float(self._p_drone(arr[None, ...])[0])
        predicted_drone = base >= 0.5

        height, width = arr.shape[:2]
        cell_h, cell_w = height / grid, width / grid
        fill = arr.mean(axis=(0, 1))

        probabilities: list[float] = []
        pending: list[np.ndarray] = []

        def flush_pending() -> None:
            if pending:
                batch = np.stack(pending).astype("float32", copy=False)
                probabilities.extend(self._p_drone(batch).tolist())
                pending.clear()

        for gy in range(grid):
            for gx in range(grid):
                occluded = arr.copy()
                y0 = int(max(0, (gy - 0.25) * cell_h))
                y1 = int(min(height, (gy + 1.25) * cell_h))
                x0 = int(max(0, (gx - 0.25) * cell_w))
                x1 = int(min(width, (gx + 1.25) * cell_w))
                occluded[y0:y1, x0:x1] = fill
                pending.append(occluded)

                if len(pending) >= max(1, batch_size):
                    flush_pending()

        flush_pending()

        p = np.asarray(probabilities, dtype=np.float32)
        cls_base = base if predicted_drone else 1.0 - base
        cls_occluded = p if predicted_drone else 1.0 - p
        heat = np.clip(cls_base - cls_occluded, 0.0, None).reshape(grid, grid)
        return heat / (heat.max() + 1e-8)
