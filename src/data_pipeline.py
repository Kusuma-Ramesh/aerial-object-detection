"""Dataset inspection, preprocessing (resize + normalise) and augmentation.

Workflow steps 1-3 of the project brief:
  1. Understand the dataset  (counts, imbalance, sample visualisation)
  2. Pre-processing          (resize to 224x224, pixel values -> [0, 1])
  3. Augmentation            (rotation, flipping, zoom, brightness, cropping/shift, contrast)

TensorFlow is imported lazily so the dashboard can read dataset statistics without loading it.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


# ------------------------------------------------------------------ 1. inspection
def list_images(folder: Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in config.IMAGE_EXTS)


def dataset_summary(root: Path | None = None) -> dict[str, dict[str, int]]:
    """{'train': {'bird': 1414, 'drone': 1248}, 'valid': {...}, 'test': {...}}"""
    root = Path(root) if root else config.require_classification_dir()
    return {s: {c: len(list_images(root / s / c)) for c in config.CLASS_NAMES} for s in config.SPLITS}


def summary_dataframe(summary: dict) -> pd.DataFrame:
    rows = []
    for split, counts in summary.items():
        for cls, n in counts.items():
            rows.append({"split": split, "class": cls, "images": n})
    return pd.DataFrame(rows)


def imbalance_report(summary: dict) -> dict:
    train = summary["train"]
    major = max(train, key=train.get)
    minor = min(train, key=train.get)
    ratio = train[major] / max(train[minor], 1)
    return {"majority": major, "minority": minor, "ratio": round(ratio, 3),
            "imbalanced": ratio > 1.5,
            "note": "Mild imbalance - handled with class weights" if 1.1 < ratio <= 1.5 else
                    ("Significant imbalance - class weights + augmentation recommended" if ratio > 1.5
                     else "Balanced")}


def compute_class_weights(summary: dict) -> dict[int, float]:
    """Inverse-frequency weights so the minority class contributes equally to the loss."""
    train = summary["train"]
    total = sum(train.values())
    n_cls = len(config.CLASS_NAMES)
    return {i: total / (n_cls * max(train[c], 1)) for i, c in enumerate(config.CLASS_NAMES)}


def sample_images(split: str, cls: str, n: int = 8, seed: int | None = None,
                  root: Path | None = None) -> list[Path]:
    root = Path(root) if root else config.require_classification_dir()
    files = list_images(root / split / cls)
    rng = random.Random(seed)
    rng.shuffle(files)
    return files[:n]


def image_stats(n_per_class: int = 80, seed: int = config.SEED, root: Path | None = None) -> pd.DataFrame:
    """Sampled per-image size + mean brightness (cheap EDA insight)."""
    from PIL import Image

    root = Path(root) if root else config.require_classification_dir()
    rows = []
    for cls in config.CLASS_NAMES:
        for p in sample_images("train", cls, n_per_class, seed, root):
            with Image.open(p) as im:
                w, h = im.size
                thumb = np.asarray(im.convert("L").resize((64, 64)), dtype=np.float32) / 255.0
            rows.append({"class": cls, "width": w, "height": h,
                         "brightness": float(thumb.mean()), "contrast": float(thumb.std())})
    return pd.DataFrame(rows)


def save_eda_figures(root: Path | None = None, out_dir: Path | None = None) -> list[Path]:
    """Class-distribution chart + sample grid -> reports/eda/*.png"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    root = Path(root) if root else config.require_classification_dir()
    out_dir = Path(out_dir) if out_dir else config.REPORTS_DIR / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = dataset_summary(root)
    df = summary_dataframe(summary)

    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.38
    xs = np.arange(len(config.SPLITS))
    for i, cls in enumerate(config.CLASS_NAMES):
        vals = [summary[s][cls] for s in config.SPLITS]
        bars = ax.bar(xs + (i - 0.5) * width, vals, width, label=cls)
        ax.bar_label(bars, padding=2, fontsize=8)
    ax.set_xticks(xs, config.SPLITS)
    ax.set_ylabel("images")
    ax.set_title("Class distribution per split")
    ax.legend()
    fig.tight_layout()
    p1 = out_dir / "class_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    for r, cls in enumerate(config.CLASS_NAMES):
        for c, p in enumerate(sample_images("train", cls, 5, config.SEED, root)):
            axes[r, c].imshow(Image.open(p).convert("RGB"))
            axes[r, c].set_title(cls, fontsize=9)
            axes[r, c].axis("off")
    fig.suptitle("Sample training images")
    fig.tight_layout()
    p2 = out_dir / "sample_images.png"
    fig.savefig(p2, dpi=120)
    plt.close(fig)
    df.to_csv(out_dir / "dataset_summary.csv", index=False)
    return [p1, p2]


# ------------------------------------------------- 2 + 3. preprocessing & augmentation
def build_augmenter():
    """Keras augmentation block (only active when called with training=True)."""
    from tensorflow import keras
    from tensorflow.keras import layers

    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15, fill_mode="reflect"),
        layers.RandomZoom((-0.25, 0.15), fill_mode="reflect"),
        layers.RandomTranslation(0.1, 0.1, fill_mode="reflect"),      # acts as random cropping
        layers.RandomBrightness(0.2, value_range=(0.0, 1.0)),
        layers.RandomContrast(0.2, value_range=(0.0, 1.0)),
    ], name="augmentation")


def build_datasets(root: Path | None = None, batch_size: int = config.BATCH_SIZE, augment: bool = True):
    """Return (train_ds, valid_ds, test_ds) yielding (float32 images in [0,1], binary labels)."""
    import tensorflow as tf
    from tensorflow import keras

    root = Path(root) if root else config.require_classification_dir()
    auto = tf.data.AUTOTUNE

    def load(split: str, shuffle: bool):
        return keras.utils.image_dataset_from_directory(
            root / split, labels="inferred", label_mode="binary", class_names=config.CLASS_NAMES,
            image_size=config.IMG_SIZE, batch_size=batch_size, shuffle=shuffle, seed=config.SEED)

    train, valid, test = load("train", True), load("valid", False), load("test", False)
    rescale = lambda x, y: (tf.cast(x, tf.float32) / 255.0, y)          # normalise to [0, 1]
    train, valid, test = (d.map(rescale, num_parallel_calls=auto) for d in (train, valid, test))

    if augment:
        aug = build_augmenter()
        train = train.map(lambda x, y: (tf.clip_by_value(aug(x, training=True), 0.0, 1.0), y),
                          num_parallel_calls=auto)
    return train.prefetch(auto), valid.prefetch(auto), test.prefetch(auto)


def load_split_arrays(split: str = "test", root: Path | None = None):
    """Whole split as numpy arrays (X in [0,1], y int) - used for evaluation / latency timing."""
    _, valid, test = build_datasets(root, augment=False)
    ds = {"valid": valid, "test": test}[split]
    xs, ys = [], []
    for x, y in ds:
        xs.append(x.numpy())
        ys.append(y.numpy().ravel())
    return np.concatenate(xs), np.concatenate(ys).astype(int)
