"""Central configuration + dataset auto-discovery for the whole project."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
RUNS_DIR = ROOT / "runs"
CONFIGS_DIR = ROOT / "configs"
for _d in (DATA_DIR, MODELS_DIR, REPORTS_DIR, RUNS_DIR, CONFIGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------- classification
IMG_SIZE = (224, 224)
INPUT_SHAPE = (*IMG_SIZE, 3)
BATCH_SIZE = 32
SEED = 42
CLASS_NAMES = ["bird", "drone"]          # alphabetical == label index (0 = bird, 1 = drone)
SPLITS = ("train", "valid", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

MODEL_NAMES = ["custom_cnn", "resnet50", "mobilenetv2", "efficientnetb0"]
DISPLAY_NAMES = {
    "custom_cnn": "Custom CNN",
    "resnet50": "ResNet50 (transfer)",
    "mobilenetv2": "MobileNetV2 (transfer)",
    "efficientnetb0": "EfficientNetB0 (transfer)",
}
BEST_MODEL_PATH = MODELS_DIR / "best_model.keras"
BEST_MODEL_META = MODELS_DIR / "best_model.json"

# ----------------------------------------------------------------------- YOLOv8
YOLO_WEIGHTS = MODELS_DIR / "yolov8_best.pt"
YOLO_REPORT_DIR = REPORTS_DIR / "yolo"
YOLO_DATA_YAML = CONFIGS_DIR / "data.yaml"
YOLO_DEFAULT_NAMES = ["bird", "drone"]   # overridden by the dataset's own data.yaml if it has one
YOLO_RUN_NAME = "aerial_yolov8"


# ------------------------------------------------------------- dataset discovery
def _has_classification_layout(p: Path) -> bool:
    return p.is_dir() and all((p / s).is_dir() for s in SPLITS) and \
        any((p / "train" / c).is_dir() for c in CLASS_NAMES)


def resolve_classification_dir() -> Path | None:
    """Find the folder that contains train/ valid/ test/ (each with bird/ and drone/)."""
    env = os.environ.get("AERIAL_CLS_DIR")
    candidates = [Path(env)] if env else []
    candidates += [DATA_DIR / "classification_dataset", DATA_DIR]
    for c in candidates:
        if _has_classification_layout(c):
            return c
    if DATA_DIR.exists():                                   # shallow search
        for p in sorted(DATA_DIR.rglob("*")):
            if p.is_dir() and len(p.relative_to(DATA_DIR).parts) <= 3 and _has_classification_layout(p):
                return p
    return None


def require_classification_dir() -> Path:
    root = resolve_classification_dir()
    if root is None:
        raise FileNotFoundError(
            "Classification dataset not found.\n"
            "  -> Run:  python setup_data.py <path-to-classification_dataset.zip>\n"
            "  -> or extract it so you have  data/classification_dataset/{train,valid,test}/{bird,drone}"
        )
    return root


def _split_dirs(root: Path, split: str) -> tuple[Path, Path] | None:
    """Return (images_dir, labels_dir) for either  <split>/images  or  images/<split>  layouts."""
    aliases = {"valid": ("valid", "val", "validation"), "train": ("train",), "test": ("test",)}[split]
    for a in aliases:
        if (root / a / "images").is_dir():
            return root / a / "images", root / a / "labels"
        if (root / "images" / a).is_dir():
            return root / "images" / a, root / "labels" / a
    return None


def resolve_detection_dir() -> Path | None:
    """Find the YOLOv8-format object detection dataset (optional part of the project)."""
    env = os.environ.get("AERIAL_DET_DIR")
    candidates = [Path(env)] if env else []
    candidates += [DATA_DIR / "object_detection_Dataset", DATA_DIR / "object_detection_dataset"]
    if DATA_DIR.exists():
        candidates += [p for p in sorted(DATA_DIR.rglob("*"))
                       if p.is_dir() and len(p.relative_to(DATA_DIR).parts) <= 3]
    for c in candidates:
        if c.is_dir() and _split_dirs(c, "train") and _split_dirs(c, "valid"):
            return c
    return None
