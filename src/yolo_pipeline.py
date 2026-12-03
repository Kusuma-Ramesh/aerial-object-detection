"""Optional part of the project: YOLOv8 object detection (bird / drone) with bounding boxes.

    python run_yolo.py yaml        # 3. create configs/data.yaml
    python run_yolo.py train       # 4. train
    python run_yolo.py val         # 5. validate (mAP, precision, recall)
    python run_yolo.py predict     # 6. inference on test images -> runs/.../predictions
"""
from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from src import config
from src.data_pipeline import list_images
from src.utils import load_json, save_json


def _require_ultralytics():
    try:
        from ultralytics import YOLO
        return YOLO
    except ImportError as exc:
        raise SystemExit("ultralytics is not installed.  Run:  pip install -r requirements-yolo.txt") from exc


def detect_class_names(root: Path) -> list[str]:
    """Use the dataset's own data.yaml (Roboflow style) if present, otherwise the defaults."""
    for cand in (root / "data.yaml", root / "dataset.yaml", root.parent / "data.yaml"):
        if cand.exists():
            try:
                names = yaml.safe_load(cand.read_text(encoding="utf-8")).get("names")
                if isinstance(names, dict):
                    names = [names[k] for k in sorted(names, key=int)]
                if names:
                    return [str(n) for n in names]
            except Exception:
                pass
    return list(config.YOLO_DEFAULT_NAMES)


def create_data_yaml(root: Path | None = None, out: Path | None = None) -> Path:
    root = Path(root) if root else config.resolve_detection_dir()
    if root is None:
        raise FileNotFoundError("Object-detection dataset not found. Put it in data/object_detection_Dataset/ "
                                "(YOLOv8 layout: <split>/images + <split>/labels).")
    out = Path(out or config.YOLO_DATA_YAML)
    cfg = {"path": str(root.resolve()).replace("\\", "/")}
    for key, split in (("train", "train"), ("val", "valid"), ("test", "test")):
        dirs = config._split_dirs(root, split)
        if dirs:
            cfg[key] = str(dirs[0].relative_to(root)).replace("\\", "/")
    names = detect_class_names(root)
    cfg["nc"] = len(names)
    cfg["names"] = {i: n for i, n in enumerate(names)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"data.yaml written -> {out}\n{out.read_text()}")
    return out


def train(epochs: int = 50, imgsz: int = 416, batch: int = 16, base: str = "yolov8n.pt", device: str | None = None):
    YOLO = _require_ultralytics()
    data = create_data_yaml()
    model = YOLO(base)
    kwargs = dict(data=str(data), epochs=epochs, imgsz=imgsz, batch=batch, project=str(config.RUNS_DIR),
                  name=config.YOLO_RUN_NAME, exist_ok=True, patience=15, plots=True)
    if device:
        kwargs["device"] = device
    model.train(**kwargs)
    run_dir = config.RUNS_DIR / config.YOLO_RUN_NAME
    best = run_dir / "weights" / "best.pt"
    if best.exists():
        shutil.copyfile(best, config.YOLO_WEIGHTS)
        print(f"best weights -> {config.YOLO_WEIGHTS}")
    config.YOLO_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for f in ("results.csv", "results.png", "confusion_matrix.png", "PR_curve.png"):
        if (run_dir / f).exists():
            shutil.copyfile(run_dir / f, config.YOLO_REPORT_DIR / f)
    return run_dir


def validate(split: str = "val") -> dict:
    YOLO = _require_ultralytics()
    if not config.YOLO_WEIGHTS.exists():
        raise SystemExit(f"{config.YOLO_WEIGHTS} not found - run  python run_yolo.py train  first.")
    data = create_data_yaml()
    res = YOLO(str(config.YOLO_WEIGHTS)).val(data=str(data), split=split, project=str(config.RUNS_DIR),
                                             name=f"{config.YOLO_RUN_NAME}_{split}", exist_ok=True)
    m = {"split": split, "map50": float(res.box.map50), "map50_95": float(res.box.map),
         "precision": float(res.box.mp), "recall": float(res.box.mr)}
    save_json(m, config.YOLO_REPORT_DIR / "metrics.json")
    print(m)
    return m


def predict(source: str | None = None, conf: float = 0.25, limit: int = 20):
    YOLO = _require_ultralytics()
    if not config.YOLO_WEIGHTS.exists():
        raise SystemExit(f"{config.YOLO_WEIGHTS} not found - run  python run_yolo.py train  first.")
    if source is None:
        root = config.resolve_detection_dir()
        dirs = config._split_dirs(root, "test") if root else None
        if not dirs:
            raise SystemExit("No source given and no detection test split found.")
        source = [str(p) for p in list_images(dirs[0])[:limit]]
    res = YOLO(str(config.YOLO_WEIGHTS)).predict(source=source, conf=conf, save=True,
                                                 project=str(config.RUNS_DIR), name="predictions", exist_ok=True)
    print(f"{len(res)} images processed -> {config.RUNS_DIR / 'predictions'}")
    return res
