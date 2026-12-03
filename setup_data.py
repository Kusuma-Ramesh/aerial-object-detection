"""Extract the dataset zip(s) into ./data with the layout the project expects.

    python setup_data.py "C:/Users/you/Downloads/classification_dataset-...-001.zip"
    python setup_data.py cls.zip det.zip        # classification + (optional) detection dataset
"""
import sys
import zipfile
from pathlib import Path

from src import config


def extract(zip_path: Path) -> None:
    print(f"Extracting {zip_path.name} ...")
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        top = {n.split("/")[0] for n in names if n.strip("/")}
        # if the zip has no single top-level folder, wrap it so nothing is scattered into data/
        target = config.DATA_DIR if len(top) == 1 else config.DATA_DIR / zip_path.stem.split("-2026")[0]
        zf.extractall(target)
    print(f"  -> {target}")


def main() -> None:
    zips = [Path(a) for a in sys.argv[1:]]
    if not zips:
        print(__doc__)
        sys.exit(1)
    for z in zips:
        if not z.exists():
            sys.exit(f"File not found: {z}")
        extract(z)
    cls = config.resolve_classification_dir()
    det = config.resolve_detection_dir()
    print("\nClassification dataset:", cls or "NOT FOUND")
    print("Detection dataset     :", det or "not found (optional - only needed for YOLOv8)")
    if cls:
        from src.data_pipeline import dataset_summary
        for split, counts in dataset_summary(cls).items():
            print(f"  {split:6s} {counts}")


if __name__ == "__main__":
    main()
