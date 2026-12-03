"""YOLOv8 helper (optional part of the project).

    python run_yolo.py yaml
    python run_yolo.py train --epochs 50 --imgsz 416 --batch 16
    python run_yolo.py val
    python run_yolo.py predict [--source path/to/image_or_folder]
"""
import argparse

from src import yolo_pipeline as yp


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["yaml", "train", "val", "predict"])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None, help="e.g. 0 for the first GPU, cpu")
    p.add_argument("--source", default=None)
    p.add_argument("--conf", type=float, default=0.25)
    a = p.parse_args()
    if a.command == "yaml":
        yp.create_data_yaml()
    elif a.command == "train":
        yp.train(a.epochs, a.imgsz, a.batch, device=a.device)
        yp.validate()
    elif a.command == "val":
        yp.validate()
    else:
        yp.predict(a.source, a.conf)


if __name__ == "__main__":
    main()
