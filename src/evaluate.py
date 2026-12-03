"""Evaluate trained models on the held-out TEST split.

Produces for each model (reports/<model>/):
    metrics.json            accuracy / precision / recall / F1 / ROC-AUC / confusion matrix / latency
    classification_report.txt
    confusion_matrix.png, training_curves.png, roc_curve.png
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from src import config, data_pipeline as dp
from src.utils import load_json, save_json


def _plots(name: str, out_dir, cm, history: dict, fpr, tpr, auc: float, boundary) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    title = config.DISPLAY_NAMES.get(name, name)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="viridis", cbar=False, ax=ax,
                xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{title} - confusion matrix")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    if history:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, key, label in zip(axes, ("accuracy", "loss"), ("Accuracy", "Loss")):
            ax.plot(history[key], label="train")
            ax.plot(history[f"val_{key}"], label="validation")
            if boundary:
                ax.axvline(boundary - 0.5, ls="--", c="grey", label="fine-tuning starts")
            ax.set_title(f"{title} - {label}")
            ax.set_xlabel("epoch")
            ax.legend()
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "training_curves.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"{title} - ROC")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curve.png", dpi=150)
    plt.close(fig)


def evaluate_model(name: str, threshold: float = 0.5) -> dict:
    from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                                 precision_score, recall_score, roc_auc_score, roc_curve)
    from tensorflow import keras
    from src import model_builders  # noqa: F401  (registers the custom ResNet pre-processing layer)

    ckpt = config.MODELS_DIR / f"{name}.keras"
    if not ckpt.exists():
        raise FileNotFoundError(f"{ckpt} not found - train '{name}' first (python -m src.train --models {name})")
    out_dir = config.REPORTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    model = keras.models.load_model(ckpt, compile=False)

    X, y_true = dp.load_split_arrays("test")
    model.predict(X[:8], verbose=0)                                  # warm-up
    t0 = time.perf_counter()
    y_prob = model.predict(X, batch_size=config.BATCH_SIZE, verbose=0).ravel()
    latency_ms = (time.perf_counter() - t0) / len(X) * 1000
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = float(roc_auc_score(y_true, y_prob))
    report_txt = classification_report(y_true, y_pred, target_names=config.CLASS_NAMES, digits=4)
    report_dict = classification_report(y_true, y_pred, target_names=config.CLASS_NAMES, output_dict=True)
    (out_dir / "classification_report.txt").write_text(report_txt, encoding="utf-8")

    hist_rec = load_json(out_dir / "history.json", {}) or {}
    history = hist_rec.get("history", {})
    be = (hist_rec.get("best_epoch") or 1) - 1
    train_acc = history.get("accuracy", [np.nan])[be] if history else float("nan")
    val_acc = history.get("val_accuracy", [np.nan])[be] if history else float("nan")
    test_acc = float(accuracy_score(y_true, y_pred))

    step = max(1, len(fpr) // 100)
    metrics = {
        "model": name, "display_name": config.DISPLAY_NAMES[name], "threshold": threshold,
        "n_test": int(len(y_true)),
        "accuracy": test_acc,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),   # positive class = drone
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": auc,
        "confusion_matrix": cm.tolist(), "classes": config.CLASS_NAMES,
        "per_class": {c: report_dict[c] for c in config.CLASS_NAMES},
        "latency_ms_per_image": round(latency_ms, 2),
        "train_time_sec": hist_rec.get("train_time_sec"), "epochs_ran": hist_rec.get("epochs_ran"),
        "params": hist_rec.get("params") or int(model.count_params()),
        "size_mb": hist_rec.get("size_mb") or round(ckpt.stat().st_size / 1e6, 2),
        "train_accuracy_at_best": None if np.isnan(train_acc) else float(train_acc),
        "val_accuracy_at_best": None if np.isnan(val_acc) else float(val_acc),
        "generalization_gap": None if np.isnan(train_acc) else float(train_acc - test_acc),
        "roc": {"fpr": fpr[::step].tolist(), "tpr": tpr[::step].tolist()},
    }
    save_json(metrics, out_dir / "metrics.json")
    _plots(name, out_dir, cm, history, fpr, tpr, auc, hist_rec.get("finetune_start_epoch"))
    print(f"\n{config.DISPLAY_NAMES[name]}  |  acc {test_acc:.4f}  f1 {metrics['f1']:.4f}  "
          f"auc {auc:.4f}  latency {latency_ms:.1f} ms/img\n{report_txt}")
    return metrics


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["all"])
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args(argv)
    names = config.MODEL_NAMES if "all" in args.models else args.models
    for n in names:
        if (config.MODELS_DIR / f"{n}.keras").exists():
            evaluate_model(n, args.threshold)
        else:
            print(f"[skip] {n}: no trained checkpoint")


if __name__ == "__main__":
    main()
