"""Train the Custom CNN and the transfer-learning models.

Examples
--------
    python -m src.train                                  # train all four models
    python -m src.train --models custom_cnn mobilenetv2
    python -m src.train --quick                          # 1-epoch smoke test (a few batches)

Strategy
--------
* Custom CNN  : single phase, Adam 1e-3.
* Transfer    : phase 1 trains the new head with the backbone frozen,
                phase 2 fine-tunes the top backbone layers with a 100x smaller learning rate.
* Callbacks   : EarlyStopping + ModelCheckpoint (best val_loss) + ReduceLROnPlateau.
* Class weights compensate for the mild bird/drone imbalance.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from src import config, data_pipeline as dp
from src.utils import save_json


def set_seed(seed: int = config.SEED) -> None:
    import random
    import tensorflow as tf
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _callbacks(ckpt_path, patience: int, threshold=None):
    from tensorflow import keras
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1),
        keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_loss", mode="min", save_best_only=True,
                                        initial_value_threshold=threshold, verbose=0),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=max(2, patience // 2),
                                          min_lr=1e-7, verbose=1),
    ]


def train_one(name: str, args) -> dict:
    from src import model_builders as mb

    set_seed()
    train_ds, val_ds, _ = dp.build_datasets(batch_size=args.batch_size)
    class_weight = dp.compute_class_weights(dp.dataset_summary())
    if args.quick:
        train_ds, val_ds = train_ds.take(4), val_ds.take(2)

    out_dir = config.REPORTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = config.MODELS_DIR / f"{name}.keras"

    print(f"\n{'=' * 70}\n  Training {config.DISPLAY_NAMES[name]}\n{'=' * 70}")
    try:
        model = mb.build_model(name)
    except Exception as exc:                                    # most likely: no internet for ImageNet weights
        raise RuntimeError(f"Could not build '{name}': {exc}\n"
                           "Transfer-learning models download ImageNet weights on first use - "
                           "check your internet connection.") from exc
    model.summary(print_fn=lambda s: None)
    start = time.perf_counter()
    boundary = None

    if name == "custom_cnn":
        mb.compile_model(model, 1e-3)
        epochs = 1 if args.quick else args.epochs
        h = model.fit(train_ds, validation_data=val_ds, epochs=epochs, class_weight=class_weight,
                      callbacks=_callbacks(ckpt, patience=8), verbose=2)
        history = h.history
    else:
        head_epochs = 1 if args.quick else args.head_epochs
        ft_epochs = 1 if args.quick else args.finetune_epochs
        mb.compile_model(model, 1e-3)
        h1 = model.fit(train_ds, validation_data=val_ds, epochs=head_epochs, class_weight=class_weight,
                       callbacks=_callbacks(ckpt, patience=4), verbose=2)
        boundary = len(h1.history["loss"])
        print(f"\n  -> Fine-tuning top {args.fine_tune_layers} backbone layers")
        mb.unfreeze_backbone(model, args.fine_tune_layers)
        mb.compile_model(model, 1e-5)
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=ft_epochs, class_weight=class_weight,
                       callbacks=_callbacks(ckpt, patience=5, threshold=min(h1.history["val_loss"])), verbose=2)
        history = {k: h1.history[k] + h2.history.get(k, []) for k in h1.history}

    elapsed = time.perf_counter() - start
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    record = {
        "model": name, "display_name": config.DISPLAY_NAMES[name],
        "train_time_sec": round(elapsed, 1), "epochs_ran": len(history["loss"]),
        "best_epoch": best_epoch, "finetune_start_epoch": boundary,
        "params": int(model.count_params()),
        "size_mb": round(ckpt.stat().st_size / 1e6, 2) if ckpt.exists() else None,
        "batch_size": args.batch_size, "class_weight": {str(k): round(v, 4) for k, v in class_weight.items()},
        "history": {k: [float(v) for v in vals] for k, vals in history.items()},
    }
    save_json(record, out_dir / "history.json")
    print(f"  Done in {elapsed / 60:.1f} min - best epoch {best_epoch}, "
          f"val_acc {history['val_accuracy'][best_epoch - 1]:.4f}")
    return record


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train bird-vs-drone classifiers")
    p.add_argument("--models", nargs="+", default=["all"], help=f"all or any of {config.MODEL_NAMES}")
    p.add_argument("--epochs", type=int, default=30, help="max epochs for the custom CNN")
    p.add_argument("--head-epochs", type=int, default=8, help="transfer learning: frozen-backbone epochs")
    p.add_argument("--finetune-epochs", type=int, default=12, help="transfer learning: fine-tuning epochs")
    p.add_argument("--fine-tune-layers", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--quick", action="store_true", help="smoke test: 1 epoch on a handful of batches")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    names = config.MODEL_NAMES if "all" in args.models else args.models
    bad = [n for n in names if n not in config.MODEL_NAMES]
    if bad:
        raise SystemExit(f"Unknown model(s): {bad}. Choose from {config.MODEL_NAMES}")
    config.require_classification_dir()
    for n in names:
        train_one(n, args)


if __name__ == "__main__":
    main()
