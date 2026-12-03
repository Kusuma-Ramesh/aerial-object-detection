"""One-click pipeline:  EDA -> train -> evaluate -> compare (promotes the best model for the app).

    python run_pipeline.py                       # everything (CPU: ~1-2 h, GPU: minutes)
    python run_pipeline.py --models custom_cnn mobilenetv2
    python run_pipeline.py --quick               # 1-epoch smoke test to verify your setup
"""
import argparse

from src import compare, config, data_pipeline, evaluate, train


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["all"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--head-epochs", type=int, default=8)
    p.add_argument("--finetune-epochs", type=int, default=12)
    p.add_argument("--fine-tune-layers", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()

    print("\n[1/4] Dataset EDA")
    config.require_classification_dir()
    data_pipeline.save_eda_figures()

    print("\n[2/4] Training")
    names = config.MODEL_NAMES if "all" in args.models else args.models
    targs = train.parse_args([])
    for k in ("epochs", "head_epochs", "finetune_epochs", "fine_tune_layers", "batch_size", "quick"):
        setattr(targs, k, getattr(args, k))
    for n in names:
        train.train_one(n, targs)

    print("\n[3/4] Evaluation on the test split")
    for n in names:
        evaluate.evaluate_model(n)

    print("\n[4/4] Model comparison")
    compare.run()
    print("\nAll done. Launch the dashboard with:  python run_app.py")


if __name__ == "__main__":
    main()
