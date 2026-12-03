"""Compare all evaluated models, rank them and promote the winner to models/best_model.keras."""
from __future__ import annotations

import shutil

import pandas as pd

from src import config
from src.utils import load_json, save_json


def collect_metrics() -> list[dict]:
    out = []
    for name in config.MODEL_NAMES:
        m = load_json(config.REPORTS_DIR / name / "metrics.json")
        if m:
            out.append(m)
    return out


def build_table(metrics: list[dict]) -> pd.DataFrame:
    rows = []
    for m in metrics:
        rows.append({
            "Model": m["display_name"], "key": m["model"],
            "Accuracy": m["accuracy"], "Precision": m["precision"], "Recall": m["recall"],
            "F1": m["f1"], "ROC-AUC": m["roc_auc"],
            "Train time (min)": (m["train_time_sec"] or 0) / 60,
            "Latency (ms/img)": m["latency_ms_per_image"],
            "Params (M)": m["params"] / 1e6, "Size (MB)": m["size_mb"],
            "Gen. gap": m.get("generalization_gap"),
        })
    df = pd.DataFrame(rows)
    # ranking rule: F1 first, then accuracy, then faster inference
    return df.sort_values(["F1", "Accuracy", "Latency (ms/img)"], ascending=[False, False, True]).reset_index(drop=True)


def run() -> pd.DataFrame | None:
    metrics = collect_metrics()
    if not metrics:
        print("No metrics.json found - run  python -m src.evaluate  first.")
        return None
    df = build_table(metrics)
    best = df.iloc[0]
    src_ckpt = config.MODELS_DIR / f"{best['key']}.keras"
    shutil.copyfile(src_ckpt, config.BEST_MODEL_PATH)
    save_json({"name": best["key"], "display_name": best["Model"], "accuracy": best["Accuracy"],
               "f1": best["F1"], "roc_auc": best["ROC-AUC"], "latency_ms": best["Latency (ms/img)"],
               "class_names": config.CLASS_NAMES, "img_size": list(config.IMG_SIZE),
               "positive_class": "drone", "source": str(src_ckpt.name)}, config.BEST_MODEL_META)

    df.drop(columns=["key"]).to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)
    md = ["# Model comparison report", "",
          "Ranking rule: highest test F1 -> accuracy -> lowest latency. Positive class = **drone**.", "",
          df.drop(columns=["key"]).round(4).to_markdown(index=False) if _has_tabulate() else
          df.drop(columns=["key"]).round(4).to_string(index=False), "",
          f"**Best model: {best['Model']}** (F1 {best['F1']:.4f}, accuracy {best['Accuracy']:.4f}) "
          f"-> saved as `models/best_model.keras` for the Streamlit app."]
    (config.REPORTS_DIR / "model_comparison.md").write_text("\n".join(md), encoding="utf-8")
    _chart(df)
    print(df.drop(columns=["key"]).round(4).to_string(index=False))
    print(f"\nBest model: {best['Model']} -> {config.BEST_MODEL_PATH}")
    return df


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def _chart(df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    cols = ["Accuracy", "Precision", "Recall", "F1"]
    x = np.arange(len(df))
    w = 0.2
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, c in enumerate(cols):
        ax.bar(x + (i - 1.5) * w, df[c], w, label=c)
    ax.set_xticks(x, df["Model"], rotation=15)
    ax.set_ylim(max(0.0, df[cols].min().min() - 0.1), 1.0)
    ax.set_title("Test-set performance by model")
    ax.legend(ncol=4)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run()
