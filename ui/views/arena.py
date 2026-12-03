"""Model Arena - side-by-side comparison of every trained model."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import config
from ui import charts, components as C, data as D


def render() -> None:
    C.hero("Model <br>Arena",
           "Custom CNN versus ImageNet transfer-learning backbones - accuracy, precision, recall, F1, "
           "training cost and generalisation, ranked on the untouched test set.",
           ["Accuracy / Precision / Recall / F1", "Confusion matrix", "Training curves", "Generalisation gap"],
           eyebrow="Benchmark suite", radar=False)

    df = D.comparison_table()
    if df is None:
        C.empty_state("🏟️", "No evaluated models yet",
                      "Train and evaluate the models - the leaderboard fills itself in:",
                      ["python run_pipeline.py", "(or step by step: python -m src.train, "
                       "python -m src.evaluate, python -m src.compare)"])
        return

    best = df.iloc[0]
    C.html(f"""
    <div class="winner fx"><div class="trophy">🏆</div><div>
      <div style="font-size:.72rem;letter-spacing:.2em;color:var(--amber);font-weight:700">BEST MODEL - DEPLOYED IN THE APP</div>
      <div style="font-size:1.5rem;font-weight:800">{best['Model']}</div>
      <div style="color:var(--muted);font-size:.88rem">F1 {best['F1']:.4f} - accuracy {best['Accuracy']:.4f} -
        ROC-AUC {best['ROC-AUC']:.4f} - {best['Latency (ms/img)']:.1f} ms/img</div></div></div>""")

    C.section("Leaderboard", "Ranked by F1, then accuracy, then inference speed")
    show = df.drop(columns=["key"]).copy()
    show.insert(0, "Rank", range(1, len(show) + 1))
    st.dataframe(
        show.style.format({c: "{:.4f}" for c in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Gen. gap"]}
                          | {"Train time (min)": "{:.1f}", "Latency (ms/img)": "{:.1f}",
                             "Params (M)": "{:.2f}", "Size (MB)": "{:.1f}"}, na_rep="-"),
        use_container_width=True, hide_index=True)

    a, b = st.columns(2, gap="large")
    a.plotly_chart(charts.metric_bars(df), use_container_width=True, key="arena_bars")
    b.plotly_chart(charts.radar(df), use_container_width=True, key="arena_radar")
    st.plotly_chart(charts.tradeoff(df), use_container_width=True, key="arena_trade")

    C.section("Model deep-dive", "Pick any model to inspect its errors and learning behaviour")
    key_by_name = dict(zip(df["Model"], df["key"]))
    choice = st.selectbox("Model", list(key_by_name), label_visibility="collapsed")
    key = key_by_name[choice]
    m, h = D.model_metrics(key), D.model_history(key)
    if m:
        c1, c2, c3 = st.columns(3, gap="large")
        c1.plotly_chart(charts.confusion(m["confusion_matrix"], m["classes"]), use_container_width=True,
                        key=f"cm_{key}")
        c2.plotly_chart(charts.roc(m["roc"]["fpr"], m["roc"]["tpr"], m["roc_auc"]), use_container_width=True,
                        key=f"roc_{key}")
        rep = pd.DataFrame(m["per_class"]).T[["precision", "recall", "f1-score", "support"]]
        with c3:
            st.markdown("**Per-class report**")
            st.dataframe(rep.round(4), use_container_width=True)
            gap = m.get("generalization_gap")
            st.markdown(f'Train-vs-test gap: **{gap * 100:.2f} pts**' if gap is not None else "")
            st.caption("A small gap means the model generalises instead of memorising the training set.")
    if h:
        st.plotly_chart(charts.curves(h["history"], h.get("finetune_start_epoch")), use_container_width=True,
                        key=f"curves_{key}")
        st.caption(f"Trained {h['epochs_ran']} epochs in {h['train_time_sec'] / 60:.1f} min - best epoch "
                   f"{h['best_epoch']} - {h['params'] / 1e6:.2f} M parameters.")

    for f in ("model_comparison.csv",):
        p = config.REPORTS_DIR / f
        if p.exists():
            st.download_button("Download comparison report (CSV)", p.read_bytes(), f, "text/csv")
