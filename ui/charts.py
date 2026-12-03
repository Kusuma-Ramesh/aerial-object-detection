"""Plotly figures styled for the dark dashboard."""
from __future__ import annotations

import plotly.graph_objects as go

COLORS = {"bird": "#34D399", "drone": "#F43F5E", "cyan": "#22D3EE", "violet": "#8B5CF6",
          "blue": "#3B82F6", "amber": "#F59E0B"}
SEQ = ["#22D3EE", "#8B5CF6", "#F59E0B", "#34D399", "#F43F5E", "#3B82F6"]


def _style(fig: go.Figure, height: int = 340, title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height, title=dict(text=title or "", x=0.01, font=dict(size=15)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#C9D6EA"),
        margin=dict(l=10, r=10, t=46 if title else 16, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)"), colorway=SEQ,
        transition=dict(duration=600, easing="cubic-in-out"),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False)
    return fig


def gauge(p_drone: float, threshold: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p_drone * 100, number=dict(suffix="%", font=dict(size=34)),
        title=dict(text="P(drone)", font=dict(size=13, color="#8FA0BC")),
        gauge=dict(axis=dict(range=[0, 100], tickcolor="#566684"),
                   bar=dict(color="#F43F5E" if p_drone >= threshold else "#34D399", thickness=0.28),
                   bgcolor="rgba(255,255,255,.04)", borderwidth=0,
                   steps=[dict(range=[0, threshold * 100], color="rgba(52,211,153,.12)"),
                          dict(range=[threshold * 100, 100], color="rgba(244,63,94,.12)")],
                   threshold=dict(line=dict(color="#F59E0B", width=3), thickness=0.8, value=threshold * 100))))
    return _style(fig, 230)


def class_split_bar(df) -> go.Figure:
    fig = go.Figure()
    for cls in ("bird", "drone"):
        d = df[df["class"] == cls]
        fig.add_bar(x=d["split"], y=d["images"], name=cls, marker_color=COLORS[cls], text=d["images"],
                    textposition="outside")
    fig.update_layout(barmode="group")
    return _style(fig, 330, "Images per split")


def donut(labels, values, colors, title=None, height=300, hole=0.62) -> go.Figure:
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=hole, marker=dict(colors=colors,
                           line=dict(color="#050816", width=3)), textinfo="label+percent", sort=False))
    return _style(fig, height, title)


def histogram(df, col: str, title: str) -> go.Figure:
    fig = go.Figure()
    for cls in ("bird", "drone"):
        fig.add_histogram(x=df[df["class"] == cls][col], name=cls, marker_color=COLORS[cls], opacity=0.7, nbinsx=20)
    fig.update_layout(barmode="overlay")
    return _style(fig, 280, title)


def metric_bars(df, metrics=("Accuracy", "Precision", "Recall", "F1")) -> go.Figure:
    fig = go.Figure()
    for i, m in enumerate(metrics):
        fig.add_bar(x=df["Model"], y=df[m], name=m, marker_color=SEQ[i], text=df[m].round(3), textposition="outside")
    fig.update_layout(barmode="group")
    lo = max(0.0, float(df[list(metrics)].min().min()) - 0.12)
    fig.update_yaxes(range=[lo, 1.03])
    return _style(fig, 380, "Test-set performance")


def radar(df) -> go.Figure:
    cats = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    fig = go.Figure()
    for i, row in df.iterrows():
        vals = [row[c] for c in cats]
        fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=cats + cats[:1], fill="toself", name=row["Model"],
                                      line=dict(color=SEQ[i % len(SEQ)]), opacity=0.55))
    lo = max(0.0, float(df[cats].min().min()) - 0.05)
    fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[lo, 1], gridcolor="rgba(255,255,255,.1)"),
                                 angularaxis=dict(gridcolor="rgba(255,255,255,.1)")))
    return _style(fig, 400, "Capability radar")


def tradeoff(df) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=df["Train time (min)"], y=df["Accuracy"], mode="markers+text", text=df["Model"], textposition="top center",
        marker=dict(size=(df["Params (M)"].clip(lower=0.3) * 9 + 14), color=SEQ[: len(df)], opacity=0.8,
                    line=dict(color="#050816", width=2))))
    fig.update_xaxes(title="Training time (min)")
    fig.update_yaxes(title="Test accuracy")
    return _style(fig, 380, "Accuracy vs. training cost (bubble = parameters)")


def confusion(cm, classes) -> go.Figure:
    fig = go.Figure(go.Heatmap(z=cm, x=[f"pred {c}" for c in classes], y=[f"true {c}" for c in classes],
                               colorscale=[[0, "#0B1226"], [1, "#22D3EE"]], showscale=False,
                               text=cm, texttemplate="%{text}", textfont=dict(size=22)))
    fig.update_yaxes(autorange="reversed")
    return _style(fig, 330, "Confusion matrix (test)")


def curves(history: dict, boundary=None) -> go.Figure:
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Accuracy", "Loss"))
    ep = list(range(1, len(history["loss"]) + 1))
    for col, key in ((1, "accuracy"), (2, "loss")):
        fig.add_trace(go.Scatter(x=ep, y=history[key], name="train", line=dict(color="#22D3EE", width=3),
                                 showlegend=col == 1), row=1, col=col)
        fig.add_trace(go.Scatter(x=ep, y=history[f"val_{key}"], name="validation", line=dict(color="#F59E0B", width=3),
                                 showlegend=col == 1), row=1, col=col)
        if boundary:
            fig.add_vline(x=boundary + 0.5, line_dash="dash", line_color="#566684", row=1, col=col)
    fig = _style(fig, 380, "Training curves" + ("  (dashed = fine-tuning starts)" if boundary else ""))
    fig.update_layout(margin=dict(l=10, r=10, t=100, b=10))
    return fig


def roc(fpr, tpr, auc) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=fpr, y=tpr, name=f"AUC {auc:.3f}", line=dict(color="#8B5CF6", width=3), fill="tozeroy",
                    fillcolor="rgba(139,92,246,.15)")
    fig.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="#566684"), showlegend=False)
    fig.update_xaxes(title="False positive rate")
    fig.update_yaxes(title="True positive rate")
    return _style(fig, 330, "ROC curve")


def yolo_curves(df) -> go.Figure:
    fig = go.Figure()
    for i, (col, name) in enumerate((("metrics/mAP50(B)", "mAP@50"), ("metrics/mAP50-95(B)", "mAP@50-95"),
                                     ("metrics/precision(B)", "precision"), ("metrics/recall(B)", "recall"))):
        if col in df:
            fig.add_scatter(x=df["epoch"], y=df[col], name=name, line=dict(width=3, color=SEQ[i]))
    fig.update_xaxes(title="epoch")
    return _style(fig, 340, "YOLOv8 validation metrics per epoch")