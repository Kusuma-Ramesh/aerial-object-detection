"""Reusable HTML building blocks for the dashboard."""
from __future__ import annotations

import html as _html

import streamlit as st


def clean(s: str) -> str:
    """Strip indentation / blank lines so Markdown never treats the HTML as a code block."""
    return "\n".join(line.strip() for line in s.splitlines() if line.strip())


def html(s: str) -> None:
    st.markdown(clean(s), unsafe_allow_html=True)


def hero(title: str, subtitle: str, pills: list[str], eyebrow: str = "Live system online", radar: bool = True) -> None:
    pills_html = "".join(f'<span class="pill">{_html.escape(p)}</span>' for p in pills)
    radar_html = '<div class="radar"><i style="top:30%;left:62%"></i><i style="top:64%;left:34%;animation-delay:.6s"></i></div>' if radar else ""
    html(f"""
    <div class="hero fx">
      <div class="eyebrow"><span class="dot"></span>{_html.escape(eyebrow)}</div>
      <h1>{title}</h1>
      <p>{subtitle}</p>
      <div class="pills">{pills_html}</div>
      {radar_html}
    </div>""")


def kpi_row(items: list[tuple]) -> None:
    """items: (label, value, sub, accent_css_color)"""
    cards = ""
    for i, it in enumerate(items):
        label, value, sub = it[0], it[1], it[2]
        acc = it[3] if len(it) > 3 else "var(--cyan)"
        cards += f'<div class="glass kpi fx d{min(i + 1, 5)}" style="--acc:{acc}"><div class="lbl">{label}</div><div class="val">{value}</div><div class="sub">{sub}</div></div>'
    html(f'<div class="kpis">{cards}</div>')


def section(title: str, subtitle: str = "") -> None:
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    html(f'<div class="sec fx"><h3>{title}</h3>{sub}</div>')


def empty_state(icon: str, title: str, body: str, commands: list[str] | None = None) -> None:
    cmds = "".join(f'<code class="codebox">{_html.escape(c)}</code>' for c in (commands or []))
    html(f'<div class="glass empty fx"><div class="ico">{icon}</div><h3>{title}</h3><p>{body}</p>{cmds}</div>')


def confidence_bar(label: str, value: float, c1: str, c2: str) -> None:
    html(f"""
    <div class="row"><span>{label}</span><b>{value * 100:.1f}%</b></div>
    <div class="cbar"><div style="--w:{value * 100:.1f}%;--c1:{c1};--c2:{c2}"></div></div>""")


def verdict_card(label: str, confidence: float, latency_ms: float, threshold: float,
                 uncertain: bool = False) -> None:
    drone = label == "drone"
    cls = "uncertain" if uncertain else ("drone" if drone else "bird")
    tag = "Low confidence" if uncertain else ("Airspace alert" if drone else "Biological target")
    big = "UNCERTAIN" if uncertain else ("DRONE DETECTED" if drone else "BIRD IDENTIFIED")
    msg = (f"The model is close to a coin-flip (leans {label}). The image may not be a bird or a drone - verify manually."
           if uncertain else
           "Unmanned aerial vehicle signature - escalate to security / airspace control."
           if drone else "Natural wildlife signature - no airspace violation.")
    c1, c2 = (("#F59E0B", "#FACC15") if uncertain else (("#F43F5E", "#F59E0B") if drone else ("#34D399", "#22D3EE")))
    html(f"""
    <div class="verdict {cls}">
      <div class="tag">{tag}</div>
      <div class="big">{big}</div>
      <div class="msg">{msg}</div>
      <div style="margin-top:14px" class="row"><span>Confidence</span><b>{confidence * 100:.1f}%</b></div>
      <div class="cbar"><div style="--w:{confidence * 100:.1f}%;--c1:{c1};--c2:{c2}"></div></div>
      <div class="row"><span>Inference</span><b>{latency_ms:.0f} ms</b></div>
      <div class="row"><span>Alert threshold (P drone)</span><b>{threshold:.2f}</b></div>
    </div>""")


def badge(text: str, color: str = "cyan") -> str:
    return f'<span class="badge {color}">{_html.escape(text)}</span>'