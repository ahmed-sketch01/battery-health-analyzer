"""Reusable presentation helpers (thin: they only format values from HealthReport)."""

from __future__ import annotations

import html

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from batterysim.data.reference import expected_soh
from batterysim.models import HealthReport, ScenarioResult

BLUE, BLUE_L, GREEN, GREEN_L, GREY, INK = "#2563eb", "#9db8f5", "#22a06b", "#9fdcbf", "#94a3b8", "#0f1b3d"

GLOSSARY = {
    "SoH": "State of Health: how much energy the battery can hold now compared with when it was new. "
    "100% = like new.",
    "SoC": "State of Charge: how full the battery is right now (like a fuel gauge), from 0% to 100%.",
    "cycle": "One full charge-and-discharge cycle. Two half charges (50% each) count as one cycle.",
    "internal resistance": "How much the battery resists current. It rises with age and mainly reduces peak "
    "power and fast-charging speed.",
    "confidence": "How much the result can be trusted. It depends on the data you gave: typical values "
    "(Indicative), a diagnostic report (Good) or raw measurements (High).",
    "range": "We always show a range because nobody can predict one battery exactly. "
    "We are about 80% sure the true value falls inside it.",
    "fast charging": "DC fast chargers (motorway chargers) charge quickly but warm the battery and wear it "
    "slightly faster than home (AC) charging.",
}

ICONS = {
    "battery": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2">'
    '<rect x="2" y="7" width="17" height="10" rx="2"/><path d="M22 11v2"/></svg>',
    "trend": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2">'
    '<path d="m3 17 6-6 4 4 8-8"/><path d="M14 7h7v7"/></svg>',
    "calendar": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2">'
    '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M16 3v4M8 3v4M3 10h18"/></svg>',
    "road": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2">'
    '<path d="M4 21 9 3M20 21 15 3M12 6v2M12 11v2M12 16v2"/></svg>',
    "clock": '<svg width="44" height="44" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="1.6">'
    '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
    "car": '<svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="1.6">'
    '<path d="M3 13l2-5a2 2 0 0 1 2-1.3h10A2 2 0 0 1 19 8l2 5v4h-2a2 2 0 0 1-4 0H9a2 2 0 0 1-4 0H3z"/>'
    '<path d="M5 13h14"/></svg>',
    "cart": '<svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="1.6">'
    '<circle cx="9" cy="20" r="1.4"/><circle cx="18" cy="20" r="1.4"/>'
    '<path d="M2 3h3l2.6 12.4a2 2 0 0 0 2 1.6h8.2a2 2 0 0 0 2-1.5L21.5 8H6"/></svg>',
}


def fmt_df(rows: object) -> object:
    """DataFrame with tiny/huge floats in scientific notation (errors, residuals) for readability."""
    import pandas as pd

    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)

    def f(v: object) -> object:
        if isinstance(v, (float, np.floating)):
            if v != 0 and np.isfinite(v) and (abs(v) < 1e-3 or abs(v) >= 1e6):
                return f"{v:.3e}"
            return round(float(v), 6)
        return v

    return df.map(f)


def md(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def badge(text: str, color: str = "green", dot: bool = True) -> str:
    d = '<span class="dot"></span>' if dot else ""
    return f'<span class="bw-badge {color}">{d}{html.escape(text)}</span>'


def confidence_badge(conf: str) -> str:
    return badge(
        f"{conf} estimate", {"Indicative": "amber", "Good": "blue", "High": "green"}.get(conf, "blue")
    )


def condition_color(soh: float) -> str:
    return "green" if soh >= 0.88 else "amber" if soh >= 0.8 else "red"


def prov_tag(p: str) -> str:
    label = {
        "measured": "Measured",
        "model": "Model estimate",
        "synthetic": "Synthetic / demo",
        "reference": "Reference data",
    }.get(p, p)
    return f'<span class="bw-prov {p}">{label}</span>'


def soh_ring(soh: float, low: float, high: float) -> str:
    """SVG donut showing SoH, with the uncertainty arc as a lighter band."""
    r, c = 70, 2 * np.pi * 70
    col = {"green": GREEN, "amber": "#d69e2e", "red": "#e05d44"}[condition_color(soh)]
    light = {"green": GREEN_L, "amber": "#f3d79b", "red": "#f4b4a6"}[condition_color(soh)]
    return f"""
<div style="display:flex;justify-content:center">
<svg width="190" height="190" viewBox="0 0 180 180" role="img" aria-label="State of health {soh:.0%}">
  <circle cx="90" cy="90" r="{r}" stroke="#edf1f7" stroke-width="14" fill="none"/>
  <circle cx="90" cy="90" r="{r}" stroke="{light}" stroke-width="14" fill="none"
     stroke-dasharray="{c * high:.1f} {c:.1f}" transform="rotate(-90 90 90)" stroke-linecap="round"/>
  <circle cx="90" cy="90" r="{r}" stroke="{col}" stroke-width="14" fill="none"
     stroke-dasharray="{c * low:.1f} {c:.1f}" transform="rotate(-90 90 90)" stroke-linecap="round"/>
  <text x="90" y="92" text-anchor="middle" font-size="38" font-weight="750" fill="{INK}">{soh * 100:.0f}%</text>
  <text x="90" y="114" text-anchor="middle" font-size="12" fill="#33415c">State of Health</text>
  <text x="90" y="129" text-anchor="middle" font-size="11" fill="#5b6b88">range {low * 100:.0f}–{high * 100:.0f}%</text>
</svg></div>"""


def metric_card(icon: str, label: str, value: str, sub: str = "", tip: str = "", prov: str = "") -> None:
    tip_html = f' <span title="{html.escape(tip)}" style="cursor:help">ⓘ</span>' if tip else ""
    md(f"""<div class="bw-card"><div class="bw-metric-label">{ICONS.get(icon, "")}{html.escape(label)}{tip_html}</div>
<div class="bw-metric-value">{value}</div><div class="bw-metric-sub">{sub}</div>
<div style="margin-top:.35rem">{prov_tag(prov) if prov else ""}</div></div>""")


def stepper(active: int) -> None:
    names = ["Input", "Results", "Details"]
    parts = []
    for i, n in enumerate(names, start=1):
        cls = "active" if i == active else "done" if i < active else ""
        parts.append(f'<div class="bw-step {cls}"><div class="c">{i}</div>{n}</div>')
    md(f'<div class="bw-stepper">{"".join(parts)}</div>')


def _layout(fig: go.Figure, height: int = 300) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color="#33415c", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
    )
    fig.update_xaxes(gridcolor="#eef2f8", zeroline=False)
    fig.update_yaxes(gridcolor="#eef2f8", zeroline=False)
    return fig


def trend_chart(r: HealthReport) -> go.Figure:
    """Degradation trend: history (measured or reference path), now-marker, projection band, 80% line."""
    fig = go.Figure()
    if r.input_level == 3:
        x, s = np.array(r.trend["x_cycle"]), np.array(r.trend["soh"]) * 100
        fig.add_scatter(
            x=x,
            y=s,
            mode="markers",
            name="Measured (integrated)"
            if r.data_provenance and "measured" in next(iter(r.data_provenance.values()))
            else "Synthetic data",
            marker=dict(color=BLUE, size=5),
        )
        fig.add_scatter(
            x=r.trend["fit_x"],
            y=np.array(r.trend["fit_soh"]) * 100,
            mode="lines",
            name="Fitted trend",
            line=dict(color=BLUE_L, width=2, dash="dot"),
        )
        fig.update_xaxes(title="Cycle")
        xmax = max(r.trend["fit_x"])
    else:
        v, u = r.vehicle, r.usage
        km_yr = r.metrics["km_per_year"]
        past_km = np.linspace(0, v.mileage_km, 25)
        ages = past_km / max(km_yr, 1)
        ref = [
            expected_soh(a, k, u.climate, u.fast_charge_share).expected
            for a, k in zip(ages, past_km, strict=True)
        ]
        fig.add_scatter(
            x=past_km,
            y=ref,
            mode="lines",
            name="Typical path (reference)",
            line=dict(color=GREY, width=2, dash="dot"),
        )
        if r.trend.get("x_km"):
            fig.add_scatter(
                x=r.trend["x_km"],
                y=np.array(r.trend["soh"]) * 100,
                mode="markers",
                name="Your readings",
                marker=dict(color=BLUE, size=8),
            )
        base = r.scenarios[0]
        fx = v.mileage_km + np.array(base.t_years) * km_yr
        keep = np.array(base.t_years) <= max(base.years_to_80.high * 1.15, 3)
        fig.add_scatter(
            x=fx[keep],
            y=np.array(base.soh_high)[keep] * 100,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
        fig.add_scatter(
            x=fx[keep],
            y=np.array(base.soh_low)[keep] * 100,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(37,99,235,.13)",
            name="Projection range (P10–P90)",
        )
        fig.add_scatter(
            x=fx[keep],
            y=np.array(base.soh_central)[keep] * 100,
            mode="lines",
            name="Projection (median)",
            line=dict(color=BLUE, width=2.5),
        )
        fig.add_scatter(
            x=[v.mileage_km],
            y=[r.soh.central * 100],
            mode="markers+text",
            name="Now",
            marker=dict(color=BLUE, size=11, line=dict(color="white", width=2)),
            text=[f"{r.soh.central:.0%} now"],
            textposition="top center",
        )
        fig.update_xaxes(title="Mileage (km)", tickformat="~s")
        xmax = float(fx[keep][-1])
    fig.add_shape(
        type="line", x0=0, x1=xmax, y0=80, y1=80, line=dict(color="#64748b", dash="dash", width=1.4)
    )
    fig.add_annotation(
        x=xmax,
        y=80,
        text="80% threshold",
        showarrow=False,
        yshift=10,
        xanchor="right",
        font=dict(size=11, color="#64748b"),
    )
    fig.update_yaxes(title="SoH (%)", range=[60, 102])
    return _layout(fig, 320)


def mini_bars(s: ScenarioResult, color: str) -> go.Figure:
    """Small bar chart of SoH every ~2 years for a scenario card."""
    t, soh = np.array(s.t_years), np.array(s.soh_central) * 100
    pts = [float(np.interp(y, t, soh)) for y in range(0, 13, 2)]
    fig = go.Figure(
        go.Bar(
            x=[f"{y}y" for y in range(0, 13, 2)],
            y=[p - 60 for p in pts],
            base=60,
            marker_color=color,
            hovertemplate="%{x}: %{y:.0f}%<extra></extra>",
        )
    )
    fig.update_yaxes(range=[60, 100], showticklabels=False)
    fig.update_xaxes(showticklabels=True, tickfont=dict(size=9))
    return _layout(fig, 110).update_layout(margin=dict(l=0, r=0, t=0, b=0), bargap=0.35)


def scenario_fan(scns: list[ScenarioResult], max_years: float = 16) -> go.Figure:
    palette = [BLUE, GREEN, "#a855f7", "#f59e0b", "#ef4444", "#14b8a6", "#64748b"]
    fig = go.Figure()
    for k, s in enumerate(scns):
        c = palette[k % len(palette)]
        t = np.array(s.t_years)
        m = t <= max_years
        rgb = tuple(int(c[i : i + 2], 16) for i in (1, 3, 5))
        fig.add_scatter(
            x=t[m], y=np.array(s.soh_high)[m] * 100, line=dict(width=0), showlegend=False, hoverinfo="skip"
        )
        fig.add_scatter(
            x=t[m],
            y=np.array(s.soh_low)[m] * 100,
            line=dict(width=0),
            fill="tonexty",
            fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},.10)",
            showlegend=False,
            hoverinfo="skip",
        )
        fig.add_scatter(
            x=t[m], y=np.array(s.soh_central)[m] * 100, name=s.name, line=dict(color=c, width=2.4)
        )
    fig.add_hline(y=80, line_dash="dash", line_color="#64748b")
    fig.update_xaxes(title="Years from now")
    fig.update_yaxes(title="SoH (%)", range=[55, 101])
    return _layout(fig, 380)
