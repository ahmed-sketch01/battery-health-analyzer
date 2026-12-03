"""Reusable presentation helpers (thin: they only format values from HealthReport). French UI."""

from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from batterysim.data.reference import expected_soh
from batterysim.models import HealthReport, ScenarioResult

BLUE, BLUE_L, GREEN, GREEN_L, GREY, INK = "#2563eb", "#93c5fd", "#16a34a", "#86efac", "#94a3b8", "#0f172a"

GLOSSARY = {
    "SoH": "État de santé : la quantité d'énergie que la batterie peut stocker aujourd'hui par rapport à neuve. "
    "100 % = comme neuve.",
    "SoC": "État de charge : le niveau de remplissage actuel de la batterie (comme une jauge), de 0 % à 100 %.",
    "cycle": "Un cycle complet de charge puis décharge. Deux demi-charges (50 % chacune) comptent pour un cycle.",
    "résistance interne": "La résistance de la batterie au passage du courant. Elle augmente avec l'âge et réduit "
    "surtout la puissance maximale et la vitesse de recharge rapide.",
    "confiance": "Le degré de fiabilité du résultat. Il dépend des données fournies : valeurs typiques "
    "(Indicative), rapport de diagnostic (Bonne) ou mesures brutes (Élevée).",
    "fourchette": "Nous montrons toujours une fourchette, car personne ne peut prédire exactement une batterie. "
    "La vraie valeur a environ 80 % de chances d'être dedans.",
    "recharge rapide": "Les bornes rapides (DC, sur autoroute) chargent vite mais chauffent la batterie et l'usent "
    "un peu plus que la recharge à domicile (AC).",
}

CONF_FR = {"Indicative": "Indicative", "Good": "Bonne", "High": "Élevée"}
PROV_LABEL = {
    "measured": ("Mesuré", "green"),
    "model": ("Estimation du modèle", "blue"),
    "synthetic": ("Démo / synthétique", "amber"),
    "reference": ("Donnée de référence", "violet"),
}
STATUS_FR = {
    "converged": "convergé",
    "max_iter": "itérations max atteintes",
    "invalid_bracket": "pas de changement de signe",
    "zero_derivative": "dérivée nulle",
    "diverged": "divergence",
    "non_finite": "valeur non finie",
    "projected": "projeté",
    "reached_in_data": "atteint dans les données",
    "not_reached": "non atteint",
    "already_below": "déjà sous le seuil",
}


def _icon(path: str, size: int = 22, color: str = BLUE, width: float = 1.8) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" '
        f'stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round">{path}</svg>'
    )


ICONS = {
    "battery": _icon('<rect x="2" y="7" width="17" height="10" rx="2"/><path d="M22 11v2"/>', 18),
    "trend": _icon('<path d="m3 17 6-6 4 4 8-8"/><path d="M14 7h7v7"/>', 18),
    "calendar": _icon('<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M16 3v4M8 3v4M3 10h18"/>', 18),
    "road": _icon('<path d="M4 21 9 3M20 21 15 3M12 6v2M12 11v2M12 16v2"/>', 18),
    "cycle": _icon('<path d="M21 12a9 9 0 1 1-3-6.7L21 8"/><path d="M21 3v5h-5"/>', 18),
    "chart": _icon('<path d="M3 3v18h18"/><path d="M7 15l4-4 3 3 5-6"/>', 18),
    "clock": _icon('<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>', 40, BLUE, 1.6),
    "car": _icon(
        '<path d="M3 13l2-5a2 2 0 0 1 2-1.3h10A2 2 0 0 1 19 8l2 5v4h-2a2 2 0 0 1-4 0H9a2 2 0 0 1-4 0H3z"/>'
        '<path d="M5 13h14"/>',
        24,
    ),
    "cart": _icon(
        '<circle cx="9" cy="20" r="1.4"/><circle cx="18" cy="20" r="1.4"/>'
        '<path d="M2 3h3l2.6 12.4a2 2 0 0 0 2 1.6h8.2a2 2 0 0 0 2-1.5L21.5 8H6"/>',
        24,
    ),
    "info": _icon('<circle cx="12" cy="12" r="9"/><path d="M12 16v-4M12 8h.01"/>', 15, "#94a3b8"),
}

HERO_BATTERY = """
<svg class="battery" width="230" height="150" viewBox="0 0 230 150" fill="none" aria-hidden="true">
  <rect x="6" y="20" width="196" height="110" rx="26" fill="#fff" stroke="#bfdbfe" stroke-width="4"/>
  <rect x="206" y="58" width="16" height="34" rx="6" fill="#bfdbfe"/>
  <rect x="22" y="36" width="44" height="78" rx="12" fill="#2563eb"/>
  <rect x="74" y="36" width="44" height="78" rx="12" fill="#3b82f6"/>
  <rect x="126" y="36" width="44" height="78" rx="12" fill="#93c5fd" opacity=".7"/>
  <path d="M103 52 88 80h12l-4 20 18-30h-12l4-18Z" fill="#fff"/>
</svg>"""


def md(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def fmt_num(x: float, d: int = 1) -> str:
    """French number format: 1 234,5."""
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def fmt_df(rows: object) -> pd.DataFrame:
    """DataFrame with tiny/huge floats in scientific notation and French status labels."""
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)

    def sci(v: object) -> bool:
        return isinstance(v, (float, np.floating)) and v != 0 and np.isfinite(v) and (abs(v) < 1e-3 or abs(v) >= 1e6)

    out = df.copy()
    for col in out.columns:
        s = out[col]
        if any(sci(v) for v in s):  # whole column as text, so Arrow never sees mixed types
            out[col] = [f"{v:.3e}" if isinstance(v, (float, np.floating)) else ("" if v is None else str(v)) for v in s]
        elif any(isinstance(v, (float, np.floating)) for v in s):
            out[col] = [round(float(v), 6) if isinstance(v, (int, float, np.number)) else v for v in s]
        else:
            out[col] = [STATUS_FR.get(v, v) if isinstance(v, str) else v for v in s]
    return out


def chip(text: str, color: str = "green", dot: bool = True) -> str:
    d = '<span class="dot"></span>' if dot else ""
    return f'<span class="chip {color}">{d}{html.escape(text)}</span>'


def confidence_chip(conf: str) -> str:
    color = {"Indicative": "amber", "Good": "blue", "High": "green"}.get(conf, "blue")
    return chip(f"Confiance {CONF_FR.get(conf, conf).lower()}", color)


def condition_color(soh: float) -> str:
    return "green" if soh >= 0.88 else "amber" if soh >= 0.8 else "red"


def prov_chip(p: str) -> str:
    label, color = PROV_LABEL.get(p, (p, "grey"))
    return chip(label, color, dot=False)


def soh_ring(soh: float, low: float, high: float, size: int = 170) -> str:
    """SVG donut showing SoH, with the uncertainty arc as a lighter band."""
    r, c = 70, 2 * np.pi * 70
    tone = condition_color(soh)
    col = {"green": GREEN, "amber": "#f59e0b", "red": "#ef4444"}[tone]
    light = {"green": "#bbf7d0", "amber": "#fde68a", "red": "#fecaca"}[tone]
    return f"""
<svg width="{size}" height="{size}" viewBox="0 0 180 180" role="img" aria-label="État de santé {soh * 100:.0f} %">
  <circle cx="90" cy="90" r="{r}" stroke="#f1f5f9" stroke-width="13" fill="none"/>
  <circle cx="90" cy="90" r="{r}" stroke="{light}" stroke-width="13" fill="none"
     stroke-dasharray="{c * high:.1f} {c:.1f}" transform="rotate(-90 90 90)" stroke-linecap="round"/>
  <circle cx="90" cy="90" r="{r}" stroke="{col}" stroke-width="13" fill="none"
     stroke-dasharray="{c * low:.1f} {c:.1f}" transform="rotate(-90 90 90)" stroke-linecap="round"/>
  <text x="90" y="92" text-anchor="middle" font-size="38" font-weight="800" fill="{INK}"
     font-family="Inter,Segoe UI,sans-serif">{soh * 100:.0f}%</text>
  <text x="90" y="116" text-anchor="middle" font-size="12" fill="#64748b"
     font-family="Inter,Segoe UI,sans-serif">entre {low * 100:.0f} et {high * 100:.0f} %</text>
</svg>"""


def kpi(icon: str, label: str, value: str, sub: str = "", tip: str = "", prov: str = "") -> None:
    tip_html = (
        f'<span title="{html.escape(tip)}" style="cursor:help;display:flex">{ICONS["info"]}</span>' if tip else ""
    )
    md(
        f'<div class="card"><div class="kpi-label">{ICONS.get(icon, "")}{html.escape(label)}{tip_html}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div>'
        f'<div style="margin-top:.5rem">{prov_chip(prov) if prov else ""}</div></div>'
    )


def stepper(active: int) -> None:
    names = ["Vos données", "Résultats", "Détails"]
    parts = []
    for i, n in enumerate(names, start=1):
        cls = "on" if i == active else "done" if i < active else ""
        mark = "✓" if i < active else str(i)
        parts.append(f'<div class="s {cls}"><div class="c">{mark}</div>{n}</div>')
    md('<div class="stepper">' + '<div class="bar"></div>'.join(parts) + "</div>")


def _layout(fig: go.Figure, height: int = 300) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=8, b=8),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color="#475569", size=12, family="Inter, Segoe UI, sans-serif"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=11)),
        separators=", ",
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    fig.update_xaxes(gridcolor="#f1f5f9", zeroline=False, linecolor="#e2e8f0")
    fig.update_yaxes(gridcolor="#f1f5f9", zeroline=False, linecolor="#e2e8f0")
    return fig


def trend_chart(r: HealthReport) -> go.Figure:
    """Degradation trend: history (measured or reference path), now-marker, projection band, 80% line."""
    fig = go.Figure()
    if r.input_level == 3:
        x, s = np.array(r.trend["x_cycle"]), np.array(r.trend["soh"]) * 100
        name = "Données synthétiques" if r.metrics.get("provenance") == "synthetic" else "Mesuré (intégré)"
        fig.add_scatter(x=x, y=s, mode="markers", name=name, marker=dict(color=BLUE, size=5))
        fig.add_scatter(
            x=r.trend["fit_x"],
            y=np.array(r.trend["fit_soh"]) * 100,
            mode="lines",
            name="Tendance ajustée",
            line=dict(color=BLUE_L, width=2, dash="dot"),
        )
        fig.update_xaxes(title="Cycle")
        xmax = max(r.trend["fit_x"])
    else:
        v, u = r.vehicle, r.usage
        km_yr = max(float(r.metrics["km_per_year"]), 1.0)
        past_km = np.linspace(0, v.mileage_km, 25)
        ref = [expected_soh(k / km_yr, k, u.climate, u.fast_charge_share).expected for k in past_km]
        fig.add_scatter(
            x=past_km,
            y=ref,
            mode="lines",
            name="Parcours typique (référence)",
            line=dict(color=GREY, width=2, dash="dot"),
        )
        if r.trend.get("x_km"):
            fig.add_scatter(
                x=r.trend["x_km"],
                y=np.array(r.trend["soh"]) * 100,
                mode="markers",
                name="Vos relevés",
                marker=dict(color=BLUE, size=8),
            )
        base = r.scenarios[0]
        t = np.array(base.t_years)
        fx = v.mileage_km + t * km_yr
        horizon = max(base.years_to_80.high * 1.15, 3.0) if base.years_to_80.high > 0 else 6.0
        keep = t <= horizon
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
            fillcolor="rgba(37,99,235,.12)",
            name="Fourchette (P10–P90)",
        )
        fig.add_scatter(
            x=fx[keep],
            y=np.array(base.soh_central)[keep] * 100,
            mode="lines",
            name="Projection (médiane)",
            line=dict(color=BLUE, width=2.6),
        )
        fig.add_scatter(
            x=[v.mileage_km],
            y=[r.soh.central * 100],
            mode="markers+text",
            name="Aujourd'hui",
            marker=dict(color=BLUE, size=12, line=dict(color="white", width=3)),
            text=[f"{r.soh.central * 100:.0f} % aujourd'hui"],
            textposition="top center",
        )
        fig.update_xaxes(title="Kilométrage (km)", tickformat="~s")
        xmax = float(fx[keep][-1])
    fig.add_shape(type="line", x0=0, x1=xmax, y0=80, y1=80, line=dict(color="#94a3b8", dash="dash", width=1.4))
    fig.add_annotation(
        x=xmax,
        y=80,
        text="seuil 80 %",
        showarrow=False,
        yshift=10,
        xanchor="right",
        font=dict(size=11, color="#64748b"),
    )
    lo = min(60.0, float(np.nanmin(fig.data[0].y)) - 3) if fig.data else 60.0
    fig.update_yaxes(title="SoH (%)", range=[max(lo, 30), 102])
    return _layout(fig, 330)


def mini_bars(s: ScenarioResult, color: str) -> go.Figure:
    """Small bar chart of SoH every 2 years for a scenario card."""
    t, soh = np.array(s.t_years), np.array(s.soh_central) * 100
    years = list(range(0, 13, 2))
    pts = [float(np.interp(y, t, soh)) for y in years]
    base = min(60.0, min(pts) - 5)
    fig = go.Figure(
        go.Bar(
            x=[f"{y} a" for y in years],
            y=[p - base for p in pts],
            base=base,
            marker_color=color,
            marker_line_width=0,
            customdata=pts,
            hovertemplate="%{x} : %{customdata:.0f} %<extra></extra>",
        )
    )
    fig.update_yaxes(range=[base, 100], showticklabels=False, showgrid=False)
    fig.update_xaxes(tickfont=dict(size=9), showgrid=False)
    return _layout(fig, 110).update_layout(margin=dict(l=0, r=0, t=0, b=0), bargap=0.35)


def scenario_fan(scns: list[ScenarioResult], max_years: float = 16) -> go.Figure:
    palette = [BLUE, GREEN, "#a855f7", "#f59e0b", "#ef4444", "#14b8a6", "#64748b"]
    fig = go.Figure()
    for k, s in enumerate(scns):
        c = palette[k % len(palette)]
        t = np.array(s.t_years)
        m = t <= max_years
        rgb = tuple(int(c[i : i + 2], 16) for i in (1, 3, 5))
        fig.add_scatter(x=t[m], y=np.array(s.soh_high)[m] * 100, line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(
            x=t[m],
            y=np.array(s.soh_low)[m] * 100,
            line=dict(width=0),
            fill="tonexty",
            fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},.08)",
            showlegend=False,
            hoverinfo="skip",
        )
        fig.add_scatter(x=t[m], y=np.array(s.soh_central)[m] * 100, name=s.name, line=dict(color=c, width=2.4))
    fig.add_hline(y=80, line_dash="dash", line_color="#94a3b8")
    fig.update_xaxes(title="Années à partir d'aujourd'hui")
    fig.update_yaxes(title="SoH (%)", range=[50, 101])
    return _layout(fig, 400)
