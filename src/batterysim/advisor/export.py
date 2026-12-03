"""Printable/exportable reports (French), rendered from the same HealthReport the UI shows."""

from __future__ import annotations

import html
import re

from batterysim.advisor.service import PROV_FR, years_text
from batterysim.models import HealthReport

CONF_FR = {"Indicative": "Indicative", "Good": "Bonne", "High": "Élevée"}


def _pct(x: float) -> str:
    return f"{100 * x:.0f} %"


def _life_text(r: HealthReport) -> str:
    lr = r.remaining_life_range
    txt = years_text(lr)
    if lr.high <= 0:
        return txt
    med = f"{lr.central:.0f}" if lr.unit == "cycles" else f"{lr.central:.1f}".replace(".", ",")
    return f"{txt} (médiane {med})"


def _num(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def to_markdown(r: HealthReport) -> str:
    lines = [
        "# Rapport de santé de la batterie",
        "",
        f"**{r.headline}**  ",
        r.meaning,
        "",
        f"- État de santé (SoH) : **{_pct(r.soh.central)}** (fourchette {_pct(r.soh.low)} - {_pct(r.soh.high)})",
        f"- Temps estimé avant 80 % de SoH : **{_life_text(r)}**",
        f"- Confiance : **{CONF_FR.get(r.confidence, r.confidence)}** (niveau de données {r.input_level})",
    ]
    if r.remaining_km_range:
        k = r.remaining_km_range
        lines.append(f"- Distance approximative avant 80 % : {k.low:,.0f} - {k.high:,.0f} km".replace(",", " "))
    if r.buyer_verdict:
        bv = r.buyer_verdict
        lines += [
            "",
            "## Verdict pour l'acheteur",
            f"**Santé {bv['label']}** (confiance du verdict : {bv['confidence_label']})",
            *[f"- {x}" for x in bv["reasons"]],  # type: ignore[union-attr]
        ]
    lines += ["", "## Constats", *[f"- [{PROV_FR.get(f.provenance, f.provenance)}] {f.text}" for f in r.findings]]
    if r.habit_ranking:
        lines += [
            "",
            "## Habitudes classées par effet estimé",
            *[f"{i + 1}. **{h['habit']}** - {h['text']}" for i, h in enumerate(r.habit_ranking)],
        ]
    if r.recommendations:
        lines += ["", "## Recommandations", *[f"- {x}" for x in r.recommendations]]
    if r.scenarios:
        lines += [
            "",
            "## Scénarios (années avant 80 % : P10 / P50 / P90)",
            "",
            "| Scénario | P10 | P50 | P90 |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {s.name} | {_num(s.years_to_80.low)} | {_num(s.years_to_80.central)} | {_num(s.years_to_80.high)} |"
            for s in r.scenarios
        ]
    lines += ["", "## Comment c'est calculé"]
    for m in r.methods:
        lines += [f"### {m.title}", f"- Méthode : {m.method}", f"- Formule : `{m.formula}`", f"- {m.detail}"]
        if m.error:
            lines.append(f"- Précision : {m.error}")
        lines.append(f"- Type de donnée : {PROV_FR.get(m.provenance, m.provenance)}")
    lines += [
        "",
        "## Hypothèses",
        *[f"- {a}" for a in r.assumptions],
        "",
        "## Origine des données",
        *[f"- {k} : {v}" for k, v in r.data_provenance.items()],
        "",
        "## Pour améliorer la confiance",
        *[f"- {x}" for x in r.improve_confidence],
        "",
        "_Toutes les durées de vie sont des estimations avec une fourchette d'incertitude, jamais des garanties._",
    ]
    return "\n".join(lines)


def to_html(r: HealthReport) -> str:
    """Self-contained printable HTML (use the browser's Print -> Save as PDF)."""
    md = to_markdown(r)
    body: list[str] = []
    block = ""  # "", "ul" or "table"
    for line in md.splitlines():
        esc = html.escape(line)
        kind = "ul" if line.startswith("- ") else "table" if line.startswith("|") else ""
        if kind != block:
            if block:
                body.append(f"</{block}>")
            if kind:
                body.append(f"<{kind}>")
            block = kind
        if kind == "ul":
            body.append(f"<li>{_inline(esc[2:])}</li>")
        elif line.startswith("### "):
            body.append(f"<h3>{esc[4:]}</h3>")
        elif line.startswith("## "):
            body.append(f"<h2>{esc[3:]}</h2>")
        elif line.startswith("# "):
            body.append(f"<h1>{esc[2:]}</h1>")
        elif line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set("".join(cells)) <= set("-"):
                continue
            body.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in cells) + "</tr>")
        elif line.strip():
            body.append(f"<p>{_inline(esc)}</p>")
    if block:
        body.append(f"</{block}>")
    out = "\n".join(body)
    css = (
        "body{font-family:Inter,Segoe UI,Arial,sans-serif;max-width:820px;margin:32px auto;color:#0f172a;"
        "line-height:1.55;padding:0 16px}h1{color:#2563eb}h2{border-bottom:1px solid #e2e8f0;padding-bottom:4px;"
        "margin-top:28px}table{border-collapse:collapse}td{border:1px solid #e2e8f0;padding:4px 10px}"
        "code{background:#f1f5f9;padding:1px 4px;border-radius:4px}"
    )
    head = f"<meta charset='utf-8'><title>Rapport de santé de la batterie</title><style>{css}</style>"
    return f"<!DOCTYPE html><html lang='fr'><head>{head}</head><body>{out}</body></html>"


def _inline(s: str) -> str:
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
    return re.sub(r"^_(.+)_$", r"<i>\1</i>", s)
