"""Printable/exportable reports, rendered from the same HealthReport the UI shows."""

from __future__ import annotations

import html

from batterysim.models import HealthReport


def _life_text(r: HealthReport) -> str:
    lr = r.remaining_life_range
    if lr.unit == "cycles":
        return f"{lr.low:.0f} - {lr.high:.0f} cycles (median {lr.central:.0f})"
    hi = f"{lr.high:.1f}" if lr.high < 24.9 else "25+"
    return f"{lr.low:.1f} - {hi} years (median {lr.central:.1f})"


def to_markdown(r: HealthReport) -> str:
    lines = [
        "# Battery Health Report",
        "",
        f"**{r.headline}**  ",
        r.meaning,
        "",
        f"- State of Health: **{r.soh.central:.0%}** (range {r.soh.low:.0%} - {r.soh.high:.0%})",
        f"- Estimated time until 80% SoH: **{_life_text(r)}**",
        f"- Confidence: **{r.confidence}** (input level {r.input_level})",
    ]
    if r.remaining_km_range:
        k = r.remaining_km_range
        lines.append(f"- Approx. distance until 80%: {k.low:,.0f} - {k.high:,.0f} km")
    if r.buyer_verdict:
        bv = r.buyer_verdict
        lines += [
            "",
            "## Buyer verdict",
            f"**{str(bv['verdict']).capitalize()}** (verdict confidence: {bv['confidence']})",
            *[f"- {x}" for x in bv["reasons"]],
        ]  # type: ignore[union-attr]
    lines += ["", "## Findings", *[f"- [{f.provenance}] {f.text}" for f in r.findings]]
    if r.habit_ranking:
        lines += [
            "",
            "## Habits ranked by estimated effect",
            *[f"{i + 1}. **{h['habit']}** - {h['text']}" for i, h in enumerate(r.habit_ranking)],
        ]
    if r.recommendations:
        lines += ["", "## Recommendations", *[f"- {x}" for x in r.recommendations]]
    if r.scenarios:
        lines += [
            "",
            "## Scenarios (years until 80%: P10 / P50 / P90)",
            "",
            "| Scenario | P10 | P50 | P90 |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {s.name} | {s.years_to_80.low:.1f} | {s.years_to_80.central:.1f} | {s.years_to_80.high:.1f} |"
            for s in r.scenarios
        ]
    lines += ["", "## How this was calculated"]
    for m in r.methods:
        lines += [f"### {m.title}", f"- Method: {m.method}", f"- Formula: `{m.formula}`", f"- {m.detail}"]
        if m.error:
            lines.append(f"- Accuracy: {m.error}")
        lines.append(f"- Data type: {m.provenance}")
    lines += [
        "",
        "## Assumptions",
        *[f"- {a}" for a in r.assumptions],
        "",
        "## Data provenance",
        *[f"- {k}: {v}" for k, v in r.data_provenance.items()],
        "",
        "## What would improve confidence",
        *[f"- {x}" for x in r.improve_confidence],
        "",
        "_All lifetime figures are estimates with uncertainty ranges, not guarantees._",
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
        "body{font-family:Segoe UI,Arial,sans-serif;max-width:820px;margin:32px auto;color:#14213d;line-height:1.5}"
        "h1{color:#1d4ed8}h2{border-bottom:1px solid #dbe4f3;padding-bottom:4px;margin-top:28px}"
        "table{border-collapse:collapse}td{border:1px solid #dbe4f3;padding:4px 10px}"
        "code{background:#f1f5fb;padding:1px 4px;border-radius:4px}"
    )
    head = f"<meta charset='utf-8'><title>Battery Health Report</title><style>{css}</style>"
    return f"<!DOCTYPE html><html><head>{head}</head><body>{out}</body></html>"


def _inline(s: str) -> str:
    import re

    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
    return re.sub(r"_(.+?)_$", r"<i>\1</i>", s)
