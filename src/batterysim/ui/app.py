"""Battery Health Analyzer - Streamlit interface (thin presentation layer over batterysim.advisor).

Run:  streamlit run src/batterysim/ui/app.py
"""

from __future__ import annotations

import datetime as _dt
import logging

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from batterysim.advisor import export, service
from batterysim.advisor.catalog import CHARGE_LIMITS, CHARGING_HABITS, CLIMATES, VEHICLE_CATALOG
from batterysim.analysis.pipeline import RawAnalysis, analyze_battery
from batterysim.data import nasa
from batterysim.data.diagnostic import DIAGNOSTIC_TEMPLATE, parse_diagnostic
from batterysim.data.errors import DataValidationError
from batterysim.data.raw import battery_to_raw_csv, load_raw_csv
from batterysim.data.reference import reference_table
from batterysim.models import HealthReport, UsageProfile, VehicleInfo
from batterysim.simulation.scenarios import run_scenario
from batterysim.simulation.synthetic import generate_synthetic_cell
from batterysim.ui import components as C
from batterysim.ui import tutorial
from batterysim.ui.styles import BOLT_SVG, CSS

log = logging.getLogger("batterysim.ui")
st.set_page_config(page_title="Voltwise · Battery Health Analyzer", page_icon="⚡", layout="wide")
C.md(CSS)

# ----------------------------------------------------------------------------- state
DEFAULTS = {
    "page": "Home",
    "persona": "owner",
    "wizard_step": 1,
    "report": None,
    "raw_analysis": None,
    "level": "Simple",
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
tutorial.init()


def go_to(page: str, **kw: object) -> None:
    st.session_state.page = page
    st.session_state.update(kw)
    st.rerun()


def friendly(fn, *a, **kw):  # noqa: ANN001, ANN202
    """Run a service call; show gentle messages instead of tracebacks."""
    try:
        return fn(*a, **kw)
    except DataValidationError as e:
        st.error(f"**{e.user_message}** {e.hint}")
    except ValueError as e:
        st.error(f"**We couldn't analyse this input.** {e}")
    except Exception:  # pragma: no cover - UI safety net
        log.exception("Unexpected error")
        st.error("Something went wrong while analysing. Please check your inputs and try again.")
    return None


@st.cache_resource(show_spinner=False)
def synthetic_cell(fade: float):
    return generate_synthetic_cell(n_cycles=120, seed=7, fade_rate=fade)


@st.cache_resource(show_spinner=False)
def cached_analysis(key: str, _battery) -> RawAnalysis:  # noqa: ANN001
    return analyze_battery(_battery)


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    C.md(f'<div class="bw-brand">{BOLT_SVG}Voltwise</div>')
    for name, icon in (("Home", "🏠"), ("Analyze", "📊"), ("About", "ⓘ"), ("Help", "?")):
        if st.button(
            f"{icon}  {name}",
            key=f"nav_{name}",
            type="primary" if st.session_state.page == name else "secondary",
        ):
            go_to(name)
    if st.session_state.get("tour_on") and st.session_state.get("tour_paused"):
        st.divider()
        if st.button("▶ Resume tour"):
            st.session_state.tour_paused = False
            go_to(tutorial.STEPS[st.session_state.tour_step][0])
    st.markdown("<br>" * 6, unsafe_allow_html=True)
    C.md('<div class="bw-muted" style="padding-left:.6rem">Smarter insights.<br>Longer journeys.</div>')


# ----------------------------------------------------------------------------- pages
def page_home() -> None:
    tutorial.render_offer()
    tutorial.render("Home")
    C.md("""<div class="bw-hero">
<h1>Understand<br>your EV battery</h1>
<p>Get a clear health diagnosis, a lifetime estimate, and practical advice — in plain language.</p>
<svg class="bw-road" viewBox="0 0 400 200"><path d="M0 200 C120 120 260 110 400 60" stroke="#c7d3e8" stroke-width="40"
 fill="none"/><path d="M0 200 C120 120 260 110 400 60" stroke="#fff" stroke-width="2" stroke-dasharray="14 12" fill="none"/></svg>
</div>""")
    st.write("")
    c1, c2, _ = st.columns([1, 1, 0.6])
    with c1, st.container(border=True):
        C.md(
            f'{C.ICONS["car"]}<h4>I own an EV</h4><div class="bw-muted">Find out how to make your battery last '
            "longer.</div>"
        )
        if st.button("Start owner checkup →", key="home_owner", use_container_width=True):
            go_to("Analyze", persona="owner", wizard_step=1)
    with c2, st.container(border=True):
        C.md(
            f'{C.ICONS["cart"]}<h4>I\'m buying a used EV</h4><div class="bw-muted">Check if the battery is in '
            "fair condition.</div>"
        )
        if st.button("Start buyer check →", key="home_buyer", use_container_width=True):
            go_to("Analyze", persona="buyer", wizard_step=1)
    st.write("")
    cc = st.columns([1, 1.2, 1])
    if cc[1].button("Or try a demo battery", key="home_demo", use_container_width=True):
        st.session_state.report = service.demo_report(st.session_state.persona)
        st.session_state.raw_analysis = None
        go_to("Analyze", wizard_step=2)


def _input_simple() -> tuple[VehicleInfo, UsageProfile] | None:
    c1, c2 = st.columns([1.6, 1])
    models = list(VEHICLE_CATALOG)
    model = c1.selectbox("Model", models, index=0, help="Sets a typical battery size; you can change it.")
    this_year = _dt.date.today().year
    year = c2.selectbox("Year", list(range(this_year, 2010, -1)), index=min(4, this_year - 2011))
    c3, c4 = st.columns([1.6, 1])
    mileage = c3.number_input(
        "Mileage (km)",
        0,
        1_000_000,
        45_000,
        step=1_000,
        help="Odometer reading. Battery wear depends partly on distance driven.",
    )
    kwh = c4.number_input(
        "Battery size (kWh)",
        10.0,
        250.0,
        float(VEHICLE_CATALOG[model]),
        step=1.0,
        help="Usable capacity when new. Pre-filled approximately for the chosen model.",
    )
    c5, c6 = st.columns([1.6, 1])
    habit = c5.selectbox("Charging habits", list(CHARGING_HABITS), index=1, help=C.GLOSSARY["fast charging"])
    climate = c6.selectbox(
        "Climate",
        list(CLIMATES),
        index=1,
        help="Heat speeds up battery aging; cold mostly affects range temporarily.",
    )
    c7, c8 = st.columns([1.6, 1])
    limit = c7.selectbox(
        "Daily charge limit",
        list(CHARGE_LIMITS),
        index=1,
        help="Sitting at a very high charge for long periods ages the battery faster.",
    )
    age = max(0.25, this_year - year + 0.5)
    km_week = c8.number_input(
        "Distance per week (km)",
        0,
        5_000,
        int(round(mileage / age / 52.18)),
        help="Estimated from mileage and age; adjust if your driving changed.",
    )
    v = VehicleInfo(model, int(year), float(age), float(mileage), float(kwh))
    u = UsageProfile(CHARGING_HABITS[habit], CHARGE_LIMITS[limit], CLIMATES[climate], float(km_week))  # type: ignore[arg-type]
    return v, u


def page_analyze() -> None:
    step = st.session_state.wizard_step
    C.stepper(step)
    tutorial.render("Analyze")
    if step == 1:
        step_input()
    elif step == 2:
        step_results()
    else:
        step_details()


def step_input() -> None:
    st.markdown("## Tell us about your vehicle")
    st.caption("We'll use this information to analyse your battery. Every field explains why it matters (ⓘ).")
    persona = st.segmented_control(
        "I am…",
        ["owner", "buyer"],
        default=st.session_state.persona,
        format_func=lambda p: "An EV owner" if p == "owner" else "Buying a used EV",
    )
    st.session_state.persona = persona or "owner"
    level = st.radio(
        "How much data do you have?",
        ["Simple", "Diagnostic file", "Raw data"],
        horizontal=True,
        index=["Simple", "Diagnostic file", "Raw data"].index(st.session_state.level),
        captions=[
            "Age, mileage & habits · Indicative",
            "OBD-app / test report · Good",
            "Voltage-current logs · High",
        ],
    )
    st.session_state.level = level
    vu = _input_simple() if level != "Raw data" else None
    diag_bytes = None
    raw_choice = None
    if level == "Diagnostic file" or level == "Simple":
        with st.container(border=True):
            st.markdown(
                "**Have a diagnostic report?**  \n"
                "<span class='bw-muted'>Upload an OBD or professional report (optional). CSV with a "
                "`soh_percent` value; see Help for the format.</span>",
                unsafe_allow_html=True,
            )
            up = st.file_uploader("Choose file", type=["csv"], label_visibility="collapsed", key="diag_up")
            if up is not None:
                diag_bytes = up.getvalue()
            if level == "Diagnostic file" and up is None:
                st.download_button("Download a template CSV", DIAGNOSTIC_TEMPLATE, "diagnostic_template.csv")
    if level == "Raw data":
        st.info(
            "Raw mode analyses **cell-level** logs (time, voltage, current, temperature per cycle). "
            "Results are reported in cycles; cell results are not scaled to a whole EV pack."
        )
        cells = nasa.list_nasa_batteries()
        options = ["Synthetic demo cell (run to 80%)", "Synthetic demo cell (still above 80%)", "Upload CSV"]
        options = [f"NASA {b}" for b in cells] + options
        raw_choice = st.selectbox("Data source", options)
        if not cells:
            st.caption(
                "NASA dataset (CSV version) not found in `data/nasa/` - see docs/data-sources.md to add it. "
                "Synthetic cells are clearly labelled as such."
            )
        if raw_choice == "Upload CSV":
            up = st.file_uploader("Raw CSV", type=["csv"], key="raw_up")
            st.session_state.raw_bytes = up.getvalue() if up else None
            st.download_button(
                "Download an example raw CSV (synthetic)",
                battery_to_raw_csv(synthetic_cell(1.2e-3))[:400_000],
                "raw_example.csv",
            )

    st.write("")
    b1, _, b3 = st.columns([1, 3, 1.3])
    if b1.button("← Back"):
        go_to("Home")
    if b3.button("Next: View Results →", type="primary", use_container_width=True):
        persona = st.session_state.persona
        report: HealthReport | None = None
        st.session_state.raw_analysis = None
        with st.spinner("Analysing your battery…"):
            if level == "Raw data":
                report = _run_raw(raw_choice or "", persona)
            elif diag_bytes is not None:
                reading = friendly(parse_diagnostic, diag_bytes)
                if reading is not None and vu:
                    report = friendly(service.analyze_diagnostic, reading, vu[0], vu[1], persona)
            elif level == "Diagnostic file":
                st.warning("Please upload a diagnostic CSV, or switch to **Simple**.")
            elif vu:
                report = friendly(service.analyze_simple, vu[0], vu[1], persona)
        if report is not None:
            st.session_state.report = report
            go_to("Analyze", wizard_step=2)


def _run_raw(choice: str, persona: str) -> HealthReport | None:
    if choice.startswith("NASA "):
        battery = friendly(nasa.load_nasa_csv, choice[5:])
        key = f"nasa:{choice[5:]}"
    elif choice.startswith("Synthetic"):
        fade = 1.9e-3 if "run to" in choice else 1.2e-3
        battery, key = synthetic_cell(fade), f"syn:{fade}"
    else:
        data = st.session_state.get("raw_bytes")
        if not data:
            st.warning("Please choose a CSV file first.")
            return None
        battery = friendly(load_raw_csv, data)
        key = f"up:{hash(data)}"
    if battery is None:
        return None
    analysis = friendly(cached_analysis, key, battery)
    if analysis is None:
        return None
    st.session_state.raw_analysis = analysis
    return friendly(service.analyze_raw, battery, persona, analysis)


def step_results() -> None:
    r: HealthReport | None = st.session_state.report
    if r is None:
        st.info("No analysis yet.")
        if st.button("Go to input"):
            go_to("Analyze", wizard_step=1)
        return
    tabs = st.tabs(["Battery overview", "Lifetime and scenarios", "Compare scenarios"])
    with tabs[0]:
        overview(r)
    with tabs[1]:
        lifetime(r)
    with tabs[2]:
        compare(r)
    st.write("")
    b1, _, b3 = st.columns([1, 3, 1.3])
    if b1.button("← Edit inputs"):
        go_to("Analyze", wizard_step=1)
    if b3.button("Details & report →", type="primary", use_container_width=True):
        go_to("Analyze", wizard_step=3)


def overview(r: HealthReport) -> None:
    h1, h2 = st.columns([3, 1.3])
    h1.markdown("## Battery overview")
    h2.markdown(
        f"<div style='text-align:right;margin-top:1.2rem'>{C.confidence_badge(r.confidence)}</div>",
        unsafe_allow_html=True,
    )
    if r.buyer_verdict:
        bv = r.buyer_verdict
        col = {"better than typical": "green", "typical": "blue", "below typical": "red"}[str(bv["verdict"])]
        reasons = "".join(f"<li>{x}</li>" for x in bv["reasons"])  # type: ignore[union-attr]
        C.md(f"""<div class="bw-card" style="margin-bottom:1rem"><div style="display:flex;gap:.8rem;align-items:center">
<h3 style="margin:0">Verdict: {str(bv["verdict"]).capitalize()}</h3>{C.badge(str(bv["verdict"]), col)}
{C.badge("verdict confidence: " + str(bv["confidence"]), "blue", False)}</div><ul class="bw-muted">{reasons}</ul></div>""")
    left, right = st.columns([1, 2])
    with left, st.container(border=True):
        C.md(C.soh_ring(r.soh.central, r.soh.low, r.soh.high))
        C.md(
            f"<div style='text-align:center'>{C.badge(str(r.metrics['condition']), C.condition_color(r.soh.central))}"
            f"</div>"
        )
        st.caption(C.GLOSSARY["SoH"])
    with right:
        m = r.metrics
        a, b = st.columns(2)
        lo, mid, hi = m["capacity_retained_pct"]  # type: ignore[misc]
        with a:
            sub = (
                f"≈ {m['usable_kwh_estimate']:.0f} kWh · range {lo:.0f}–{hi:.0f}%"
                if "usable_kwh_estimate" in m
                else f"{m['capacity_ah']:.3f} Ah of {m['initial_capacity_ah']:.3f} Ah"
            )
            C.metric_card(
                "battery",
                "Capacity retained",
                f"≈ {mid:.0f}%",
                sub,
                C.GLOSSARY["SoH"],
                _prov(r, "Current health", "Capacity & SoH"),
            )
        with b:
            ri = m.get("resistance_increase_pct")
            C.metric_card(
                "trend",
                "Internal resistance",
                "n/a" if ri is None else f"↑ {ri:.0f}% vs new",
                "estimated from aging model" if r.input_level < 3 else "from voltage step at load",
                C.GLOSSARY["internal resistance"],
                "model" if r.input_level < 3 else _prov(r, "", "Capacity & SoH"),
            )
        st.write("")
        c, d = st.columns(2)
        if r.input_level < 3:
            with c:
                C.metric_card("calendar", "Age", f"{m['age_years']:.1f} years", "")
            with d:
                C.metric_card(
                    "road", "Mileage", f"{m['mileage_km']:,.0f} km", f"≈ {m['km_per_year']:,.0f} km/year"
                )
        else:
            with c:
                C.metric_card(
                    "calendar", "Cycles observed", f"{m['cycles_observed']}", "", C.GLOSSARY["cycle"]
                )
            with d:
                C.metric_card("road", "Trend model", str(m["best_model"]), "chosen by back-test error")
    st.write("")
    g, w = st.columns([2, 1])
    with g, st.container(border=True):
        st.markdown("**Degradation trend**")
        st.plotly_chart(C.trend_chart(r), use_container_width=True, config={"displayModeBar": False})
    with w, st.container(border=True):
        st.markdown("**What this means**")
        st.markdown(f"**{r.headline}**")
        st.write(r.meaning)
        for f in r.findings[:4]:
            C.md(f"<div class='bw-muted' style='margin:.3rem 0'>{C.prov_tag(f.provenance)}{f.text}</div>")
        if st.button("See detailed report ↓", key="ov_details"):
            go_to("Analyze", wizard_step=3)


def _prov(r: HealthReport, key1: str, key2: str) -> str:
    v = r.data_provenance.get(key1) or r.data_provenance.get(key2) or ""
    for p in ("measured", "synthetic", "reference", "model"):
        if p in v:
            return p
    return "model"


def _years_txt(lr) -> str:  # noqa: ANN001
    if lr.unit == "cycles":
        return f"{lr.low:.0f} – {lr.high:.0f} cycles"
    hi = f"{lr.high:.1f}" if lr.high < 24.9 else "25+"
    return f"{lr.low:.1f} – {hi} years"


def lifetime(r: HealthReport) -> None:
    st.markdown("## Lifetime and scenarios")
    lr, km = r.remaining_life_range, r.remaining_km_range
    km_txt = (
        f"(≈ {km.low / 1000:.0f}k – {km.high / 1000:.0f}k km)"
        if km
        else ("(cycles of the tested cell, not pack years)" if lr.unit == "cycles" else "")
    )
    if lr.unit == "cycles" and lr.high == 0:
        big, km_txt = "Already below 80%", ""
    else:
        big = _years_txt(lr)
    C.md(f"""<div class="bw-life">{C.ICONS["clock"]}<div style="flex:1">
<div style="font-weight:600">Estimated time until 80% SoH</div><div class="big">{big}</div>
<div class="bw-muted">{km_txt} · median {lr.central:.1f} {lr.unit}</div></div>
<div class="bw-muted" title="{C.GLOSSARY["confidence"]}">ⓘ Confidence: <b>{r.confidence}</b></div></div>""")
    st.caption(C.GLOSSARY["range"])
    if r.scenarios:
        base = r.scenarios[0]
        gentle = next((s for s in r.scenarios if s.name == "Gentler charging"), None)
        cols = st.columns(2)
        for col, s, color, title in (
            (cols[0], base, C.BLUE_L, "Current habits"),
            (cols[1], gentle, C.GREEN_L, "Gentler charging"),
        ):
            with col, st.container(border=True):
                if s is None:
                    st.markdown(f"**{title}**")
                    st.write("You already charge gently - nothing to improve here. 👍")
                    continue
                a, b = st.columns([1.1, 1])
                a.markdown(f"**{title}**")
                a.markdown(
                    f"<div class='bw-metric-value' style='font-size:1.5rem'>{_years_txt(s.years_to_80)}</div>"
                    f"<div class='bw-muted'>(≈ {s.km_to_80.low / 1000:.0f}k – {s.km_to_80.high / 1000:.0f}k km)"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                b.plotly_chart(
                    C.mini_bars(s, color),
                    use_container_width=True,
                    config={"displayModeBar": False},
                    key=f"mini_{title}",
                )
    if r.habit_ranking:
        with st.container(border=True):
            st.markdown("**Habits ranked by estimated effect on lifetime**")
            for i, h in enumerate(r.habit_ranking, 1):
                st.markdown(f"{i}. **{h['habit']}** — {h['text']}")
    if r.recommendations:
        with st.container(border=True):
            st.markdown("**Recommendations**")
            for x in r.recommendations:
                st.markdown(f"- {x}")
    with st.expander("How was this calculated?"):
        st.write(
            "We use numerical methods (integration, interpolation, root-finding, RK4 time stepping) on "
            "validated models. " + " ".join(f"**{m.title}:** {m.method}." for m in r.methods[:4])
        )
        st.caption("Assumptions: " + " ".join(r.assumptions[:3]))
        for x in r.improve_confidence:
            st.markdown(f"- 💡 {x}")


def compare(r: HealthReport) -> None:
    st.markdown("## Compare scenarios")
    if not r.scenarios:
        st.info(
            "Scenario comparison uses the pack aging model and needs vehicle information "
            "(Simple or Diagnostic input). Raw cell data are reported in cycles only."
        )
        return
    st.caption("Median projection with shaded P10–P90 ranges. Model-based estimates, not guarantees.")
    custom = []
    with st.expander("➕ Build your own scenario"):
        u0 = r.usage
        c1, c2, c3 = st.columns(3)
        fs = c1.slider("Fast-charging share", 0, 100, int(u0.fast_charge_share * 100), 5) / 100
        lim = c2.slider("Charge limit (%)", 50, 100, int(u0.soc_window[1] * 100), 5) / 100
        cl = c3.selectbox(
            "Climate", ["cold", "temperate", "hot"], index=["cold", "temperate", "hot"].index(u0.climate)
        )
        kmw = st.slider("Distance per week (km)", 0, 1500, int(u0.km_per_week), 10)
        if st.checkbox("Show my scenario", value=False):
            u = UsageProfile(fs, (min(u0.soc_window[0], lim - 0.05), lim), cl, float(kmw))  # type: ignore[arg-type]
            custom.append(
                run_scenario(
                    "My scenario", "Custom", u, r.vehicle.battery_kwh, (r.soh.low, r.soh.central, r.soh.high)
                )
            )
    scns = r.scenarios + custom
    st.plotly_chart(C.scenario_fan(scns), use_container_width=True, config={"displayModeBar": False})
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Scenario": s.name,
                    "What changes": s.description,
                    "Years to 80% (P10)": round(s.years_to_80.low, 1),
                    "Median": round(s.years_to_80.central, 1),
                    "P90": round(s.years_to_80.high, 1),
                }
                for s in scns
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )


def step_details() -> None:
    r: HealthReport | None = st.session_state.report
    if r is None:
        go_to("Analyze", wizard_step=1)
        return
    st.markdown("## How it was calculated")
    st.caption(
        "Formulas, numerical methods, error metrics and assumptions behind your result. Tags show "
        "whether a number is measured, reference data, a model estimate or synthetic demo data."
    )
    tabs = st.tabs(["Method details", "Raw-data charts", "Numerical methods lab", "Export report"])
    with tabs[0]:
        for m in r.methods:
            with st.expander(f"{m.title} — {m.method}", expanded=False):
                C.md(C.prov_tag(m.provenance))
                st.code(m.formula, language=None)
                st.write(m.detail)
                if m.error:
                    st.markdown(f"**Accuracy / error:** {m.error}")
                if m.table:
                    st.dataframe(C.fmt_df(m.table), hide_index=True, use_container_width=True)
        st.markdown("#### Assumptions")
        for a in r.assumptions:
            st.markdown(f"- {a}")
        st.markdown("#### Data provenance")
        for k, v in r.data_provenance.items():
            st.markdown(f"- **{k}:** {v}")
    with tabs[1]:
        raw_charts(st.session_state.raw_analysis)
    with tabs[2]:
        from batterysim.ui.lab import render_lab

        render_lab()
    with tabs[3]:
        st.write("Both downloads are generated from the same result object you see on screen.")
        c1, c2 = st.columns(2)
        c1.download_button(
            "Download report (HTML, printable to PDF)",
            export.to_html(r),
            "battery_report.html",
            "text/html",
            use_container_width=True,
        )
        c2.download_button(
            "Download report (Markdown)", export.to_markdown(r), "battery_report.md", use_container_width=True
        )
        with st.expander("Preview"):
            st.markdown(export.to_markdown(r))
    if st.button("← Back to results"):
        go_to("Analyze", wizard_step=2)


def raw_charts(a: RawAnalysis | None) -> None:
    if a is None:
        st.info(
            "Charts of raw time-series analysis appear here for **Raw data** inputs. Try the synthetic demo "
            "cell under Analyze → Raw data."
        )
        return
    for n in a.notes:
        st.warning(n)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Capacity per cycle (integrated) vs recorded**")
        fig = go.Figure()
        fig.add_scatter(
            x=a.cycles,
            y=[x.capacity for x in a.records],
            mode="markers",
            name="Trapezoid ∫I dt",
            marker=dict(color=C.BLUE, size=5),
        )
        rec = [x.recorded_capacity for x in a.records]
        if any(v is not None for v in rec):
            fig.add_scatter(x=a.cycles, y=rec, mode="lines", name="Dataset-recorded", line=dict(color=C.GREY))
        st.plotly_chart(
            C._layout(fig).update_yaxes(title="Ah").update_xaxes(title="Cycle"), use_container_width=True
        )
    with c2:
        st.markdown("**Aligned discharge curves (PCHIP)**")
        if a.aligned is not None:
            fig = go.Figure()
            n = len(a.aligned.cycle_indices)
            for k, idx in enumerate(a.aligned.cycle_indices):
                shade = int(40 + 180 * k / max(n - 1, 1))
                fig.add_scatter(
                    x=a.aligned.grid,
                    y=a.aligned.voltages[k],
                    mode="lines",
                    line=dict(color=f"rgb({shade // 3},{90 + shade // 3},{255 - shade // 2})"),
                    name=f"cycle {idx + 1}",
                    showlegend=k in (0, n - 1),
                )
            st.plotly_chart(
                C._layout(fig)
                .update_xaxes(title="Depth of discharge (q / Q)")
                .update_yaxes(title="Voltage (V)"),
                use_container_width=True,
            )
    st.markdown("**Root-finding iteration history (80% crossing)**")
    sol = a.crossing.solvers
    if sol:
        fig = go.Figure()
        for name, res in sol.items():
            fig.add_scatter(
                x=[h.k for h in res.history],
                y=[max(abs(h.fx), 1e-16) for h in res.history],
                mode="lines+markers",
                name=f"{name} ({res.status})",
            )
        st.plotly_chart(
            C._layout(fig)
            .update_yaxes(type="log", title="|g(x_k)| residual")
            .update_xaxes(title="iteration k"),
            use_container_width=True,
        )
        pick = st.selectbox("Show iteration table for", list(sol))
        st.dataframe(C.fmt_df(sol[pick].as_rows()), hide_index=True, use_container_width=True)
    else:
        st.write(f"Crossing status: {a.crossing.status}. {a.crossing.message}")
    st.markdown("**Uncertainty ensemble of crossing cycle**")
    finite = a.uncertainty.samples[np.isfinite(a.uncertainty.samples)]
    if finite.size:
        fig = go.Figure(go.Histogram(x=finite, marker_color=C.BLUE_L, nbinsx=30))
        for q, lab in ((a.uncertainty.p10, "P10"), (a.uncertainty.p50, "P50"), (a.uncertainty.p90, "P90")):
            fig.add_vline(x=q, line_dash="dash", annotation_text=lab)
        st.plotly_chart(C._layout(fig, 260).update_xaxes(title="cycle at 80% SoH"), use_container_width=True)


def page_about() -> None:
    st.markdown("## About")
    st.write(
        "**Voltwise — Battery Health Analyzer** is a numerical-analysis application. It estimates an EV "
        "battery's State of Health, projects when it will reach 80%, and compares charging habits, using "
        "numerical integration, interpolation, root-finding and Euler/RK4 time stepping, all implemented "
        "from scratch and validated against analytical solutions."
    )
    st.markdown("""
- **Measured** numbers come from your files (diagnostic report or raw logs).
- **Reference data** are published fleet averages (see Data sources).
- **Model estimates** come from the aging simulator, always shown with ranges.
- **Synthetic** data are generated by the simulator for demos and are always labelled.

Lifetime results are estimates with uncertainty, never guarantees. Laboratory cell results are not
presented as whole-pack behaviour. Out of scope: real-time BMS, safety control, electrochemical PDE models,
price/tariff advice and live OBD streaming.""")
    st.markdown("#### Reference: expected SoH (%) by age and annual mileage (temperate climate)")
    st.dataframe(pd.DataFrame(reference_table()), hide_index=True)
    st.caption("Smooth curve fitted to Geotab fleet studies (2020, 2024) — indicative, not model-specific.")


def page_help() -> None:
    st.markdown("## Help")
    with st.container(border=True):
        st.markdown("**Tutorial**")
        c1, c2 = st.columns(2)
        if c1.button("▶ Start / replay the tour", type="primary"):
            tutorial.start_tour()
            st.rerun()
        if c2.button("Reset 'tutorial seen'"):
            tutorial.save_prefs(tutorial_done=False)
            st.session_state.tour_offer = True
            st.success("The welcome tour will be offered again on the Home page.")
    st.markdown("#### Glossary")
    for k, v in C.GLOSSARY.items():
        st.markdown(f"- **{k}** — {v}")
    st.markdown("#### Where can I find battery data?")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Source": "Basic knowledge (age, km, habits)",
                    "How": "Your logbook / the ad",
                    "Confidence": "Indicative",
                },
                {
                    "Source": "Dashboard / app SoH",
                    "How": "Some cars show battery health in the menu or app",
                    "Confidence": "Good",
                },
                {
                    "Source": "OBD adapter + app",
                    "How": "Bluetooth OBD-II dongle with an EV app; export to CSV",
                    "Confidence": "Good",
                },
                {
                    "Source": "Professional battery test",
                    "How": "Dealer or independent test certificate",
                    "Confidence": "Good",
                },
                {
                    "Source": "Raw voltage/current logs",
                    "How": "Lab or data-logger capacity test",
                    "Confidence": "High",
                },
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.markdown("#### File formats")
    st.markdown(
        "**Diagnostic CSV** — columns `mileage_km, soh_percent` (+ optional `min_cell_voltage`, "
        "`max_cell_voltage`, `avg_temperature_c`, `cycle_count`). One row per reading, or a two-column "
        "`field,value` list."
    )
    st.download_button("Download diagnostic template", DIAGNOSTIC_TEMPLATE, "diagnostic_template.csv")
    st.markdown(
        "**Raw CSV** — columns `cycle, time, voltage, current, temperature` (seconds, V, A with "
        "discharge negative, °C), optional `type`."
    )


PAGES = {"Home": page_home, "Analyze": page_analyze, "About": page_about, "Help": page_help}
PAGES[st.session_state.page]()
