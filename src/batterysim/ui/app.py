"""Voltwise - Analyseur de santé de batterie : interface Streamlit (couche de présentation sur batterysim.advisor).

Lancer :  streamlit run src/batterysim/ui/app.py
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
st.set_page_config(page_title="Voltwise · Santé de batterie", page_icon="⚡", layout="wide")
C.md(CSS)

PLOT_CFG = {"displayModeBar": False}
KM_WEEK_MAX = 10_000
LEVELS = ["Simple", "Fichier de diagnostic", "Données brutes"]
CLIMATE_FR = {"cold": "Froid", "temperate": "Tempéré", "hot": "Chaud"}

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
if st.session_state.level not in LEVELS:  # value from an older (English) session
    st.session_state.level = "Simple"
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
        st.error(f"**Impossible d'analyser ces données.** {e}")
    except Exception:  # pragma: no cover - UI safety net
        log.exception("Unexpected error")
        st.error("Un problème est survenu pendant l'analyse. Vérifiez vos données et réessayez.")
    return None


@st.cache_resource(show_spinner=False)
def synthetic_cell(fade: float):
    return generate_synthetic_cell(n_cycles=120, seed=7, fade_rate=fade)


@st.cache_resource(show_spinner=False)
def cached_analysis(key: str, _battery) -> RawAnalysis:  # noqa: ANN001
    return analyze_battery(_battery)


# ----------------------------------------------------------------------------- sidebar
NAV = (("Home", "🏠", "Accueil"), ("Analyze", "📊", "Analyser"), ("About", "ℹ️", "À propos"), ("Help", "❓", "Aide"))

with st.sidebar:
    C.md(
        f'<div class="brand"><div class="logo">{BOLT_SVG}</div><div><div class="name">Voltwise</div>'
        '<div class="sub">Santé de batterie VE</div></div></div>'
    )
    for key, icon, label in NAV:
        if st.button(
            f"{icon}  {label}",
            key=f"nav_{key}",
            type="primary" if st.session_state.page == key else "secondary",
            width="stretch",
        ):
            go_to(key)
    if st.session_state.get("tour_on") and st.session_state.get("tour_paused"):
        st.divider()
        if st.button("▶ Reprendre la visite", width="stretch"):
            st.session_state.tour_paused = False
            go_to(tutorial.STEPS[st.session_state.tour_step][0])
    C.md(
        '<div class="side-foot">🔒 Tout est calculé sur votre ordinateur. Les durées de vie sont des '
        "estimations, jamais des garanties.</div>"
    )


# ----------------------------------------------------------------------------- pages
def page_home() -> None:
    tutorial.render_offer()
    tutorial.render("Home")
    C.md(f"""<div class="hero">
<div class="eyebrow">Diagnostic de batterie · voiture électrique</div>
<h1>Comprenez la batterie<br>de votre <span>voiture électrique</span></h1>
<p>Un diagnostic de santé clair, une estimation de durée de vie et des conseils concrets, en langage simple.</p>
{C.HERO_BATTERY}
</div>""")
    st.write("")
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        C.md(
            f'<div class="choice"><div class="ic">{C.ICONS["car"]}</div><div><h4>J\'ai une voiture électrique</h4>'
            '<div class="muted">Découvrez l\'état de votre batterie et comment la faire durer plus longtemps.'
            "</div></div></div>"
        )
        st.write("")
        if st.button("Commencer mon bilan →", key="home_owner", type="primary", width="stretch"):
            go_to("Analyze", persona="owner", wizard_step=1)
    with c2, st.container(border=True):
        C.md(
            f'<div class="choice"><div class="ic">{C.ICONS["cart"]}</div><div><h4>J\'achète une occasion</h4>'
            '<div class="muted">Vérifiez si la batterie est en bon état pour son âge et son kilométrage.'
            "</div></div></div>"
        )
        st.write("")
        if st.button("Vérifier une occasion →", key="home_buyer", width="stretch"):
            go_to("Analyze", persona="buyer", wizard_step=1)
    st.write("")
    C.md("""<div class="card"><div class="steps">
<div class="step-mini"><div class="n">1</div><div><b>Décrivez la voiture</b><div class="muted">Modèle, âge,
 kilométrage et habitudes - ou un fichier de diagnostic.</div></div></div>
<div class="step-mini"><div class="n">2</div><div><b>Obtenez le diagnostic</b><div class="muted">Santé actuelle,
 années restantes avant 80 % et niveau de confiance.</div></div></div>
<div class="step-mini"><div class="n">3</div><div><b>Agissez</b><div class="muted">Des conseils classés selon
 leur effet réel sur la durée de vie.</div></div></div>
</div></div>""")
    st.write("")
    cc = st.columns([1, 1.2, 1])
    if cc[1].button("✨ Essayer avec une batterie de démonstration", key="home_demo", width="stretch"):
        st.session_state.report = service.demo_report(st.session_state.persona)
        st.session_state.raw_analysis = None
        go_to("Analyze", wizard_step=2)


def _input_simple() -> tuple[VehicleInfo, UsageProfile]:
    with st.container(border=True):
        st.markdown("**🚗 Le véhicule**")
        c1, c2 = st.columns([1.6, 1])
        models = list(VEHICLE_CATALOG)
        model = c1.selectbox("Modèle", models, index=0, help="Fixe une taille de batterie typique ; modifiable.")
        this_year = _dt.date.today().year
        years = list(range(this_year, 2010, -1))
        year = c2.selectbox("Année", years, index=min(4, len(years) - 1))
        c3, c4 = st.columns([1.6, 1])
        mileage = c3.number_input(
            "Kilométrage (km)",
            0,
            1_000_000,
            45_000,
            step=1_000,
            help="Le compteur kilométrique. L'usure dépend en partie de la distance parcourue.",
        )
        kwh = c4.number_input(
            "Taille de batterie (kWh)",
            10.0,
            250.0,
            float(VEHICLE_CATALOG[model]),
            step=1.0,
            help="Capacité utile à neuf, pré-remplie selon le modèle choisi.",
        )
    with st.container(border=True):
        st.markdown("**🔌 Vos habitudes**")
        c5, c6 = st.columns([1.6, 1])
        habit = c5.selectbox(
            "Habitudes de recharge", list(CHARGING_HABITS), index=1, help=C.GLOSSARY["recharge rapide"]
        )
        climate = c6.selectbox(
            "Climat",
            list(CLIMATES),
            index=1,
            help="La chaleur accélère le vieillissement ; le froid réduit surtout l'autonomie de façon temporaire.",
        )
        c7, c8 = st.columns([1.6, 1])
        limit = c7.selectbox(
            "Limite de charge habituelle",
            list(CHARGE_LIMITS),
            index=1,
            help="Rester longtemps à une charge très élevée fait vieillir la batterie plus vite.",
        )
        age = max(0.25, this_year - year + 0.5)
        # Bug fix: a high mileage on a young car gave a default above the field's maximum -> crash.
        default_week = int(min(KM_WEEK_MAX, round(mileage / age / 52.18)))
        km_week = c8.number_input(
            "Distance par semaine (km)",
            0,
            KM_WEEK_MAX,
            default_week,
            step=10,
            help="Estimée à partir du kilométrage et de l'âge ; ajustez si vos trajets ont changé.",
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


def _sync_choice(widget_key: str, state_key: str) -> None:
    """Copy a segmented control's choice to the app state; clicking the selected option keeps it selected."""
    value = st.session_state[widget_key]
    if value is None:
        st.session_state[widget_key] = st.session_state[state_key]
    else:
        st.session_state[state_key] = value


def step_input() -> None:
    st.markdown("## Parlez-nous de votre voiture")
    st.caption("Ces informations servent à analyser la batterie. Chaque champ explique pourquoi il compte (ⓘ).")
    # Bug fix: these controls used `default=<session value>`. Changing the default on every click made
    # Streamlit treat them as new widgets, so a click was sometimes lost (needed a second click).
    # They are now bound to stable keys, kept in sync with the app state.
    st.session_state.persona_sel = st.session_state.persona
    st.session_state.level_sel = st.session_state.level
    a, b = st.columns([1, 1.6])
    with a:
        st.segmented_control(
            "Je suis…",
            ["owner", "buyer"],
            key="persona_sel",
            on_change=_sync_choice,
            args=("persona_sel", "persona"),
            format_func=lambda p: "Propriétaire" if p == "owner" else "Acheteur d'occasion",
        )
    with b:
        st.segmented_control(
            "Quelles données avez-vous ?",
            LEVELS,
            key="level_sel",
            on_change=_sync_choice,
            args=("level_sel", "level"),
        )
    level = st.session_state.level
    st.caption(
        {
            "Simple": "Âge, kilométrage et habitudes · confiance **indicative**",
            "Fichier de diagnostic": "Rapport d'application OBD ou de test · confiance **bonne**",
            "Données brutes": "Mesures tension / courant d'une cellule · confiance **élevée**",
        }[level]
    )
    vu = _input_simple() if level != "Données brutes" else None
    diag_bytes = None
    raw_choice = None
    if level in ("Simple", "Fichier de diagnostic"):
        with st.container(border=True):
            st.markdown(
                "**📄 Un rapport de diagnostic ?**" + (" (facultatif)" if level == "Simple" else "") + "  \n"
                "<span class='muted'>Rapport OBD ou professionnel au format CSV, avec une valeur "
                "`soh_percent` (format décrit dans l'Aide).</span>",
                unsafe_allow_html=True,
            )
            up = st.file_uploader("Choisir un fichier", type=["csv"], label_visibility="collapsed", key="diag_up")
            if up is not None:
                diag_bytes = up.getvalue()
            if level == "Fichier de diagnostic" and up is None:
                st.download_button("Télécharger un modèle CSV", DIAGNOSTIC_TEMPLATE, "modele_diagnostic.csv")
    if level == "Données brutes":
        with st.container(border=True):
            st.info(
                "Ce mode analyse des mesures **de cellule** (temps, tension, courant, température par cycle). "
                "Les résultats sont donnés en cycles ; ils ne sont pas extrapolés à une batterie complète."
            )
            cells = nasa.list_nasa_batteries()
            options = [
                "Cellule de démo synthétique (jusqu'à 80 %)",
                "Cellule de démo synthétique (encore au-dessus de 80 %)",
                "Importer un CSV",
            ]
            options = [f"NASA {b}" for b in cells] + options
            raw_choice = st.selectbox("Source des données", options)
            if not cells:
                st.caption(
                    "Jeu de données NASA (version CSV) absent de `data/nasa/` - voir docs/data-sources.md. "
                    "Les cellules synthétiques sont toujours signalées comme telles."
                )
            if raw_choice == "Importer un CSV":
                up = st.file_uploader("CSV brut", type=["csv"], key="raw_up")
                st.session_state.raw_bytes = up.getvalue() if up else None
                st.download_button(
                    "Télécharger un exemple de CSV brut (synthétique)",
                    battery_to_raw_csv(synthetic_cell(1.2e-3))[:400_000],
                    "exemple_brut.csv",
                )

    st.write("")
    b1, _, b3 = st.columns([1, 2.5, 1.5])
    if b1.button("← Accueil"):
        go_to("Home")
    if b3.button("Voir les résultats →", type="primary", width="stretch"):
        persona = st.session_state.persona
        report: HealthReport | None = None
        st.session_state.raw_analysis = None
        with st.spinner("Analyse de la batterie…"):
            if level == "Données brutes":
                report = _run_raw(raw_choice or "", persona)
            elif diag_bytes is not None:
                reading = friendly(parse_diagnostic, diag_bytes)
                if reading is not None and vu:
                    report = friendly(service.analyze_diagnostic, reading, vu[0], vu[1], persona)
            elif level == "Fichier de diagnostic":
                st.warning("Importez un CSV de diagnostic, ou choisissez **Simple**.")
            elif vu:
                report = friendly(service.analyze_simple, vu[0], vu[1], persona)
        if report is not None:
            st.session_state.report = report
            go_to("Analyze", wizard_step=2)


def _run_raw(choice: str, persona: str) -> HealthReport | None:
    if choice.startswith("NASA "):
        battery = friendly(nasa.load_nasa_csv, choice[5:])
        key = f"nasa:{choice[5:]}"
    elif choice.startswith("Cellule de démo"):
        fade = 1.9e-3 if "jusqu'à" in choice else 1.2e-3
        battery, key = synthetic_cell(fade), f"syn:{fade}"
    else:
        data = st.session_state.get("raw_bytes")
        if not data:
            st.warning("Choisissez d'abord un fichier CSV.")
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
        st.info("Aucune analyse pour l'instant.")
        if st.button("Saisir mes données"):
            go_to("Analyze", wizard_step=1)
        return
    tabs = st.tabs(["Vue d'ensemble", "Durée de vie", "Comparer les scénarios"])
    with tabs[0]:
        overview(r)
    with tabs[1]:
        lifetime(r)
    with tabs[2]:
        compare(r)
    st.write("")
    b1, _, b3 = st.columns([1, 2.5, 1.5])
    if b1.button("← Modifier les données"):
        go_to("Analyze", wizard_step=1)
    if b3.button("Détails et rapport →", type="primary", width="stretch"):
        go_to("Analyze", wizard_step=3)


def _prov(r: HealthReport) -> str:
    return str(r.metrics.get("provenance", "model"))


def overview(r: HealthReport) -> None:
    m = r.metrics
    if r.buyer_verdict:
        bv = r.buyer_verdict
        col = {"better than typical": "green", "typical": "blue", "below typical": "red"}.get(
            str(bv["verdict"]), "blue"
        )
        reasons = "".join(f"<li>{x}</li>" for x in bv["reasons"])  # type: ignore[union-attr]
        label = str(bv.get("label", bv["verdict"]))
        conf = str(bv.get("confidence_label", bv["confidence"]))
        C.md(f"""<div class="card" style="margin-bottom:1rem"><div class="eyebrow">Verdict acheteur</div>
<div style="display:flex;gap:.7rem;align-items:center;flex-wrap:wrap;margin:.3rem 0">
<h3 style="margin:0">Batterie {label}</h3>{C.chip(label.capitalize(), col)}
{C.chip("fiabilité du verdict : " + conf, "grey", False)}</div><ul class="muted" style="margin:0">{reasons}</ul></div>""")

    left, right = st.columns([1.05, 2])
    with left, st.container(border=True):
        C.md(
            f"<div style='text-align:center'>{C.soh_ring(r.soh.central, r.soh.low, r.soh.high)}"
            f"<div style='margin-top:.3rem'>{C.chip(str(m['condition']), C.condition_color(r.soh.central))}</div>"
            f"<div style='margin-top:.5rem'>{C.confidence_chip(r.confidence)}</div></div>"
        )
    with right, st.container(border=True):
        C.md(
            f'<div class="summary"><div><div class="eyebrow">État de santé</div><h2>{r.headline}</h2>'
            f'<div class="muted">{r.meaning}</div></div></div>'
        )
    st.write("")
    k1, k2, k3, k4 = st.columns(4)
    lo, mid, hi = m["capacity_retained_pct"]  # type: ignore[misc]
    with k1:
        sub = (
            f"≈ {C.fmt_num(float(m['usable_kwh_estimate']), 0)} kWh utiles · {lo:.0f}–{hi:.0f} %"
            if "usable_kwh_estimate" in m
            else f"{m['capacity_ah']:.3f} Ah sur {m['initial_capacity_ah']:.3f} Ah"
        )
        C.kpi("battery", "Capacité conservée", f"≈ {mid:.0f} %", sub, C.GLOSSARY["SoH"], _prov(r))
    with k2:
        ri = m.get("resistance_increase_pct")
        C.kpi(
            "trend",
            "Résistance interne",
            "n/d" if ri is None else f"+{ri:.0f} %",
            "vs neuve · modèle de vieillissement" if r.input_level < 3 else "vs début · saut de tension en charge",
            C.GLOSSARY["résistance interne"],
            "model" if r.input_level < 3 else _prov(r),
        )
    if r.input_level < 3:
        with k3:
            C.kpi("calendar", "Âge", f"{C.fmt_num(float(m['age_years']), 1)} ans")
        with k4:
            C.kpi(
                "road",
                "Kilométrage",
                f"{C.fmt_num(float(m['mileage_km']), 0)} km",
                f"≈ {C.fmt_num(float(m['km_per_year']), 0)} km/an",
            )
    else:
        with k3:
            C.kpi("cycle", "Cycles observés", f"{m['cycles_observed']}", "", C.GLOSSARY["cycle"])
        with k4:
            C.kpi("chart", "Modèle de tendance", str(m["best_model"]), "choisi par back-test")
    st.write("")
    g, w = st.columns([2, 1])
    with g, st.container(border=True):
        st.markdown("**Évolution de la santé**")
        st.plotly_chart(C.trend_chart(r), width="stretch", config=PLOT_CFG)
    with w, st.container(border=True):
        st.markdown("**À retenir**")
        for f in r.findings[:4]:
            icon = {"good": "✅", "warn": "⚠️"}.get(f.severity, "💡")
            C.md(f"<div class='finding'><span>{icon}</span><div>{f.text}<br>{C.prov_chip(f.provenance)}</div></div>")
        if st.button("Voir le rapport détaillé →", key="ov_details", width="stretch"):
            go_to("Analyze", wizard_step=3)


def _km_txt(km) -> str:  # noqa: ANN001
    return f"≈ {C.fmt_num(km.low / 1000, 0)} 000 à {C.fmt_num(km.high / 1000, 0)} 000 km"


def lifetime(r: HealthReport) -> None:
    lr, km = r.remaining_life_range, r.remaining_km_range
    already = lr.high <= 0
    if already:
        sub = "La batterie est déjà sous le seuil de 80 % : voir les conseils ci-dessous."
    elif lr.unit == "cycles":
        sub = f"cycles de la cellule testée (pas des années de batterie complète) · médiane {lr.central:.0f}"
    else:
        sub = (_km_txt(km) + " · " if km else "") + f"médiane {C.fmt_num(lr.central, 1)} ans"
    C.md(f"""<div class="life">{C.ICONS["clock"]}<div style="flex:1">
<div class="eyebrow">Temps estimé avant 80 % de santé</div><div class="big">{service.years_text(lr)}</div>
<div class="muted">{sub}</div></div>
<div title="{C.GLOSSARY["confiance"]}">{C.confidence_chip(r.confidence)}</div></div>""")
    st.caption("ⓘ " + C.GLOSSARY["fourchette"])
    if r.scenarios:
        base = r.scenarios[0]
        gentle = next((s for s in r.scenarios if s.name == "Recharge plus douce"), None)
        cols = st.columns(2)
        for col, s, color, title in (
            (cols[0], base, C.BLUE_L, "Habitudes actuelles"),
            (cols[1], gentle, C.GREEN_L, "Recharge plus douce"),
        ):
            with col, st.container(border=True):
                if s is None:
                    st.markdown(f"**{title}**")
                    st.write("Vous rechargez déjà en douceur : rien à améliorer ici. 👍")
                    continue
                a, b = st.columns([1.1, 1])
                a.markdown(f"**{title}**")
                km_line = _km_txt(s.km_to_80) if s.years_to_80.high > 0 else ""
                a.markdown(
                    f"<div class='kpi-value'>{service.years_text(s.years_to_80)}</div>"
                    f"<div class='kpi-sub'>{km_line}</div>",
                    unsafe_allow_html=True,
                )
                b.plotly_chart(C.mini_bars(s, color), width="stretch", config=PLOT_CFG, key=f"mini_{title}")
    c1, c2 = st.columns(2)
    if r.habit_ranking:
        with c1, st.container(border=True):
            st.markdown("**Habitudes classées par effet sur la durée de vie**")
            for i, h in enumerate(r.habit_ranking, 1):
                st.markdown(f"{i}. **{h['habit']}** — {h['text']}")
    if r.recommendations:
        with c2 if r.habit_ranking else c1, st.container(border=True):
            st.markdown("**Recommandations**")
            for x in r.recommendations:
                st.markdown(f"- {x}")
    with st.expander("Comment est-ce calculé ?"):
        st.write(
            "Nous utilisons des méthodes numériques (intégration, interpolation, recherche de racine, RK4) sur des "
            "modèles validés. " + " ".join(f"**{m.title} :** {m.method}." for m in r.methods[:4])
        )
        st.caption("Hypothèses : " + " ".join(r.assumptions[:3]))
        for x in r.improve_confidence:
            st.markdown(f"- 💡 {x}")


def compare(r: HealthReport) -> None:
    if not r.scenarios or r.vehicle is None or r.usage is None:
        st.info(
            "La comparaison de scénarios utilise le modèle de vieillissement de la batterie complète et demande "
            "les informations du véhicule (saisie Simple ou Diagnostic). Les données brutes de cellule sont "
            "données en cycles uniquement."
        )
        return
    st.caption("Projection médiane avec fourchettes P10–P90 en ombré. Estimations du modèle, pas des garanties.")
    custom = []
    with st.expander("➕ Créer mon propre scénario"):
        u0 = r.usage
        c1, c2, c3 = st.columns(3)
        fs = c1.slider("Part de recharge rapide (%)", 0, 100, int(round(u0.fast_charge_share * 100)), 5) / 100
        lim = c2.slider("Limite de charge (%)", 50, 100, int(round(u0.soc_window[1] * 100)), 5) / 100
        cl = c3.selectbox(
            "Climat",
            ["cold", "temperate", "hot"],
            index=["cold", "temperate", "hot"].index(u0.climate),
            format_func=CLIMATE_FR.get,
        )
        kmw = st.slider("Distance par semaine (km)", 0, 1500, int(min(1500, u0.km_per_week)), 10)
        if st.checkbox("Afficher mon scénario", value=False):
            u = UsageProfile(fs, (min(u0.soc_window[0], lim - 0.05), lim), cl, float(kmw))  # type: ignore[arg-type]
            custom.append(
                run_scenario(
                    "Mon scénario", "Personnalisé", u, r.vehicle.battery_kwh, (r.soh.low, r.soh.central, r.soh.high)
                )
            )
    scns = r.scenarios + custom
    with st.container(border=True):
        st.plotly_chart(C.scenario_fan(scns), width="stretch", config=PLOT_CFG)
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Scénario": s.name,
                    "Ce qui change": s.description,
                    "Années avant 80 % (P10)": round(s.years_to_80.low, 1),
                    "Médiane": round(s.years_to_80.central, 1),
                    "P90": round(s.years_to_80.high, 1),
                }
                for s in scns
            ]
        ),
        hide_index=True,
        width="stretch",
    )


def step_details() -> None:
    r: HealthReport | None = st.session_state.report
    if r is None:
        go_to("Analyze", wizard_step=1)
        return
    st.markdown("## Comment c'est calculé")
    st.caption(
        "Formules, méthodes numériques, erreurs et hypothèses derrière votre résultat. Les étiquettes indiquent "
        "si un chiffre est mesuré, une donnée de référence, une estimation du modèle ou une donnée de démonstration."
    )
    tabs = st.tabs(["Méthodes", "Graphiques des données brutes", "Laboratoire numérique", "Exporter le rapport"])
    with tabs[0]:
        for m in r.methods:
            with st.expander(f"{m.title} — {m.method}", expanded=False):
                C.md(C.prov_chip(m.provenance))
                st.code(m.formula, language=None)
                st.write(m.detail)
                if m.error:
                    st.markdown(f"**Précision / erreur :** {m.error}")
                if m.table:
                    st.dataframe(C.fmt_df(m.table), hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        with c1, st.container(border=True):
            st.markdown("**Hypothèses**")
            for a in r.assumptions:
                st.markdown(f"- {a}")
        with c2, st.container(border=True):
            st.markdown("**Origine des données**")
            for k, v in r.data_provenance.items():
                st.markdown(f"- **{k} :** {v}")
    with tabs[1]:
        raw_charts(st.session_state.raw_analysis)
    with tabs[2]:
        from batterysim.ui.lab import render_lab

        render_lab()
    with tabs[3]:
        st.write("Les deux fichiers sont générés à partir du même résultat que celui affiché à l'écran.")
        c1, c2 = st.columns(2)
        c1.download_button(
            "Télécharger le rapport (HTML, imprimable en PDF)",
            export.to_html(r),
            "rapport_batterie.html",
            "text/html",
            width="stretch",
        )
        c2.download_button(
            "Télécharger le rapport (Markdown)", export.to_markdown(r), "rapport_batterie.md", width="stretch"
        )
        with st.expander("Aperçu"):
            st.markdown(export.to_markdown(r))
    st.write("")
    if st.button("← Retour aux résultats"):
        go_to("Analyze", wizard_step=2)


def raw_charts(a: RawAnalysis | None) -> None:
    if a is None:
        st.info(
            "Les graphiques de l'analyse des séries temporelles apparaissent ici pour les **données brutes**. "
            "Essayez la cellule de démonstration synthétique dans Analyser → Données brutes."
        )
        return
    for n in a.notes:
        st.warning(n)
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown("**Capacité par cycle (intégrée) vs enregistrée**")
        fig = go.Figure()
        fig.add_scatter(
            x=a.cycles,
            y=[x.capacity for x in a.records],
            mode="markers",
            name="Trapèzes ∫I dt",
            marker=dict(color=C.BLUE, size=5),
        )
        rec = [x.recorded_capacity for x in a.records]
        if any(v is not None for v in rec):
            fig.add_scatter(x=a.cycles, y=rec, mode="lines", name="Valeur du jeu de données", line=dict(color=C.GREY))
        st.plotly_chart(C._layout(fig).update_yaxes(title="Ah").update_xaxes(title="Cycle"), width="stretch")
    with c2, st.container(border=True):
        st.markdown("**Courbes de décharge alignées (PCHIP)**")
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
                C._layout(fig).update_xaxes(title="Profondeur de décharge (q / Q)").update_yaxes(title="Tension (V)"),
                width="stretch",
            )
    with st.container(border=True):
        st.markdown("**Historique des itérations (passage à 80 %)**")
        sol = a.crossing.solvers
        if sol:
            fig = go.Figure()
            for name, res in sol.items():
                fig.add_scatter(
                    x=[h.k for h in res.history],
                    y=[max(abs(h.fx), 1e-16) for h in res.history],
                    mode="lines+markers",
                    name=f"{name} ({C.STATUS_FR.get(res.status, res.status)})",
                )
            st.plotly_chart(
                C._layout(fig).update_yaxes(type="log", title="résidu |g(x_k)|").update_xaxes(title="itération k"),
                width="stretch",
            )
            pick = st.selectbox("Tableau des itérations pour", list(sol))
            st.dataframe(C.fmt_df(sol[pick].as_rows()), hide_index=True, width="stretch")
        else:
            st.write(
                f"Statut du passage : {C.STATUS_FR.get(a.crossing.status, a.crossing.status)}. {a.crossing.message}"
            )
    finite = a.uncertainty.samples[np.isfinite(a.uncertainty.samples)]
    if finite.size:
        with st.container(border=True):
            st.markdown("**Ensemble d'incertitude du cycle de passage**")
            fig = go.Figure(go.Histogram(x=finite, marker_color=C.BLUE_L, nbinsx=30))
            for q, lab in ((a.uncertainty.p10, "P10"), (a.uncertainty.p50, "P50"), (a.uncertainty.p90, "P90")):
                fig.add_vline(x=q, line_dash="dash", annotation_text=lab)
            st.plotly_chart(C._layout(fig, 260).update_xaxes(title="cycle à 80 % de SoH"), width="stretch")


def page_about() -> None:
    st.markdown("## À propos")
    with st.container(border=True):
        st.write(
            "**Voltwise — Analyseur de santé de batterie** est une application d'analyse numérique. Elle estime "
            "l'état de santé (SoH) d'une batterie de voiture électrique, prévoit quand elle atteindra 80 % et compare "
            "des habitudes de recharge, grâce à l'intégration numérique, l'interpolation, la recherche de racine et "
            "les schémas d'Euler / RK4, tous programmés de zéro et validés sur des solutions analytiques."
        )
        C.md(
            f"<div style='display:flex;gap:.5rem;flex-wrap:wrap;margin:.4rem 0 .8rem 0'>"
            f"{C.prov_chip('measured')}{C.prov_chip('reference')}{C.prov_chip('model')}{C.prov_chip('synthetic')}</div>"
        )
        st.markdown("""
- **Mesuré** : chiffres issus de vos fichiers (rapport de diagnostic ou mesures brutes).
- **Donnée de référence** : moyennes de flottes publiées (voir Sources de données).
- **Estimation du modèle** : issue du simulateur de vieillissement, toujours avec une fourchette.
- **Synthétique** : données générées par le simulateur pour les démonstrations, toujours signalées.

Les durées de vie sont des estimations avec incertitude, jamais des garanties. Les résultats de cellules de
laboratoire ne sont pas présentés comme le comportement d'une batterie complète. Hors périmètre : BMS temps réel,
contrôle de sécurité, modèles électrochimiques EDP, conseils de prix / tarifs et lecture OBD en direct.""")
    with st.container(border=True):
        st.markdown("**Référence : SoH attendu (%) selon l'âge et le kilométrage annuel (climat tempéré)**")
        st.dataframe(pd.DataFrame(reference_table()), hide_index=True, width="stretch")
        st.caption(
            "Courbe lissée ajustée sur des études de flottes Geotab (2020, 2024) — indicative, pas propre à un modèle."
        )


def page_help() -> None:
    st.markdown("## Aide")
    with st.container(border=True):
        st.markdown("**Visite guidée**")
        c1, c2, _ = st.columns([1, 1, 1.5])
        if c1.button("▶ Lancer / revoir la visite", type="primary", width="stretch"):
            tutorial.start_tour()
            st.rerun()
        if c2.button("Proposer à nouveau la visite", width="stretch"):
            tutorial.save_prefs(tutorial_done=False)
            st.session_state.tour_offer = True
            st.success("La visite sera de nouveau proposée sur la page d'accueil.")
    with st.container(border=True):
        st.markdown("**Glossaire**")
        for k, v in C.GLOSSARY.items():
            st.markdown(f"- **{k}** — {v}")
    with st.container(border=True):
        st.markdown("**Où trouver des données sur la batterie ?**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Source": "Informations de base (âge, km, habitudes)",
                        "Comment": "Carnet d'entretien / annonce",
                        "Confiance": "Indicative",
                    },
                    {
                        "Source": "SoH affiché par la voiture / l'appli",
                        "Comment": "Certaines voitures l'affichent dans un menu ou l'application",
                        "Confiance": "Bonne",
                    },
                    {
                        "Source": "Adaptateur OBD + appli",
                        "Comment": "Dongle OBD-II Bluetooth avec une appli VE ; export CSV",
                        "Confiance": "Bonne",
                    },
                    {
                        "Source": "Test de batterie professionnel",
                        "Comment": "Certificat d'un concessionnaire ou d'un expert indépendant",
                        "Confiance": "Bonne",
                    },
                    {
                        "Source": "Mesures brutes tension / courant",
                        "Comment": "Test de capacité en laboratoire ou enregistreur",
                        "Confiance": "Élevée",
                    },
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    with st.container(border=True):
        st.markdown("**Formats de fichiers**")
        st.markdown(
            "**CSV de diagnostic** — colonnes `mileage_km, soh_percent` (+ facultatif `min_cell_voltage`, "
            "`max_cell_voltage`, `avg_temperature_c`, `cycle_count`). Une ligne par relevé, ou une liste à deux "
            "colonnes `field,value`."
        )
        st.download_button("Télécharger le modèle de diagnostic", DIAGNOSTIC_TEMPLATE, "modele_diagnostic.csv")
        st.markdown(
            "**CSV brut** — colonnes `cycle, time, voltage, current, temperature` (secondes, V, A avec la "
            "décharge en négatif, °C), `type` facultatif."
        )


PAGES = {"Home": page_home, "Analyze": page_analyze, "About": page_about, "Help": page_help}
PAGES.get(st.session_state.page, page_home)()
