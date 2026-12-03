"""Optional first-visit tutorial: skippable, pausable, replayable; completion remembered on disk."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

PREFS = Path.home() / ".batterysim" / "prefs.json"


def load_prefs() -> dict[str, object]:
    try:
        return json.loads(PREFS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_prefs(**kw: object) -> None:
    prefs = load_prefs()
    prefs.update(kw)
    try:
        PREFS.parent.mkdir(parents=True, exist_ok=True)
        PREFS.write_text(json.dumps(prefs), encoding="utf-8")
    except OSError:
        pass  # read-only home: tutorial simply shows again next time


# (page, wizard step, title, owner text, buyer text)
STEPS = [
    (
        "Home",
        1,
        "Welcome",
        "This app checks your EV battery's health, estimates how long it will stay above 80%, and suggests "
        "charging habits that help it last.",
        "This app checks whether a used EV's battery is in better or worse shape than typical for its age "
        "and mileage.",
    ),
    (
        "Home",
        1,
        "The menu",
        "The menu on the left takes you to <b>Home</b>, <b>Analyze</b> (your checkup), <b>About</b> and "
        "<b>Help</b>. You can replay this tour from Help at any time.",
        None,
    ),
    (
        "Analyze",
        1,
        "Choose how much data you have",
        "<b>Simple</b> needs only age, mileage and habits. <b>Diagnostic file</b> uses an OBD-app or test "
        "report. <b>Raw data</b> uses measured voltage/current logs. More data = higher confidence.",
        None,
    ),
    (
        "Analyze",
        1,
        "Enter your vehicle",
        "We've pre-filled a realistic example car. Change any value, then press <b>Next: View Results</b>.",
        "Enter the car you're looking at - the seller's ad usually lists model, year and mileage.",
    ),
    (
        "Analyze",
        2,
        "Your results",
        "<b>State of Health (SoH)</b> is how much energy the battery holds compared with new. The ring shows "
        "the estimate and its range; the badge shows how confident we are.",
        None,
    ),
    (
        "Analyze",
        2,
        "Lifetime and uncertainty",
        "We show a <b>range of years</b> until 80% health, never a single promise. The scenario cards show how "
        "gentler charging could stretch it.",
        "The <b>verdict</b> compares this battery with typical cars of the same age and mileage.",
    ),
    (
        "Analyze",
        3,
        "How it was calculated",
        "Curious? <b>Details</b> shows the formulas, numerical methods, errors and assumptions behind every "
        "number, and lets you download the report.",
        None,
    ),
]


def tour_active() -> bool:
    return bool(st.session_state.get("tour_on")) and not st.session_state.get("tour_paused")


def start_tour() -> None:
    st.session_state.update(tour_on=True, tour_paused=False, tour_step=0, page="Home", tour_offer=False)


def _finish() -> None:
    st.session_state.update(tour_on=False, tour_paused=False)
    save_prefs(tutorial_done=True)


def init() -> None:
    if "tour_on" not in st.session_state:
        done = bool(load_prefs().get("tutorial_done"))
        st.session_state.update(tour_on=False, tour_offer=not done, tour_paused=False, tour_step=0)


def render_offer() -> None:
    """First-visit invitation (never forced)."""
    if not st.session_state.get("tour_offer") or st.session_state.get("tour_on"):
        return
    with st.container(border=True):
        st.markdown("**👋 New here?** Take a 1-minute tour with a demo battery - or skip it, it's optional.")
        c1, c2, _ = st.columns([1, 1, 3])
        if c1.button("Start tour", type="primary", key="offer_start"):
            st.session_state.tour_offer = False
            start_tour()
            st.rerun()
        if c2.button("No thanks", key="offer_skip"):
            st.session_state.tour_offer = False
            save_prefs(tutorial_done=True)
            st.rerun()


def render(page: str) -> None:
    """Show the current tour card if it belongs to this page; keeps pages and wizard in sync."""
    if not tour_active():
        return
    k = int(st.session_state.tour_step)
    pg, wstep, title, owner, buyer = STEPS[k]
    if pg != page:
        return
    persona = st.session_state.get("persona", "owner")
    text = buyer if (persona == "buyer" and buyer) else owner
    st.markdown(
        f'<div class="bw-tour"><div class="prog">Tour · step {k + 1} of {len(STEPS)}</div>'
        f'<div style="font-weight:650;font-size:1.05rem;margin:.2rem 0">{title}</div>{text}</div>',
        unsafe_allow_html=True,
    )
    c = st.columns([1, 1, 1, 1, 4])
    if c[0].button("← Back", disabled=k == 0, key=f"tour_back_{k}"):
        _goto(k - 1)
    if c[1].button("Next →" if k < len(STEPS) - 1 else "Finish", type="primary", key=f"tour_next_{k}"):
        if k == len(STEPS) - 1:
            _finish()
            st.rerun()
        _goto(k + 1)
    if c[2].button("Pause", key=f"tour_pause_{k}"):
        st.session_state.tour_paused = True
        st.rerun()
    if c[3].button("Skip tour", key=f"tour_skip_{k}"):
        _finish()
        st.rerun()


def _goto(k: int) -> None:
    pg, wstep, *_ = STEPS[k]
    st.session_state.tour_step = k
    st.session_state.page = pg
    if pg == "Analyze":
        rep = st.session_state.get("report")
        if wstep >= 2 and (rep is None or rep.input_level == 3):  # tour explains the vehicle demo
            from batterysim.advisor.service import demo_report

            st.session_state.report = demo_report(st.session_state.get("persona", "owner"))
        st.session_state.wizard_step = wstep
    st.rerun()
