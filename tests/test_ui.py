"""Headless smoke tests of the Streamlit app (streamlit.testing AppTest)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "src" / "batterysim" / "ui" / "app.py")


@pytest.fixture(autouse=True)
def _isolated_prefs(tmp_path, monkeypatch):
    from batterysim.ui import tutorial

    monkeypatch.setattr(tutorial, "PREFS", tmp_path / "prefs.json")


def _click(at: AppTest, label: str) -> AppTest:
    next(b for b in at.button if label in b.label).click()
    return at.run(timeout=120)


def test_home_renders():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("Commencer mon bilan" in b.label for b in at.button)


def test_demo_flow_through_details():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at = _click(at, "batterie de démonstration")
    assert not at.exception
    assert at.session_state.report is not None and at.session_state.wizard_step == 2
    at = _click(at, "Détails et rapport")
    assert not at.exception and at.session_state.wizard_step == 3


def test_simple_input_buyer():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at = _click(at, "Vérifier une occasion")
    at = _click(at, "Voir les résultats")
    assert not at.exception
    assert at.session_state.report.buyer_verdict is not None


def test_high_mileage_young_car_does_not_crash():
    """Regression: the km/week default used to exceed the field maximum (StreamlitAPIException)."""
    at = AppTest.from_file(APP, default_timeout=120).run()
    at = _click(at, "Commencer mon bilan")
    km = next(n for n in at.number_input if "Kilométrage" in n.label)
    km.set_value(900_000)
    at = at.run(timeout=120)
    assert not at.exception
    at = _click(at, "Voir les résultats")
    assert not at.exception and at.session_state.wizard_step == 2


def test_raw_synthetic_flow():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at = _click(at, "Commencer mon bilan")
    at.segmented_control[1].set_value("Données brutes")
    at = at.run(timeout=120)
    at = _click(at, "Voir les résultats")
    assert not at.exception and at.session_state.report.input_level == 3


def test_persona_and_level_switch_on_first_click():
    """Regression: switching back and forth used to need a second click (widget default changed every run)."""
    at = AppTest.from_file(APP, default_timeout=120).run()
    at = _click(at, "Commencer mon bilan")
    for persona in ("buyer", "owner", "buyer"):
        at.segmented_control(key="persona_sel").set_value(persona)
        at = at.run(timeout=120)
        assert not at.exception and at.session_state.persona == persona
    for level in ("Données brutes", "Simple", "Fichier de diagnostic"):
        at.segmented_control(key="level_sel").set_value(level)
        at = at.run(timeout=120)
        assert not at.exception and at.session_state.level == level
