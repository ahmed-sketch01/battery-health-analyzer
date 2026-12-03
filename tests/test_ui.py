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
    assert any("Start owner checkup" in b.label for b in at.button)


def test_demo_flow_through_details():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at = _click(at, "Or try a demo battery")
    assert not at.exception
    assert at.session_state.report is not None and at.session_state.wizard_step == 2
    at = _click(at, "Details & report")
    assert not at.exception and at.session_state.wizard_step == 3


def test_simple_input_buyer():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at = _click(at, "Start buyer check")
    at = _click(at, "Next: View Results")
    assert not at.exception
    assert at.session_state.report.buyer_verdict is not None
