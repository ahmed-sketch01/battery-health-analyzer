"""Advisor/service: report consistency, wording rules, persona outputs, export single-source."""

import pytest

from batterysim.advisor import export, service
from batterysim.data.diagnostic import DIAGNOSTIC_TEMPLATE, parse_diagnostic
from batterysim.models import UsageProfile, VehicleInfo

BANNED = ("garanti ", "garantie ", "durera exactement", "guarantee")


@pytest.fixture(scope="module")
def owner_report():
    return service.demo_report("owner")


def test_level1_owner(owner_report):
    r = owner_report
    assert r.confidence == "Indicative" and r.input_level == 1
    assert r.soh.low < r.soh.central < r.soh.high
    lr = r.remaining_life_range
    assert 0 < lr.low <= lr.central <= lr.high
    assert r.habit_ranking and r.habit_ranking[0]["years_gained"] >= r.habit_ranking[-1]["years_gained"]
    assert any(m.table for m in r.methods)  # ODE + root tables present


def test_level1_buyer_verdict():
    r = service.analyze_simple(VehicleInfo(age_years=5, mileage_km=80_000), UsageProfile(), "buyer")
    assert r.buyer_verdict["verdict"] == "typical"  # level 1 = reference itself
    assert r.buyer_verdict["confidence"] == "Low"


def test_level2_below_typical():
    reading = parse_diagnostic(b"soh_percent,mileage_km\n82,60000\n")
    r = service.analyze_diagnostic(reading, VehicleInfo(age_years=4), UsageProfile(), "buyer")
    assert r.confidence == "Good" and r.buyer_verdict["verdict"] == "below typical"


def test_level2_history_trend():
    r = service.analyze_diagnostic(parse_diagnostic(DIAGNOSTIC_TEMPLATE.encode()), VehicleInfo(), UsageProfile())
    assert "fit_soh" in r.trend
    assert any(m.title == "Tendance de vos propres relevés" for m in r.methods)


def test_level3_raw(syn_cell, syn_analysis):
    r = service.analyze_raw(syn_cell, analysis=syn_analysis)
    assert r.confidence == "High" and r.remaining_life_range.unit == "cycles"
    assert any(f.provenance == "synthetic" for f in r.findings)
    assert any("pas extrapolés" in a for a in r.assumptions)


def test_wording_and_single_source(owner_report):
    md = export.to_markdown(owner_report).lower()
    assert not any(b in md for b in BANNED)
    assert "estimation" in md
    assert f"{owner_report.soh.central * 100:.0f} %" in export.to_markdown(owner_report)
    assert "<table>" in export.to_html(owner_report)
