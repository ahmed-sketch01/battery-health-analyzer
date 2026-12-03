"""Battery analysis on synthetic data with known ground truth."""

import numpy as np
import pytest

from batterysim.analysis import alignment, capacity, degradation, soh
from batterysim.models import MeasurementSeries


def test_capacity_constant_current_exact():
    t = np.sort(np.concatenate(([0, 3600], np.random.default_rng(0).uniform(0, 3600, 300))))
    s = MeasurementSeries(t, np.full_like(t, 3.7), np.full_like(t, -2.0), np.full_like(t, 25))
    assert capacity.discharge_capacity(s).capacity_ah == pytest.approx(2.0, rel=1e-12)


def test_integrated_capacity_matches_recorded(syn_cell):
    for c in syn_cell.discharge_cycles()[::30]:
        res = capacity.discharge_capacity(c.series)
        assert res.capacity_ah == pytest.approx(c.recorded_capacity, rel=5e-3)


def test_soh_tracks_truth(syn_cell):
    recs = soh.health_records(syn_cell)
    true = np.array([c.recorded_capacity for c in syn_cell.discharge_cycles()])
    true_soh = true / true[:3].mean()
    assert np.max(np.abs(np.array([r.soh for r in recs]) - true_soh)) < 5e-3
    assert soh.resistance_growth(recs) > 0.1


def test_alignment_shapes(syn_cell):
    al = alignment.align_discharge_curves(syn_cell, n_grid=50, max_curves=5)
    assert al.voltages.shape == (5, 50)
    assert np.all(np.diff(al.voltages[:, 5:-5], axis=1) < 0.01)  # roughly decreasing voltage


def test_fit_and_crossing_recover_linear_truth():
    x = np.arange(1.0, 101.0)
    s = 1.0 - 0.002 * x  # crosses 0.8 at x = 100 -> project from x_range end 100? use partial data
    fit = degradation.fit_degradation(x[:60], s[:60], "linear")
    cr = degradation.threshold_crossing(fit, 0.8)
    assert cr.status == "projected" and cr.x_cross == pytest.approx(100.0, abs=1e-6)
    assert all(r.converged for r in cr.solvers.values())
    assert cr.solvers["newton"].iterations <= 2  # linear model: Newton is exact in one step


def test_not_reached():
    x = np.arange(1.0, 50.0)
    fit = degradation.fit_degradation(x, np.full_like(x, 0.99) + 1e-5 * x, "linear")
    assert degradation.threshold_crossing(fit, 0.8).status == "not_reached"


def test_pipeline(syn_analysis):
    a = syn_analysis
    assert a.method_comparison["mean_rel_err_vs_recorded"] < 5e-3
    assert a.observed_crossing is not None
    assert a.uncertainty.p10 <= a.uncertainty.p50 <= a.uncertainty.p90
    assert a.backtest and a.best_model in degradation.MODELS
    assert any("SYNTHÉTIQUES" in n for n in a.notes)


def test_backtest_reports_errors(syn_analysis):
    rows = [r for r in syn_analysis.backtest if r["model"] == "linear"]
    assert all(r["test_rmse"] < 0.03 for r in rows)
