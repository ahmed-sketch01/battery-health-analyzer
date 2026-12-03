"""ODE solvers and physical models: convergence, analytical validation, conservation, constraints."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from batterysim.models import UsageProfile
from batterysim.numerics.errors import observed_order
from batterysim.numerics.ode import forward_euler, rk4
from batterysim.simulation import aging, electrical


@pytest.mark.parametrize("solver,order", [(forward_euler, 1), (rk4, 4)])
def test_ode_convergence_order(solver, order):
    hs = [0.2, 0.1, 0.05, 0.025]
    errs = [abs(solver(lambda t, y: -y, (0, 2), [1.0], h).y[-1, 0] - np.exp(-2)) for h in hs]
    assert observed_order(hs, errs) == pytest.approx(order, abs=0.15)


def test_euler_instability_region():
    # y' = -50 y: Euler unstable for h > 2/50 = 0.04, RK4 stable up to ~0.0557
    assert abs(forward_euler(lambda t, y: -50 * y, (0, 1), [1.0], 0.05).y[-1, 0]) > 1
    assert abs(rk4(lambda t, y: -50 * y, (0, 1), [1.0], 0.05).y[-1, 0]) < 1e-3


def test_ecm_matches_analytic_and_scipy():
    p = electrical.CellParams()
    sim = electrical.simulate(p, 2.0, 1800, h=1.0, thermal=False, stop_at_cutoff=False)
    ref = electrical.analytic_constant_current(p, 2.0, sim.time)
    assert np.max(np.abs(sim.soc - ref["soc"])) < 1e-12
    assert np.max(np.abs(sim.v1 - ref["v1"])) < 1e-8
    sp = solve_ivp(
        electrical.make_rhs(p, lambda t: 2.0, 297.15),
        (0, 1800),
        [1, 0, 297.15],
        t_eval=sim.time,
        rtol=1e-10,
        atol=1e-12,
    )
    full = electrical.simulate(p, 2.0, 1800, h=1.0, stop_at_cutoff=False)
    assert np.max(np.abs(full.temperature_c + 273.15 - sp.y[2])) < 1e-6


def test_thermal_analytic():
    m_cp, ha, q = 45.0, 0.05, 0.3
    t = np.linspace(0, 3000, 301)
    res = rk4(lambda _t, y: np.array([(q - ha * (y[0] - 298.0)) / m_cp]), (0, 3000), [298.0], 10.0)
    assert np.max(np.abs(res.y[:, 0] - electrical.analytic_thermal_step(q, ha, m_cp, 298.0, t))) < 1e-8


def test_conservation_and_constraints():
    sim = electrical.simulate(electrical.CellParams(), 2.0, 4 * 3600, h=1.0)
    chk = electrical.conservation_checks(sim)
    assert chk["charge_rel_residual"] < 1e-10
    assert chk["energy_rel_residual"] < 1e-4
    assert sim.stopped_at_cutoff and not sim.constraint_violations
    assert sim.voltage[-1] <= sim.params.v_min + 0.05


def test_aging_analytic_constant_coefficients():
    p = aging.AgingParams()
    k, ls = 1e-4, p.l_s
    t = np.linspace(0, 3650, 366)
    for method, tol in (("rk4", 1e-10), ("euler", 1e-3)):
        res = rk4 if method == "rk4" else forward_euler
        sol = res(lambda _t, L: k / (1 + L / ls), (0, 3650), [0.02], 10.0)
        assert np.max(np.abs(sol.y[:, 0] - aging.analytic_constant(k, 0.02, ls, t))) < tol


def test_aging_calibration_and_ordering():
    assert 1.6 < aging.calibration_report()["fade_pct_per_year_first_4y"] < 2.1

    def yrs(**kw):
        pr = aging.project(UsageProfile(**kw), 75.0, 0.92)
        return aging.years_to_threshold(pr.t_years, pr.soh[:, 0])

    assert yrs(climate="hot") < yrs(climate="temperate") < yrs(climate="cold")
    assert yrs(fast_charge_share=0.8) < yrs(fast_charge_share=0.0)


def test_rk4_vs_euler_projection_agree_at_small_step():
    u = UsageProfile()
    a = aging.project(u, 75, 0.95, years=10, h_days=1, method="rk4").soh[-1, 0]
    b = aging.project(u, 75, 0.95, years=10, h_days=1, method="euler").soh[-1, 0]
    assert abs(a - b) < 1e-4
