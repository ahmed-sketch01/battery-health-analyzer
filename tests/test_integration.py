"""Integration: analytical validation, convergence order, irregular grids, SciPy cross-check."""

import numpy as np
import pytest
from scipy import integrate as sp_integrate

from batterysim.numerics import integration as I
from batterysim.numerics.errors import observed_order


def test_trapezoid_exact_for_linear_nonuniform():
    x = np.sort(np.random.default_rng(0).uniform(0, 3, 50))
    assert I.trapezoid(2 * x + 1, x) == pytest.approx((x[-1] ** 2 + x[-1]) - (x[0] ** 2 + x[0]))


def test_simpson_exact_for_cubic():
    x = np.linspace(0, 2, 11)
    assert I.simpson(x**3, x) == pytest.approx(4.0, abs=1e-12)


@pytest.mark.parametrize("rule,order", [(I.trapezoid_fn, 2), (I.simpson_fn, 4)])
def test_convergence_orders(rule, order):
    ns = [8, 16, 32, 64, 128]
    exact = 1 - np.cos(np.pi)  # int_0^pi sin = 2
    errs = [abs(rule(np.sin, 0, np.pi, n) - exact) for n in ns]
    p = observed_order([np.pi / n for n in ns], errs)
    assert p == pytest.approx(order, abs=0.15)


def test_matches_scipy_on_irregular_data():
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.uniform(0.5, 2.0, 300))
    y = np.exp(-x / 200) * (1 + 0.01 * rng.standard_normal(300))
    assert I.trapezoid(y, x) == pytest.approx(sp_integrate.trapezoid(y, x), rel=1e-12)
    xu = np.linspace(0, 1, 101)
    assert I.simpson(np.exp(xu), xu) == pytest.approx(sp_integrate.simpson(np.exp(xu), x=xu), rel=1e-12)


def test_simpson_rejects_nonuniform_and_odd():
    with pytest.raises(I.IntegrationError):
        I.simpson([1, 2, 3], [0, 1, 3])
    with pytest.raises(I.IntegrationError):
        I.simpson([1, 2, 3, 4], [0, 1, 2, 3])


def test_simpson_resampled_on_irregular_smooth_data():
    rng = np.random.default_rng(2)
    x = np.sort(np.concatenate(([0.0, np.pi], rng.uniform(0, np.pi, 200))))
    res = I.simpson_resampled(np.sin(x), x)
    assert res.value == pytest.approx(2.0, abs=1e-4)
    assert res.error_estimate is not None


def test_auto_routing():
    xu = np.linspace(0, 1, 11)
    assert I.integrate_samples(xu, xu).method == "simpson"
    assert I.integrate_samples([0, 1, 2], [0, 0.3, 1.0]).method == "trapezoid"


def test_bad_inputs():
    with pytest.raises(I.IntegrationError):
        I.trapezoid([1, 2], [1, 1])
    with pytest.raises(I.IntegrationError):
        I.trapezoid([1, np.nan], [0, 1])
