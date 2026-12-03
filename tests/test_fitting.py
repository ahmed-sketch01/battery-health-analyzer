import numpy as np
import pytest

from batterysim.numerics import fitting as F


def test_qr_reconstructs():
    a = np.random.default_rng(0).standard_normal((8, 3))
    q, r = F.householder_qr(a)
    assert np.allclose(q @ r, a) and np.allclose(q.T @ q, np.eye(3))


def test_polyfit_matches_numpy():
    rng = np.random.default_rng(1)
    x = np.linspace(0, 200, 80)
    y = 2 - 0.003 * x + 1e-6 * x**2 + 0.01 * rng.standard_normal(80)
    ours = F.polyfit_ls(x, y, 2)
    ref = np.polynomial.polynomial.polyfit(x, y, 2)
    assert np.allclose(ours, ref, rtol=1e-8, atol=1e-12)


def test_smoothers():
    y = np.ones(20)
    y[10] = 50
    assert F.running_median(y, 5)[10] == 1
    assert F.moving_average(np.arange(5.0), 3)[2] == pytest.approx(2.0)
