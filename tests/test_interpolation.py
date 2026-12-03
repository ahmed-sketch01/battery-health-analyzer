"""Interpolation: Lagrange vs Newton, Runge phenomenon, Chebyshev, piecewise, SciPy cross-check."""

import numpy as np
import pytest
from scipy import interpolate as sp_interp

from batterysim.numerics import interpolation as P


def test_lagrange_equals_newton():
    xn = np.linspace(-1, 1, 9)
    yn = np.cos(3 * xn)
    xe = np.linspace(-1, 1, 101)
    assert np.allclose(P.lagrange_eval(xn, yn, xe), P.newton_interpolate(xn, yn, xe), atol=1e-12)


def test_polynomial_reproduced_exactly():
    xn = np.array([0.0, 1.0, 2.5, 4.0])
    f = lambda x: 2 - x + 0.5 * x**3  # noqa: E731
    xe = np.linspace(0, 4, 17)
    assert np.allclose(P.newton_interpolate(xn, f(xn), xe), f(xe))


def test_runge_uniform_diverges_chebyshev_converges():
    xe = np.linspace(-1, 1, 2001)
    fe = P.runge_function(xe)
    err_u, err_c = [], []
    for n in (6, 11, 16, 21):
        xu = np.linspace(-1, 1, n)
        xc = P.chebyshev_nodes(n)
        err_u.append(np.max(np.abs(P.newton_interpolate(xu, P.runge_function(xu), xe) - fe)))
        err_c.append(np.max(np.abs(P.newton_interpolate(xc, P.runge_function(xc), xe) - fe)))
    assert err_u[-1] > err_u[0] and err_u[-1] > 10  # Runge: grows
    assert err_c[-1] < err_c[0] and err_c[-1] < 0.05  # Chebyshev: converges


def test_lebesgue_constant_growth():
    n = 15
    assert P.lebesgue_constant(np.linspace(-1, 1, n), -1, 1) > 20 * P.lebesgue_constant(
        P.chebyshev_nodes(n), -1, 1
    )


def test_pchip_matches_scipy_and_is_monotone():
    x = np.array([0, 1, 2, 3, 4, 6, 8.0])
    y = np.array([4.2, 4.0, 3.9, 3.85, 3.7, 3.4, 2.7])
    xe = np.linspace(0, 8, 400)
    ours = P.pchip_eval(x, y, xe)
    assert np.allclose(ours, sp_interp.PchipInterpolator(x, y)(xe), atol=1e-12)
    assert np.all(np.diff(ours) <= 1e-12)


def test_natural_spline_matches_scipy():
    x = np.linspace(0, 5, 12)
    y = np.sin(x)
    xe = np.linspace(0, 5, 300)
    ref = sp_interp.CubicSpline(x, y, bc_type="natural")(xe)
    assert np.allclose(P.natural_cubic_spline_eval(x, y, xe), ref, atol=1e-12)


def test_piecewise_linear_error_bound():
    x = np.linspace(0, np.pi, 21)
    xe = np.linspace(0, np.pi, 1000)
    h = x[1] - x[0]
    assert np.max(np.abs(P.linear_eval(x, np.sin(x), xe) - np.sin(xe))) <= h**2 / 8 + 1e-12


def test_errors():
    with pytest.raises(P.InterpolationError):
        P.lagrange_eval([0, 0], [1, 2], [0.5])
    with pytest.raises(P.InterpolationError):
        P.interpolate([0, 1], [0, 1], [0.5], method="magic")
