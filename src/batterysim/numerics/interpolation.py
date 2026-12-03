r"""Polynomial and piecewise interpolation implemented from scratch with NumPy.

Global polynomial interpolation
    Given nodes :math:`x_0<\dots<x_n` and values :math:`y_i`, the unique polynomial
    :math:`p_n` of degree <= n with :math:`p_n(x_i)=y_i` can be written as

    * **Lagrange form**: :math:`p_n(x)=\sum_i y_i\,\ell_i(x)`,
      :math:`\ell_i(x)=\prod_{j\ne i}\frac{x-x_j}{x_i-x_j}` (O(n^2) per evaluation point).
    * **Newton form**: :math:`p_n(x)=\sum_k f[x_0,\dots,x_k]\prod_{j<k}(x-x_j)` with divided
      differences :math:`f[x_i,\dots,x_{i+k}]=\frac{f[x_{i+1},\dots,x_{i+k}]-f[x_i,\dots,x_{i+k-1}]}{x_{i+k}-x_i}`;
      evaluated with nested (Horner) multiplication in O(n). Adding a node costs O(n).

    Both forms represent the *same* polynomial; differences are round-off only.

    Interpolation error: :math:`f(x)-p_n(x)=\frac{f^{(n+1)}(\xi)}{(n+1)!}\prod_i (x-x_i)`.
    For equally spaced nodes the node polynomial grows like :math:`2^n` near the ends, which
    together with growing derivatives produces **Runge's phenomenon** (divergence for
    :math:`f(x)=1/(1+25x^2)`). **Chebyshev nodes** :math:`x_k=\cos\frac{(2k+1)\pi}{2(n+1)}` minimise
    :math:`\max|\prod(x-x_i)|=2^{-n}` on [-1, 1] and give convergence for analytic functions.

Piecewise interpolation
    * Piecewise linear: error :math:`\le h^2\max|f''|/8`, never oscillates.
    * PCHIP (Fritsch-Carlson monotone cubic Hermite): C^1, preserves monotonicity, no overshoot;
      ideal for discharge curves (voltage vs. delivered charge) which are monotone.
    * Natural cubic spline: C^2, solves a tridiagonal system with the Thomas algorithm;
      can overshoot near steep features.

Policy: never fit high-degree global polynomials to noisy measurements. Interpolating noise with a
degree-n polynomial amplifies it by the Lebesgue constant (exponential in n for uniform nodes).
Use piecewise interpolants for alignment and low-order least squares for trends.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


class InterpolationError(ValueError):
    """Raised for invalid interpolation inputs."""


def _validate_nodes(xn: ArrayLike, yn: ArrayLike, increasing: bool = False) -> tuple[FloatArray, FloatArray]:
    x = np.asarray(xn, dtype=float)
    y = np.asarray(yn, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise InterpolationError("Les nœuds et les valeurs doivent être des tableaux 1-D de même longueur.")
    if x.size < 1:
        raise InterpolationError("Il faut au moins un nœud.")
    if np.unique(x).size != x.size:
        raise InterpolationError("Les nœuds d'interpolation doivent être distincts.")
    if increasing and np.any(np.diff(x) <= 0):
        raise InterpolationError("Les nœuds doivent être strictement croissants pour l'interpolation par morceaux.")
    return x, y


# --------------------------------------------------------------------------- global polynomials


def lagrange_eval(xn: ArrayLike, yn: ArrayLike, x: ArrayLike) -> FloatArray:
    """Evaluate the Lagrange interpolating polynomial in its basis form at points ``x``."""
    nodes, vals = _validate_nodes(xn, yn)
    xe = np.atleast_1d(np.asarray(x, dtype=float))
    result = np.zeros_like(xe)
    for i in range(nodes.size):
        li = np.ones_like(xe)
        for j in range(nodes.size):
            if j != i:
                li *= (xe - nodes[j]) / (nodes[i] - nodes[j])
        result += vals[i] * li
    return result


def newton_divided_differences(xn: ArrayLike, yn: ArrayLike) -> FloatArray:
    """Return Newton coefficients ``c_k = f[x_0, ..., x_k]`` via the divided-difference table."""
    nodes, vals = _validate_nodes(xn, yn)
    coef = vals.copy()
    n = nodes.size
    for k in range(1, n):
        coef[k:] = (coef[k:] - coef[k - 1 : -1]) / (nodes[k:] - nodes[: n - k])
    return coef


def newton_eval(xn: ArrayLike, coef: ArrayLike, x: ArrayLike) -> FloatArray:
    """Evaluate a Newton-form polynomial with nested multiplication (Horner-like)."""
    nodes = np.asarray(xn, dtype=float)
    c = np.asarray(coef, dtype=float)
    xe = np.atleast_1d(np.asarray(x, dtype=float))
    p = np.full_like(xe, c[-1])
    for k in range(c.size - 2, -1, -1):
        p = p * (xe - nodes[k]) + c[k]
    return p


def newton_interpolate(xn: ArrayLike, yn: ArrayLike, x: ArrayLike) -> FloatArray:
    """Convenience: build Newton coefficients and evaluate at ``x``."""
    return newton_eval(xn, newton_divided_differences(xn, yn), x)


def chebyshev_nodes(n_points: int, a: float = -1.0, b: float = 1.0) -> FloatArray:
    """Chebyshev points of the first kind mapped to [a, b], in increasing order."""
    if n_points < 1:
        raise InterpolationError("n_points doit être >= 1.")
    k = np.arange(n_points)
    t = np.cos((2 * k + 1) * np.pi / (2 * n_points))
    return np.sort(0.5 * (a + b) + 0.5 * (b - a) * t)


def lebesgue_constant(xn: ArrayLike, a: float, b: float, n_eval: int = 2001) -> float:
    """Approximate Lebesgue constant max_x sum_i |l_i(x)| (noise amplification factor)."""
    nodes = np.asarray(xn, dtype=float)
    xe = np.linspace(a, b, n_eval)
    total = np.zeros_like(xe)
    for i in range(nodes.size):
        li = np.ones_like(xe)
        for j in range(nodes.size):
            if j != i:
                li *= (xe - nodes[j]) / (nodes[i] - nodes[j])
        total += np.abs(li)
    return float(total.max())


# --------------------------------------------------------------------------- piecewise


def _locate(nodes: FloatArray, xe: FloatArray) -> NDArray[np.intp]:
    idx = np.searchsorted(nodes, xe, side="right") - 1
    return np.clip(idx, 0, nodes.size - 2)


def linear_eval(xn: ArrayLike, yn: ArrayLike, x: ArrayLike) -> FloatArray:
    """Piecewise-linear interpolation (linear extrapolation outside the node range)."""
    nodes, vals = _validate_nodes(xn, yn, increasing=True)
    if nodes.size < 2:
        raise InterpolationError("L'interpolation par morceaux exige au moins deux nœuds.")
    xe = np.atleast_1d(np.asarray(x, dtype=float))
    i = _locate(nodes, xe)
    t = (xe - nodes[i]) / (nodes[i + 1] - nodes[i])
    return vals[i] + t * (vals[i + 1] - vals[i])


def pchip_slopes(xn: ArrayLike, yn: ArrayLike) -> FloatArray:
    """Fritsch-Carlson monotone slopes (weighted harmonic mean, as in Fritsch & Butland 1984)."""
    x, y = _validate_nodes(xn, yn, increasing=True)
    h = np.diff(x)
    delta = np.diff(y) / h
    n = x.size
    d = np.zeros(n)
    if n == 2:
        d[:] = delta[0]
        return d
    for k in range(1, n - 1):
        if delta[k - 1] * delta[k] > 0:
            w1 = 2 * h[k] + h[k - 1]
            w2 = h[k] + 2 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
    # one-sided three-point end slopes with shape-preserving limits
    for end, (h0, h1, d0, d1) in {
        0: (h[0], h[1], delta[0], delta[1]),
        n - 1: (h[-1], h[-2], delta[-1], delta[-2]),
    }.items():
        s = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if np.sign(s) != np.sign(d0):
            s = 0.0
        elif np.sign(d0) != np.sign(d1) and abs(s) > abs(3 * d0):
            s = 3 * d0
        d[end] = s
    return d


def hermite_eval(xn: FloatArray, yn: FloatArray, d: FloatArray, x: ArrayLike) -> FloatArray:
    """Evaluate a cubic Hermite interpolant with node slopes ``d``."""
    xe = np.atleast_1d(np.asarray(x, dtype=float))
    i = _locate(xn, xe)
    h = xn[i + 1] - xn[i]
    t = (xe - xn[i]) / h
    h00 = (1 + 2 * t) * (1 - t) ** 2
    h10 = t * (1 - t) ** 2
    h01 = t**2 * (3 - 2 * t)
    h11 = t**2 * (t - 1)
    return h00 * yn[i] + h10 * h * d[i] + h01 * yn[i + 1] + h11 * h * d[i + 1]


def pchip_eval(xn: ArrayLike, yn: ArrayLike, x: ArrayLike) -> FloatArray:
    """Monotone piecewise cubic Hermite interpolation (PCHIP)."""
    nodes, vals = _validate_nodes(xn, yn, increasing=True)
    if nodes.size < 2:
        raise InterpolationError("L'interpolation par morceaux exige au moins deux nœuds.")
    return hermite_eval(nodes, vals, pchip_slopes(nodes, vals), x)


def thomas_solve(lower: ArrayLike, diag: ArrayLike, upper: ArrayLike, rhs: ArrayLike) -> FloatArray:
    """Solve a tridiagonal system with the Thomas algorithm (no pivoting; needs diagonal dominance)."""
    a = np.asarray(lower, dtype=float).copy()
    b = np.asarray(diag, dtype=float).copy()
    c = np.asarray(upper, dtype=float).copy()
    r = np.asarray(rhs, dtype=float).copy()
    n = b.size
    for k in range(1, n):
        m = a[k - 1] / b[k - 1]
        b[k] -= m * c[k - 1]
        r[k] -= m * r[k - 1]
    xsol = np.zeros(n)
    xsol[-1] = r[-1] / b[-1]
    for k in range(n - 2, -1, -1):
        xsol[k] = (r[k] - c[k] * xsol[k + 1]) / b[k]
    return xsol


def natural_cubic_spline_eval(xn: ArrayLike, yn: ArrayLike, x: ArrayLike) -> FloatArray:
    """Natural cubic spline (S''=0 at both ends) evaluated at ``x``."""
    nodes, vals = _validate_nodes(xn, yn, increasing=True)
    n = nodes.size
    if n < 3:
        return linear_eval(nodes, vals, x)
    h = np.diff(nodes)
    rhs = 6 * (np.diff(vals[1:]) / h[1:] - np.diff(vals[:-1]) / h[:-1])
    m_inner = thomas_solve(h[1:-1], 2 * (h[:-1] + h[1:]), h[1:-1], rhs)
    m = np.concatenate(([0.0], m_inner, [0.0]))
    xe = np.atleast_1d(np.asarray(x, dtype=float))
    i = _locate(nodes, xe)
    hi = h[i]
    a = nodes[i + 1] - xe
    b = xe - nodes[i]
    return (
        m[i] * a**3 / (6 * hi)
        + m[i + 1] * b**3 / (6 * hi)
        + (vals[i] / hi - m[i] * hi / 6) * a
        + (vals[i + 1] / hi - m[i + 1] * hi / 6) * b
    )


def interpolate(xn: ArrayLike, yn: ArrayLike, x: ArrayLike, method: str = "pchip") -> FloatArray:
    """Dispatch to an interpolation method by name."""
    methods = {
        "lagrange": lagrange_eval,
        "newton": newton_interpolate,
        "linear": linear_eval,
        "pchip": pchip_eval,
        "spline": natural_cubic_spline_eval,
    }
    if method not in methods:
        raise InterpolationError(f"Méthode inconnue '{method}'. Choix possibles : {sorted(methods)}.")
    return methods[method](xn, yn, x)


def runge_function(x: ArrayLike) -> FloatArray:
    """Runge's function f(x) = 1 / (1 + 25 x^2)."""
    xa = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + 25.0 * xa**2)
