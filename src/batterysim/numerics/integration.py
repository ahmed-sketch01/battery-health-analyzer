r"""Numerical integration (quadrature) implemented from scratch with NumPy.

Methods
-------
Composite trapezoidal rule (arbitrary increasing abscissae)
    .. math:: \int_{t_0}^{t_N} y\,dt \approx \sum_{k=0}^{N-1} \frac{\Delta t_k}{2}(y_k + y_{k+1}),
       \qquad \Delta t_k = t_{k+1} - t_k

    Error for smooth ``y`` on a uniform grid: :math:`-\frac{(b-a)h^2}{12} y''(\xi)`, i.e. O(h^2).
    On non-uniform grids the local error per panel is :math:`-\frac{\Delta t_k^3}{12} y''(\xi_k)`.

Composite Simpson 1/3 rule (equally spaced, even number of intervals)
    .. math:: \int_a^b y\,dt \approx \frac{h}{3}\Big[y_0 + 4\sum_{odd} y_k + 2\sum_{even} y_k + y_N\Big]

    Error: :math:`-\frac{(b-a)h^4}{180} y^{(4)}(\xi)`, i.e. O(h^4). Simpson's rule requires a
    *uniform* step and an *even* number of intervals; it is rejected otherwise.

Irregular sampling strategy (:func:`simpson_resampled`)
    Measured battery data are sampled at irregular instants, so Simpson's rule cannot be applied
    directly. We resample onto a uniform grid using a monotone piecewise-cubic Hermite interpolant
    (PCHIP, no overshoot) and then apply composite Simpson. The total error is the sum of
    (i) interpolation error of PCHIP (O(h^3) for smooth data, O(h) near kinks) and (ii) Simpson
    quadrature error on the resampled grid. Because the interpolation error dominates, the result
    is *not* more accurate than the trapezoidal rule on the raw samples for noisy measurements;
    the function reports the trapezoid value on the raw data as a cross-check.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from batterysim.numerics.interpolation import pchip_eval

FloatArray = NDArray[np.float64]


class IntegrationError(ValueError):
    """Raised when inputs violate the preconditions of a quadrature rule."""


@dataclass(frozen=True)
class IntegrationResult:
    """Result of an integration with metadata for transparency reporting."""

    value: float
    method: str
    n_intervals: int
    error_estimate: float | None = None
    notes: list[str] = field(default_factory=list)


def _as_xy(y: ArrayLike, x: ArrayLike) -> tuple[FloatArray, FloatArray]:
    ya = np.asarray(y, dtype=float)
    xa = np.asarray(x, dtype=float)
    if ya.ndim != 1 or xa.ndim != 1:
        raise IntegrationError("y and x must be one-dimensional arrays.")
    if ya.shape != xa.shape:
        raise IntegrationError(f"y and x must have equal length (got {ya.size} and {xa.size}).")
    if xa.size < 2:
        raise IntegrationError("At least two samples are required to integrate.")
    if not (np.all(np.isfinite(ya)) and np.all(np.isfinite(xa))):
        raise IntegrationError("y and x must not contain NaN or infinite values.")
    if np.any(np.diff(xa) <= 0):
        raise IntegrationError("x must be strictly increasing.")
    return ya, xa


def is_uniform(x: ArrayLike, rtol: float = 1e-6) -> bool:
    """Return True if consecutive spacings of ``x`` agree within relative tolerance ``rtol``."""
    xa = np.asarray(x, dtype=float)
    if xa.size < 3:
        return True
    dx = np.diff(xa)
    h = (xa[-1] - xa[0]) / (xa.size - 1)
    return bool(np.max(np.abs(dx - h)) <= rtol * abs(h))


def trapezoid(y: ArrayLike, x: ArrayLike) -> float:
    """Composite trapezoidal rule for samples on an arbitrary strictly increasing grid."""
    ya, xa = _as_xy(y, x)
    dx = np.diff(xa)
    return float(np.sum(0.5 * dx * (ya[:-1] + ya[1:])))


def cumulative_trapezoid(y: ArrayLike, x: ArrayLike) -> FloatArray:
    """Running trapezoid integral; first element is 0. Same length as ``x``."""
    ya, xa = _as_xy(y, x)
    panels = 0.5 * np.diff(xa) * (ya[:-1] + ya[1:])
    return np.concatenate(([0.0], np.cumsum(panels)))


def simpson(y: ArrayLike, x: ArrayLike, rtol: float = 1e-6) -> float:
    """Composite Simpson 1/3 rule.

    Requires equally spaced ``x`` (within ``rtol``) and an even number of intervals
    (odd number of samples). Raises :class:`IntegrationError` otherwise; use
    :func:`simpson_resampled` for irregular data.
    """
    ya, xa = _as_xy(y, x)
    n = xa.size - 1
    if n < 2 or n % 2 != 0:
        raise IntegrationError(
            f"Simpson's 1/3 rule needs an even number of intervals (got {n}). "
            "Use simpson_resampled() or trapezoid() instead."
        )
    if not is_uniform(xa, rtol):
        raise IntegrationError(
            "Simpson's 1/3 rule needs equally spaced samples. "
            "Use simpson_resampled() for irregular sampling or trapezoid()."
        )
    h = (xa[-1] - xa[0]) / n
    return float(h / 3.0 * (ya[0] + ya[-1] + 4.0 * ya[1:-1:2].sum() + 2.0 * ya[2:-1:2].sum()))


def simpson_resampled(y: ArrayLike, x: ArrayLike, n_intervals: int | None = None) -> IntegrationResult:
    """Simpson's rule for irregular samples via PCHIP resampling onto a uniform grid.

    ``n_intervals`` defaults to the smallest even number >= the number of raw intervals, so the
    resampled grid is at least as fine as the mean raw spacing. The ``error_estimate`` is the
    absolute difference to the trapezoid rule on the raw samples (a pragmatic discrepancy measure,
    not a rigorous bound).
    """
    ya, xa = _as_xy(y, x)
    n = n_intervals if n_intervals is not None else xa.size - 1
    n = max(2, n + (n % 2))
    grid = np.linspace(xa[0], xa[-1], n + 1)
    y_grid = pchip_eval(xa, ya, grid)
    value = simpson(y_grid, grid)
    trap = trapezoid(ya, xa)
    notes = [
        f"Resampled {xa.size} irregular samples onto {n + 1} uniform points with PCHIP.",
        "Error = PCHIP interpolation error + Simpson O(h^4) error; interpolation dominates.",
        f"Cross-check vs trapezoid on raw samples: |diff| = {abs(value - trap):.3e}.",
    ]
    return IntegrationResult(value, "simpson_resampled_pchip", n, abs(value - trap), notes)


def integrate_samples(y: ArrayLike, x: ArrayLike, method: str = "auto") -> IntegrationResult:
    """Integrate sampled data, routing to the appropriate rule.

    ``method`` is ``"trapezoid"``, ``"simpson"``, ``"simpson_resampled"`` or ``"auto"``. In auto mode
    Simpson is used if the grid is uniform with an even number of intervals, else trapezoid. The
    error estimate is the difference between the trapezoid and Simpson values where both apply
    (Simpson is the higher-order rule, so the difference estimates the trapezoid error).
    """
    ya, xa = _as_xy(y, x)
    n = xa.size - 1
    uniform_even = is_uniform(xa) and n % 2 == 0 and n >= 2
    if method == "auto":
        method = "simpson" if uniform_even else "trapezoid"
    if method == "trapezoid":
        val = trapezoid(ya, xa)
        est = abs(val - simpson(ya, xa)) if uniform_even else None
        note = ["Non-uniform steps handled panel by panel."] if not is_uniform(xa) else []
        return IntegrationResult(val, "trapezoid", n, est, note)
    if method == "simpson":
        val = simpson(ya, xa)
        return IntegrationResult(val, "simpson", n, abs(val - trapezoid(ya, xa)) / 15.0)
    if method == "simpson_resampled":
        return simpson_resampled(ya, xa)
    raise IntegrationError(f"Unknown integration method '{method}'.")


# ---------------------------------------------------------------------------
# Function-based composite rules (for analytical demonstrations / convergence studies)
# ---------------------------------------------------------------------------


def trapezoid_fn(f: Callable[[FloatArray], FloatArray], a: float, b: float, n: int) -> float:
    """Composite trapezoid for a vectorised function on ``n`` uniform intervals."""
    if n < 1:
        raise IntegrationError("n must be >= 1.")
    x = np.linspace(a, b, n + 1)
    return trapezoid(f(x), x)


def simpson_fn(f: Callable[[FloatArray], FloatArray], a: float, b: float, n: int) -> float:
    """Composite Simpson for a vectorised function on ``n`` (even) uniform intervals."""
    if n < 2 or n % 2:
        raise IntegrationError("n must be an even integer >= 2.")
    x = np.linspace(a, b, n + 1)
    return simpson(f(x), x)


def richardson_error(coarse: float, fine: float, order: int) -> float:
    """Richardson estimate of the error in ``fine`` when the step is halved: (fine-coarse)/(2^p-1)."""
    return (fine - coarse) / (2.0**order - 1.0)
