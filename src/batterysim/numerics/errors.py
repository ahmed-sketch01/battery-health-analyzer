"""Error metrics and convergence-order estimation."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def abs_error(approx: float, exact: float) -> float:
    """|approx - exact|."""
    return abs(approx - exact)


def rel_error(approx: float, exact: float) -> float:
    """|approx - exact| / |exact| (absolute error if exact == 0)."""
    return abs(approx - exact) / abs(exact) if exact != 0 else abs(approx)


def rmse(a: ArrayLike, b: ArrayLike) -> float:
    """Root-mean-square difference."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return float(np.sqrt(np.mean(d**2)))


def mae(a: ArrayLike, b: ArrayLike) -> float:
    """Mean absolute difference."""
    return float(np.mean(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def max_abs(a: ArrayLike, b: ArrayLike) -> float:
    """Maximum absolute difference."""
    return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def observed_order(steps: ArrayLike, errors: ArrayLike) -> float:
    """Least-squares slope of log(error) vs log(step): the empirical convergence order p."""
    h = np.log(np.asarray(steps, dtype=float))
    e = np.log(np.asarray(errors, dtype=float))
    slope = np.sum((h - h.mean()) * (e - e.mean())) / np.sum((h - h.mean()) ** 2)
    return float(slope)
