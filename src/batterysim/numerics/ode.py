r"""Explicit time stepping for initial value problems y' = f(t, y), y(t0) = y0.

Forward Euler
    :math:`y_{n+1} = y_n + h f(t_n, y_n)`. Global error O(h). Stable for the linear test
    equation :math:`y'=\lambda y` only when :math:`|1+h\lambda|\le1`, i.e. :math:`h\le 2/|\lambda|`
    for real negative :math:`\lambda`.

Classical Runge-Kutta (RK4)
    :math:`k_1=f(t_n,y_n)`, :math:`k_2=f(t_n+h/2, y_n+hk_1/2)`, :math:`k_3=f(t_n+h/2, y_n+hk_2/2)`,
    :math:`k_4=f(t_n+h, y_n+hk_3)`, :math:`y_{n+1}=y_n+\frac h6(k_1+2k_2+2k_3+k_4)`.
    Global error O(h^4); stability interval on the negative real axis about :math:`h|\lambda|\le2.785`.

Why explicit methods suit this project: the battery ODEs (equivalent-circuit electrical model,
lumped thermal balance, semi-empirical aging) are low-dimensional and only mildly stiff. Their
fastest time constant is the RC pair (tens of seconds), so a 1 s step keeps both methods well
inside their stability regions while staying cheap. Implicit methods would only pay off for much
stiffer models (e.g. full electrochemical PDEs, out of scope).

An optional ``project`` callback is applied after each step to enforce physical constraints
(e.g. clipping SoC to [0, 1]); any clipping is counted and reported, never silent.
An optional ``stop`` callback ends integration early (e.g. cut-off voltage reached).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
RHS = Callable[[float, FloatArray], FloatArray]


@dataclass
class ODEResult:
    """Solution trajectory and diagnostics."""

    t: FloatArray
    y: FloatArray  # shape (n_steps + 1, n_states)
    method: str
    h: float
    n_rhs_evals: int
    stopped_early: bool = False
    projections: int = 0
    notes: list[str] = field(default_factory=list)


def euler_step(f: RHS, t: float, y: FloatArray, h: float) -> FloatArray:
    """One forward Euler step."""
    return y + h * f(t, y)


def rk4_step(f: RHS, t: float, y: FloatArray, h: float) -> FloatArray:
    """One classical RK4 step."""
    k1 = f(t, y)
    k2 = f(t + 0.5 * h, y + 0.5 * h * k1)
    k3 = f(t + 0.5 * h, y + 0.5 * h * k2)
    k4 = f(t + h, y + h * k3)
    return y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


_STEPPERS = {"euler": (euler_step, 1), "rk4": (rk4_step, 4)}


def solve_ivp_fixed(
    f: RHS,
    t_span: tuple[float, float],
    y0: ArrayLike,
    h: float,
    method: str = "rk4",
    project: Callable[[FloatArray], FloatArray] | None = None,
    stop: Callable[[float, FloatArray], bool] | None = None,
) -> ODEResult:
    """Integrate with a fixed step ``h`` from t_span[0] to t_span[1] (last step shortened)."""
    if method not in _STEPPERS:
        raise ValueError(f"Méthode inconnue '{method}' (utilisez 'euler' ou 'rk4').")
    if h <= 0:
        raise ValueError("Le pas h doit être positif.")
    step, evals_per_step = _STEPPERS[method]
    t0, t1 = float(t_span[0]), float(t_span[1])
    n = int(np.ceil((t1 - t0) / h - 1e-12))
    ts = [t0]
    ys = [np.atleast_1d(np.asarray(y0, dtype=float)).copy()]
    projections = 0
    stopped = False
    t, y = t0, ys[0]
    for _ in range(n):
        hk = min(h, t1 - t)
        y_new = step(f, t, y, hk)
        if project is not None:
            y_proj = project(y_new)
            if not np.array_equal(y_proj, y_new):
                projections += 1
            y_new = y_proj
        t = t + hk
        ts.append(t)
        ys.append(y_new)
        y = y_new
        if not np.all(np.isfinite(y)):
            break
        if stop is not None and stop(t, y):
            stopped = True
            break
    notes = []
    if projections:
        notes.append(f"Projection sur les contraintes physiques appliquée à {projections} pas.")
    return ODEResult(
        np.array(ts), np.vstack(ys), method, h, (len(ts) - 1) * evals_per_step, stopped, projections, notes
    )


def forward_euler(f: RHS, t_span: tuple[float, float], y0: ArrayLike, h: float, **kw: object) -> ODEResult:
    """Forward Euler wrapper around :func:`solve_ivp_fixed`."""
    return solve_ivp_fixed(f, t_span, y0, h, "euler", **kw)  # type: ignore[arg-type]


def rk4(f: RHS, t_span: tuple[float, float], y0: ArrayLike, h: float, **kw: object) -> ODEResult:
    """RK4 wrapper around :func:`solve_ivp_fixed`."""
    return solve_ivp_fixed(f, t_span, y0, h, "rk4", **kw)  # type: ignore[arg-type]
