r"""Root-finding methods implemented from scratch with full iteration diagnostics.

Bisection
    Requires a sign change on [a, b]. Each step halves the bracket:
    :math:`|x_k - x^*| \le (b-a)/2^{k+1}`. Linear convergence (rate 1/2), guaranteed for
    continuous f. Needs about :math:`\log_2((b-a)/tol)` iterations.

Newton-Raphson
    :math:`x_{k+1} = x_k - f(x_k)/f'(x_k)`. Quadratic convergence near a simple root
    (:math:`e_{k+1}\approx\frac{f''}{2f'}e_k^2`) but may diverge, cycle, or fail when
    :math:`f'(x_k)\approx0`. If no derivative is given a central finite difference is used.

Secant
    :math:`x_{k+1} = x_k - f(x_k)\frac{x_k-x_{k-1}}{f(x_k)-f(x_{k-1})}`. Superlinear convergence of
    order :math:`\phi\approx1.618`, one function evaluation per step, no derivative; same failure
    modes as Newton (flat secant, divergence).

All solvers return :class:`RootResult` instead of raising on non-convergence, so callers and the UI
can report the status (``converged``, ``max_iter``, ``invalid_bracket``, ``zero_derivative``,
``diverged``, ``non_finite``) gracefully.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

Scalar = Callable[[float], float]


@dataclass
class IterationRecord:
    """One solver iteration."""

    k: int
    x: float
    fx: float
    step: float
    bracket: tuple[float, float] | None = None


@dataclass
class RootResult:
    """Outcome of a root-finding run, including diagnostics."""

    method: str
    root: float
    converged: bool
    status: str
    iterations: int
    function_evals: int
    residual: float
    tol: float
    history: list[IterationRecord] = field(default_factory=list)
    message: str = ""
    runtime_s: float = 0.0

    def as_rows(self) -> list[dict[str, float | int | None]]:
        """History as plain dicts (for tables / reports)."""
        return [
            {
                "k": r.k,
                "x": r.x,
                "f(x)": r.fx,
                "step": r.step,
                "a": r.bracket[0] if r.bracket else None,
                "b": r.bracket[1] if r.bracket else None,
            }
            for r in self.history
        ]


class _Counted:
    def __init__(self, f: Scalar) -> None:
        self.f = f
        self.n = 0

    def __call__(self, x: float) -> float:
        self.n += 1
        return float(self.f(x))


def _finish(
    method: str,
    x: float,
    fx: float,
    ok: bool,
    status: str,
    hist: list[IterationRecord],
    f: _Counted,
    tol: float,
    t0: float,
    msg: str,
) -> RootResult:
    n_init = {"secant": 2}.get(method, 0 if method == "bisection" else 1)  # starting points in history
    return RootResult(
        method,
        x,
        ok,
        status,
        max(0, len(hist) - n_init),
        f.n,
        abs(fx) if math.isfinite(fx) else math.inf,
        tol,
        hist,
        msg,
        time.perf_counter() - t0,
    )


def bisection(f: Scalar, a: float, b: float, tol: float = 1e-10, max_iter: int = 200) -> RootResult:
    """Bisection on [a, b]. Stops when half-width < tol or f(mid) == 0."""
    t0 = time.perf_counter()
    fc = _Counted(f)
    fa, fb = fc(a), fc(b)
    hist: list[IterationRecord] = []
    if not (math.isfinite(fa) and math.isfinite(fb)):
        return _finish(
            "bisection",
            a,
            fa,
            False,
            "non_finite",
            hist,
            fc,
            tol,
            t0,
            "Function is not finite at the bracket ends.",
        )
    if fa == 0.0:
        return _finish("bisection", a, fa, True, "converged", hist, fc, tol, t0, "Root at left end.")
    if fb == 0.0:
        return _finish("bisection", b, fb, True, "converged", hist, fc, tol, t0, "Root at right end.")
    if fa * fb > 0:
        return _finish(
            "bisection",
            0.5 * (a + b),
            math.nan,
            False,
            "invalid_bracket",
            hist,
            fc,
            tol,
            t0,
            f"No sign change on [{a:g}, {b:g}]: f(a)={fa:.3g}, f(b)={fb:.3g}.",
        )
    lo, hi = a, b
    mid, fm = 0.5 * (lo + hi), math.nan
    for k in range(1, max_iter + 1):
        mid = 0.5 * (lo + hi)
        fm = fc(mid)
        hist.append(IterationRecord(k, mid, fm, 0.5 * (hi - lo), (lo, hi)))
        if fm == 0.0 or 0.5 * (hi - lo) < tol:
            return _finish(
                "bisection",
                mid,
                fm,
                True,
                "converged",
                hist,
                fc,
                tol,
                t0,
                f"Bracket half-width below {tol:g}.",
            )
        if fa * fm < 0:
            hi = mid
        else:
            lo, fa = mid, fm
    return _finish(
        "bisection", mid, fm, False, "max_iter", hist, fc, tol, t0, f"Reached {max_iter} iterations."
    )


def newton(
    f: Scalar,
    x0: float,
    df: Scalar | None = None,
    tol: float = 1e-10,
    max_iter: int = 50,
    fd_step: float = 1e-6,
    divergence_limit: float = 1e12,
) -> RootResult:
    """Newton-Raphson from ``x0``. Converged when |step| < tol*(1+|x|) and |f| is small."""
    t0 = time.perf_counter()
    fc = _Counted(f)
    method = "newton" if df is not None else "newton_fd"

    def deriv(x: float) -> float:
        if df is not None:
            return float(df(x))
        h = fd_step * max(1.0, abs(x))
        return (fc(x + h) - fc(x - h)) / (2 * h)

    x = float(x0)
    fx = fc(x)
    hist: list[IterationRecord] = [IterationRecord(0, x, fx, 0.0)]
    for k in range(1, max_iter + 1):
        if not math.isfinite(fx):
            return _finish(method, x, fx, False, "non_finite", hist, fc, tol, t0, "f(x) became non-finite.")
        d = deriv(x)
        if not math.isfinite(d) or abs(d) < 1e-14:
            return _finish(
                method,
                x,
                fx,
                False,
                "zero_derivative",
                hist,
                fc,
                tol,
                t0,
                f"Derivative ~0 at x={x:.6g}; Newton step undefined.",
            )
        step = -fx / d
        x = x + step
        fx = fc(x)
        hist.append(IterationRecord(k, x, fx, step))
        if abs(x) > divergence_limit or not math.isfinite(x):
            return _finish(method, x, fx, False, "diverged", hist, fc, tol, t0, "Iterates diverged.")
        if abs(step) < tol * (1 + abs(x)):
            return _finish(
                method, x, fx, True, "converged", hist, fc, tol, t0, f"Step size below {tol:g} (relative)."
            )
    return _finish(method, x, fx, False, "max_iter", hist, fc, tol, t0, f"Reached {max_iter} iterations.")


def secant(
    f: Scalar, x0: float, x1: float, tol: float = 1e-10, max_iter: int = 100, divergence_limit: float = 1e12
) -> RootResult:
    """Secant method from starting points ``x0`` and ``x1``."""
    t0 = time.perf_counter()
    fc = _Counted(f)
    xa, xb = float(x0), float(x1)
    fa, fb = fc(xa), fc(xb)
    hist = [IterationRecord(0, xa, fa, 0.0), IterationRecord(1, xb, fb, xb - xa)]
    for k in range(2, max_iter + 2):
        if not (math.isfinite(fa) and math.isfinite(fb)):
            return _finish(
                "secant", xb, fb, False, "non_finite", hist, fc, tol, t0, "f(x) became non-finite."
            )
        denom = fb - fa
        if abs(denom) < 1e-300 or abs(denom) < 1e-14 * max(abs(fa), abs(fb), 1e-300):
            ok = abs(fb) < tol
            return _finish(
                "secant",
                xb,
                fb,
                ok,
                "converged" if ok else "zero_derivative",
                hist,
                fc,
                tol,
                t0,
                "Secant slope vanished." if not ok else "f(x) ~ 0.",
            )
        step = -fb * (xb - xa) / denom
        xa, fa = xb, fb
        xb = xb + step
        fb = fc(xb)
        hist.append(IterationRecord(k, xb, fb, step))
        if abs(xb) > divergence_limit or not math.isfinite(xb):
            return _finish("secant", xb, fb, False, "diverged", hist, fc, tol, t0, "Iterates diverged.")
        if abs(step) < tol * (1 + abs(xb)):
            return _finish(
                "secant", xb, fb, True, "converged", hist, fc, tol, t0, f"Step size below {tol:g} (relative)."
            )
    return _finish("secant", xb, fb, False, "max_iter", hist, fc, tol, t0, f"Reached {max_iter} iterations.")


def find_bracket(f: Scalar, a: float, b: float, n: int = 200) -> tuple[float, float] | None:
    """Scan [a, b] on ``n`` sub-intervals for the first sign change; None if absent."""
    xs = [a + (b - a) * i / n for i in range(n + 1)]
    prev_x, prev_f = xs[0], f(xs[0])
    for x in xs[1:]:
        fx = f(x)
        if math.isfinite(prev_f) and math.isfinite(fx) and prev_f * fx <= 0:
            return (prev_x, x)
        prev_x, prev_f = x, fx
    return None


def compare_solvers(
    f: Scalar, a: float, b: float, df: Scalar | None = None, tol: float = 1e-10
) -> dict[str, RootResult]:
    """Run bisection on [a,b], Newton from the midpoint, and secant from (a, b)."""
    return {
        "bisection": bisection(f, a, b, tol=tol),
        "newton": newton(f, 0.5 * (a + b), df=df, tol=tol),
        "secant": secant(f, a, b, tol=tol),
    }
