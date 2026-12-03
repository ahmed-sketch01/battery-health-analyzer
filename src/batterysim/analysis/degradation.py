r"""Degradation-curve modelling, threshold crossing, uncertainty and back-testing.

Trend models for SoH(x) (x = cycle, km or years), all fitted by least squares (Householder QR):

* ``linear``    : :math:`s(x) = c_0 + c_1 x`
* ``quadratic`` : :math:`s(x) = c_0 + c_1 x + c_2 x^2` (low degree only - never high-degree)
* ``power``     : :math:`1 - s(x) = a\,(x+1)^b`, fitted linearly in log space
  (:math:`\ln(1-s) = \ln a + b\ln(x+1)`), typical of SEI-driven fade (b ~ 0.5-1).

Data are first despiked with a running median (NASA cells show capacity "regeneration" jumps after
rest periods). The end-of-life threshold crossing solves :math:`g(x)=s(x)-s^*=0` with bisection,
Newton-Raphson (analytic derivative of the fitted model) and secant, and the three are compared.

Uncertainty: the crossing is recomputed over an ensemble of model choices, fitting windows
(most recent 50-100 % of the data) and residual-bootstrap replicates; we report the 10th/50th/90th
percentiles. Back-testing fits on the first part of the history only and scores predictions on
the held-out later part.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from batterysim.numerics import fitting, roots
from batterysim.numerics.errors import mae, max_abs, rmse

MODELS = ("linear", "quadratic", "power")


@dataclass
class DegradationFit:
    model: str
    params: np.ndarray
    rmse: float
    r2: float
    n_points: int
    x_range: tuple[float, float]

    def predict(self, x: np.ndarray | float) -> np.ndarray:
        xa = np.asarray(x, dtype=float)
        if self.model == "power":
            a, b = self.params
            return 1.0 - a * (xa + 1.0) ** b
        return fitting.polyval_asc(self.params, xa)

    def derivative(self, x: float) -> float:
        if self.model == "power":
            a, b = self.params
            return float(-a * b * (x + 1.0) ** (b - 1))
        c = self.params
        return float(sum(k * c[k] * x ** (k - 1) for k in range(1, c.size)))

    def formula(self) -> str:
        p = self.params
        if self.model == "power":
            return f"SoH(x) = 1 - {p[0]:.3e}·(x+1)^{p[1]:.3f}"
        terms = " + ".join(f"{c:.4e}·x^{k}" if k else f"{c:.4f}" for k, c in enumerate(p))
        return f"SoH(x) = {terms}"


def despike(soh: np.ndarray, window: int = 5) -> np.ndarray:
    """Running-median despiking (robust to regeneration spikes)."""
    return fitting.running_median(soh, window) if soh.size >= window else soh.copy()


def fit_degradation(x: np.ndarray, soh: np.ndarray, model: str = "linear") -> DegradationFit:
    """Least-squares fit of one trend model."""
    xa, ya = np.asarray(x, dtype=float), np.asarray(soh, dtype=float)
    if xa.size < 3:
        raise ValueError("Il faut au moins trois points pour ajuster une tendance de dégradation.")
    if model in ("linear", "quadratic"):
        deg = 1 if model == "linear" else 2
        if xa.size <= deg + 1:
            deg = 1
        params = fitting.polyfit_ls(xa, ya, deg)
    elif model == "power":
        fade = 1.0 - ya
        ok = fade > 1e-4
        if ok.sum() < 3:
            raise ValueError("Perte de capacité trop faible pour ajuster une loi puissance.")
        c = fitting.polyfit_ls(np.log(xa[ok] + 1.0), np.log(fade[ok]), 1)
        params = np.array([math.exp(c[0]), c[1]])
    else:
        raise ValueError(f"Modèle inconnu '{model}'.")
    fit = DegradationFit(model, params, 0.0, 0.0, int(xa.size), (float(xa.min()), float(xa.max())))
    pred = fit.predict(xa)
    fit.rmse = rmse(pred, ya)
    fit.r2 = fitting.r_squared(ya, pred)
    return fit


@dataclass
class CrossingResult:
    threshold: float
    x_cross: float | None
    status: str  # projected | reached_in_data | not_reached | already_below
    solvers: dict[str, roots.RootResult] = field(default_factory=dict)
    message: str = ""


def threshold_crossing(
    fit: DegradationFit,
    threshold: float = 0.8,
    x_from: float | None = None,
    horizon: float | None = None,
    tol: float = 1e-8,
) -> CrossingResult:
    """Solve fit(x) = threshold for x >= x_from with bisection, Newton and secant."""
    x0 = fit.x_range[1] if x_from is None else x_from
    span = max(fit.x_range[1] - fit.x_range[0], 1.0)
    x_hi = horizon if horizon is not None else x0 + 20 * span

    def g(x: float) -> float:
        return float(fit.predict(x)) - threshold

    if g(x0) <= 0:
        # already below: find where it crossed inside the data range
        br = roots.find_bracket(g, fit.x_range[0], x0, 400)
        if br is None:
            return CrossingResult(threshold, None, "already_below", message="Sous le seuil partout.")
        res = roots.bisection(g, *br, tol=tol)
        return CrossingResult(threshold, res.root, "reached_in_data", {"bisection": res})
    br = roots.find_bracket(g, x0, x_hi, 400)
    if br is None:
        return CrossingResult(
            threshold,
            None,
            "not_reached",
            message=f"La tendance n'atteint pas {threshold * 100:.0f} % avant x = {x_hi:.4g}.",
        )
    solvers = {
        "bisection": roots.bisection(g, br[0], br[1], tol=tol),
        "newton": roots.newton(g, x0, fit.derivative, tol=tol),
        "secant": roots.secant(g, x0, br[1], tol=tol),
    }
    best = solvers["bisection"]
    for s in solvers.values():  # prefer a converged fast method that agrees with bisection
        if s.converged and abs(s.root - best.root) < 1e-4 * max(1.0, abs(best.root)):
            best = s if s.iterations < best.iterations else best
    return CrossingResult(
        threshold,
        best.root if best.converged else None,
        "projected" if best.converged else "not_reached",
        solvers,
    )


def observed_crossing(x: np.ndarray, soh: np.ndarray, threshold: float = 0.8) -> float | None:
    """First crossing of the despiked *data* (piecewise linear) via bisection; None if not crossed."""
    s = despike(np.asarray(soh, float))
    below = np.flatnonzero(s <= threshold)
    if below.size == 0 or below[0] == 0:
        return None
    k = int(below[0])
    xa, xb, ya, yb = x[k - 1], x[k], s[k - 1], s[k]
    res = roots.bisection(lambda z: ya + (yb - ya) * (z - xa) / (xb - xa) - threshold, xa, xb)
    return res.root


@dataclass
class UncertaintyResult:
    p10: float
    p50: float
    p90: float
    samples: np.ndarray
    table: list[dict[str, object]]
    horizon: float
    fraction_not_reached: float


def crossing_uncertainty(
    x: np.ndarray,
    soh: np.ndarray,
    threshold: float = 0.8,
    models: tuple[str, ...] = MODELS,
    window_fracs: tuple[float, ...] = (0.5, 0.75, 1.0),
    n_boot: int = 40,
    horizon: float | None = None,
    seed: int = 0,
) -> UncertaintyResult:
    """Ensemble of crossings across models, fitting windows and residual bootstraps."""
    rng = np.random.default_rng(seed)
    xa, sa = np.asarray(x, float), despike(np.asarray(soh, float))
    span = max(xa[-1] - xa[0], 1.0)
    hz = horizon if horizon is not None else xa[-1] + 20 * span
    samples: list[float] = []
    table: list[dict[str, object]] = []
    for m in models:
        for w in window_fracs:
            k = max(5, int(round(w * xa.size)))
            xs, ys = xa[-k:], sa[-k:]
            try:
                fit = fit_degradation(xs, ys, m)
            except (ValueError, np.linalg.LinAlgError):
                continue
            cr = threshold_crossing(fit, threshold, xa[-1], hz)
            table.append(
                {
                    "model": m,
                    "window": f"last {w:.0%}",
                    "rmse": fit.rmse,
                    "crossing": cr.x_cross,
                    "status": cr.status,
                }
            )
            samples.append(cr.x_cross if cr.x_cross is not None else math.inf)
            resid = ys - fit.predict(xs)
            for _ in range(n_boot // max(1, len(window_fracs))):
                yb = fit.predict(xs) + rng.choice(resid, resid.size, replace=True)
                try:
                    fb = fit_degradation(xs, yb, m)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                g = threshold_crossing(fb, threshold, xa[-1], hz)
                samples.append(g.x_cross if g.x_cross is not None else math.inf)
    arr = np.array(samples) if samples else np.array([math.inf])
    finite_frac = float(np.mean(np.isfinite(arr)))
    capped = np.where(np.isfinite(arr), arr, hz)
    p10, p50, p90 = (float(np.percentile(capped, q)) for q in (10, 50, 90))
    return UncertaintyResult(p10, p50, p90, arr, table, float(hz), 1.0 - finite_frac)


def backtest(
    x: np.ndarray,
    soh: np.ndarray,
    train_fracs: tuple[float, ...] = (0.3, 0.5, 0.7),
    models: tuple[str, ...] = MODELS,
    threshold: float = 0.8,
) -> list[dict[str, object]]:
    """Fit on the first fraction of the history, score on the held-out remainder."""
    xa, sa = np.asarray(x, float), despike(np.asarray(soh, float))
    true_cross = observed_crossing(xa, np.asarray(soh, float), threshold)
    rows: list[dict[str, object]] = []
    for frac in train_fracs:
        k = int(round(frac * xa.size))
        if k < 5 or xa.size - k < 3:
            continue
        for m in models:
            try:
                fit = fit_degradation(xa[:k], sa[:k], m)
            except (ValueError, np.linalg.LinAlgError):
                continue
            pred = fit.predict(xa[k:])
            cr = threshold_crossing(fit, threshold, xa[k - 1])
            err = None
            if true_cross is not None and cr.x_cross is not None:
                err = cr.x_cross - true_cross
            rows.append(
                {
                    "train_fraction": frac,
                    "model": m,
                    "test_rmse": rmse(pred, sa[k:]),
                    "test_mae": mae(pred, sa[k:]),
                    "test_max_err": max_abs(pred, sa[k:]),
                    "pred_crossing": cr.x_cross,
                    "true_crossing": true_cross,
                    "crossing_error": err,
                }
            )
    return rows
