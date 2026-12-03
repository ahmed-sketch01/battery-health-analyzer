"""End-to-end Level-3 (raw time series) analysis of one battery."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import numpy as np

from batterysim.analysis import alignment, capacity, degradation, soh
from batterysim.models import Battery, HealthRecord


@dataclass
class RawAnalysis:
    battery_id: str
    source: str
    records: list[HealthRecord]
    capacity_check: list[dict[str, object]]
    method_comparison: dict[str, float]
    interpolation_holdout: dict[str, float]
    aligned: alignment.AlignedCurves | None
    fits: dict[str, degradation.DegradationFit]
    crossing: degradation.CrossingResult
    observed_crossing: float | None
    uncertainty: degradation.UncertaintyResult
    backtest: list[dict[str, object]]
    resistance_growth: float | None
    threshold: float
    best_model: str
    notes: list[str] = field(default_factory=list)

    @property
    def cycles(self) -> np.ndarray:
        return np.array([r.cycle_index for r in self.records], float)

    @property
    def soh(self) -> np.ndarray:
        return np.array([r.soh for r in self.records], float)


def analyze_battery(battery: Battery, threshold: float = 0.8, n_boot: int = 40) -> RawAnalysis:
    """Run capacity integration, SoH, alignment, trend fitting, root finding, UQ and back-test."""
    records = soh.health_records(battery)
    if len(records) < 6:
        raise ValueError("Il faut au moins 6 cycles de décharge pour analyser une tendance.")
    # cycle number along the discharge sequence (dataset indices count charge/impedance too)
    x = np.arange(1, len(records) + 1, dtype=float)
    for k, r in enumerate(records):
        r.cycle_index = k + 1
    s = np.array([r.soh for r in records])

    # integration vs dataset-recorded capacity and trapezoid vs Simpson
    check: list[dict[str, object]] = []
    diffs: list[float] = []
    dis = [c for c in battery.discharge_cycles() if c.series is not None]
    sample_idx = sorted(set(np.linspace(0, len(dis) - 1, min(8, len(dis))).round().astype(int)))
    for k in sample_idx:
        c = dis[k]
        cmp_ = capacity.compare_capacity_methods(c.series)  # type: ignore[arg-type]
        trap, simp = cmp_["trapezoid"].capacity_ah, cmp_["simpson_resampled"].capacity_ah
        diffs.append(abs(trap - simp))
        row: dict[str, object] = {
            "discharge_no": k + 1,
            "trapezoid_ah": trap,
            "simpson_ah": simp,
            "samples": cmp_["trapezoid"].n_samples,
        }
        if c.recorded_capacity is not None and np.isfinite(c.recorded_capacity):
            row["recorded_ah"] = c.recorded_capacity
            row["rel_err_vs_recorded"] = abs(trap - c.recorded_capacity) / c.recorded_capacity
        check.append(row)
    rel = [r["rel_err_vs_recorded"] for r in check if "rel_err_vs_recorded" in r]
    method_cmp = {
        "max_abs_trap_minus_simpson_ah": float(max(diffs)),
        "mean_rel_err_vs_recorded": float(np.mean(rel)) if rel else float("nan"),
    }

    holdout = alignment.holdout_interpolation_error(dis[0].series)  # type: ignore[arg-type]
    try:
        aligned = alignment.align_discharge_curves(battery, max_curves=12)
    except ValueError:
        aligned = None

    sd = degradation.despike(s)
    fits = {}
    for m in degradation.MODELS:
        with contextlib.suppress(ValueError, np.linalg.LinAlgError):  # model not applicable to this data
            fits[m] = degradation.fit_degradation(x, sd, m)
    # Model selection by out-of-sample (back-test) error, not in-sample fit: in-sample RMSE always
    # favours the more flexible model, which may extrapolate badly.
    bt = degradation.backtest(x, s, threshold=threshold)
    notes = []
    largest = max((r["train_fraction"] for r in bt), default=None)
    scores = {r["model"]: float(r["test_rmse"]) for r in bt if r["train_fraction"] == largest}
    scores = {m: v for m, v in scores.items() if m in fits}
    if scores:
        best_rmse = min(scores.values())
        admitted = tuple(m for m, v in scores.items() if v <= 2.5 * best_rmse)
        best = fits[min(scores, key=scores.get)]  # type: ignore[arg-type]
        rejected = sorted(set(scores) - set(admitted))
        if rejected:
            notes.append(
                f"Modèle(s) {', '.join(rejected)} exclu(s) de l'ensemble d'incertitude : "
                "erreur de back-test > 2,5 x celle du meilleur modèle."
            )
    else:
        admitted, best = tuple(fits), min(fits.values(), key=lambda f: f.rmse)
    crossing = degradation.threshold_crossing(best, threshold)
    obs = degradation.observed_crossing(x, s, threshold)
    unc = degradation.crossing_uncertainty(x, s, threshold, models=admitted, n_boot=n_boot)
    if battery.source == "synthetic":
        notes.append("Données de démonstration SYNTHÉTIQUES générées par le simulateur - ce ne sont pas des mesures.")
    if battery.source == "lab":
        notes.append(
            "Données de cellule 18650 de laboratoire. Les résultats de cellule ne représentent pas "
            "directement une batterie de VE."
        )
    return RawAnalysis(
        battery.id,
        battery.source,
        records,
        check,
        method_cmp,
        holdout,
        aligned,
        fits,
        crossing,
        obs,
        unc,
        bt,
        soh.resistance_growth(records),
        threshold,
        best.model,
        notes,
    )
