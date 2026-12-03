r"""Capacity from measured current by numerical integration.

Delivered charge during a discharge:

.. math:: Q = \frac{1}{3600}\int_{t_s}^{t_e} -I(t)\,dt\quad[\mathrm{Ah}],\qquad I<0 \text{ while discharging}

``t_s``/``t_e`` bound the loaded segment (|I| above a small threshold). Sampling in lab and vehicle
logs is irregular, so the trapezoidal rule (non-uniform steps) is the primary estimator; Simpson
is applied after documented PCHIP resampling as a cross-check.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from batterysim.models import MeasurementSeries
from batterysim.numerics import integration as quad


@dataclass
class CapacityResult:
    capacity_ah: float
    method: str
    n_samples: int
    t_start: float
    t_end: float
    error_estimate_ah: float | None = None
    notes: list[str] = field(default_factory=list)


def loaded_segment(series: MeasurementSeries, threshold_a: float = 0.05) -> slice:
    """Index slice covering the discharge (first to last sample with I < -threshold)."""
    idx = np.flatnonzero(series.current < -threshold_a)
    if idx.size < 2:
        raise ValueError("Aucun segment de décharge trouvé (le courant ne passe jamais sous -seuil).")
    return slice(int(idx[0]), int(idx[-1]) + 1)


def discharge_capacity(
    series: MeasurementSeries, method: str = "trapezoid", threshold_a: float = 0.05
) -> CapacityResult:
    """Integrate -I dt over the loaded segment. ``method``: trapezoid | simpson_resampled | auto."""
    seg = loaded_segment(series, threshold_a)
    t = series.time[seg]
    i = -series.current[seg]
    # drop duplicate timestamps (logger artefacts) to keep x strictly increasing
    keep = np.concatenate(([True], np.diff(t) > 0))
    t, i = t[keep], i[keep]
    res = quad.integrate_samples(i, t, method=method)
    notes = list(res.notes)
    if not quad.is_uniform(t, rtol=1e-3):
        dt = np.diff(t)
        notes.append(f"Échantillonnage irrégulier : dt de {dt.min():.2f} s à {dt.max():.2f} s.")
    err = res.error_estimate / 3600 if res.error_estimate is not None else None
    return CapacityResult(res.value / 3600.0, res.method, int(t.size), float(t[0]), float(t[-1]), err, notes)


def compare_capacity_methods(series: MeasurementSeries) -> dict[str, CapacityResult]:
    """Trapezoid (raw) vs Simpson (PCHIP-resampled) on the same discharge."""
    return {m: discharge_capacity(series, m) for m in ("trapezoid", "simpson_resampled")}
