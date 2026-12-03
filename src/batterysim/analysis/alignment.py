"""Discharge-curve alignment across ages by piecewise interpolation.

Each discharge curve is re-parameterised by delivered charge q(t) = cumulative trapezoid of -I,
then voltage is interpolated onto a common grid. Two grids are offered:

* ``normalized``: depth of discharge q/Q in [0, 1] (compares curve *shape*),
* ``absolute``: q in Ah up to the smallest capacity (shows lost capacity as a shift).

Piecewise interpolation (PCHIP by default) is used deliberately: a global polynomial through
hundreds of noisy samples would oscillate wildly (Runge / noise amplification).
:func:`holdout_interpolation_error` quantifies interpolation accuracy on the real data by removing
every other sample and predicting it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from batterysim.analysis.capacity import loaded_segment
from batterysim.models import Battery, MeasurementSeries
from batterysim.numerics import integration as quad
from batterysim.numerics import interpolation as interp


@dataclass
class AlignedCurves:
    grid: np.ndarray
    voltages: np.ndarray  # (n_cycles, n_grid)
    cycle_indices: list[int]
    grid_kind: str
    method: str


def voltage_vs_charge(series: MeasurementSeries) -> tuple[np.ndarray, np.ndarray]:
    """Return (q [Ah], V) over the loaded segment, with strictly increasing q."""
    seg = loaded_segment(series)
    t, i, v = series.time[seg], -series.current[seg], series.voltage[seg]
    keep = np.concatenate(([True], np.diff(t) > 0))
    t, i, v = t[keep], i[keep], v[keep]
    q = quad.cumulative_trapezoid(i, t) / 3600.0
    mono = np.concatenate(([True], np.diff(q) > 1e-12))
    return q[mono], v[mono]


def align_discharge_curves(
    battery: Battery,
    n_grid: int = 200,
    grid_kind: str = "normalized",
    method: str = "pchip",
    max_curves: int | None = None,
) -> AlignedCurves:
    """Interpolate all discharge curves onto a common grid."""
    cycles = [c for c in battery.discharge_cycles() if c.series is not None]
    if max_curves and len(cycles) > max_curves:
        pick = np.unique(np.linspace(0, len(cycles) - 1, max_curves).round().astype(int))
        cycles = [cycles[k] for k in pick]
    curves = [voltage_vs_charge(c.series) for c in cycles]  # type: ignore[arg-type]
    if grid_kind == "normalized":
        grid = np.linspace(0, 1, n_grid)
        volts = [interp.interpolate(q / q[-1], v, grid, method) for q, v in curves]
    else:
        q_max = min(q[-1] for q, _ in curves)
        grid = np.linspace(0, q_max, n_grid)
        volts = [interp.interpolate(q, v, grid, method) for q, v in curves]
    return AlignedCurves(grid, np.vstack(volts), [c.index for c in cycles], grid_kind, method)


def holdout_interpolation_error(series: MeasurementSeries) -> dict[str, float]:
    """Max/RMS error predicting held-out (odd) samples from even samples, per method (in V)."""
    q, v = voltage_vs_charge(series)
    q_tr, v_tr, q_te, v_te = q[::2], v[::2], q[1::2], v[1::2]
    inside = (q_te > q_tr[0]) & (q_te < q_tr[-1])
    out: dict[str, float] = {}
    for m in ("linear", "pchip", "spline"):
        pred = interp.interpolate(q_tr, v_tr, q_te[inside], m)
        out[f"{m}_rms_v"] = float(np.sqrt(np.mean((pred - v_te[inside]) ** 2)))
        out[f"{m}_max_v"] = float(np.max(np.abs(pred - v_te[inside])))
    return out
