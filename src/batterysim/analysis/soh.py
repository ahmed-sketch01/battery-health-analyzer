r"""State of health and internal resistance from cycle data.

.. math:: \mathrm{SoH}_n = Q_n / Q_\mathrm{ref}

``Q_ref`` is the mean integrated capacity of the first ``n_ref`` discharge cycles (robust to a
single noisy first cycle), or the nominal capacity if requested.

Internal resistance (ohmic) from the instantaneous voltage drop when the load is applied:

.. math:: R_0 \approx \frac{V_\mathrm{rest} - V_\mathrm{loaded}}{|I_\mathrm{load}|}

If impedance cycles exist (NASA EIS: ``Re + Rct``), the most recent value before each discharge is
used instead and marked as measured.
"""

from __future__ import annotations

import numpy as np

from batterysim.analysis.capacity import discharge_capacity
from batterysim.models import Battery, HealthRecord, MeasurementSeries


def resistance_from_step(series: MeasurementSeries, threshold_a: float = 0.05) -> float | None:
    """Estimate R0 from the voltage step at load onset; None if no rest sample precedes the load."""
    loaded = np.flatnonzero(series.current < -threshold_a)
    if loaded.size == 0 or loaded[0] == 0:
        return None
    k = int(loaded[0])
    dv = series.voltage[k - 1] - series.voltage[k]
    di = abs(series.current[k] - series.current[k - 1])
    if di < threshold_a or dv <= 0:
        return None
    return float(dv / di)


def health_records(
    battery: Battery, method: str = "trapezoid", n_ref: int = 3, reference: str = "initial"
) -> list[HealthRecord]:
    """Compute capacity (by integration), SoH and resistance for every discharge cycle."""
    caps: list[tuple[int, float, float | None, float | None]] = []
    last_eis: float | None = None
    for c in battery.cycles:
        if c.type == "impedance" and c.resistance is not None:
            last_eis = c.resistance
        if c.type != "discharge" or c.series is None:
            continue
        try:
            cap = discharge_capacity(c.series, method).capacity_ah
        except ValueError:
            continue
        r = last_eis if last_eis is not None else resistance_from_step(c.series)
        caps.append((c.index, cap, r, c.recorded_capacity))
    if not caps:
        return []
    if reference == "nominal" and battery.nominal_capacity > 0:
        q_ref = battery.nominal_capacity
    else:
        q_ref = float(np.mean([x[1] for x in caps[:n_ref]]))
    return [HealthRecord(i, q, q / q_ref, r, rec) for i, q, r, rec in caps]


def resistance_growth(records: list[HealthRecord]) -> float | None:
    """Relative growth of resistance (last 5 vs first 5 available values); None if unavailable."""
    r = np.array([x.internal_resistance for x in records if x.internal_resistance is not None])
    if r.size < 4:
        return None
    k = min(5, r.size // 2)
    return float(np.median(r[-k:]) / np.median(r[:k]) - 1.0)
