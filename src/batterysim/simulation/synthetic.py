"""Synthetic aged-cell generator (fallback / demo data when real datasets are absent).

Produces a NASA-PCoE-like 18650 cell history: constant-current 2 A discharges at 24 C to 2.7 V,
with capacity fade from a cycle-domain aging ODE (solved with RK4), random capacity
"regeneration" after rests, resistance growth, irregular sampling and sensor noise. Every cycle is
simulated with the electrical + thermal model (RK4). The battery is tagged ``source="synthetic"``
and must never be presented as measured data.
"""

from __future__ import annotations

import numpy as np

from batterysim.models import Battery, Cycle, MeasurementSeries
from batterysim.numerics.ode import rk4
from batterysim.simulation.electrical import CellParams, simulate


def fade_curve(n_cycles: int, k: float = 1.9e-3, l_s: float = 1.2, seed: int = 0) -> np.ndarray:
    """Capacity-loss fraction per cycle: dL/dn = k (1 + 0.3 n/N) / (1 + L/L_s) + regeneration jumps."""
    rng = np.random.default_rng(seed)
    res = rk4(lambda n, L: k * (1 + 0.3 * n / n_cycles) / (1 + L / l_s), (0, n_cycles - 1), [0.0], 1.0)
    loss = res.y[:, 0].copy()
    regen = np.zeros(n_cycles)
    for start in rng.choice(np.arange(10, n_cycles - 5), size=max(1, n_cycles // 30), replace=False):
        jump = rng.uniform(0.01, 0.025)
        decay = np.exp(-np.arange(n_cycles - start) / 3.0)
        regen[start:] += jump * decay
    return np.clip(loss - regen, 0, 0.95)


def generate_synthetic_cell(
    n_cycles: int = 120,
    seed: int = 7,
    h: float = 10.0,
    base: CellParams | None = None,
    current_a: float = 2.0,
    ambient_c: float = 24.0,
    cell_id: str = "SYN-01",
    fade_rate: float = 1.9e-3,
) -> Battery:
    """Generate a synthetic cell with ``n_cycles`` discharge cycles.

    ``fade_rate`` 1.9e-3 runs past 80 % SoH within ~100 cycles (run-to-failure, for back-testing);
    1.2e-3 stops near 85 % (for forward projection demos).
    """
    rng = np.random.default_rng(seed)
    p0 = base or CellParams(capacity_ah=1.86)
    loss = fade_curve(n_cycles, k=fade_rate, seed=seed)
    cycles: list[Cycle] = []
    t_clock = 0.0
    for n in range(n_cycles):
        p = p0.aged(float(loss[n]))
        sim = simulate(p, current_a, t_end=4 * 3600, h=h, method="rk4", t_amb_c=ambient_c)
        # prepend 30 s of rest so the load step (resistance) is observable
        t_rest = np.array([0.0, 10.0, 20.0])
        t = np.concatenate((t_rest, sim.time + 30.0))
        v = np.concatenate((np.full(3, sim.voltage[0] + current_a * p.r0), sim.voltage))
        i = np.concatenate((np.zeros(3), -sim.current))
        temp = np.concatenate((np.full(3, ambient_c), sim.temperature_c))
        # irregular sampling: drop ~35 % of interior samples, keep rest + endpoints
        keep = rng.random(t.size) > 0.35
        keep[:4] = True
        keep[-1] = True
        t, v, i, temp = t[keep], v[keep], i[keep], temp[keep]
        v = v + rng.normal(0, 0.002, v.size)
        i = np.where(i != 0, i + rng.normal(0, 0.005, i.size), i)
        temp = temp + rng.normal(0, 0.1, temp.size)
        series = MeasurementSeries(t, v, i, temp)
        cycles.append(Cycle(n, "discharge", ambient_c, t_clock, series, recorded_capacity=sim.delivered_ah))
        t_clock += 6 * 3600
    return Battery(cell_id, "Li-ion 18650 (synthetic, NASA-like)", 2.0, 0.0, "synthetic", "Ah", cycles)
