"""Scenario simulation with uncertainty ensembles (UI-agnostic)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from batterysim.models import Range, ScenarioResult, UsageProfile
from batterysim.simulation.aging import AgingParams, project, years_to_threshold


def ensemble_inputs(
    soh_low: float, soh_mid: float, soh_high: float, n: int = 40, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Starting SoH (triangular within band) and lognormal rate multipliers (sigma 0.25)."""
    rng = np.random.default_rng(seed)
    lo, hi = min(soh_low, soh_mid), max(soh_high, soh_mid)
    soh0 = rng.triangular(lo, soh_mid, hi, n) if hi > lo else np.full(n, soh_mid)
    soh0[0] = soh_mid
    s_cal = np.exp(rng.normal(0, 0.25, n))
    s_cyc = np.exp(rng.normal(0, 0.25, n))
    s_cal[0] = s_cyc[0] = 1.0
    return soh0, s_cal, s_cyc


def run_scenario(
    name: str,
    description: str,
    usage: UsageProfile,
    pack_kwh: float,
    soh_band: tuple[float, float, float],
    threshold: float = 0.8,
    years: float = 25.0,
    n: int = 40,
    method: str = "rk4",
    p: AgingParams | None = None,
) -> ScenarioResult:
    """Project an ensemble and summarise years/km to ``threshold`` as a P10-P50-P90 range."""
    soh0, s_cal, s_cyc = ensemble_inputs(*soh_band, n=n)
    pr = project(usage, pack_kwh, soh0, years=years, method=method, p=p, scale_cal=s_cal, scale_cyc=s_cyc)
    yrs = []
    for k in range(pr.soh.shape[1]):
        y = years_to_threshold(pr.t_years, pr.soh[:, k], threshold)
        yrs.append(years if y is None else y)
    arr = np.array(yrs)
    p10, p50, p90 = (float(np.percentile(arr, q)) for q in (10, 50, 90))
    km_yr = usage.km_per_week * 52.18
    step = max(1, len(pr.t_years) // 120)
    return ScenarioResult(
        name,
        description,
        Range(p10, p50, p90, "years"),
        Range(p10 * km_yr, p50 * km_yr, p90 * km_yr, "km"),
        pr.t_years[::step].tolist(),
        pr.percentile(50)[::step].tolist(),
        pr.percentile(10)[::step].tolist(),
        pr.percentile(90)[::step].tolist(),
    )


def habit_variants(base: UsageProfile) -> dict[str, tuple[str, UsageProfile]]:
    """Alternative habits to compare against the current profile (Person A)."""
    lo, hi = base.soc_window
    return {
        "Recharge plus douce": (
            "Charger à 80 % au quotidien et réserver la recharge rapide aux voyages.",
            replace(
                base,
                soc_window=(max(lo, 0.2), min(hi, 0.8)),
                fast_charge_share=min(base.fast_charge_share, 0.05),
            ),
        ),
        "Moins de recharge rapide": (
            "Diviser par deux la part de recharge rapide (DC).",
            replace(base, fast_charge_share=base.fast_charge_share / 2),
        ),
        "Limite de charge plus basse": (
            "Régler la limite de charge quotidienne à 80 % au lieu de plus.",
            replace(base, soc_window=(lo, min(hi, 0.8))),
        ),
        "Éviter les décharges profondes": (
            "Brancher avant de descendre sous 20 %.",
            replace(base, soc_window=(max(lo, 0.2), hi)),
        ),
        "Garer à l'ombre / au garage": (
            "Garder la voiture au frais quand elle est garée par forte chaleur.",
            replace(base, climate="temperate" if base.climate == "hot" else base.climate),
        ),
    }
