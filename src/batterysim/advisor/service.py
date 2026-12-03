"""Service layer: build a :class:`HealthReport` for each input level (UI-agnostic facade).

Every number shown on screen or exported comes from the returned ``HealthReport``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from batterysim.advisor.buyer import buyer_verdict
from batterysim.advisor.owner import rank_habits
from batterysim.analysis import degradation
from batterysim.analysis.pipeline import RawAnalysis, analyze_battery
from batterysim.data.diagnostic import DiagnosticReading
from batterysim.data.reference import A_CAL, A_KM, expected_soh
from batterysim.models import (
    Battery,
    Finding,
    HealthReport,
    MethodNote,
    Range,
    ScenarioResult,
    UsageProfile,
    VehicleInfo,
)
from batterysim.simulation import aging
from batterysim.simulation.scenarios import habit_variants, run_scenario

THRESHOLD = 0.8

COMMON_ASSUMPTIONS = [
    "End of life is defined here as 80% State of Health (SoH); many cars remain usable below that.",
    "Aging model: semi-empirical calendar + cycle fade with Arrhenius temperature dependence, calibrated "
    "to published fleet averages (~1.8%/year); not specific to your car's make or cell chemistry.",
    "Battery temperature assumed halfway between outside air and 25 C (thermally managed pack).",
    "Future habits are assumed to stay as entered.",
    "Projected ranges are 10th-90th percentiles of an ensemble that varies starting health and aging "
    "rates (+/-25%). They are estimates, not guarantees.",
]


def condition_label(soh: float) -> str:
    if soh >= 0.95:
        return "Excellent condition"
    if soh >= 0.88:
        return "Good condition"
    if soh >= 0.80:
        return "Fair condition"
    return "Worn - below 80%"


def _scenarios(
    vehicle: VehicleInfo, usage: UsageProfile, band: tuple[float, float, float], persona: str
) -> tuple[ScenarioResult, list[ScenarioResult], list[dict[str, object]]]:
    base = run_scenario("Current habits", "Your habits as entered.", usage, vehicle.battery_kwh, band)
    variants = []
    for name, (desc, u) in habit_variants(usage).items():
        if u == usage:
            continue
        variants.append(run_scenario(name, desc, u, vehicle.battery_kwh, band))
    ranking = rank_habits(base, variants) if persona == "owner" else []
    return base, variants, ranking


def _ode_method_note(vehicle: VehicleInfo, usage: UsageProfile, soh0: float) -> MethodNote:
    ref = aging.project(usage, vehicle.battery_kwh, soh0, years=10, h_days=0.5, method="rk4").soh[-1, 0]
    rows = []
    for m in ("euler", "rk4"):
        for h in (30.0, 7.0, 1.0):
            v = aging.project(usage, vehicle.battery_kwh, soh0, years=10, h_days=h, method=m).soh[-1, 0]
            rows.append(
                {
                    "method": m,
                    "step_days": h,
                    "SoH_after_10y_%": round(100 * v, 5),
                    "abs_error_vs_ref": abs(v - ref),
                }
            )
    return MethodNote(
        "Aging projection",
        "RK4 (h = 7 days) with Forward Euler comparison",
        "dL/dt = f_T(T(t)) (k_cal f_SoC + k_cyc f_fast f_DoD N_FEC) / (1 + L/L_s),  SoH = 1 - L",
        "The capacity-loss ODE has a seasonal (time-varying) temperature term, so it is integrated "
        "numerically. The whole uncertainty ensemble is one vector state. Reference solution: RK4 with "
        "h = 0.5 day. Euler's error shrinks ~linearly with h, RK4's ~h^4.",
        f"RK4 at h = 7 d: |error| ~ {rows[4]['abs_error_vs_ref']:.1e} in SoH after 10 years.",
        "model",
        rows,
    )


def _root_note(scn: ScenarioResult) -> MethodNote:
    t = np.array(scn.t_years)
    s = np.array(scn.soh_central)
    rows: list[dict[str, object]] = []
    if s[0] > THRESHOLD and s.min() <= THRESHOLD:
        from batterysim.numerics import roots
        from batterysim.numerics.interpolation import pchip_eval

        def g(x: float) -> float:
            return float(pchip_eval(t, s, [x])[0]) - THRESHOLD

        k = int(np.flatnonzero(s <= THRESHOLD)[0])
        res = roots.compare_solvers(g, float(t[k - 1]), float(t[k]), tol=1e-9)
        for name, r in res.items():
            rows.append(
                {
                    "solver": name,
                    "root_years": r.root,
                    "iterations": r.iterations,
                    "f_evals": r.function_evals,
                    "residual": r.residual,
                    "status": r.status,
                }
            )
    return MethodNote(
        "Time until 80% SoH",
        "Root finding on the projected SoH curve",
        "Solve g(t) = SoH(t) - 0.80 = 0",
        "The median projected curve is interpolated piecewise (PCHIP - no overshoot) and the crossing is "
        "found with bisection, Newton (finite-difference derivative) and secant; all three must agree.",
        "Solver tolerance 1e-9 years; the uncertainty of the answer is dominated by the model, not the solver.",
        "model",
        rows,
    )


def _common_report(
    vehicle: VehicleInfo,
    usage: UsageProfile,
    band: tuple[float, float, float],
    persona: str,
    level: int,
    confidence: str,
) -> HealthReport:
    base, variants, ranking = _scenarios(vehicle, usage, band, persona)
    lo, mid, hi = band
    soh = Range(lo, mid, hi, "fraction")
    r_inc = aging.resistance_increase(mid)
    km_yr = usage.km_per_week * 52.18
    yr = base.years_to_80
    years_txt = f"{yr.low:.1f} - {yr.high:.1f} years" if yr.high < 24.9 else f"more than {yr.low:.0f} years"
    rep = HealthReport(
        soh=soh,
        remaining_life_range=yr,
        remaining_km_range=base.km_to_80,
        confidence=confidence,  # type: ignore[arg-type]
        input_level=level,
        persona=persona,  # type: ignore[arg-type]
        headline=f"{condition_label(mid)}: about {mid:.0%} of original capacity",
        meaning=(
            f"Your battery should keep working well for a long time. At your current habits it is "
            f"estimated to reach 80% health in roughly {years_txt}."
            if mid >= 0.8
            else "The battery has lost more than 20% of its capacity; range is noticeably reduced."
        ),
        vehicle=vehicle,
        usage=usage,
    )
    rep.metrics = {
        "capacity_retained_pct": (lo * 100, mid * 100, hi * 100),
        "usable_kwh_estimate": mid * vehicle.battery_kwh,
        "resistance_increase_pct": 100 * r_inc,
        "age_years": vehicle.age_years,
        "mileage_km": vehicle.mileage_km,
        "km_per_year": km_yr,
        "condition": condition_label(mid),
    }
    rep.scenarios = [base, *variants]
    rep.habit_ranking = ranking
    rep.findings.append(
        Finding(
            f"Internal resistance estimated about {100 * r_inc:.0f}% higher than new (model-based; not measured). "
            "Higher resistance mainly reduces peak power and fast-charge speed.",
            "model",
        )
    )
    if ranking and float(ranking[0]["years_gained"]) > 0.25:  # type: ignore[arg-type]
        rep.recommendations.append(str(ranking[0]["text"]))
    rep.recommendations += [
        "Day to day, keep the charge between about 20% and 80%; charge to 100% before long trips.",
        "Avoid leaving the car parked at a very high charge in hot weather.",
    ]
    if usage.fast_charge_share > 0.3:
        rep.recommendations.append(
            "Fast charging is fine on trips; using home/AC charging day-to-day reduces stress."
        )
    rep.methods += [_ode_method_note(vehicle, usage, mid), _root_note(base)]
    rep.assumptions = list(COMMON_ASSUMPTIONS)
    if persona == "buyer":
        rep.buyer_verdict = buyer_verdict(
            soh, vehicle.age_years, vehicle.mileage_km, usage.climate, usage.fast_charge_share, level
        )
        v = rep.buyer_verdict["verdict"]
        rep.headline = f"Battery health looks {v} for its age and mileage"
        rep.meaning = (
            f"Estimated {mid:.0%} of original capacity (range {lo:.0%}-{hi:.0%}); "
            f"expected around {rep.buyer_verdict['expected']:.0f}% for this age and mileage."
        )
    return rep


def _reference_note(vehicle: VehicleInfo, usage: UsageProfile) -> MethodNote:
    ref = expected_soh(vehicle.age_years, vehicle.mileage_km, usage.climate, usage.fast_charge_share)
    return MethodNote(
        "Current health (Level 1)",
        "Reference fleet curve (no measurement of your battery)",
        f"SoH = 100 - {A_CAL}·age·k_climate - {A_KM}·(km/10,000)·k_fast  (+/- (1.5 + 0.6·age) points)",
        "Smooth curve fitted to published fleet averages (Geotab 2020/2024; see Data sources). "
        "It describes a typical car, not yours.",
        f"Band {ref.low:.1f}-{ref.high:.1f}% reflects fleet scatter.",
        "reference",
    )


def analyze_simple(vehicle: VehicleInfo, usage: UsageProfile, persona: str = "owner") -> HealthReport:
    """Level 1: age, mileage, battery size, habits, climate."""
    usage.validate()
    ref = expected_soh(vehicle.age_years, vehicle.mileage_km, usage.climate, usage.fast_charge_share)
    band = (ref.low / 100, ref.expected / 100, ref.high / 100)
    rep = _common_report(vehicle, usage, band, persona, 1, "Indicative")
    rep.methods.insert(0, _reference_note(vehicle, usage))
    rep.findings.insert(
        0,
        Finding(
            f"Estimated health about {ref.expected:.0f}% (likely {ref.low:.0f}-{ref.high:.0f}%), based on typical "
            "cars of the same age and mileage - your battery itself was not measured.",
            "reference",
        ),
    )
    rep.data_provenance = {
        "Current health": "reference (fleet averages)",
        "Projection": "model-based estimate",
        "Resistance": "model-based estimate",
    }
    rep.improve_confidence = [
        "Upload an OBD-app export or a professional battery test (Level 2) to move to Good confidence.",
        "The car's own SoH reading (if the dashboard or app shows one) narrows the range a lot.",
    ]
    return rep


def analyze_diagnostic(
    reading: DiagnosticReading, vehicle: VehicleInfo, usage: UsageProfile, persona: str = "owner"
) -> HealthReport:
    """Level 2: diagnostic SoH (+ optional reading history)."""
    usage.validate()
    if reading.mileage_km is not None:
        vehicle = replace(vehicle, mileage_km=reading.mileage_km)
    if reading.age_years is not None:
        vehicle = replace(vehicle, age_years=reading.age_years)
    s = min(reading.soh_percent, 100.0) / 100
    unc = 0.025  # typical BMS / test-report SoH uncertainty (assumption)
    band = (max(0.4, s - unc), s, min(1.0, s + unc))
    rep = _common_report(vehicle, usage, band, persona, 2, "Good")
    rep.findings.insert(
        0,
        Finding(
            f"Diagnostic State of Health {reading.soh_percent:.1f}% (treated as +/-2.5 points to allow for "
            "BMS estimation error).",
            "measured",
        ),
    )
    for w in reading.warnings:
        rep.findings.append(Finding(w, "measured", "warn"))
    if reading.cell_spread_mv is not None:
        sp = reading.cell_spread_mv
        rep.findings.append(
            Finding(
                f"Cell voltage spread {sp:.0f} mV (" + ("normal)." if sp <= 50 else "elevated)."),
                "measured",
                "good" if sp <= 50 else "warn",
            )
        )
    if len(reading.history_km) >= 3:
        km = np.array(reading.history_km)
        sh = np.array(reading.history_soh) / 100
        fit = degradation.fit_degradation(km, sh, "linear")
        cr = degradation.threshold_crossing(fit, THRESHOLD)
        rows = [
            {
                "solver": k,
                "root_km": r.root,
                "iterations": r.iterations,
                "residual": r.residual,
                "status": r.status,
            }
            for k, r in cr.solvers.items()
        ]
        rep.methods.append(
            MethodNote(
                "Trend of your own readings",
                "Linear least squares (QR) + root finding",
                fit.formula().replace("x", "km") + "  ;  solve SoH(km) = 0.80",
                f"{len(km)} readings fitted; RMSE {100 * fit.rmse:.2f} points. A straight line is a simple, "
                "stable choice for few, noisy readings (a high-degree curve would chase the noise).",
                "Straight-line extrapolation ignores the usual slowing of fade, so it tends to be pessimistic.",
                "measured",
                rows,
            )
        )
        rep.trend = {
            "x_km": km.tolist(),
            "soh": sh.tolist(),
            "fit_x": np.linspace(0, km.max() * 1.05, 40).tolist(),
        }
        rep.trend["fit_soh"] = fit.predict(np.array(rep.trend["fit_x"])).tolist()
        if cr.x_cross is not None:
            rep.findings.append(
                Finding(
                    f"Extrapolating your own {len(km)} readings in a straight line reaches 80% near "
                    f"{cr.x_cross:,.0f} km (simple trend cross-check).",
                    "measured",
                )
            )
    rep.data_provenance = {
        "Current health": "measured (diagnostic report)",
        "Projection": "model-based estimate",
        "Resistance": "model-based estimate",
    }
    rep.improve_confidence = [
        "Several readings over time (e.g. every 10,000 km) let the app fit your own degradation trend.",
        "A raw capacity test (Level 3) gives the highest confidence.",
    ]
    return rep


def analyze_raw(
    battery: Battery, persona: str = "owner", analysis: RawAnalysis | None = None
) -> HealthReport:
    """Level 3: raw time series (lab or logged cell data). Life is reported in cycles."""
    a = analysis or analyze_battery(battery)
    s = a.soh
    last = float(np.median(s[-5:]))
    noise = float(np.std(s[-10:] - degradation.despike(s)[-10:])) if s.size >= 10 else 0.01
    band = (last - 2 * noise - 0.005, last, min(1.0, last + 2 * noise + 0.005))
    unc = a.uncertainty
    cyc_now = float(a.cycles[-1])
    if a.observed_crossing is not None:
        life = Range(0.0, 0.0, 0.0, "cycles")
        meaning = (
            f"The capacity already fell below 80% at about cycle {a.observed_crossing:.0f} "
            "(found by root-finding on the measured curve)."
        )
    else:
        life = Range(
            max(0.0, unc.p10 - cyc_now), max(0.0, unc.p50 - cyc_now), max(0.0, unc.p90 - cyc_now), "cycles"
        )
        meaning = (
            f"About {life.low:.0f}-{life.high:.0f} more full cycles until 80% health "
            "(estimate from the measured trend)."
        )
    rep = HealthReport(
        soh=Range(*band, "fraction"),
        remaining_life_range=life,
        remaining_km_range=None,
        confidence="High",
        input_level=3,
        persona=persona,  # type: ignore[arg-type]
        headline=f"{condition_label(last)}: {last:.0%} of initial capacity "
        + ("(synthetic demo data)" if battery.source == "synthetic" else "(measured)"),
        meaning=meaning,
    )
    is_syn = battery.source == "synthetic"
    prov = "synthetic" if is_syn else "measured"
    rep.metrics = {
        "capacity_retained_pct": tuple(100 * b for b in band),
        "capacity_ah": a.records[-1].capacity,
        "initial_capacity_ah": a.records[0].capacity,
        "cycles_observed": int(cyc_now),
        "resistance_increase_pct": None if a.resistance_growth is None else 100 * a.resistance_growth,
        "best_model": a.best_model,
        "condition": condition_label(last),
        "observed_crossing_cycle": a.observed_crossing,
        "projected_crossing_cycle": (unc.p10, unc.p50, unc.p90),
    }
    rep.trend = {"x_cycle": a.cycles.tolist(), "soh": s.tolist()}
    fit = a.fits[a.best_model]
    fx = np.linspace(1, max(cyc_now * 1.6, (unc.p90 if np.isfinite(unc.p90) else cyc_now) * 1.05), 120)
    rep.trend["fit_x"], rep.trend["fit_soh"] = fx.tolist(), fit.predict(fx).tolist()
    rep.findings = [
        Finding(
            f"Capacity computed by integrating the measured current: {a.records[-1].capacity:.3f} Ah now vs "
            f"{a.records[0].capacity:.3f} Ah initially.",
            prov,
        ),
    ]
    if a.resistance_growth is not None:
        rep.findings.append(
            Finding(
                f"Internal resistance (from the voltage step at load start) up "
                f"{100 * a.resistance_growth:.0f}% vs the first cycles.",
                prov,
            )
        )
    if is_syn:
        rep.findings.append(
            Finding("This is SYNTHETIC demonstration data produced by the simulator.", "synthetic", "warn")
        )
    rep.findings.append(
        Finding(
            "These are cell-level results. A full EV pack contains hundreds of cells, a management system and "
            "thermal control; cell cycles are not directly equal to pack years.",
            "model",
            "warn",
        )
    )
    rep.recommendations = [
        "Use the trend and cycle range to plan testing or second-life decisions; "
        "re-run the analysis as more cycles are logged."
    ]
    # transparency notes
    cap_rows = [
        {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in a.capacity_check
    ]
    rep.methods = [
        MethodNote(
            "Capacity from current",
            "Trapezoidal rule (irregular steps) vs Simpson after PCHIP resampling",
            "Q = (1/3600) ∫ -I(t) dt ≈ Σ Δt_k (I_k + I_k+1)/2",
            "Samples are irregular, so Simpson's rule cannot be used directly; we resample with a monotone "
            "piecewise-cubic (PCHIP) and compare.",
            f"Max |trapezoid - Simpson| = {a.method_comparison['max_abs_trap_minus_simpson_ah']:.2e} Ah; "
            f"mean relative difference vs dataset-recorded capacity = "
            f"{a.method_comparison['mean_rel_err_vs_recorded']:.2e}.",
            prov,
            cap_rows,
        ),
        MethodNote(
            "Discharge-curve alignment",
            "Piecewise interpolation (linear / PCHIP / natural spline)",
            "V(q) on a common depth-of-discharge grid",
            "Hold-out test: predict every other sample from its neighbours. A global high-degree "
            "polynomial is deliberately NOT used on noisy data (Runge's phenomenon / noise amplification).",
            ", ".join(f"{k}: {v * 1000:.2f} mV" for k, v in a.interpolation_holdout.items()),
            prov,
        ),
        MethodNote(
            "Degradation trend",
            f"Least squares (QR); selected model: {a.best_model} (by back-test error)",
            fit.formula().replace("x", "n"),
            "Spikes from capacity regeneration are removed with a running median before fitting.",
            f"In-sample RMSE {100 * fit.rmse:.2f} SoH points, R² = {fit.r2:.3f}.",
            "model",
            [{"model": m, "rmse_pts": 100 * f.rmse, "r2": f.r2} for m, f in a.fits.items()],
        ),
        MethodNote(
            "80% threshold crossing",
            "Bisection vs Newton-Raphson vs Secant",
            "Solve g(n) = SoH_fit(n) - 0.80 = 0",
            a.crossing.message or f"Status: {a.crossing.status}.",
            "",
            "model",
            [
                {
                    "solver": k,
                    "root_cycle": r.root,
                    "iterations": r.iterations,
                    "f_evals": r.function_evals,
                    "residual": r.residual,
                    "status": r.status,
                }
                for k, r in a.crossing.solvers.items()
            ],
        ),
        MethodNote(
            "Uncertainty",
            "Ensemble: models x fitting windows x residual bootstrap",
            "Report P10 / P50 / P90 of the crossing cycle",
            f"{a.uncertainty.samples.size} ensemble members; "
            f"{a.uncertainty.fraction_not_reached:.0%} did not reach 80% within the horizon.",
            f"P10-P90 = {unc.p10:.0f}-{unc.p90:.0f} cycles.",
            "model",
            a.uncertainty.table,
        ),
        MethodNote(
            "Back-test",
            "Fit on early cycles, score on held-out later cycles",
            "RMSE / MAE / max error on the held-out part; crossing error if the data crossed 80%",
            "Honest out-of-sample error of the forecasting approach.",
            "",
            "model",
            [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in a.backtest],
        ),
    ]
    rep.assumptions = [
        "Capacity reference = mean of the first 3 discharge cycles.",
        "One discharge cycle counts as one cycle; lab cycles (full depth, constant current) are harsher "
        "than typical driving, so cycle counts do not convert directly into years of EV use.",
        "Cell results are not scaled to a pack: doing so would need pack configuration, balancing and "
        "thermal data that raw cell logs do not contain.",
        *a.notes,
    ]
    rep.data_provenance = {
        "Capacity & SoH": prov + (" (simulator)" if is_syn else " (integrated)"),
        "Trend & crossing": "model-based estimate from " + prov + " data",
    }
    rep.improve_confidence = ["More cycles (especially closer to 80%) narrow the projection range."]
    return rep


DEMO_VEHICLE = VehicleInfo("Tesla Model 3", 2021, 4.0, 45_000.0, 75.0)
DEMO_USAGE = UsageProfile(fast_charge_share=0.2, soc_window=(0.15, 0.9), climate="temperate", km_per_week=216)


def demo_report(persona: str = "owner") -> HealthReport:
    """Level-1 demo battery for instant exploration (clearly labelled as demo)."""
    rep = analyze_simple(DEMO_VEHICLE, DEMO_USAGE, persona)
    rep.findings.insert(0, Finding("Demo battery: example inputs, not your car.", "synthetic", "warn"))
    return rep
