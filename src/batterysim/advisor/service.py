"""Service layer: build a :class:`HealthReport` for each input level (UI-agnostic facade).

Every number shown on screen or exported comes from the returned ``HealthReport``.
User-facing text is in French; internal codes (provenance, verdict keys, statuses) stay in English.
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
    "La fin de vie est définie ici à 80 % d'état de santé (SoH) ; beaucoup de voitures restent utilisables en dessous.",
    "Modèle de vieillissement : usure calendaire + usure par cycles, dépendance à la température (loi d'Arrhenius), "
    "calibré sur des moyennes de flottes publiées (~1,8 %/an) ; il n'est pas propre à votre modèle ni à sa chimie.",
    "Température de la batterie supposée à mi-chemin entre l'air extérieur et 25 °C (batterie régulée).",
    "Vos habitudes futures sont supposées identiques à celles saisies.",
    "Les fourchettes projetées sont les percentiles 10-90 d'un ensemble de simulations qui fait varier la santé "
    "de départ et les vitesses de vieillissement (±25 %). Ce sont des estimations, pas des garanties.",
]

PROV_FR = {"measured": "mesuré", "reference": "référence", "model": "estimation du modèle", "synthetic": "synthétique"}


def condition_label(soh: float) -> str:
    if soh >= 0.95:
        return "Excellent état"
    if soh >= 0.88:
        return "Bon état"
    if soh >= 0.80:
        return "État correct"
    return "Usée - sous 80 %"


def years_text(r: Range) -> str:
    """Plain-language lifetime range (handles 'already below' and 'beyond horizon')."""
    if r.unit == "cycles":
        return "déjà sous 80 %" if r.high <= 0 else f"{r.low:.0f} à {r.high:.0f} cycles"
    if r.high <= 0:
        return "déjà sous 80 %"
    if r.low >= 24.9:
        return "plus de 25 ans"
    hi = f"{r.high:.1f}".replace(".", ",") if r.high < 24.9 else "25+"
    return f"{r.low:.1f}".replace(".", ",") + f" à {hi} ans"


def _scenarios(
    vehicle: VehicleInfo, usage: UsageProfile, band: tuple[float, float, float], persona: str
) -> tuple[ScenarioResult, list[ScenarioResult], list[dict[str, object]]]:
    base = run_scenario("Habitudes actuelles", "Vos habitudes telles que saisies.", usage, vehicle.battery_kwh, band)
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
                    "méthode": m,
                    "pas (jours)": h,
                    "SoH après 10 ans (%)": round(100 * v, 5),
                    "erreur abs. vs référence": abs(v - ref),
                }
            )
    return MethodNote(
        "Projection du vieillissement",
        "RK4 (h = 7 jours) comparé à Euler explicite",
        "dL/dt = f_T(T(t)) (k_cal f_SoC + k_cyc f_rapide f_DoD N_FEC) / (1 + L/L_s),  SoH = 1 - L",
        "L'équation de perte de capacité contient une température saisonnière (variable dans le temps), elle est "
        "donc intégrée numériquement. Tout l'ensemble d'incertitude est un seul vecteur d'état. Solution de "
        "référence : RK4 avec h = 0,5 jour. L'erreur d'Euler diminue ~ comme h, celle de RK4 ~ comme h⁴.",
        f"RK4 à h = 7 j : |erreur| ~ {rows[4]['erreur abs. vs référence']:.1e} sur le SoH après 10 ans.",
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
                    "méthode": name,
                    "racine (années)": r.root,
                    "itérations": r.iterations,
                    "évaluations de f": r.function_evals,
                    "résidu": r.residual,
                    "statut": r.status,
                }
            )
    return MethodNote(
        "Temps avant 80 % de SoH",
        "Recherche de racine sur la courbe de SoH projetée",
        "Résoudre g(t) = SoH(t) - 0,80 = 0",
        "La courbe médiane projetée est interpolée par morceaux (PCHIP, sans dépassement) et le passage est "
        "trouvé par dichotomie, Newton (dérivée par différences finies) et sécante ; les trois doivent concorder.",
        "Tolérance 1e-9 an ; l'incertitude du résultat vient du modèle, pas du solveur.",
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
    provenance: str,
) -> HealthReport:
    base, variants, ranking = _scenarios(vehicle, usage, band, persona)
    lo, mid, hi = band
    soh = Range(lo, mid, hi, "fraction")
    r_inc = aging.resistance_increase(mid)
    km_yr = usage.km_per_week * 52.18
    yr = base.years_to_80
    if mid < THRESHOLD:
        meaning = (
            "La batterie a perdu plus de 20 % de sa capacité : l'autonomie est nettement réduite. "
            "Elle peut rester utilisable, mais un contrôle professionnel est conseillé."
        )
    else:
        meaning = (
            "Votre batterie devrait encore bien fonctionner longtemps. Avec vos habitudes actuelles, elle "
            f"atteindrait 80 % de santé dans environ {years_text(yr)}."
        )
    rep = HealthReport(
        soh=soh,
        remaining_life_range=yr,
        remaining_km_range=base.km_to_80 if yr.high > 0 else None,
        confidence=confidence,  # type: ignore[arg-type]
        input_level=level,
        persona=persona,  # type: ignore[arg-type]
        headline=f"{condition_label(mid)} : environ {mid * 100:.0f} % de la capacité d'origine",
        meaning=meaning,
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
        "provenance": provenance,
    }
    rep.scenarios = [base, *variants]
    rep.habit_ranking = ranking
    rep.findings.append(
        Finding(
            f"Résistance interne estimée à environ +{100 * r_inc:.0f} % par rapport au neuf (estimation du modèle, "
            "non mesurée). Elle réduit surtout la puissance maximale et la vitesse de recharge rapide.",
            "model",
        )
    )
    if ranking and float(ranking[0]["years_gained"]) > 0.25:  # type: ignore[arg-type]
        rep.recommendations.append(str(ranking[0]["text"]))
    rep.recommendations += [
        "Au quotidien, gardez la charge entre environ 20 % et 80 % ; chargez à 100 % avant les longs trajets.",
        "Évitez de laisser la voiture garée longtemps très chargée par forte chaleur.",
    ]
    if usage.fast_charge_share > 0.3:
        rep.recommendations.append(
            "La recharge rapide est très bien en voyage ; au quotidien, la recharge à domicile (AC) use moins."
        )
    rep.methods += [_ode_method_note(vehicle, usage, mid), _root_note(base)]
    rep.assumptions = list(COMMON_ASSUMPTIONS)
    if persona == "buyer":
        rep.buyer_verdict = buyer_verdict(
            soh, vehicle.age_years, vehicle.mileage_km, usage.climate, usage.fast_charge_share, level
        )
        label = rep.buyer_verdict["label"]
        rep.headline = f"Santé de la batterie {label} pour son âge et son kilométrage"
        rep.meaning = (
            f"Estimée à {mid * 100:.0f} % de la capacité d'origine (fourchette {lo * 100:.0f}-{hi * 100:.0f} %) ; "
            f"on attend environ {rep.buyer_verdict['expected']:.0f} % pour cet âge et ce kilométrage."
        )
    return rep


def _reference_note(vehicle: VehicleInfo, usage: UsageProfile) -> MethodNote:
    ref = expected_soh(vehicle.age_years, vehicle.mileage_km, usage.climate, usage.fast_charge_share)
    return MethodNote(
        "Santé actuelle (niveau 1)",
        "Courbe de référence de flottes (votre batterie n'est pas mesurée)",
        f"SoH = 100 - {A_CAL}·âge·k_climat - {A_KM}·(km/10 000)·k_rapide  (± (1,5 + 0,6·âge) points)",
        "Courbe lissée ajustée sur des moyennes de flottes publiées (Geotab 2020/2024 ; voir Sources de données). "
        "Elle décrit une voiture typique, pas la vôtre.",
        f"La bande {ref.low:.1f}-{ref.high:.1f} % reflète la dispersion entre véhicules.",
        "reference",
    )


def analyze_simple(vehicle: VehicleInfo, usage: UsageProfile, persona: str = "owner") -> HealthReport:
    """Level 1: age, mileage, battery size, habits, climate."""
    usage.validate()
    ref = expected_soh(vehicle.age_years, vehicle.mileage_km, usage.climate, usage.fast_charge_share)
    band = (ref.low / 100, ref.expected / 100, ref.high / 100)
    rep = _common_report(vehicle, usage, band, persona, 1, "Indicative", "reference")
    rep.methods.insert(0, _reference_note(vehicle, usage))
    rep.findings.insert(
        0,
        Finding(
            f"Santé estimée à environ {ref.expected:.0f} % (probablement {ref.low:.0f}-{ref.high:.0f} %), d'après des "
            "voitures typiques du même âge et kilométrage - votre batterie elle-même n'a pas été mesurée.",
            "reference",
        ),
    )
    rep.data_provenance = {
        "Santé actuelle": "référence (moyennes de flottes)",
        "Projection": "estimation du modèle",
        "Résistance": "estimation du modèle",
    }
    rep.improve_confidence = [
        "Importez un export d'application OBD ou un test de batterie professionnel (niveau 2) "
        "pour une confiance Bonne.",
        "La valeur de SoH affichée par la voiture (tableau de bord ou application) réduit beaucoup la fourchette.",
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
    rep = _common_report(vehicle, usage, band, persona, 2, "Good", "measured")
    rep.findings.insert(
        0,
        Finding(
            f"État de santé du diagnostic : {reading.soh_percent:.1f} % (compté ±2,5 points pour tenir compte de "
            "l'erreur d'estimation du BMS).",
            "measured",
        ),
    )
    for w in reading.warnings:
        rep.findings.append(Finding(w, "measured", "warn"))
    if reading.cell_spread_mv is not None:
        sp = reading.cell_spread_mv
        rep.findings.append(
            Finding(
                f"Écart de tension entre cellules : {sp:.0f} mV (" + ("normal)." if sp <= 50 else "élevé)."),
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
                "méthode": k,
                "racine (km)": r.root,
                "itérations": r.iterations,
                "résidu": r.residual,
                "statut": r.status,
            }
            for k, r in cr.solvers.items()
        ]
        rep.methods.append(
            MethodNote(
                "Tendance de vos propres relevés",
                "Moindres carrés linéaires (QR) + recherche de racine",
                fit.formula().replace("x", "km") + "  ;  résoudre SoH(km) = 0,80",
                f"{len(km)} relevés ajustés ; RMSE {100 * fit.rmse:.2f} points. Une droite est un choix simple et "
                "stable pour peu de relevés bruités (une courbe de haut degré suivrait le bruit).",
                "L'extrapolation en ligne droite ignore le ralentissement habituel de l'usure : elle est plutôt "
                "pessimiste.",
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
                    f"En prolongeant vos {len(km)} relevés en ligne droite, 80 % serait atteint vers "
                    f"{cr.x_cross:,.0f} km (simple vérification de tendance).".replace(",", " "),
                    "measured",
                )
            )
    rep.data_provenance = {
        "Santé actuelle": "mesuré (rapport de diagnostic)",
        "Projection": "estimation du modèle",
        "Résistance": "estimation du modèle",
    }
    rep.improve_confidence = [
        "Plusieurs relevés dans le temps (par ex. tous les 10 000 km) permettent d'ajuster votre propre tendance.",
        "Un test de capacité brut (niveau 3) donne la confiance la plus élevée.",
    ]
    return rep


def analyze_raw(battery: Battery, persona: str = "owner", analysis: RawAnalysis | None = None) -> HealthReport:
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
            f"La capacité est déjà passée sous 80 % vers le cycle {a.observed_crossing:.0f} "
            "(trouvé par recherche de racine sur la courbe mesurée)."
        )
    else:
        life = Range(max(0.0, unc.p10 - cyc_now), max(0.0, unc.p50 - cyc_now), max(0.0, unc.p90 - cyc_now), "cycles")
        meaning = (
            f"Encore environ {life.low:.0f} à {life.high:.0f} cycles complets avant 80 % de santé "
            "(estimation à partir de la tendance mesurée)."
        )
    is_syn = battery.source == "synthetic"
    prov = "synthetic" if is_syn else "measured"
    rep = HealthReport(
        soh=Range(*band, "fraction"),
        remaining_life_range=life,
        remaining_km_range=None,
        confidence="High",
        input_level=3,
        persona=persona,  # type: ignore[arg-type]
        headline=f"{condition_label(last)} : {last * 100:.0f} % de la capacité initiale "
        + ("(données de démonstration synthétiques)" if is_syn else "(mesuré)"),
        meaning=meaning,
    )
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
        "provenance": prov,
    }
    rep.trend = {"x_cycle": a.cycles.tolist(), "soh": s.tolist()}
    fit = a.fits[a.best_model]
    fx = np.linspace(1, max(cyc_now * 1.6, (unc.p90 if np.isfinite(unc.p90) else cyc_now) * 1.05), 120)
    rep.trend["fit_x"], rep.trend["fit_soh"] = fx.tolist(), fit.predict(fx).tolist()
    rep.findings = [
        Finding(
            f"Capacité calculée en intégrant le courant mesuré : {a.records[-1].capacity:.3f} Ah aujourd'hui contre "
            f"{a.records[0].capacity:.3f} Ah au départ.",
            prov,
        ),
    ]
    if a.resistance_growth is not None:
        rep.findings.append(
            Finding(
                f"Résistance interne (saut de tension au début de la décharge) en hausse de "
                f"{100 * a.resistance_growth:.0f} % par rapport aux premiers cycles.",
                prov,
            )
        )
    if is_syn:
        rep.findings.append(
            Finding(
                "Ce sont des données de démonstration SYNTHÉTIQUES produites par le simulateur.", "synthetic", "warn"
            )
        )
    rep.findings.append(
        Finding(
            "Résultats au niveau d'une cellule. Une batterie de VE complète contient des centaines de cellules, un "
            "système de gestion et une régulation thermique : des cycles de cellule ne valent pas des années de "
            "batterie.",
            "model",
            "warn",
        )
    )
    rep.recommendations = [
        "Utilisez la tendance et la fourchette de cycles pour planifier des tests ou une seconde vie ; "
        "relancez l'analyse quand de nouveaux cycles sont enregistrés."
    ]
    cap_rows = [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in a.capacity_check]
    rep.methods = [
        MethodNote(
            "Capacité à partir du courant",
            "Méthode des trapèzes (pas irréguliers) comparée à Simpson après rééchantillonnage PCHIP",
            "Q = (1/3600) ∫ -I(t) dt ≈ Σ Δt_k (I_k + I_k+1)/2",
            "Les mesures sont irrégulières : la règle de Simpson ne s'applique pas directement ; on rééchantillonne "
            "avec une cubique par morceaux monotone (PCHIP) puis on compare.",
            f"Max |trapèzes - Simpson| = {a.method_comparison['max_abs_trap_minus_simpson_ah']:.2e} Ah ; "
            f"écart relatif moyen avec la capacité enregistrée = "
            f"{a.method_comparison['mean_rel_err_vs_recorded']:.2e}.",
            prov,
            cap_rows,
        ),
        MethodNote(
            "Alignement des courbes de décharge",
            "Interpolation par morceaux (linéaire / PCHIP / spline naturelle)",
            "V(q) sur une grille commune de profondeur de décharge",
            "Test de validation : on prédit un point sur deux à partir de ses voisins. Un polynôme global de haut "
            "degré n'est volontairement PAS utilisé sur des données bruitées (phénomène de Runge, amplification du "
            "bruit).",
            ", ".join(f"{k} : {v * 1000:.2f} mV" for k, v in a.interpolation_holdout.items()),
            prov,
        ),
        MethodNote(
            "Tendance de dégradation",
            f"Moindres carrés (QR) ; modèle retenu : {a.best_model} (selon l'erreur de back-test)",
            fit.formula().replace("x", "n"),
            "Les pics de régénération de capacité sont retirés par une médiane glissante avant l'ajustement.",
            f"RMSE sur les données {100 * fit.rmse:.2f} points de SoH, R² = {fit.r2:.3f}.",
            "model",
            [{"modèle": m, "rmse (points)": 100 * f.rmse, "r2": f.r2} for m, f in a.fits.items()],
        ),
        MethodNote(
            "Passage du seuil de 80 %",
            "Dichotomie, Newton-Raphson et sécante",
            "Résoudre g(n) = SoH_ajusté(n) - 0,80 = 0",
            f"Statut : {a.crossing.status}.",
            "",
            "model",
            [
                {
                    "méthode": k,
                    "racine (cycle)": r.root,
                    "itérations": r.iterations,
                    "évaluations de f": r.function_evals,
                    "résidu": r.residual,
                    "statut": r.status,
                }
                for k, r in a.crossing.solvers.items()
            ],
        ),
        MethodNote(
            "Incertitude",
            "Ensemble : modèles x fenêtres d'ajustement x bootstrap des résidus",
            "On rapporte les percentiles P10 / P50 / P90 du cycle de passage",
            f"{a.uncertainty.samples.size} membres ; "
            f"{100 * a.uncertainty.fraction_not_reached:.0f} % n'atteignent pas 80 % dans l'horizon.",
            f"P10-P90 = {unc.p10:.0f}-{unc.p90:.0f} cycles.",
            "model",
            a.uncertainty.table,
        ),
        MethodNote(
            "Back-test",
            "Ajustement sur les premiers cycles, évaluation sur les cycles suivants mis de côté",
            "RMSE / MAE / erreur max sur la partie mise de côté ; erreur sur le passage si les données passent 80 %",
            "Erreur honnête, hors échantillon, de la méthode de prévision.",
            "",
            "model",
            [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in a.backtest],
        ),
    ]
    rep.assumptions = [
        "Capacité de référence = moyenne des 3 premières décharges.",
        "Une décharge compte pour un cycle ; les cycles de laboratoire (décharge complète, courant constant) sont "
        "plus sévères que la conduite, ils ne se convertissent donc pas directement en années d'usage.",
        "Les résultats de cellule ne sont pas extrapolés à une batterie complète : il faudrait la configuration, "
        "l'équilibrage et les données thermiques de la batterie, absents des mesures de cellule.",
        *a.notes,
    ]
    rep.data_provenance = {
        "Capacité et SoH": PROV_FR[prov] + (" (simulateur)" if is_syn else " (intégré)"),
        "Tendance et passage": "estimation du modèle à partir de données " + PROV_FR[prov] + "s",
    }
    rep.improve_confidence = ["Davantage de cycles (surtout proches de 80 %) resserrent la fourchette."]
    return rep


DEMO_VEHICLE = VehicleInfo("Tesla Model 3", 2021, 4.0, 45_000.0, 75.0)
DEMO_USAGE = UsageProfile(fast_charge_share=0.2, soc_window=(0.15, 0.9), climate="temperate", km_per_week=216)


def demo_report(persona: str = "owner") -> HealthReport:
    """Level-1 demo battery for instant exploration (clearly labelled as demo)."""
    rep = analyze_simple(DEMO_VEHICLE, DEMO_USAGE, persona)
    rep.findings.insert(
        0, Finding("Batterie de démonstration : valeurs d'exemple, pas votre voiture.", "synthetic", "warn")
    )
    return rep
