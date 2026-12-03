"""Person A (EV owner): rank habit changes by their estimated effect on battery lifetime."""

from __future__ import annotations

from batterysim.models import ScenarioResult


def rank_habits(baseline: ScenarioResult, variants: list[ScenarioResult]) -> list[dict[str, object]]:
    """Sort variants by median years gained to 80 % SoH vs the baseline (plain-language French text)."""
    rows = []
    already_below = baseline.years_to_80.high <= 0
    for v in variants:
        gain = v.years_to_80.central - baseline.years_to_80.central
        if already_below:
            text = f"{v.description} Ralentirait l'usure à venir (la batterie est déjà sous 80 %)."
        elif gain > 0.25:
            g = f"{gain:.1f}".replace(".", ",")
            text = f"{v.description} Pourrait ajouter environ {g} an(s) avant d'atteindre 80 % (estimation)."
        elif gain > 0.05:
            text = f"{v.description} Petit gain (quelques mois, estimation)."
        else:
            text = f"{v.description} Peu ou pas d'effet avec vos habitudes actuelles."
        rows.append(
            {
                "habit": v.name,
                "years_gained": gain,
                "text": text,
                "years_to_80": (v.years_to_80.low, v.years_to_80.central, v.years_to_80.high),
            }
        )
    return sorted(rows, key=lambda r: -float(r["years_gained"]))  # type: ignore[arg-type]
