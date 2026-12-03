"""Person B (used-EV buyer): compare measured/estimated SoH against the reference for age & mileage.

The ``verdict`` key stays in English (stable code); ``label`` is the French text shown to users.
"""

from __future__ import annotations

from batterysim.data.reference import expected_soh
from batterysim.models import Range

VERDICT_LABELS = {
    "better than typical": "meilleure que la moyenne",
    "typical": "dans la moyenne",
    "below typical": "inférieure à la moyenne",
}
CONFIDENCE_LABELS = {"Low": "faible", "Moderate": "moyenne", "High": "élevée"}


def buyer_verdict(
    soh: Range, age_years: float, mileage_km: float, climate: str, fast_share: float, input_level: int
) -> dict[str, object]:
    """Return verdict, reasons and confidence. SoH values are fractions."""
    ref = expected_soh(age_years, mileage_km, climate, fast_share)
    central = soh.central * 100
    half_spread = (ref.high - ref.low) / 2
    diff = central - ref.expected
    if diff > 0.5 * half_spread:
        verdict = "better than typical"
    elif diff < -0.5 * half_spread:
        verdict = "below typical"
    else:
        verdict = "typical"
    km = f"{mileage_km:,.0f}".replace(",", " ")
    reasons = [
        f"Santé estimée à {central:.0f} % contre environ {ref.expected:.0f} % attendus pour une voiture de "
        f"{age_years:.0f} an(s) et {km} km (fourchette habituelle {ref.low:.0f}-{ref.high:.0f} %).",
    ]
    if input_level == 1:
        reasons.append(
            "Basé uniquement sur l'âge et le kilométrage : la batterie de cette voiture n'a pas été mesurée, on ne "
            "peut donc pas distinguer une batterie exceptionnellement bonne ou mauvaise d'une batterie moyenne."
        )
        confidence = "Low"
    else:
        width = (soh.high - soh.low) * 100
        overlap = width > abs(diff)
        confidence = "Moderate" if (input_level == 2 or overlap) else "High"
        reasons.append(
            f"Incertitude de mesure d'environ ±{width / 2:.1f} points".replace(".", ",")
            + (" : elle chevauche la fourchette habituelle, le verdict n'est donc pas tranché." if overlap else ".")
        )
    if verdict == "below typical":
        reasons.append("Demandez au vendeur un test professionnel de la batterie avant d'acheter.")
    return {
        "verdict": verdict,
        "label": VERDICT_LABELS[verdict],
        "expected": ref.expected,
        "expected_low": ref.low,
        "expected_high": ref.high,
        "difference_points": diff,
        "reasons": reasons,
        "confidence": confidence,
        "confidence_label": CONFIDENCE_LABELS[confidence],
        "provenance": "reference",
    }
