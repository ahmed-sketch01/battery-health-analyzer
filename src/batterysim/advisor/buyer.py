"""Person B (used-EV buyer): compare measured/estimated SoH against the reference for age & mileage."""

from __future__ import annotations

from batterysim.data.reference import expected_soh
from batterysim.models import Range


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
    reasons = [
        f"Estimated health {central:.0f}% vs about {ref.expected:.0f}% expected for a {age_years:.0f}-year-old "
        f"car with {mileage_km:,.0f} km (typical range {ref.low:.0f}-{ref.high:.0f}%).",
    ]
    if input_level == 1:
        reasons.append(
            "Based on age and mileage only: the car's own battery was not measured, so this "
            "cannot tell an unusually good or bad battery apart from an average one."
        )
        confidence = "Low"
    else:
        width = (soh.high - soh.low) * 100
        overlap = width > abs(diff)
        confidence = "Moderate" if (input_level == 2 or overlap) else "High"
        reasons.append(
            f"Measurement uncertainty about +/-{width / 2:.1f} points"
            + (" overlaps the typical range, so the verdict is not clear-cut." if overlap else ".")
        )
    if verdict == "below typical":
        reasons.append("Ask the seller for a professional battery health test before buying.")
    return {
        "verdict": verdict,
        "expected": ref.expected,
        "expected_low": ref.low,
        "expected_high": ref.high,
        "difference_points": diff,
        "reasons": reasons,
        "confidence": confidence,
        "provenance": "reference",
    }
