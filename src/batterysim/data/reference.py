"""Reference (expected) SoH by age and mileage for passenger EVs.

Source basis (see docs/data-sources.md for full citations):

* Geotab (2020), "What can 6,000 electric vehicles tell us about EV battery health?" - fleet
  telematics from ~6,300 vehicles / 21 models; average degradation about 2.3 %/year, faster in
  hot climates and with frequent DC fast charging.
* Geotab (2024) updated analysis of ~10,000 EVs: average about 1.8 %/year; vehicles with heavy DC
  fast-charge use degraded noticeably faster (around 3 %/year) than low-DCFC vehicles (~1.5 %/year).

The curve below is OUR smooth parameterisation chosen to reproduce those published fleet averages:

    expected SoH [%] = 100 - a_cal * age * k_climate - a_km * (mileage_km / 10_000) * k_fast

with ``a_cal = 1.55 %/year`` and ``a_km = 0.17 % per 10,000 km`` so that a typical car
(15,000 km/year, temperate, low fast charging) loses ~1.8 %/year. Climate and fast-charging
multipliers are coarse and stated as assumptions. The fleet spread band ``+/- (1.5 + 0.6*age)``
percentage points reflects the vehicle-to-vehicle scatter visible in those reports.

It is *reference data* (provenance ``"reference"``): indicative of fleet averages, not a
model-specific or vehicle-specific measurement.
"""

from __future__ import annotations

from dataclasses import dataclass

A_CAL = 1.55  # % per year
A_KM = 0.17  # % per 10,000 km
CLIMATE_FACTOR = {"cold": 0.9, "temperate": 1.0, "hot": 1.4}


def fast_charge_factor(fast_share: float) -> float:
    """Multiplier on use-related fade: 1.0 at 0 % DCFC, ~2.4 at 100 % DCFC (linear)."""
    return 1.0 + 1.4 * max(0.0, min(1.0, fast_share))


@dataclass(frozen=True)
class ReferenceBand:
    expected: float  # % SoH
    low: float
    high: float


def expected_soh(
    age_years: float, mileage_km: float, climate: str = "temperate", fast_share: float = 0.2
) -> ReferenceBand:
    """Expected SoH band (%) for a vehicle of given age, mileage and usage."""
    age = max(0.0, age_years)
    km = max(0.0, mileage_km)
    k_c = CLIMATE_FACTOR.get(climate, 1.0)
    fade = A_CAL * age * k_c + A_KM * (km / 10_000) * fast_charge_factor(fast_share)
    exp_ = max(50.0, 100.0 - fade)
    spread = 1.5 + 0.6 * age
    return ReferenceBand(exp_, max(40.0, exp_ - spread), min(100.0, exp_ + spread))


def reference_table(
    ages: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 10), km_per_year: tuple[int, ...] = (10_000, 15_000, 25_000)
) -> list[dict[str, float]]:
    """Lookup table of expected SoH (%) by age and annual mileage (temperate, 20 % DCFC)."""
    rows = []
    for a in ages:
        row: dict[str, float] = {"âge (ans)": a}
        for k in km_per_year:
            row[f"{k // 1000} 000 km/an"] = round(expected_soh(a, a * k).expected, 1)
        rows.append(row)
    return rows
