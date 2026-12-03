"""Level-2 diagnostic import: OBD/app exports or professional battery-test values.

Two CSV layouts are accepted:

1. **Key/value** (two columns ``field,value``) - one reading, e.g. a test certificate.
2. **Tabular** (header row, one row per reading) - e.g. an app history. Multiple rows with
   ``mileage_km`` or ``date`` allow trend fitting.

Recognised fields: ``soh_percent`` (required), ``mileage_km``, ``age_years``, ``cycle_count``,
``min_cell_voltage``, ``max_cell_voltage``, ``avg_temperature_c``, ``usable_kwh``, ``nominal_kwh``,
``date``.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from batterysim.data.errors import DataValidationError

FIELD_ALIASES = {
    "soh_percent": ["soh_percent", "soh", "state_of_health", "soh_%", "health"],
    "mileage_km": ["mileage_km", "mileage", "odometer", "odometer_km", "km"],
    "age_years": ["age_years", "age"],
    "cycle_count": ["cycle_count", "cycles", "charge_cycles"],
    "min_cell_voltage": ["min_cell_voltage", "min_cell_v", "cell_v_min"],
    "max_cell_voltage": ["max_cell_voltage", "max_cell_v", "cell_v_max"],
    "avg_temperature_c": ["avg_temperature_c", "temperature_c", "battery_temp", "temperature"],
    "usable_kwh": ["usable_kwh", "usable_capacity_kwh", "capacity_kwh"],
    "nominal_kwh": ["nominal_kwh", "battery_kwh", "pack_kwh"],
    "date": ["date", "timestamp"],
}

RANGES = {
    "soh_percent": (30.0, 105.0),
    "mileage_km": (0.0, 1_500_000.0),
    "age_years": (0.0, 30.0),
    "cycle_count": (0.0, 10_000.0),
    "min_cell_voltage": (2.0, 4.5),
    "max_cell_voltage": (2.0, 4.5),
    "avg_temperature_c": (-40.0, 70.0),
    "usable_kwh": (1.0, 300.0),
    "nominal_kwh": (1.0, 300.0),
}


@dataclass
class DiagnosticReading:
    """Validated diagnostic data (latest reading plus optional history)."""

    soh_percent: float
    mileage_km: float | None = None
    age_years: float | None = None
    cycle_count: float | None = None
    min_cell_voltage: float | None = None
    max_cell_voltage: float | None = None
    avg_temperature_c: float | None = None
    usable_kwh: float | None = None
    nominal_kwh: float | None = None
    history_km: list[float] = field(default_factory=list)
    history_soh: list[float] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def cell_spread_mv(self) -> float | None:
        if self.min_cell_voltage is None or self.max_cell_voltage is None:
            return None
        return 1000 * (self.max_cell_voltage - self.min_cell_voltage)


def _canon(name: str) -> str | None:
    n = name.strip().lower().replace(" ", "_")
    for key, al in FIELD_ALIASES.items():
        if n in al:
            return key
    return None


def _validate_value(key: str, value: float) -> None:
    lo, hi = RANGES.get(key, (-np.inf, np.inf))
    if not (lo <= value <= hi):
        raise DataValidationError(
            f"'{key}' = {value:g} est hors de la plage plausible {lo:g}-{hi:g}.",
            "Vérifiez les unités (pourcentage, km, volts, °C).",
        )


def parse_diagnostic(src: str | Path | bytes) -> DiagnosticReading:
    """Parse and validate a diagnostic CSV. Raises :class:`DataValidationError` on bad input."""
    try:
        raw = src if isinstance(src, bytes) else Path(src).read_bytes()
        df = pd.read_csv(io.BytesIO(raw))
    except DataValidationError:
        raise
    except Exception as exc:
        raise DataValidationError(
            "Impossible de lire ce fichier de diagnostic.",
            "Importez un export CSV (séparé par des virgules, avec une ligne d'en-tête).",
        ) from exc
    if df.empty:
        raise DataValidationError("Le fichier de diagnostic est vide.")

    # key/value layout?
    first_col_keys = [_canon(str(v)) for v in df.iloc[:, 0]]
    if (
        df.shape[1] == 2
        and _canon(str(df.columns[1])) is None
        and ("soh_percent" in first_col_keys or _canon(str(df.columns[0])) == "soh_percent")
    ):
        pairs = list(zip(first_col_keys, df.iloc[:, 1], strict=True))
        if _canon(str(df.columns[0])):  # header row itself is a key/value pair (no header given)
            pairs.append((_canon(str(df.columns[0])), df.columns[1]))
        df = pd.DataFrame([{k: v for k, v in pairs if k}])
    else:
        df = df.rename(columns={c: _canon(str(c)) or c for c in df.columns})

    if "soh_percent" not in df.columns:
        raise DataValidationError(
            "Aucune valeur d'état de santé (SoH) trouvée.", "Ajoutez une colonne ou ligne 'soh_percent' (par ex. 92.5)."
        )
    for col in [c for c in RANGES if c in df.columns]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["soh_percent"])
    if df.empty:
        raise DataValidationError("Les valeurs de SoH sont vides ou ne sont pas des nombres.")
    if df["soh_percent"].max() <= 1.05:  # given as fraction
        df["soh_percent"] *= 100
    if "mileage_km" in df.columns and df["mileage_km"].notna().sum() > 1:
        df = df.sort_values("mileage_km")
    last = df.iloc[-1]
    values: dict[str, float | None] = {}
    for key in RANGES:
        v = last.get(key) if key in df.columns else None
        if v is not None and pd.notna(v):
            _validate_value(key, float(v))
            values[key] = float(v)
    reading = DiagnosticReading(**{k: values.get(k) for k in RANGES})  # type: ignore[arg-type]
    if "mileage_km" in df.columns:
        h = df.dropna(subset=["mileage_km"])
        if len(h) >= 2:
            for v in h["soh_percent"]:
                _validate_value("soh_percent", float(v))
            reading.history_km = h["mileage_km"].astype(float).tolist()
            reading.history_soh = h["soh_percent"].astype(float).tolist()
    spread = reading.cell_spread_mv
    if spread is not None and spread > 100:
        reading.warnings.append(
            f"L'écart de tension entre cellules ({spread:.0f} mV) est élevé ; demandez un contrôle professionnel."
        )
    if reading.soh_percent > 100:
        reading.warnings.append("SoH supérieur à 100 % : certains BMS indiquent la capacité brute. Compté comme 100 %.")
        reading.soh_percent = 100.0
    return reading


DIAGNOSTIC_TEMPLATE = (
    "mileage_km,soh_percent,min_cell_voltage,max_cell_voltage,avg_temperature_c,cycle_count\n"
    "10000,98.1,3.861,3.879,22,60\n25000,95.6,3.858,3.880,21,150\n45000,92.4,3.855,3.882,23,270\n"
)
