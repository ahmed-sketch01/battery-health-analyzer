"""Level-3 raw time-series importer (CSV) with schema and unit checks.

Expected columns (aliases accepted, case-insensitive):

==============  =====================================  ========
column          aliases                                 unit
==============  =====================================  ========
cycle           cycle_index, cycle_number               integer
time            time_s, t, seconds                      s
voltage         voltage_v, v, voltage_measured          V
current         current_a, i, current_measured          A (discharge negative)
temperature     temperature_c, temp, temperature_measured  deg C
type            cycle_type                              charge/discharge (optional)
==============  =====================================  ========
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

from batterysim.data.errors import DataValidationError
from batterysim.models import Battery, Cycle, MeasurementSeries

ALIASES = {
    "cycle": ["cycle", "cycle_index", "cycle_number", "cycle_no"],
    "time": ["time", "time_s", "t", "seconds", "test_time"],
    "voltage": ["voltage", "voltage_v", "v", "voltage_measured"],
    "current": ["current", "current_a", "i", "current_measured"],
    "temperature": ["temperature", "temperature_c", "temp", "temperature_measured"],
    "type": ["type", "cycle_type"],
}


def _read_table(src: str | Path | bytes | io.IOBase) -> pd.DataFrame:
    try:
        if isinstance(src, bytes):
            return pd.read_csv(io.BytesIO(src))
        return pd.read_csv(src)
    except Exception as exc:
        raise DataValidationError(
            "We couldn't read this file as a CSV table.",
            "Save it as comma-separated values with a header row.",
        ) from exc


def _map_columns(df: pd.DataFrame, required: list[str]) -> dict[str, str]:
    lower = {c.strip().lower(): c for c in df.columns}
    out: dict[str, str] = {}
    for key, names in ALIASES.items():
        for n in names:
            if n in lower:
                out[key] = lower[n]
                break
    missing = [k for k in required if k not in out]
    if missing:
        raise DataValidationError(
            f"The file is missing column(s): {', '.join(missing)}.",
            "Expected: cycle, time, voltage, current, temperature (see the Help page for a template).",
        )
    return out


def load_raw_csv(
    src: str | Path | bytes,
    battery_id: str = "uploaded",
    nominal_capacity: float | None = None,
    ambient_temperature: float = 24.0,
) -> Battery:
    """Parse a raw multi-cycle CSV into a :class:`Battery` (source ``"vehicle"`` or lab test)."""
    df = _read_table(src)
    if df.empty:
        raise DataValidationError("The file is empty.")
    cols = _map_columns(df, ["cycle", "time", "voltage", "current", "temperature"])
    num = df[[cols[k] for k in ("cycle", "time", "voltage", "current", "temperature")]].apply(
        pd.to_numeric, errors="coerce"
    )
    bad = int(num.isna().any(axis=1).sum())
    if bad > 0.2 * len(num):
        raise DataValidationError(
            f"{bad} of {len(num)} rows have non-numeric or empty values.",
            "Check for text in numeric columns.",
        )
    keep = ~num.isna().any(axis=1)
    num = num[keep]
    types = df.loc[keep, cols["type"]].astype(str).str.lower() if "type" in cols else None
    num.columns = ["cycle", "time", "voltage", "current", "temperature"]
    check_units(num["voltage"].to_numpy(), num["current"].to_numpy(), num["temperature"].to_numpy())

    cycles: list[Cycle] = []
    for idx, g in num.groupby("cycle", sort=True):
        g = g.sort_values("time").drop_duplicates("time")
        if len(g) < 5:
            continue
        ctype = None
        if types is not None:
            ctype = types.loc[g.index].mode().iat[0]
        if ctype not in ("charge", "discharge"):
            ctype = "discharge" if g["current"].mean() < 0 else "charge"
        t = g["time"].to_numpy(float)
        series = MeasurementSeries(
            t - t[0],
            g["voltage"].to_numpy(float),
            g["current"].to_numpy(float),
            g["temperature"].to_numpy(float),
        )
        cycles.append(Cycle(int(idx), ctype, ambient_temperature, float(t[0]), series))
    if not any(c.type == "discharge" for c in cycles):
        raise DataValidationError(
            "No discharge cycles found (current should be negative while discharging).",
            "If your logger uses positive discharge current, flip its sign.",
        )
    return Battery(battery_id, "unknown", nominal_capacity or 0.0, 0.0, "vehicle", "Ah", cycles)


def check_units(voltage: np.ndarray, current: np.ndarray, temperature: np.ndarray) -> None:
    """Plausibility checks for cell-level raw data; raises DataValidationError with a hint."""
    if np.nanmin(voltage) < 0 or np.nanmax(voltage) > 5.0:
        raise DataValidationError(
            "Voltages are outside the 0-5 V range expected for a single Li-ion cell.",
            "Raw mode expects cell-level data in volts (not millivolts or pack voltage).",
        )
    if np.nanmax(np.abs(current)) > 200:
        raise DataValidationError(
            "Currents above 200 A look unrealistic for cell data.",
            "Check that current is in amperes, not milliamperes.",
        )
    if np.nanmin(temperature) < -40 or np.nanmax(temperature) > 90:
        raise DataValidationError(
            "Temperatures outside -40..90 deg C.",
            "Check that temperature is in Celsius (not Kelvin/Fahrenheit).",
        )


def battery_to_raw_csv(battery: Battery) -> str:
    """Export a battery's cycles in the raw CSV format (used for templates / round trips)."""
    frames = []
    for c in battery.cycles:
        if c.series is None:
            continue
        frames.append(
            pd.DataFrame(
                {
                    "cycle": c.index,
                    "type": c.type,
                    "time": c.series.time,
                    "voltage": c.series.voltage,
                    "current": c.series.current,
                    "temperature": c.series.temperature,
                }
            )
        )
    return pd.concat(frames).to_csv(index=False) if frames else ""
