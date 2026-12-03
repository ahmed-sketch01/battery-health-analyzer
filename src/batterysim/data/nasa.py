"""Loader for the NASA PCoE Li-ion Battery Aging dataset in **CSV** form (no MATLAB files).

Dataset: B. Saha and K. Goebel (2007), "Battery Data Set", NASA Prognostics Data Repository,
NASA Ames Research Center. 18650 Li-ion cells (2 Ah rated) cycled at room temperature through
charge, constant-current discharge (2 A to a cut-off, e.g. 2.7 V for B0005) and EIS impedance cycles.

Expected layout (the widely used CSV conversion, e.g. "cleaned_dataset"):

    data/nasa/
      metadata.csv          one row per cycle
      data/00001.csv        one time series per cycle
      data/00002.csv ...

``metadata.csv`` columns: ``type`` (charge/discharge/impedance), ``start_time``, ``ambient_temperature``,
``battery_id`` (e.g. B0005), ``test_id``, ``filename``, ``Capacity`` [Ah], ``Re``, ``Rct`` [ohm].
Cycle CSV columns: ``Time`` [s], ``Voltage_measured`` [V], ``Current_measured`` [A, discharge < 0],
``Temperature_measured`` [deg C] (other columns are ignored). Only pandas is used to read files.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from batterysim.data.errors import DataValidationError
from batterysim.models import Battery, Cycle, MeasurementSeries

DEFAULT_ROOT = Path("data/nasa")
SERIES_COLS = ("Time", "Voltage_measured", "Current_measured", "Temperature_measured")


def _num(v: object) -> float | None:
    """Parse numbers that may be stored as text, e.g. '1.856' or '(0.05+0.01j)' (real part kept)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (int, float, np.floating)):
        return float(v)
    s = str(v).strip().strip("()[]")
    m = re.match(r"^[-+]?\d*\.?\d+(e[-+]?\d+)?", s, re.IGNORECASE)
    return float(m.group(0)) if m else None


def _start_seconds(v: object) -> float:
    """start_time like '[2008. 4. 2. 13. 8. 17.921]' -> seconds; numbers pass through; else 0."""
    nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", str(v))]
    if len(nums) >= 6:
        y, mo, d, h, mi, s = nums[:6]
        return pd.Timestamp(int(y), int(mo), int(d), int(h), int(mi)).timestamp() + s
    return nums[0] if nums else 0.0


def find_metadata(root: str | Path = DEFAULT_ROOT) -> Path | None:
    """Locate metadata.csv under ``root`` (sub-folders allowed)."""
    r = Path(root)
    if not r.exists():
        return None
    hits = sorted(r.rglob("metadata.csv"))
    return hits[0] if hits else None


def list_nasa_batteries(root: str | Path = DEFAULT_ROOT) -> list[str]:
    """Battery ids that have discharge cycles, e.g. ['B0005', 'B0006', ...]; [] if no dataset."""
    meta = find_metadata(root)
    if meta is None:
        return []
    try:
        df = pd.read_csv(meta, usecols=["type", "battery_id"])
    except (ValueError, OSError):
        return []
    return sorted(df.loc[df["type"].astype(str).str.strip() == "discharge", "battery_id"].astype(str).unique())


def load_nasa_csv(battery_id: str, root: str | Path = DEFAULT_ROOT) -> Battery:
    """Load all cycles of one battery from the CSV dataset into a :class:`Battery` (source ``"lab"``)."""
    meta_path = find_metadata(root)
    if meta_path is None:
        raise DataValidationError(
            "Fichier metadata.csv de la NASA introuvable.",
            "Voir docs/data-sources.md pour l'organisation des dossiers.",
        )
    try:
        meta = pd.read_csv(meta_path)
    except Exception as exc:
        raise DataValidationError("Impossible de lire metadata.csv.") from exc
    missing = {"type", "battery_id", "filename"} - set(meta.columns)
    if missing:
        raise DataValidationError(f"Il manque des colonnes dans metadata.csv : {', '.join(sorted(missing))}.")
    rows = meta[meta["battery_id"].astype(str) == battery_id]
    if rows.empty:
        raise DataValidationError(f"La batterie {battery_id} n'est pas dans metadata.csv.")
    if "test_id" in rows.columns:
        rows = rows.sort_values("test_id", kind="stable")
    data_dir = meta_path.parent / "data"
    cycles: list[Cycle] = []
    t_first: float | None = None
    for i, row in enumerate(rows.itertuples(index=False)):
        r = row._asdict()
        ctype = str(r["type"]).strip()
        if ctype not in ("charge", "discharge", "impedance"):
            continue
        start = _start_seconds(r.get("start_time", 0))
        t_first = start if t_first is None else t_first
        series = None
        if ctype != "impedance":
            f = data_dir / str(r["filename"])
            if not f.exists():
                continue
            ts = pd.read_csv(f)
            if not set(SERIES_COLS) <= set(ts.columns):
                continue
            ts = ts[list(SERIES_COLS)].apply(pd.to_numeric, errors="coerce").dropna()
            series = MeasurementSeries(*(ts[c].to_numpy(float) for c in SERIES_COLS))
        res = None
        re_, rct = _num(r.get("Re")), _num(r.get("Rct"))
        if re_ is not None and rct is not None:
            res = abs(re_) + abs(rct)
        amb = _num(r.get("ambient_temperature"))
        amb = 24.0 if amb is None else amb
        cap = _num(r.get("Capacity")) if ctype == "discharge" else None
        cycles.append(Cycle(i, ctype, amb, start - t_first, series, cap, res))  # type: ignore[arg-type]
    if not any(c.type == "discharge" and c.series is not None for c in cycles):
        raise DataValidationError(
            f"Aucun fichier de décharge trouvé pour {battery_id}.",
            "Vérifiez que le dossier data/ est à côté de metadata.csv.",
        )
    return Battery(battery_id, "Li-ion 18650 (NASA PCoE)", 2.0, 0.0, "lab", "Ah", cycles)


def write_nasa_csv(battery: Battery, root: str | Path) -> Path:
    """Write a battery in the same CSV layout (used for tests and for exporting synthetic cells)."""
    root = Path(root)
    (root / "data").mkdir(parents=True, exist_ok=True)
    meta = []
    for k, c in enumerate(battery.cycles, start=1):
        if c.series is None:
            continue
        name = f"{k:05d}.csv"
        pd.DataFrame(
            {
                "Time": c.series.time,
                "Voltage_measured": c.series.voltage,
                "Current_measured": c.series.current,
                "Temperature_measured": c.series.temperature,
            }
        ).to_csv(root / "data" / name, index=False)
        meta.append(
            {
                "type": c.type,
                "start_time": c.start_time,
                "ambient_temperature": c.ambient_temperature,
                "battery_id": battery.id,
                "test_id": k,
                "filename": name,
                "Capacity": c.recorded_capacity,
                "Re": None,
                "Rct": None,
            }
        )
    path = root / "metadata.csv"
    pd.DataFrame(meta).to_csv(path, index=False)
    return path
