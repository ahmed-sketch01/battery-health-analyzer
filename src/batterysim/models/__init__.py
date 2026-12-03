"""Domain data models. Plain dataclasses so the core stays UI-agnostic and serialisable."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Source = Literal["lab", "vehicle", "synthetic"]
CycleType = Literal["charge", "discharge", "impedance"]
Provenance = Literal["measured", "model", "synthetic", "reference"]
Confidence = Literal["Indicative", "Good", "High"]
Climate = Literal["cold", "temperate", "hot"]


@dataclass
class MeasurementSeries:
    """Time series of one cycle. Units: s, V, A (negative = discharge), deg C."""

    time: NDArray[np.float64]
    voltage: NDArray[np.float64]
    current: NDArray[np.float64]
    temperature: NDArray[np.float64]

    def __post_init__(self) -> None:
        self.time = np.asarray(self.time, dtype=float)
        self.voltage = np.asarray(self.voltage, dtype=float)
        self.current = np.asarray(self.current, dtype=float)
        self.temperature = np.asarray(self.temperature, dtype=float)
        n = self.time.size
        if not all(a.size == n for a in (self.voltage, self.current, self.temperature)):
            raise ValueError("All measurement arrays must have the same length.")

    def __len__(self) -> int:
        return int(self.time.size)


@dataclass
class Cycle:
    """One charge, discharge or impedance cycle."""

    index: int
    type: CycleType
    ambient_temperature: float  # deg C
    start_time: float  # s since first cycle (or epoch)
    series: MeasurementSeries | None = None
    recorded_capacity: float | None = None  # Ah, as stored in the dataset (discharge only)
    resistance: float | None = None  # ohm (impedance cycles: Re + Rct)


@dataclass
class Battery:
    """A cell or pack. ``nominal_capacity`` in Ah (cell) or kWh (pack, see ``capacity_unit``)."""

    id: str
    chemistry: str
    nominal_capacity: float
    age: float  # years
    source: Source
    capacity_unit: str = "Ah"
    cycles: list[Cycle] = field(default_factory=list)

    def discharge_cycles(self) -> list[Cycle]:
        return [c for c in self.cycles if c.type == "discharge"]

    def impedance_cycles(self) -> list[Cycle]:
        return [c for c in self.cycles if c.type == "impedance"]


@dataclass
class HealthRecord:
    """Health derived from one discharge cycle."""

    cycle_index: int
    capacity: float  # Ah
    soh: float  # fraction 0..1
    internal_resistance: float | None = None  # ohm
    recorded_capacity: float | None = None


@dataclass
class UsageProfile:
    """How the vehicle is used. ``soc_window`` as fractions (low, high)."""

    fast_charge_share: float = 0.2  # fraction of energy from DC fast charging
    soc_window: tuple[float, float] = (0.2, 0.8)
    climate: Climate = "temperate"
    km_per_week: float = 250.0
    consumption_kwh_per_km: float = 0.17

    def validate(self) -> None:
        lo, hi = self.soc_window
        if not (0 <= lo < hi <= 1):
            raise ValueError("La plage de charge doit vérifier 0 <= bas < haut <= 100 %.")
        if not 0 <= self.fast_charge_share <= 1:
            raise ValueError("La part de recharge rapide doit être entre 0 % et 100 %.")
        if self.km_per_week < 0:
            raise ValueError("La distance par semaine ne peut pas être négative.")
        if self.climate not in ("cold", "temperate", "hot"):
            raise ValueError("Le climat doit être froid, tempéré ou chaud.")


@dataclass
class VehicleInfo:
    """Level-1 vehicle description (from the input wizard)."""

    model: str = "Generic EV"
    year: int = 2021
    age_years: float = 4.0
    mileage_km: float = 45_000.0
    battery_kwh: float = 75.0
    chemistry: str = "NMC"


@dataclass
class Finding:
    """One statement in a report, tagged with where it came from."""

    text: str
    provenance: Provenance
    severity: Literal["info", "good", "warn"] = "info"


@dataclass
class MethodNote:
    """Transparency entry: what numerical method produced a number and how accurate it is."""

    title: str
    method: str
    formula: str
    detail: str
    error: str = ""
    provenance: Provenance = "model"
    table: list[dict[str, object]] = field(default_factory=list)


@dataclass
class Range:
    """Uncertainty range with a central estimate."""

    low: float
    central: float
    high: float
    unit: str = ""


@dataclass
class ScenarioResult:
    """One usage scenario's projection."""

    name: str
    description: str
    years_to_80: Range
    km_to_80: Range
    t_years: list[float]
    soh_central: list[float]
    soh_low: list[float]
    soh_high: list[float]


@dataclass
class HealthReport:
    """Single source of truth for on-screen results and exported reports."""

    soh: Range  # fraction
    remaining_life_range: Range  # years until 80% SoH
    remaining_km_range: Range | None
    confidence: Confidence
    input_level: int
    persona: Literal["owner", "buyer"]
    headline: str
    meaning: str
    findings: list[Finding] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    metrics: dict[str, object] = field(default_factory=dict)
    trend: dict[str, list[float]] = field(default_factory=dict)  # x, soh, fit_x, fit_soh
    scenarios: list[ScenarioResult] = field(default_factory=list)
    buyer_verdict: dict[str, object] | None = None
    habit_ranking: list[dict[str, object]] = field(default_factory=list)
    methods: list[MethodNote] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    data_provenance: dict[str, str] = field(default_factory=dict)
    improve_confidence: list[str] = field(default_factory=list)
    vehicle: VehicleInfo | None = None
    usage: UsageProfile | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
