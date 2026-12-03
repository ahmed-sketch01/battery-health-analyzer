r"""Coupled electrical (1-RC Thevenin) and lumped thermal cell model.

Governing equations (discharge current :math:`i(t) > 0`; data convention stores :math:`I=-i`):

.. math::
    \frac{d\,\mathrm{SoC}}{dt} = -\frac{i}{3600\,Q}, \qquad
    \frac{dV_1}{dt} = -\frac{V_1}{R_1C_1} + \frac{i}{C_1}, \qquad
    m c_p \frac{dT}{dt} = i^2 R_0(T) + \frac{V_1^2}{R_1} - hA\,(T - T_\infty)

    V = \mathrm{OCV}(\mathrm{SoC}) - i R_0(T) - V_1, \qquad
    R_0(T) = R_{0,\mathrm{ref}}\exp\!\Big[E_R\Big(\tfrac1T-\tfrac1{T_\mathrm{ref}}\Big)\Big]

=============  ==========================================  ========
symbol         meaning                                      unit
=============  ==========================================  ========
SoC            state of charge                              - (0..1)
Q              capacity                                     Ah
V1             RC-pair (polarisation) voltage                V
R0, R1         ohmic / polarisation resistance              ohm
C1             polarisation capacitance                     F
T, T_inf       cell / ambient temperature                   K
m, c_p         mass, specific heat                          kg, J/(kg K)
hA             convective conductance                       W/K
E_R            activation temperature (Ea / R_gas)           K
=============  ==========================================  ========

Initial conditions: SoC(0)=SoC0 (default 1), V1(0)=0 (rested), T(0)=T_inf. Boundary condition:
convective exchange with constant ambient. Assumptions: lumped (uniform) cell temperature, single
RC pair, OCV independent of temperature and hysteresis-free, no aging within one cycle.

Conservation checks (:func:`conservation_checks`):

* charge: :math:`3600\,Q\,(\mathrm{SoC}_0-\mathrm{SoC}_\mathrm{end}) = \int i\,dt`
* energy: :math:`\int \mathrm{OCV}\,i\,dt = \int V i\,dt + \int i^2R_0\,dt + \int V_1^2/R_1\,dt
  + \tfrac12C_1V_1^2|_\mathrm{end}`
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from batterysim.numerics import integration as quad
from batterysim.numerics.ode import solve_ivp_fixed

KELVIN = 273.15


@dataclass(frozen=True)
class CellParams:
    capacity_ah: float = 2.0
    r0: float = 0.07
    r1: float = 0.03
    c1: float = 1000.0
    mass_kg: float = 0.045
    cp: float = 1000.0
    h_a: float = 0.05
    e_r: float = 1500.0  # K
    t_ref_k: float = 298.15
    v_min: float = 2.7
    v_max: float = 4.2

    def aged(self, capacity_loss: float, resistance_growth_per_loss: float = 1.4) -> CellParams:
        """Parameters after a fractional capacity loss (resistance grows with fade)."""
        g = 1.0 + resistance_growth_per_loss * capacity_loss
        return replace(self, capacity_ah=self.capacity_ah * (1 - capacity_loss), r0=self.r0 * g, r1=self.r1 * g)


def ocv(soc: np.ndarray | float) -> np.ndarray:
    """Empirical NMC-like open-circuit voltage curve [V]; monotone, 2.7 V at 0 and 4.2 V at 1."""
    s = np.clip(np.asarray(soc, dtype=float), 0.0, 1.0)
    return 2.7 + 1.0 * s + 0.4 * (1.0 - np.exp(-12.0 * s)) / (1.0 - np.exp(-12.0)) + 0.1 * s**3


def r0_at(p: CellParams, t_k: float) -> float:
    return p.r0 * float(np.exp(p.e_r * (1.0 / t_k - 1.0 / p.t_ref_k)))


def make_rhs(
    p: CellParams, current: Callable[[float], float], t_amb_k: float, thermal: bool = True
) -> Callable[[float, np.ndarray], np.ndarray]:
    """Right-hand side for state y = [SoC, V1, T]; ``current(t)`` is discharge-positive."""

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        soc, v1, tk = y
        i = current(t)
        r0 = r0_at(p, tk) if thermal else p.r0
        dsoc = -i / (3600.0 * p.capacity_ah)
        dv1 = -v1 / (p.r1 * p.c1) + i / p.c1
        dt = (i * i * r0 + v1 * v1 / p.r1 - p.h_a * (tk - t_amb_k)) / (p.mass_kg * p.cp) if thermal else 0.0
        return np.array([dsoc, dv1, dt])

    return rhs


@dataclass
class SimResult:
    time: np.ndarray
    voltage: np.ndarray
    current: np.ndarray  # discharge positive
    temperature_c: np.ndarray
    soc: np.ndarray
    v1: np.ndarray
    method: str
    h: float
    params: CellParams
    stopped_at_cutoff: bool
    constraint_violations: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def delivered_ah(self) -> float:
        return quad.trapezoid(self.current, self.time) / 3600.0


def simulate(
    p: CellParams,
    current: float | Callable[[float], float],
    t_end: float,
    h: float = 1.0,
    method: str = "rk4",
    t_amb_c: float = 24.0,
    soc0: float = 1.0,
    thermal: bool = True,
    stop_at_cutoff: bool = True,
) -> SimResult:
    """Simulate the cell under a current profile until ``t_end`` or the voltage cut-off."""
    cur = current if callable(current) else (lambda _t, c=float(current): c)
    t_amb = t_amb_c + KELVIN

    def terminal(t: float, y: np.ndarray) -> float:
        return float(ocv(y[0])) - cur(t) * (r0_at(p, y[2]) if thermal else p.r0) - y[1]

    def project(y: np.ndarray) -> np.ndarray:
        return np.array([min(max(y[0], 0.0), 1.0), y[1], max(y[2], 1.0)])

    stop = (lambda t, y: terminal(t, y) <= p.v_min or y[0] <= 0.0) if stop_at_cutoff else None
    res = solve_ivp_fixed(
        make_rhs(p, cur, t_amb, thermal),
        (0.0, t_end),
        [soc0, 0.0, t_amb],
        h,
        method,
        project=project,
        stop=stop,
    )
    soc, v1, tk = res.y[:, 0], res.y[:, 1], res.y[:, 2]
    i = np.array([cur(t) for t in res.t])
    v = np.array([terminal(t, y) for t, y in zip(res.t, res.y, strict=True)])
    sim = SimResult(res.t, v, i, tk - KELVIN, soc, v1, method, h, p, res.stopped_early, notes=res.notes)
    sim.constraint_violations = physical_checks(sim)
    return sim


def physical_checks(sim: SimResult) -> list[str]:
    """Return a list of violated physical constraints (empty if all fine)."""
    issues = []
    if np.any(sim.temperature_c + KELVIN <= 0):
        issues.append("La température est descendue au zéro absolu ou en dessous.")
    if np.any((sim.soc < -1e-9) | (sim.soc > 1 + 1e-9)):
        issues.append("SoC left [0, 1].")
    if np.any(sim.voltage < 0) or np.any(sim.voltage > 5.0):
        issues.append("Tension aux bornes hors de 0-5 V.")
    if np.any(sim.temperature_c > 80):
        issues.append("Température de cellule au-dessus de 80 °C (zone de risque d'emballement thermique).")
    return issues


def conservation_checks(sim: SimResult) -> dict[str, float]:
    """Relative charge and energy balance residuals (should be ~0 up to discretisation error)."""
    p, t, i = sim.params, sim.time, sim.current
    q_int = quad.trapezoid(i, t)
    q_soc = 3600.0 * p.capacity_ah * (sim.soc[0] - sim.soc[-1])
    r0 = np.array([r0_at(p, tk + KELVIN) for tk in sim.temperature_c])
    e_ocv = quad.trapezoid(ocv(sim.soc) * i, t)
    e_out = quad.trapezoid(sim.voltage * i, t)
    e_r0 = quad.trapezoid(i * i * r0, t)
    e_r1 = quad.trapezoid(sim.v1**2 / p.r1, t)
    e_c1 = 0.5 * p.c1 * (sim.v1[-1] ** 2 - sim.v1[0] ** 2)
    return {
        "charge_rel_residual": abs(q_int - q_soc) / max(abs(q_soc), 1e-12),
        "energy_rel_residual": abs(e_ocv - e_out - e_r0 - e_r1 - e_c1) / max(abs(e_ocv), 1e-12),
    }


def analytic_constant_current(p: CellParams, i: float, t: np.ndarray, soc0: float = 1.0) -> dict[str, np.ndarray]:
    """Exact SoC(t) and V1(t) for constant current (electrical sub-model)."""
    tau = p.r1 * p.c1
    return {"soc": soc0 - i * t / (3600 * p.capacity_ah), "v1": i * p.r1 * (1 - np.exp(-t / tau))}


def analytic_thermal_step(q_w: float, h_a: float, m_cp: float, t_amb: float, t: np.ndarray) -> np.ndarray:
    """Exact lumped temperature for a constant heat source: T = T_inf + Q/hA (1 - exp(-hA t / m c_p))."""
    return t_amb + q_w / h_a * (1 - np.exp(-h_a * t / m_cp))
