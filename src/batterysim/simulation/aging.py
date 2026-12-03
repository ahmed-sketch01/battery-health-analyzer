r"""Semi-empirical pack aging model (capacity-fade ODE) and scenario projection.

Governing equation for the fractional capacity loss :math:`L(t)` (t in days):

.. math::
    \frac{dL}{dt} = \frac{k_\mathrm{cal}\, f_T(T(t))\, f_\mathrm{SoC}
          \;+\; k_\mathrm{cyc}\, f_T(T(t))\, f_\mathrm{fast}\, f_\mathrm{DoD}\, \dot N_\mathrm{FEC}}
          {1 + L/L_s}

* :math:`f_T = \exp[-E_a/R_g\,(1/T_b - 1/T_\mathrm{ref})]` Arrhenius acceleration,
  battery temperature :math:`T_b = 0.5\,T_\mathrm{amb}(t) + 0.5\cdot 25^\circ C` (assumes a thermally
  managed pack), seasonal ambient :math:`T_\mathrm{amb}(t)=\bar T + A\sin(2\pi t/365)`.
* :math:`f_\mathrm{SoC} = \exp[1.2(\mathrm{SoC}_\mathrm{rest}-0.5)]`, resting SoC
  :math:`0.3\,\mathrm{low}+0.7\,\mathrm{high}` of the charge window (cars rest after charging).
* :math:`f_\mathrm{fast} = 1 + 1.5\,s_\mathrm{DCFC}`, :math:`f_\mathrm{DoD}=(\mathrm{DoD}/0.6)^{0.5}`.
* :math:`\dot N_\mathrm{FEC}` = full equivalent cycles per day = (km/day x kWh/km) / pack kWh.
* The denominator :math:`1+L/L_s` makes fade decelerate as the SEI layer thickens. With constant
  coefficients :math:`k` the exact solution is
  :math:`L(t) = L_s\big(\sqrt{1 + 2(kt + L_0 + L_0^2/2L_s)/L_s} - 1\big)` (used for validation).

==========  =========================================  ========
parameter   meaning                                     unit
==========  =========================================  ========
k_cal       calendar fade rate at 25 C, SoC 0.5         1/day
k_cyc       cycle fade per full equivalent cycle         1/FEC
L_s         deceleration scale                           -
E_a         activation energy                            J/mol
==========  =========================================  ========

The coefficients are calibrated (see :func:`calibration_report`) so that a typical profile
(temperate, 20 % DCFC, ~13,000 km/yr, 20-80 % window) loses about 1.8-2 %/year over the first
years, matching published fleet averages (docs/data-sources.md). They are *model-based estimates*,
not measurements of any specific vehicle.

Resistance growth is linked to fade: :math:`R/R_\mathrm{new} = 1 + 1.4\,L` (model assumption).

The ODE has a time-varying coefficient (seasons), so it is integrated numerically with RK4
(default) or forward Euler; the state is a vector so an entire uncertainty ensemble is advanced
in one integration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from batterysim.models import UsageProfile
from batterysim.numerics import roots
from batterysim.numerics.interpolation import linear_eval
from batterysim.numerics.ode import solve_ivp_fixed

R_GAS = 8.314
CLIMATES = {"cold": (4.0, 12.0), "temperate": (11.0, 8.0), "hot": (26.0, 7.0)}  # (mean, amplitude) deg C


@dataclass(frozen=True)
class AgingParams:
    k_cal: float = 5.8e-5  # 1/day
    k_cyc: float = 8.5e-5  # 1/FEC
    l_s: float = 0.25
    e_a: float = 30_000.0  # J/mol
    t_ref_c: float = 25.0
    resistance_per_loss: float = 1.4


def usage_factors(u: UsageProfile, pack_kwh: float) -> dict[str, float]:
    """Dimensionless stress factors and cycling rate derived from the usage profile."""
    lo, hi = u.soc_window
    soc_rest = 0.3 * lo + 0.7 * hi
    dod = max(hi - lo, 0.05)
    fec_per_day = (u.km_per_week / 7.0) * u.consumption_kwh_per_km / max(pack_kwh, 1.0)
    return {
        "f_soc": float(np.exp(1.2 * (soc_rest - 0.5))),
        "f_fast": 1.0 + 1.5 * u.fast_charge_share,
        "f_dod": float((dod / 0.6) ** 0.5),
        "fec_per_day": fec_per_day,
    }


def ambient_temperature(t_days: np.ndarray | float, climate: str) -> np.ndarray:
    mean, amp = CLIMATES.get(climate, CLIMATES["temperate"])
    return mean + amp * np.sin(2 * np.pi * np.asarray(t_days, float) / 365.0)


def arrhenius(t_batt_c: np.ndarray | float, p: AgingParams) -> np.ndarray:
    tk = np.asarray(t_batt_c, float) + 273.15
    return np.exp(-p.e_a / R_GAS * (1.0 / tk - 1.0 / (p.t_ref_c + 273.15)))


def make_rhs(
    u: UsageProfile,
    pack_kwh: float,
    p: AgingParams,
    scale_cal: np.ndarray | float = 1.0,
    scale_cyc: np.ndarray | float = 1.0,
):
    """dL/dt for a (vector) state L; ``scale_*`` perturb rates per ensemble member."""
    f = usage_factors(u, pack_kwh)
    cal = p.k_cal * f["f_soc"] * np.asarray(scale_cal, float)
    cyc = p.k_cyc * f["f_fast"] * f["f_dod"] * f["fec_per_day"] * np.asarray(scale_cyc, float)

    def rhs(t: float, L: np.ndarray) -> np.ndarray:
        t_b = 0.5 * ambient_temperature(t, u.climate) + 0.5 * 25.0
        return arrhenius(t_b, p) * (cal + cyc) / (1.0 + L / p.l_s)

    return rhs


def analytic_constant(k: float, l0: float, l_s: float, t: np.ndarray) -> np.ndarray:
    """Exact solution of dL/dt = k / (1 + L/L_s), L(0) = L0."""
    c = l0 + l0**2 / (2 * l_s)
    return l_s * (np.sqrt(1 + 2 * (k * np.asarray(t, float) + c) / l_s) - 1)


@dataclass
class Projection:
    t_years: np.ndarray
    soh: np.ndarray  # (n_t, n_members)
    method: str
    h_days: float

    def percentile(self, q: float) -> np.ndarray:
        return np.percentile(self.soh, q, axis=1)


def project(
    u: UsageProfile,
    pack_kwh: float,
    soh0: float | np.ndarray,
    years: float = 25.0,
    h_days: float = 7.0,
    method: str = "rk4",
    p: AgingParams | None = None,
    scale_cal: np.ndarray | float = 1.0,
    scale_cyc: np.ndarray | float = 1.0,
    t0_days: float = 0.0,
) -> Projection:
    """Integrate SoH forward from ``soh0`` (scalar or ensemble vector)."""
    u.validate()
    p = p or AgingParams()
    l0 = 1.0 - np.atleast_1d(np.asarray(soh0, float))
    n = max(l0.size, np.size(scale_cal), np.size(scale_cyc))
    l0 = np.broadcast_to(l0, (n,)).copy()
    rhs = make_rhs(u, pack_kwh, p, scale_cal, scale_cyc)

    def shifted(t: float, L: np.ndarray) -> np.ndarray:
        return rhs(t + t0_days, L)

    res = solve_ivp_fixed(
        shifted, (0.0, years * 365.0), l0, h_days, method, project=lambda L: np.clip(L, 0.0, 1.0)
    )
    return Projection(res.t / 365.0, 1.0 - res.y, method, h_days)


def years_to_threshold(t_years: np.ndarray, soh: np.ndarray, threshold: float = 0.8) -> float | None:
    """Root of the (piecewise-linear interpolated) trajectory minus threshold, via bisection."""
    if soh[0] <= threshold:
        return 0.0
    below = np.flatnonzero(soh <= threshold)
    if below.size == 0:
        return None
    k = int(below[0])
    res = roots.bisection(
        lambda t: float(linear_eval(t_years, soh, [t])[0]) - threshold,
        float(t_years[k - 1]),
        float(t_years[k]),
        tol=1e-6,
    )
    return res.root if res.converged else None


def calibration_report(p: AgingParams | None = None) -> dict[str, float]:
    """Average fade rate (%/yr over 4 years) for the reference 'typical' profile."""
    u = UsageProfile(fast_charge_share=0.2, soc_window=(0.2, 0.8), climate="temperate", km_per_week=250)
    pr = project(u, 75.0, 1.0, years=4.0, h_days=1.0, p=p)
    return {"fade_pct_per_year_first_4y": float((1 - pr.soh[-1, 0]) * 100 / 4)}


def resistance_increase(soh: float, p: AgingParams | None = None) -> float:
    """Model-based relative resistance increase vs new for a given SoH."""
    return (p or AgingParams()).resistance_per_loss * (1.0 - soh)
