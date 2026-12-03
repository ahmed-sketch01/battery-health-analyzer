# Numerical methods — what, where, how validated, how applied

All core methods live in `src/batterysim/numerics/` (pure NumPy, no battery knowledge, no SciPy).
Full formulas are in each module's docstring and are shown in the app (**Details → Method details** and
**Numerical methods lab**). Measured numbers: `docs/validation-report.md` (`python scripts/validate_numerics.py`).

| Method | Module | Analytical demo / test | Battery application | Errors reported |
|---|---|---|---|---|
| Composite trapezoid (non-uniform Δt) | `integration.trapezoid` | ∫sin, order 2.00; exact for linear; = SciPy | Capacity `Q = ∫−I dt/3600` per discharge | abs/rel error vs exact; vs dataset-recorded capacity |
| Composite Simpson 1/3 (uniform, even n) | `integration.simpson` | ∫sin, order 4.02; exact for cubics | Cross-check of capacity | trapezoid−Simpson difference |
| Irregular-sampling strategy | `integration.simpson_resampled` | random grids on ∫sin | Simpson on irregular logs via PCHIP resampling | interpolation + quadrature error, discrepancy vs trapezoid |
| Lagrange (basis form) | `interpolation.lagrange_eval` | equals Newton to round-off; reproduces polynomials | — (demo only, by design) | max error, Lebesgue constant |
| Newton divided differences | `interpolation.newton_*` | Runge function, uniform nodes | — (demo only) | max error |
| Chebyshev nodes | `interpolation.chebyshev_nodes` | Runge: error 0.40→0.015 as n 5→21 | — | max error, Lebesgue constant ≈ 2–3 |
| Piecewise linear / PCHIP / natural spline (Thomas) | `interpolation.*` | error bound h²/8; = SciPy (3e-16) | Discharge-curve alignment V(q); resampling; root-finding on projected curves | hold-out (leave-every-other-sample) RMS/max error in mV |
| Bisection | `roots.bisection` | x³−2x−5, √2 | 80 % SoH crossing (cycles, km, years) | iteration history, residual, bracket, status |
| Newton–Raphson (analytic or FD derivative) | `roots.newton` | quadratic convergence | crossing on fitted trend (analytic derivative) | same + zero-derivative / divergence status |
| Secant | `roots.secant` | order ≈ 1.6 | crossing on fitted trend | same |
| Householder QR least squares | `fitting.*` | = NumPy polyfit | degradation trend (linear / quadratic / power) | RMSE, R², back-test |
| Forward Euler | `ode.forward_euler` | y'=−y order 1.01; instability for h>2/|λ| | aging projections (comparison), electro-thermal model | error vs analytic & vs RK4 reference |
| RK4 | `ode.rk4` | order 4.07; analytic aging solution to 1e-13 | aging ensemble, electro-thermal cell model, synthetic data | conservation residuals (charge 1e-14, energy 1e-8) |

## Comparisons and trade-offs

- **Trapezoid vs Simpson**: Simpson converges much faster on smooth, uniformly sampled functions, but measured
  logs are irregular and noisy. The trapezoid rule handles any Δt and, for noise, is as accurate as anything
  higher-order (the noise dominates). Simpson is kept as a cross-check after documented resampling.
- **Global polynomial vs piecewise**: uniform-node global interpolation diverges (Runge; Lebesgue constant
  1.1×10⁴ at 21 nodes) and amplifies measurement noise by that factor; Chebyshev nodes fix the node problem but
  real data aren't sampled at Chebyshev nodes. Therefore battery curves use piecewise (PCHIP) interpolation and
  trends use low-degree least squares. High-degree global polynomials are never fitted to noisy data.
- **Bisection vs Newton vs Secant**: bisection is guaranteed given a bracket but slow (44 iterations to 1e-13);
  Newton needs a derivative and a good start (6 iterations) and can fail (zero derivative, divergence — both
  demonstrated); secant needs no derivative (7 iterations). In the app all three run and must agree; the bracket
  for bisection comes from a scan of the trend.
- **Euler vs RK4**: Euler is first order and needs ~10⁴× more steps for the same accuracy; RK4 at a 7-day step
  is accurate to ~1e-12 on the aging ODE. Both are explicit: the models are non-stiff (fastest time constant ≈
  30 s for the RC pair vs 1 s steps), so implicit methods are unnecessary.
- **Model selection**: the trend model is selected by back-test (out-of-sample) error, not in-sample fit —
  in-sample RMSE always favours the most flexible model. Models with back-test error > 2.5× the best are
  excluded from the uncertainty ensemble (reported in the UI).

## Limitations and failure cases

- Simpson is rejected on non-uniform or odd-interval data (explicit error).
- Root finding reports `invalid_bracket`, `zero_derivative`, `diverged`, `max_iter`, `non_finite` instead of
  raising; the UI shows the status.
- Trend extrapolation far beyond the data is uncertain; ranges come from the ensemble (models × windows ×
  residual bootstrap), and back-test errors are shown.
- Capacity regeneration spikes (NASA cells after rests) are removed with a running median before fitting.
- Lab cell cycles (100 % DoD, 1C) are harsher than driving and are not converted to pack years.
