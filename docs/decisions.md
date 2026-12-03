# Phase decision notes

## Phase 0 — environment
- Requested Python 3.14.10; the machine has **CPython 3.14.5** (`py -0p`), used for the venv. All dependencies
  installed as wheels without issues on 3.14: numpy 2.5.5, pandas 3.1.2, streamlit 1.68.0, plotly 7.2.0,
  scipy 1.18.1, pytest 9.2.0, ruff. `requires-python = ">=3.12"` so 3.12/3.13 remain possible fallbacks.
- PowerShell 5.1 `Set-Content -Encoding utf8` writes a BOM; files are written with Python/IO APIs instead.

## Tier 1 — core numerics (built and tested first)
- Integration, interpolation (Lagrange, Newton, Chebyshev, linear, PCHIP, natural spline), root finding with
  diagnostics, QR least squares. 31 tests incl. SciPy cross-checks and convergence orders passed before any
  application code was written.
- Root solvers return a `RootResult` with status instead of raising, so the UI can never show a traceback.

## Tier 1 — data & analysis
- Capacity by trapezoid on the loaded segment (|I| > 50 mA); Simpson only after PCHIP resampling.
- SoH reference = mean of first 3 cycles (robust to a noisy first cycle).
- Trend model chosen by **back-test error** (the power law back-tests poorly on near-linear fade and is then
  excluded from the ensemble — reported, not hidden).
- No MATLAB anywhere: the NASA dataset is read in its CSV form with pandas (no .mat files, no SciPy at runtime). The dataset is not bundled; synthetic NASA-like
  cells are the fallback and are labelled.

## Tier 2 — simulation
- Electro-thermal 1-RC model with Arrhenius R0(T); charge/energy conservation checks; physical-constraint
  projection is counted and reported.
- Pack aging ODE with seasonal temperature (so a numerical solver is genuinely needed); its constant-coefficient
  form has an exact solution used for validation. Calibrated to ≈1.8 %/yr fleet average.
- Uncertainty ensembles are integrated as one vector state (fast).

## Tier 3 — application
- One `HealthReport` per analysis is the single source of truth for screen, Markdown and HTML exports.
- Level 3 (raw cell data) reports remaining life in **cycles**; no pack-year conversion (no justified scaling
  without pack configuration data).

## Interface mapping and discrepancies (provided screen designs)

| Design element | Mapped to | Note / discrepancy |
|---|---|---|
| Brand "Voltwise" | sidebar brand, page title | Spec name is "Battery Health Analyzer"; both shown. |
| Hero car photo | CSS gradient + road illustration | No image asset was provided; can drop one in later. |
| Home cards / "try a demo battery" | `persona`, `service.demo_report()` | — |
| Stepper Input → Results → Details | `wizard_step` 1–3 | Spec's 6 screens map: Start=Home, Choose situation=Home cards + persona toggle, Provide data=Input, Results & Compare scenarios=Results tabs, Method details=Details. |
| Model, Year, Mileage, Battery size, Charging habits, Climate | `VehicleInfo`, `UsageProfile` | Design lacks **charge limit** (`soc_window`) and **km/week** fields needed by `UsageProfile`; added ("Daily charge limit", "Distance per week", pre-filled from mileage/age). |
| "Have a diagnostic report? Choose file" | Level 2 `parse_diagnostic` | Design has no Level 3 entry point; added the "How much data do you have?" selector with Raw data. |
| SoH ring 91 %, "Good condition" | `report.soh`, `condition_label` | Ring also shows the uncertainty arc (always-visible uncertainty rule). |
| Capacity retained ≈ 91 % (≈ 68 kWh) | `metrics.capacity_retained_pct`, `usable_kwh_estimate` | — |
| Internal resistance ↑ 14 % vs new | `metrics.resistance_increase_pct` | Not measurable from Level 1/2 inputs → shown as **model estimate** tag. |
| Degradation trend 100 %→91 % vs km | `trend_chart` | Past segment is the *reference* path (dotted) unless readings exist; future = projection band. |
| "Indicative estimate" badge | `report.confidence` | — |
| Lifetime 4.5–7.0 years, "Confidence: Good" | `remaining_life_range`, `confidence` | Design pairs Level-1-style inputs with "Good"; per spec Level 1 = **Indicative**, Level 2 = Good, Level 3 = High. |
| Current habits vs Gentler charging cards | `scenarios[0]`, scenario "Gentler charging" | — |
| "How was this calculated?" … "validated data from NASA battery datasets" | expander | Wording made accurate: NASA data are used when present; otherwise synthetic data are labelled. |
| Not in design | Compare-scenarios tab, buyer verdict card, habit ranking, Details/exports, tutorial | Added per spec. |
