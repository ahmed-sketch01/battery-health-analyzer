# Battery Health Analyzer (Voltwise)

EV battery checkup, degradation projection, scenario simulation and owner/buyer advice — built as a
**numerical analysis and scientific computing** application. Integration, interpolation, root finding and
Euler/RK4 time stepping are implemented from scratch (NumPy only), validated against analytical solutions and
SciPy, and then applied to battery data. Every result is shown with uncertainty ranges, its numerical method,
error metrics and data provenance (measured / reference / model / synthetic).

## Quick start (Windows PowerShell)

Developed and tested with **CPython 3.14.5** (target: Python 3.14; 3.12+ supported).

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
pytest
streamlit run src/batterysim/ui/app.py
```

macOS/Linux: `python3.14 -m venv .venv && source .venv/bin/activate`, then the same commands.

Other commands:

```powershell
ruff check src tests                    # lint
python scripts/validate_numerics.py     # regenerate docs/validation-report.md
```

## Using real NASA data

The NASA PCoE battery dataset is not bundled. Use its **CSV version** (`metadata.csv` + `data/*.csv`) in
`data/nasa/`; the cells then appear in **Analyze → Raw data**. No MATLAB or `.mat` files are needed or read.
See `docs/data-sources.md`.

## Layout

```
src/batterysim/
  numerics/    pure numerical methods (integration, interpolation, roots, fitting, ode, errors)
  models/      dataclasses: Battery, Cycle, MeasurementSeries, HealthRecord, UsageProfile, HealthReport…
  data/        NASA loader, raw/diagnostic CSV importers, unit checks, reference SoH table
  analysis/    capacity integration, SoH, curve alignment, degradation fits, threshold roots, UQ, back-test
  simulation/  electro-thermal cell model, aging ODE, scenarios, synthetic data
  advisor/     owner habit ranking, buyer verdict, HealthReport builder, Markdown/HTML export
  ui/          Streamlit app (thin layer; all numbers come from HealthReport)
tests/         unit, convergence, validation and headless UI tests
docs/          numerical-methods.md, validation-report.md, data-sources.md, decisions.md
scripts/       validate_numerics.py
```

## Input levels

| Level | Input | Confidence |
|---|---|---|
| 1 Simple | model, year, mileage, battery size, habits, climate | Indicative |
| 2 Diagnostic | OBD-app / professional report CSV (template in Help) | Good |
| 3 Raw | time, voltage, current, temperature per cycle | High (cell-level, results in cycles) |

## Honesty rules built in

- Lifetimes are ranges (P10–P90 of an ensemble), never single promises.
- Measured, reference, model-based and synthetic numbers are labelled everywhere.
- Lab cell results are not presented as EV pack behaviour.
- Out of scope: BMS/safety control, electrochemical PDE models, price/tariff advice, live OBD streaming.

The first-visit tutorial remembers completion in `~/.batterysim/prefs.json`; replay it from **Help**.
