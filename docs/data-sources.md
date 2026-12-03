# Data sources

Every number in the app is tagged with its provenance: **measured**, **reference**, **model** or **synthetic**.

## 1. NASA PCoE Li-ion Battery Aging dataset (primary, experimental)

- B. Saha and K. Goebel (2007). *Battery Data Set*, NASA Prognostics Data Repository, NASA Ames Research
  Center, Moffett Field, CA.
- 18650 Li-ion cells (2 Ah rated), cycled at room temperature: CC 1.5 A charge to 4.2 V then CV to 20 mA;
  2 A CC discharge to a cut-off voltage (2.7 V for B0005); periodic EIS impedance cycles (Re, Rct). Run until
  ~30 % capacity fade.
- **No MATLAB.** NASA distributes the data as MATLAB `.mat` files; this project does not read them. It uses
  the **CSV version** of the same data (for example the "NASA Battery Dataset" CSV conversion published on
  Kaggle, folder `cleaned_dataset/`), read with pandas only.
- **Not bundled** (licence/size). To use it:
  1. Download the CSV version of the dataset.
  2. Copy it so that `data/nasa/metadata.csv` and `data/nasa/data/00001.csv …` exist (an extra sub-folder
     such as `data/nasa/cleaned_dataset/` is fine).
  3. The cells (B0005, B0006, …) appear automatically under **Analyze → Raw data → Data source**.
- Expected columns: `metadata.csv` — `type, start_time, ambient_temperature, battery_id, test_id, filename,
  Capacity, Re, Rct`; each cycle file — `Time, Voltage_measured, Current_measured, Temperature_measured`.
- Loader: `src/batterysim/data/nasa.py`. Integrated capacity is compared against the dataset's own `Capacity`
  field in the transparency panel (`rel_err_vs_recorded`).

Secondary / upgrade path: NASA Randomized & Recommissioned Battery dataset and CALCE datasets can be added as
further loaders producing the same `Battery`/`Cycle`/`MeasurementSeries` objects; any tool can also export to
the raw CSV format (`cycle,time,voltage,current,temperature`).

## 2. Reference SoH by age and mileage (reference data)

Used for Level-1 estimates and for the buyer verdict (`src/batterysim/data/reference.py`).

- Geotab (2020). *What can 6,000 electric vehicles tell us about EV battery health?* Telematics from ~6,300
  vehicles across 21 models; average ≈ 2.3 %/year, faster in hot climates and with frequent DC fast charging.
- Geotab (2024). Updated EV battery health analysis (~10,000 vehicles); average ≈ 1.8 %/year; heavy DC
  fast-charge use associated with markedly faster degradation (~3 %/year vs ~1.5 %/year for low use).

Our curve `SoH = 100 − 1.55·age·k_climate − 0.17·(km/10,000)·k_fast` (± (1.5 + 0.6·age) points) is a smooth
parameterisation chosen to reproduce those **published averages**. It is not raw data, not model-specific and
not a statement about any individual car. Climate (cold 0.9 / temperate 1.0 / hot 1.4) and fast-charge
multipliers are coarse assumptions. Please re-check the cited figures against the original publications before
using them in formal work.

## 3. Aging model coefficients (model)

`src/batterysim/simulation/aging.py` — calibrated so the typical profile loses ≈1.8 %/year over 4 years
(`aging.calibration_report()`); see `docs/validation-report.md`.

## 4. Synthetic data (synthetic)

`src/batterysim/simulation/synthetic.py` generates NASA-like cells (electro-thermal model + aging ODE + noise +
irregular sampling) for demos and tests whenever real data are absent. Always labelled synthetic in UI and
reports; never presented as measurements.

## 5. Vehicle presets

`src/batterysim/advisor/catalog.py` — approximate usable pack sizes (rounded public figures) used only to
pre-fill the form; users should overwrite with their exact value.
