# Notebooks

Interactive demonstrations live in the app (**Analyze → Details → Numerical methods lab**) and the reproducible
validation run is `scripts/validate_numerics.py` (writes `docs/validation-report.md`). Exploratory notebooks
can import the package directly:

```python
from batterysim.simulation.synthetic import generate_synthetic_cell
from batterysim.analysis.pipeline import analyze_battery
a = analyze_battery(generate_synthetic_cell())
```
