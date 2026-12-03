import pytest

from batterysim.simulation.synthetic import generate_synthetic_cell


@pytest.fixture(scope="session")
def syn_cell():
    """Run-to-failure synthetic cell (crosses 80 % SoH)."""
    return generate_synthetic_cell(n_cycles=120, seed=7)


@pytest.fixture(scope="session")
def syn_analysis(syn_cell):
    from batterysim.analysis.pipeline import analyze_battery

    return analyze_battery(syn_cell, n_boot=20)
