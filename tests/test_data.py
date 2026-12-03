"""Importers: schema validation and friendly errors."""

import pytest

from batterysim.data import diagnostic, raw, reference
from batterysim.data.errors import DataValidationError


def test_diagnostic_template_parses():
    r = diagnostic.parse_diagnostic(diagnostic.DIAGNOSTIC_TEMPLATE.encode())
    assert r.soh_percent == pytest.approx(92.4) and len(r.history_km) == 3


def test_diagnostic_key_value():
    r = diagnostic.parse_diagnostic(b"field,value\nsoh_percent,0.93\nmileage_km,40000\n")
    assert r.soh_percent == pytest.approx(93.0) and r.mileage_km == 40000


@pytest.mark.parametrize("content", [b"", b"mileage_km\n100\n", b"soh_percent\n250\n", b"soh_percent\nabc\n"])
def test_diagnostic_errors_are_friendly(content):
    with pytest.raises(DataValidationError) as e:
        diagnostic.parse_diagnostic(content)
    assert e.value.user_message


def test_raw_round_trip(syn_cell):
    csv = raw.battery_to_raw_csv(syn_cell).encode()
    b = raw.load_raw_csv(csv)
    assert len(b.discharge_cycles()) == len(syn_cell.discharge_cycles())


def test_nasa_csv_round_trip(syn_cell, tmp_path):
    from batterysim.data import nasa

    sub = syn_cell.cycles[:8]
    small = type(syn_cell)("B0005", syn_cell.chemistry, 2.0, 0.0, "lab", "Ah", sub)
    nasa.write_nasa_csv(small, tmp_path / "cleaned_dataset")
    assert nasa.list_nasa_batteries(tmp_path) == ["B0005"]
    b = nasa.load_nasa_csv("B0005", tmp_path)
    assert b.source == "lab" and len(b.discharge_cycles()) == 8
    assert b.cycles[0].recorded_capacity == pytest.approx(sub[0].recorded_capacity)
    with pytest.raises(DataValidationError):
        nasa.load_nasa_csv("B9999", tmp_path)


def test_nasa_missing_dataset(tmp_path):
    from batterysim.data import nasa

    assert nasa.list_nasa_batteries(tmp_path) == []
    with pytest.raises(DataValidationError, match="metadata.csv"):
        nasa.load_nasa_csv("B0005", tmp_path)


def test_raw_unit_check():
    rows = "cycle,time,voltage,current,temperature\n" + "".join(f"1,{t},3700,-2,25\n" for t in range(10))
    with pytest.raises(DataValidationError, match="0-5 V"):
        raw.load_raw_csv(rows.encode())


def test_raw_missing_columns():
    with pytest.raises(DataValidationError, match="Il manque"):
        raw.load_raw_csv(b"time,voltage\n1,3.7\n")


def test_reference_monotone():
    a = reference.expected_soh(2, 30_000).expected
    b = reference.expected_soh(6, 90_000).expected
    assert 100 > a > b > 80
    assert reference.expected_soh(4, 60_000, "hot").expected < reference.expected_soh(4, 60_000).expected
