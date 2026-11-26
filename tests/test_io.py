import pytest

from data_analysis import Catalog, DomainError
from data_analysis.io import scalar
from data_analysis.io.headers import parse_header_column


@pytest.mark.parametrize(
    "header,alias,kind,unit,channel,component,harmonic",
    [
        ("set_curr_16 (A)", "i16set", "current_source", "A", "16", "", ""),
        ("set_current_16 (uA)", "i16set", "current_source", "uA", "16", "", ""),
        ("ret_curr_76 (A)", "i76ret", "current_source", "A", "76", "", ""),
        ("set_volt_76 (V)", "v76set", "voltage_source", "V", "76", "", ""),
        ("ret_volt_76 (mV)", "v76ret", "voltage_source", "mV", "76", "", ""),
        ("meas_volt_X_23FH (V)", "v23xfh", "voltage_measure", "V", "23", "x", "fh"),
        ("meas_volt_Y_23SH (mV)", "v23ysh", "voltage_measure", "mV", "23", "y", "sh"),
        ("meas_volt_X_35FOH (V)", "v35xfoh", "voltage_measure", "V", "35", "x", "foh"),
        ("meas_volt_23 (V)", "v23", "voltage_measure", "V", "23", "", ""),
        ("temperature (K)", "tmeas", "temperature_measured", "K", "", "", ""),
        ("field (T)", "fmeas", "field_measured", "T", "", "", ""),
        ("timestamp (ms)", "time", "time", "ms", "", "", ""),
        ("elapsed_time (s)", "etime", "time", "s", "", "", ""),
        ("Custom Signal (Ohm)", "customsignal", "unknown", "Ohm", "", "", ""),
    ],
)
def test_characterized_header_aliases(header, alias, kind, unit, channel, component, harmonic):
    column = parse_header_column(0, header)
    assert (column.alias, column.kind, column.unit, column.channel, column.component, column.harmonic) == (
        alias,
        kind,
        unit,
        channel,
        component,
        harmonic,
    )


@pytest.mark.parametrize(
    "suffix,temperature,field",
    [
        ("t10_f10m", 10, 0.01),
        ("t10K_f-3", 10, -3),
        ("300K_f-3T", 300, -3),
        ("300K_1T", 300, 1),
        ("t-5_1mT", -5, 0.001),
        ("t300m_f200m", 0.3, 0.2),
        ("t300mK_f20uT", 0.3, 20e-6),
        ("300mK_f-2.5m", 0.3, -0.0025),
        ("t-2.5u_20uT", -2.5e-6, 20e-6),
        ("2kK_f20u", 2000, 20e-6),
    ],
)
def test_characterized_filename_conditions_and_gate_roles(tmp_path, suffix, temperature, field):
    path = tmp_path / f"dev_001_IVgateT_I16_V76(gate)_V23_{suffix}.dat"
    path.write_text(
        "timestamp\tset_curr_16 (A)\tset_volt_76 (V)\tret_volt_76 (V)\tmeas_volt_X_23FH (V)\ttemperature (K)\tfield (T)\n0\t0\t0\t0\t0\t9\t8\n"
    )
    record = Catalog.scan(tmp_path).record("001")
    assert record.scalar("temperature").to("K") == pytest.approx(temperature)
    assert record.scalar("field").to("T") == pytest.approx(field)
    assert record.conditions["temperature_measured"].alias == "tmeas"
    assert record.conditions["field_measured"].alias == "fmeas"
    assert record.column("tmeas").quantity == "temperature"
    assert record.roles["gate"] == ("v76set",)
    assert record.roles["gate_return"] == ("v76ret",)
    assert record.roles["source"] == ("i16set",)
    assert record.roles["measures"] == ("v23xfh",)


@pytest.mark.parametrize(
    "prefix,scale", [("m", 1e-3), ("u", 1e-6), ("n", 1e-9), ("p", 1e-12), ("k", 1e3), ("a", 1e-18)]
)
def test_si_prefix_conditions_and_filters(tmp_path, prefix, scale):
    path = tmp_path / f"dev_001_IVT_I16_V23_t300{prefix}K_f20{prefix}.dat"
    path.write_text("set_curr_16 (A)\tmeas_volt_23 (V)\n0\t0\n")
    cat = Catalog.scan(tmp_path)
    assert cat.record("001").scalar("temperature").to("K") == pytest.approx(300 * scale)
    assert cat.select({"filters": [{"field": "field", "value": f"{20 * scale:.22g}T"}]}).ids == ("001",)


@pytest.mark.parametrize(
    "subtype,kind",
    [
        ("IVnnT", "IV"),
        ("IVgateT", "IV"),
        ("RHT", "RH"),
        ("RnnH", "RH"),
        ("RnhH", "RH"),
        ("VIT", "VI"),
        ("RT", "RT"),
    ],
)
def test_measurement_subtypes(tmp_path, subtype, kind):
    path = tmp_path / f"dev_001_{subtype}_I16_V23_2K.dat"
    path.write_text("set_curr_16 (A)\tmeas_volt_23 (V)\n0\t0\n")
    assert Catalog.scan(tmp_path).record("001").kind == kind


def test_vi_source_and_current_output(tmp_path):
    path = tmp_path / "dev_001_VIT_V76_I16_2K.dat"
    path.write_text("set_volt_76 (mV)\tret_curr_16 (uA)\n0\t0\n1\t2\n")
    record = Catalog.scan(tmp_path).record("001")
    assert record.roles["source"] == ("v76set",)
    assert record.roles["measures"] == ("i16ret",)


@pytest.mark.parametrize(
    "value,unit,target,expected",
    [
        ("300m", "T", "T", 0.3),
        ("1u", "A", "A", 1e-6),
        ("1mA", "A", "A", 1e-3),
        ("300mK", "K", "K", 0.3),
        ("17.77Hz", "Hz", "Hz", 17.77),
        ("1e-6", "A", "A", 1e-6),
        (2, "uA", "A", 2e-6),
    ],
)
def test_scalar_boundary_forms(value, unit, target, expected):
    assert scalar(value, unit).to(target) == pytest.approx(expected)


def test_trailing_tabs_and_existing_elapsed_column(tmp_path):
    path = tmp_path / "dev_001_IVT_I16_V23_2K.dat"
    path.write_text("timestamp (ms)\telapsed_time (ms)\tmeas_volt_23 (V)\t\n100\t20\t1\t\n200\t40\t2\t\n")
    raw = Catalog.scan(tmp_path).load("001")
    assert raw["etime"].tolist() == [20, 40]
    assert len(raw.record.columns) == 3


def test_generic_time_is_not_automatically_elapsed_time(tmp_path):
    path = tmp_path / "dev_001_IVT_I16_V23_2K.dat"
    path.write_text("time (s)\tmeas_volt_23 (V)\n100\t1\n200\t2\n")
    assert "etime" not in Catalog.scan(tmp_path).load("001").values


@pytest.mark.parametrize("text", ["timestamp (V)\n0\n", "timestamp\nstart\n", "timestamp\n2020-01-01\n"])
def test_invalid_timestamps_fail(tmp_path, text):
    path = tmp_path / "dev_001_IVT_I16_V23_2K.dat"
    path.write_text(text)
    with pytest.raises((ValueError, DomainError)):
        Catalog.scan(tmp_path).load("001")
