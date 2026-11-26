import numpy as np
import pytest

from data_analysis.analysis import apply_expression, apply_operation, sweep_runs
from data_analysis.analysis.specs import (
    ACPolar,
    Calculate,
    ColumnOperand,
    ConditionOperand,
    CriticalFields,
    CriticalPair,
    Derivative,
    ExtractSegments,
    ExtractSweep,
    FindPeaks,
    LinearFit,
    Normalize,
    NumberOperand,
    OutwardSweep,
    QuantityOperand,
    Resistance,
    ScaleColumn,
    Statistics,
    SweepRuns,
    SweepSegment,
)
from data_analysis.analysis.validation import validate_operation
from data_analysis import DomainError, ScalarCondition
from data_analysis.units import PhysScalar


def test_characterized_arithmetic_and_derivative(make_measurement, baseline):
    expected = baseline["arithmetic"]
    raw = make_measurement(
        {"current": expected["current (uA)"], "voltage": expected["voltage (mV)"]},
        {"current": "uA", "voltage": "mV"},
    )
    resistance, _ = apply_operation(
        raw, Resistance(voltage="voltage", current=ColumnOperand(alias="current"), result="resistance")
    )
    derivative, _ = apply_operation(raw, Derivative(y="voltage", x="current", result="derivative"))
    np.testing.assert_allclose(resistance["resistance"], expected["resistance (kOhm)"])
    np.testing.assert_allclose(derivative["derivative"], expected["derivative (kOhm)"])
    assert (
        resistance.record.column("resistance").unit == derivative.record.column("derivative").unit == "kOhm"
    )
    assert list(raw.values) == ["current", "voltage"]
    assert derivative.provenance[-1].parameters["y"] == "voltage"


@pytest.mark.parametrize(
    "right,expected",
    [(QuantityOperand(value=1, unit="uA"), [1000, 2000]), (ConditionOperand(key="bias"), [500, 1000])],
)
def test_scalar_and_condition_resistance(make_measurement, right, expected):
    raw = make_measurement(
        {"v": [1, 2]}, {"v": "mV"}, conditions={"bias": ScalarCondition(value=2, unit="uA")}
    )
    output, _ = apply_operation(raw, Resistance(voltage="v", current=right, result="r", unit="Ohm"))
    np.testing.assert_allclose(output["r"], expected)
    assert raw.record.conditions["bias"].unit == "uA"


@pytest.mark.parametrize(
    "operator,expected",
    [("add", [1001, 2002]), ("subtract", [-999, -1998]), ("divide", [0.001, 0.001]), ("multiply", [1, 4])],
)
def test_structured_arithmetic(make_measurement, operator, expected):
    raw = make_measurement({"a": [1, 2], "b": [1, 2]}, {"a": "mV", "b": "V"})
    step = Calculate(
        left=ColumnOperand(alias="a"), right=ColumnOperand(alias="b"), operator=operator, result="out"
    )
    if operator == "multiply":
        # The retained engine deliberately rejects unsupported squared-voltage units.
        with pytest.raises((DomainError, TypeError)):
            apply_operation(raw, step)
        return
    output, _ = apply_operation(raw, step)
    np.testing.assert_allclose(output["out"], expected if operator != "divide" else [1, 1])
    if operator == "divide":
        assert output.record.column("out").unit == "ma.u."


def test_python_expression_and_number_scaling(make_measurement):
    raw = make_measurement({"v": [2, 4]}, {"v": "mV"})
    result = apply_expression(raw, "r", lambda c: c["v"] / PhysScalar(2, "uA"), unit="Ohm")
    np.testing.assert_allclose(result["r"], [1000, 2000])
    result, _ = apply_operation(
        raw,
        Calculate(
            left=ColumnOperand(alias="v"), operator="divide", right=NumberOperand(value=2), result="half"
        ),
    )
    np.testing.assert_allclose(result["half"], [1, 2])
    assert result.record.column("half").unit == "mV"
    scaled, _ = apply_operation(raw, ScaleColumn(column="v", factor=10, result="v10"))
    np.testing.assert_allclose(scaled["v10"], [20, 40])
    assert scaled.record.column("v10").unit == "mV"


@pytest.mark.parametrize(
    "kwargs", [{"reference_index": 1}, {"reference_value": 2}, {"at_column": "x", "at_value": 1}]
)
def test_normalization_retains_legacy_fraction_values(make_measurement, kwargs):
    raw = make_measurement({"x": [0, 1, 2], "v": [1, 2, 4]}, {"v": "mV"})
    result, _ = apply_operation(raw, Normalize(column="v", result="norm", **kwargs))
    np.testing.assert_allclose(result["norm"], [0.5, 1, 2])
    assert result.record.column("norm").unit == "a.u."


def test_normalization_at_zero_rejected(make_measurement):
    raw = make_measurement({"v": [0, 2]})
    with pytest.raises(DomainError):
        apply_operation(raw, Normalize(column="v", result="out", reference_index=0))


def test_ac_polar_mixed_units(make_measurement):
    raw = make_measurement({"x": [3, 0, -3], "y": [0.004, 0, 0.004]}, {"x": "mV", "y": "V"})
    out, _ = apply_operation(raw, ACPolar(x="x", y="y", magnitude="r", phase="phase"))
    np.testing.assert_allclose(out["r"], [5, 0, 5])
    np.testing.assert_allclose(
        out["phase"], [np.degrees(np.arctan2(4, 3)), np.nan, np.degrees(np.arctan2(4, -3))], equal_nan=True
    )
    assert out.record.column("phase").unit == "deg"


def test_characterized_sweeps_and_segments(make_measurement, baseline):
    expected = baseline["sweeps"]
    raw = make_measurement(
        {"current": expected["input"], "etime": list(range(len(expected["input"])))},
        {"current": "uA", "etime": "s"},
    )
    assert sweep_runs(raw["current"]) == expected["runs"]
    step = ExtractSegments(
        column="current",
        segments=(
            SweepSegment(direction="up", start=0, end="max"),
            SweepSegment(direction="down", start=0, end="-max"),
        ),
    )
    output, _ = apply_operation(raw, step)
    assert output["current"].tolist() == expected["segments"]
    assert output["etime"].tolist() == [0, 1, 2, 3, 6, 7, 8]
    outward, _ = apply_operation(raw, OutwardSweep(column="current"))
    assert outward["current"].tolist() == baseline["outward"]


@pytest.mark.parametrize(
    "values,directions,starts",
    [([0, 1, 2, 2, 1, 0, -1], ["up", "down"], [0, 3]), ([0, 0, 0], [], []), ([0], [], [])],
)
def test_sweep_flats(values, directions, starts):
    runs = sweep_runs(values)
    assert [r["direction"] for r in runs] == directions
    assert [r["start"] for r in runs] == starts


@pytest.mark.parametrize("run", [0, "first", "last", "all"])
def test_sweep_selection(make_measurement, run):
    raw = make_measurement({"x": [0, 1, 2, 1, 0]})
    out, _ = apply_operation(raw, ExtractSweep(column="x", direction="down", run=run))
    assert out["x"].tolist() == [2, 1, 0]


def test_largest_outward_run_is_selected(make_measurement):
    raw = make_measurement({"x": [0, 1, 0, -1, 0, 3, 0, -4, 0]})
    out, _ = apply_operation(raw, OutwardSweep(column="x"))
    assert out["x"].tolist() == [-4, 0, 3]


@pytest.mark.parametrize(
    "operation",
    [
        ExtractSegments(column="x", segments=(SweepSegment(direction="up", end="-max"),)),
        OutwardSweep(column="x"),
        ExtractSweep(column="x", direction="up", run=8),
    ],
)
def test_invalid_sweep_requests(make_measurement, operation):
    raw = make_measurement({"x": [0, 1, 2]})
    with pytest.raises(DomainError):
        apply_operation(raw, operation)


def test_empty_sweep_table(make_measurement):
    _, table = apply_operation(make_measurement({"x": []}), SweepRuns(column="x"))
    assert table.rows == ()


def test_characterized_statistics_and_overload(make_measurement, baseline):
    raw = make_measurement({"v": [1, 2, 6, 1e36]}, {"v": "V"})
    _, table = apply_operation(raw, Statistics(column="v"))
    expected = baseline["time_statistics"][0]
    assert table.rows[0] == {
        "mean": expected["V_voltage (V)"],
        "error_plus": 3.0,
        "error_minus": 2.0,
        "count": 3,
    }


def test_all_masked_statistics_are_serializable(make_measurement):
    _, table = apply_operation(make_measurement({"v": [1e36, np.nan]}), Statistics(column="v"))
    assert table.rows[0]["mean"] is None
    assert "NaN" not in table.model_dump_json()


def test_characterized_critical_pair(make_measurement, baseline):
    raw = make_measurement({"i": [3, -2]}, {"i": "A"})
    _, table = apply_operation(raw, CriticalPair(column="i"))
    row = table.rows[0]
    old = baseline["critical_pair"][0]
    assert row["positive"] == old["positive_current (A)"]
    assert row["negative"] == old["negative_current (A)"]
    assert row["efficiency"] == old["efficiency (a.u.)"]
    assert row["delta"] == 1


def test_characterized_critical_fields(make_measurement, baseline):
    raw = make_measurement(
        {"b": [-3, -2, -1, 0, 1, 2, 3], "r": [10, 5, 0, 0, 0, 5, 10]}, {"b": "T", "r": "Ohm"}
    )
    _, table = apply_operation(raw, CriticalFields(x="b", y="r", normal_above=2))
    assert [r["index"] for r in table.rows] == baseline["critical_fields"]["indices"]
    assert [r["field"] for r in table.rows] == [-2, 2]


def test_scipy_peaks_and_linear_fit(make_measurement):
    raw = make_measurement({"i": [0, 1, 2, 3, 4], "r": [0, 3, 0, 4, 0]}, {"i": "uA", "r": "Ohm"})
    selected, table = apply_operation(raw, FindPeaks(x="i", y="r", prominence=2, select_samples=True))
    assert [r["index"] for r in table.rows] == [1, 3]
    assert selected["i"].tolist() == [1, 3]
    _, fit = apply_operation(
        make_measurement({"x": [0, 1, 2, 3], "y": [2, 5, 8, 11]}, {"x": "A", "y": "V"}),
        LinearFit(x="x", y="y"),
    )
    assert fit.rows[0]["slope"] == pytest.approx(3)
    assert fit.rows[0]["intercept"] == pytest.approx(2)


@pytest.mark.parametrize(
    "step",
    [
        Derivative(x="i", y="missing", result="out"),
        Resistance(voltage="i", current=QuantityOperand(value=1, unit="A"), result="out"),
        ACPolar(x="i", y="v", magnitude="out", phase="p"),
        ScaleColumn(column="i", factor=1, result="i"),
    ],
)
def test_metadata_validation_rejects_invalid_operations(make_measurement, step):
    raw = make_measurement({"i": [1, 2], "v": [1, 2]}, {"i": "A", "v": "V"})
    with pytest.raises((DomainError, ValueError, TypeError)):
        validate_operation(raw.record, step)


def test_auto_ac_pairs_harmonics_and_quadrants(make_measurement):
    from data_analysis.analysis.specs import ACPolarAuto

    raw = make_measurement(
        {
            "v23x": [3, 0, -3, 0, 0, np.nan],
            "v23y": [0, 0.004, 0, -0.004, 0, 1],
            "v35xsh": [5] * 6,
            "v35ysh": [12] * 6,
        },
        {"v23x": "mV", "v23y": "V", "v35xsh": "mV", "v35ysh": "mV"},
        roles={"measures": ("v23x", "v23y", "v35xsh", "v35ysh")},
    )
    out, _ = apply_operation(raw, ACPolarAuto())
    np.testing.assert_allclose(out["v23_R"], [3, 4, 3, 4, 0, np.nan], equal_nan=True)
    np.testing.assert_allclose(out["v23_phase"], [0, 90, 180, -90, np.nan, np.nan], equal_nan=True)
    np.testing.assert_allclose(out["v35sh_R"], [13] * 6)
    assert out.record.column("v23_R").unit == "mV"


def test_auto_ac_incomplete_pair_identifies_measurement(make_measurement):
    from data_analysis.analysis.specs import ACPolarAuto

    raw = make_measurement({"v23x": [3, 4]}, {"v23x": "mV"}, roles={"measures": ("v23x",)})
    with pytest.raises(DomainError) as error:
        apply_operation(raw, ACPolarAuto())
    assert error.value.diagnostic.context["measurement"] == "001"


def test_explicit_percent_normalization(make_measurement):
    raw = make_measurement({"v": [1, 2, 4]}, {"v": "mV"})
    out, _ = apply_operation(
        raw, Normalize(column="v", result="percent", reference_value=2, representation="percent")
    )
    np.testing.assert_allclose(out["percent"], [50, 100, 200])
    assert out.record.column("percent").unit == "%"


def test_characterized_linear_background(make_measurement, baseline):
    from data_analysis.analysis.specs import SubtractLinearBackground

    case = baseline["linear_background"]
    raw = make_measurement({"i": case["x"], "v": case["y"]}, {"i": "A", "v": "V"})
    output, fit = apply_operation(
        raw, SubtractLinearBackground(x="i", y="v", result="corrected", fit_indices=case["fit_indices"])
    )
    np.testing.assert_allclose(output["corrected"], case["corrected"], atol=1e-10)
    assert output.record.column("corrected").unit == "V"
    assert fit.rows[0]["slope"] == pytest.approx(3)
    assert raw["v"].tolist() == case["y"]


def test_background_fit_range_and_insufficient_samples(make_measurement):
    from data_analysis.analysis.specs import SubtractLinearBackground

    raw = make_measurement({"b": [0, 1, 2, 3], "v": [1, 3, 5, 7]}, {"b": "T", "v": "mV"})
    out, fit = apply_operation(
        raw, SubtractLinearBackground(x="b", y="v", result="corrected", fit_range=(0, 2))
    )
    np.testing.assert_allclose(out["corrected"], 0, atol=1e-10)
    assert fit.columns["slope"] == "mV/T"
    with pytest.raises(DomainError):
        apply_operation(raw, SubtractLinearBackground(x="b", y="v", result="bad", fit_range=(10, 20)))


def test_characterized_prominent_critical_pair(make_measurement, baseline):
    case = baseline["prominent_critical_pair"]
    raw = make_measurement({"i": case["values"], "prominence": case["prominences"]}, {"i": "uA"})
    _, table = apply_operation(raw, CriticalPair(column="i", prominence_column="prominence"))
    expected = case["result"]
    row = table.rows[0]
    assert row["positive"] == expected["positive (uA)"]
    assert row["negative"] == expected["negative (uA)"]
    assert row["efficiency"] == expected["efficiency (a.u.)"]
    assert row["delta"] == expected["delta (uA)"]


def test_prominent_pair_without_both_signs_is_missing(make_measurement):
    raw = make_measurement({"i": [1, 2, 3], "prominence": [3, 2, 1]}, {"i": "uA"})
    _, table = apply_operation(raw, CriticalPair(column="i", prominence_column="prominence"))
    assert table.rows[0]["positive"] is None
    assert table.rows[0]["efficiency"] is None


@pytest.mark.parametrize("keep,zero_value", [("first", 6), ("last", 5)])
def test_outward_deduplication_is_explicit_and_preserves_rows(make_measurement, keep, zero_value):
    raw = make_measurement(
        {"i": [0, 0, 1, 2, 1, 0, 0, -1, -2, 0], "v": list(range(10))}, {"i": "A", "v": "V"}
    )
    result, _ = apply_operation(raw, OutwardSweep(column="i", deduplicate=keep))
    assert np.all(np.diff(result["i"]) > 0)
    assert len(np.unique(result["i"])) == len(result["i"])
    assert result["v"][result["i"] == 0].tolist() == [zero_value]
    assert raw["i"].tolist() == [0, 0, 1, 2, 1, 0, 0, -1, -2, 0]
