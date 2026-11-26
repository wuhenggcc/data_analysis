import matplotlib as mpl
import numpy as np
import pytest

from data_analysis.plotting import ExportSpec, MapSpec, PlotSpec, TraceSpec, export_plot, render
from data_analysis import ScalarCondition


def test_plot_units_styles_and_input_unchanged(make_measurement, tmp_path):
    first = make_measurement({"i": [1, 2], "v": [2, 4]}, {"i": "uA", "v": "mV"})
    second = make_measurement(
        {"i": [0.000001, 0.000002], "v": [0.002, 0.004]}, {"i": "A", "v": "V"}, measurement_id="002"
    )
    before = dict(mpl.rcParams)
    for style, width in [("compact", 60), ("publication", 89), ("double_column", 183)]:
        spec = PlotSpec(
            traces=(
                TraceSpec(measurement_id="001", x="i", y="v"),
                TraceSpec(measurement_id="002", x="i", y="v"),
            ),
            xunit="uA",
            yunit="mV",
            style=style,
        )
        result = render(spec, {"001": first, "002": second})
        assert result.figure.get_size_inches()[0] == pytest.approx(width / 25.4)
        for line in result.axes[0].lines:
            np.testing.assert_allclose(line.get_xdata(), [1, 2])
            np.testing.assert_allclose(line.get_ydata(), [2, 4])
        result.close()
    assert dict(mpl.rcParams) == before
    assert second["v"].tolist() == [0.002, 0.004]


def test_twin_axis_and_consolidated_legend(make_measurement):
    raw = make_measurement({"i": [1, 2], "v": [2, 4], "r": [2, 2]}, {"i": "uA", "v": "mV", "r": "kOhm"})
    result = render(
        PlotSpec(
            traces=(
                TraceSpec(measurement_id="001", x="i", y="v", label="voltage"),
                TraceSpec(measurement_id="001", x="i", y="r", axis="right", label="resistance"),
            )
        ),
        {"001": raw},
    )
    assert len(result.axes) == 2
    assert [t.get_text() for t in result.axes[0].get_legend().get_texts()] == ["voltage", "resistance"]
    assert "kOhm" in result.axes[1].get_ylabel()
    result.close()


def test_error_bars_mask_shifts_and_limits(make_measurement):
    raw = make_measurement(
        {"x": [0, 1, 2, 3], "v": [0, 2, 4, 6], "lo": [0.1] * 4, "hi": [0.2] * 4},
        {"x": "uA", "v": "mV", "lo": "mV", "hi": "mV"},
    )
    result = render(
        PlotSpec(
            traces=(
                TraceSpec(
                    measurement_id="001",
                    x="x",
                    y="v",
                    yerr=("lo", "hi"),
                    ignore=(0,),
                    xshift=1,
                    yshift=2,
                    xmax=4,
                ),
            )
        ),
        {"001": raw},
    )
    np.testing.assert_allclose(result.axes[0].lines[0].get_xdata(), [2, 3])
    np.testing.assert_allclose(result.axes[0].lines[0].get_ydata(), [4, 6])
    result.close()


def test_scalar_colorbar_and_more_than_four_curve_palette(make_measurement):
    data = {
        str(i): make_measurement(
            {"i": [1, 2], "v": [1, 2]},
            {"i": "A", "v": "V"},
            conditions={"temperature": ScalarCondition(value=i + 1, unit="K")},
            measurement_id=str(i),
        )
        for i in range(6)
    }
    traces = tuple(TraceSpec(measurement_id=k, x="i", y="v") for k in data)
    result = render(PlotSpec(traces=traces, legend="colorbar", colorby="temperature", cmap="viridis"), data)
    assert len(result.figure.axes) == 2
    assert result.figure.axes[-1].get_ylabel() == "temperature (K)"
    assert result.axes[0].get_legend() is None
    result.close()
    result = render(PlotSpec(traces=traces), data)
    assert len({tuple(line.get_color()) for line in result.axes[0].lines}) == 6
    result.close()


@pytest.mark.parametrize("kind", ["line", "scatter", "iv", "ivflip"])
def test_plot_kinds(make_measurement, kind):
    raw = make_measurement({"x": [0, 1, 0, -1, 0], "y": [0, 2, 0, -2, 0]}, {"x": "A", "y": "V"})
    result = render(
        PlotSpec(kind=kind, traces=(TraceSpec(measurement_id="001", x="x", y="y"),)), {"001": raw}
    )
    if kind == "ivflip":
        line = next(line for line in result.axes[0].lines if line.get_label().endswith("negative"))
        np.testing.assert_allclose(line.get_xdata(), [0, 1, 0])
    result.close()


@pytest.mark.parametrize(
    "grid,different", [("auto", False), ("aligned", False), ("strips", True), ("auto", True)]
)
def test_mapping_grids_and_values(make_measurement, grid, different):
    data = {
        "001": make_measurement(
            {"i": [-1, 0, 1], "r": [2, 3, 4]},
            {"i": "uA", "r": "Ohm"},
            conditions={"field": ScalarCondition(value=0, unit="T")},
        ),
        "002": make_measurement(
            {"i": [-2, 0, 2] if different else [-1, 0, 1], "r": [4, 5, 6]},
            {"i": "uA", "r": "Ohm"},
            conditions={"field": ScalarCondition(value=1, unit="T")},
            measurement_id="002",
        ),
    }
    result = render(
        PlotSpec(
            kind="map",
            traces=tuple(TraceSpec(measurement_id=k, x="i", y="r") for k in data),
            mapping=MapSpec(base="field", grid=grid),
        ),
        data,
    )
    meshes = result.axes[0].collections
    expected = np.array([[2, 4], [3, 5], [4, 6]])
    if len(meshes) == 1:
        np.testing.assert_allclose(meshes[0].get_array(), expected)
    else:
        np.testing.assert_allclose(meshes[0].get_array().ravel(), [2, 3, 4])
        np.testing.assert_allclose(meshes[1].get_array().ravel(), [4, 5, 6])
    assert result.axes[0].get_xlabel() == "field (T)"
    result.close()


@pytest.mark.parametrize("failure", ["duplicate_base", "nonmonotonic", "different_grid", "no_finite"])
def test_invalid_mapping(make_measurement, failure):
    values = [-1, 0, 1] if failure != "nonmonotonic" else [0, 1, 0]
    data = {
        "001": make_measurement(
            {"i": values, "r": [np.nan] * 3 if failure == "no_finite" else [1, 2, 3]},
            {"i": "A", "r": "Ohm"},
            conditions={"field": ScalarCondition(value=0, unit="T")},
        ),
        "002": make_measurement(
            {
                "i": [-2, 0, 2] if failure == "different_grid" else values,
                "r": [np.nan] * 3 if failure == "no_finite" else [1, 2, 3],
            },
            {"i": "A", "r": "Ohm"},
            conditions={"field": ScalarCondition(value=0 if failure == "duplicate_base" else 1, unit="T")},
            measurement_id="002",
        ),
    }
    with pytest.raises(ValueError):
        render(
            PlotSpec(
                kind="map",
                traces=tuple(TraceSpec(measurement_id=k, x="i", y="r") for k in data),
                mapping=MapSpec(base="field", grid="aligned"),
            ),
            data,
        )


def test_export_formats_and_cleanup(make_measurement, tmp_path):
    raw = make_measurement({"x": [0, 1], "y": [0, 1]})
    result = render(
        PlotSpec(id="curve", traces=(TraceSpec(measurement_id="001", x="x", y="y"),)), {"001": raw}
    )
    artifacts = export_plot(
        result, ExportSpec(directory=str(tmp_path), formats=("png", "pdf", "svg", "eps"), dpi=100)
    )
    assert {p.path.rsplit(".", 1)[-1] for p in artifacts} == {"png", "pdf", "svg", "eps"}
    assert all(__import__("pathlib").Path(p.path).stat().st_size > 0 for p in artifacts)
    assert not result.figure.axes


def test_render_does_not_register_pyplot_managers(make_measurement):
    from matplotlib._pylab_helpers import Gcf

    before = Gcf.get_num_fig_managers()
    raw = make_measurement({"x": [0, 1], "y": [0, 1]})
    for i in range(5):
        result = render(PlotSpec(traces=(TraceSpec(measurement_id="001", x="x", y="y"),)), {"001": raw})
        result.close()
    assert Gcf.get_num_fig_managers() == before


def test_absolute_iv_compares_both_absolute_axes_without_mutation(make_measurement):
    raw = make_measurement(
        {"i": [0, 1, 2, 1, 0, -1, -2, -1, 0], "v": [0, 2, 5, 2, 0, -3, -7, -3, 0]}, {"i": "uA", "v": "mV"}
    )
    spec = PlotSpec(kind="absolute_iv", traces=(TraceSpec(measurement_id="001", x="i", y="v"),))
    result = render(spec, {"001": raw})
    try:
        assert len(result.axes[0].lines) == 2
        for line in result.axes[0].lines:
            assert np.all(np.asarray(line.get_xdata()) >= 0)
            assert np.all(np.asarray(line.get_ydata()) >= 0)
        np.testing.assert_allclose(result.axes[0].lines[1].get_ydata(), [0, 0, 3, 7, 3, 0])
        assert result.axes[0].get_xlabel() == "|i| (uA)"
        assert raw["v"].tolist() == [0, 2, 5, 2, 0, -3, -7, -3, 0]
    finally:
        result.close()


def test_absolute_iv_requires_both_polarities(make_measurement):
    raw = make_measurement({"i": [0, 1, 2], "v": [0, 2, 3]}, {"i": "A", "v": "V"})
    with pytest.raises(ValueError, match="both current polarities"):
        render(
            PlotSpec(kind="absolute_iv", traces=(TraceSpec(measurement_id="001", x="i", y="v"),)),
            {"001": raw},
        )
