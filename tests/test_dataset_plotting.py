import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data_analysis.basic.data_set import DataSet
from data_analysis.basic.raw_data import RawData
from data_analysis.general import make_colors


def _plot_raw(yunit="mV", yvalues=None):
    if yvalues is None:
        yvalues = [1, 2]
    return RawData(pd.DataFrame({
        "current (A)": [0, 1],
        f"voltage ({yunit})": yvalues,
    }))


def _plot_dataset(count, stored_color="black"):
    return DataSet(pd.DataFrame({
        "file_id": [str(index) for index in range(count)],
        "color": [stored_color] * count,
        "data": [_plot_raw() for _ in range(count)],
    }))


class TestDataSetPlotting(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_shows_uses_dataset_labels_for_auto_legend(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "label": ["2K", "4K"],
            "data": [_plot_raw(), _plot_raw()],
        }))

        _, ax = ds.shows("all", "current", "voltage")

        self.assertIsNotNone(ax.get_legend())
        self.assertEqual([text.get_text() for text in ax.get_legend().texts], ["2K", "4K"])

    def test_shows_labels_argument_creates_auto_legend(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "data": [_plot_raw(), _plot_raw()],
        }))

        _, ax = ds.shows("all", "current", "voltage", labels=["low", "high"])

        self.assertIsNotNone(ax.get_legend())
        self.assertEqual([text.get_text() for text in ax.get_legend().texts], ["low", "high"])

    def test_empty_labels_do_not_create_auto_legend(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "data": [_plot_raw(), _plot_raw()],
        }))

        _, ax = ds.shows("all", "current", "voltage")

        self.assertIsNone(ax.get_legend())

    def test_legend_none_suppresses_auto_legend(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "label": ["2K", "4K"],
            "data": [_plot_raw(), _plot_raw()],
        }))

        _, ax = ds.shows("all", "current", "voltage", legend=None)

        self.assertIsNone(ax.get_legend())

    def test_colorbar_legend_uses_colorby_values(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "label": ["2K", "4K"],
            "temperature": [2, 4],
            "data": [_plot_raw(), _plot_raw()],
        }))
        ds.reg_unit("temperature", "K")

        fig, ax = ds.shows("all", "current", "voltage", legend="colorbar", colorby="temperature")

        self.assertIsNone(ax.get_legend())
        self.assertEqual(len(fig.axes), 2)
        self.assertEqual(fig.axes[1].get_ylabel(), "$T\\ \\mathrm{(K)}$")

    def test_dataset_columns_store_physical_metadata(self):
        ds = DataSet(pd.DataFrame({
            "temperature": [2, 4],
            "field": [0, 1],
            "current": [1, 2],
            "voltage": [3, 4],
            "data": [_plot_raw(), _plot_raw()],
        }))

        metadata = ds.columns.set_index("full")

        self.assertEqual(metadata.loc["temperature", "variable"].abvar, "T")
        self.assertEqual(str(metadata.loc["temperature", "unit"]), "K")
        self.assertEqual(metadata.loc["field", "variable"].abvar, "B")
        self.assertEqual(str(metadata.loc["field", "unit"]), "T")
        self.assertEqual(metadata.loc["current", "variable"].abvar, "I")
        self.assertEqual(str(metadata.loc["current", "unit"]), "A")
        self.assertEqual(metadata.loc["voltage", "variable"].abvar, "V")
        self.assertEqual(str(metadata.loc["voltage", "unit"]), "V")

    def test_reg_unit_updates_metadata_and_meta_units(self):
        ds = DataSet(pd.DataFrame({
            "temperature": [2, 4],
            "data": [_plot_raw(), _plot_raw()],
        }))

        ds.reg_unit("temperature", "mK")
        row = ds.columns.loc[ds.columns["full"] == "temperature"].iloc[0]

        self.assertEqual(ds.meta["units"]["temperature"], "mK")
        self.assertEqual(str(row["unit"]), "mK")
        self.assertEqual(row["variable"].abvar, "T")

    def test_field_colorbar_uses_physical_symbol(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "field": [0, 1],
            "data": [_plot_raw(), _plot_raw()],
        }))

        fig, _ = ds.shows("all", "current", "voltage", legend="colorbar", colorby="field")

        self.assertEqual(fig.axes[1].get_ylabel(), "$B\\ \\mathrm{(T)}$")

    def test_explicit_colorbar_label_overrides_metadata(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "temperature": [2, 4],
            "data": [_plot_raw(), _plot_raw()],
        }))

        fig, _ = ds.shows(
            "all",
            "current",
            "voltage",
            legend="colorbar",
            colorby="temperature",
            cbar_label="Temperature",
        )

        self.assertEqual(fig.axes[1].get_ylabel(), "Temperature")

    def test_unknown_colorbar_column_falls_back_to_name(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "sample_index": [10, 20],
            "data": [_plot_raw(), _plot_raw()],
        }))

        fig, _ = ds.shows("all", "current", "voltage", legend="colorbar", colorby="sample_index")

        self.assertEqual(fig.axes[1].get_ylabel(), "sample_index")

    def test_mixed_units_are_converted_for_plot_only(self):
        first = _plot_raw("mV", [1, 2])
        second = _plot_raw("V", [1, 2])
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "data": [first, second],
        }))

        _, ax = ds.shows("all", "current", "voltage")

        self.assertEqual(list(ax.lines[0].get_ydata()), [1, 2])
        self.assertEqual(list(ax.lines[1].get_ydata()), [1000, 2000])
        self.assertEqual(second.data["voltage (V)"].tolist(), [1, 2])
        self.assertIn("m V", ax.get_ylabel())

    def test_explicit_plot_unit_converts_without_mutating_data(self):
        first = _plot_raw("mV", [1000, 2000])
        second = _plot_raw("V", [1, 2])
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "data": [first, second],
        }))

        _, ax = ds.shows("all", "current", "voltage", yunit="V")

        self.assertEqual(list(ax.lines[0].get_ydata()), [1, 2])
        self.assertEqual(list(ax.lines[1].get_ydata()), [1, 2])
        self.assertEqual(first.data["voltage (mV)"].tolist(), [1000, 2000])
        self.assertIn("V", ax.get_ylabel())

    def test_incompatible_plot_units_raise(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "data": [
                _plot_raw("mV", [1, 2]),
                RawData(pd.DataFrame({
                    "current (A)": [0, 1],
                    "voltage (A)": [1, 2],
                })),
            ],
        }))

        with self.assertRaises(TypeError):
            ds.shows("all", "current", "voltage")

    def test_plural_styles_are_per_call_and_do_not_mutate_dataset(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "label": ["stored-a", "stored-b"],
            "color": ["black", "grey"],
            "data": [_plot_raw(), _plot_raw()],
        }))

        _, ax = ds.shows(
            "all", "current", "voltage",
            colors=["red", "blue"], labels=["A", "B"],
        )

        self.assertEqual([line.get_color() for line in ax.lines], ["red", "blue"])
        self.assertEqual([line.get_label() for line in ax.lines], ["A", "B"])
        self.assertEqual(ds.ds["color"].tolist(), ["black", "grey"])
        self.assertEqual(ds.ds["label"].tolist(), ["stored-a", "stored-b"])

    def test_four_or_fewer_curves_use_matplotlib_color_cycle(self):
        ds = _plot_dataset(4)
        expected = plt.rcParams["axes.prop_cycle"].by_key()["color"][:4]

        _, ax = ds.shows("all", "current", "voltage")

        self.assertEqual([line.get_color() for line in ax.lines], expected)
        self.assertEqual(ds.ds["color"].tolist(), ["black"] * 4)

    def test_five_or_more_curves_use_selection_sized_palette(self):
        ds = _plot_dataset(7)
        selected = ["1", "2", "3", "4", "5"]
        expected = make_colors("rainbow", len(selected))

        _, ax = ds.shows(selected, "current", "voltage")

        self.assertEqual([line.get_color() for line in ax.lines], expected)
        self.assertEqual(ds.ds["color"].tolist(), ["black"] * 7)

    def test_large_plot_respects_cmap(self):
        ds = _plot_dataset(5)
        expected = make_colors("viridis", 5)

        _, ax = ds.shows("all", "current", "voltage", cmap="viridis")

        self.assertEqual([line.get_color() for line in ax.lines], expected)

    def test_shows_array_uses_automatic_large_palette(self):
        ds = _plot_dataset(5)
        expected = make_colors("rainbow", 5)

        _, ax = ds.shows_array(
            "all", ["current"] * 5, ["voltage"] * 5,
        )

        self.assertEqual([line.get_color() for line in ax.lines], expected)

    def test_singular_style_applies_to_every_curve(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "data": [_plot_raw(), _plot_raw()],
        }))

        _, ax = ds.shows("all", "current", "voltage", color="green", label="trace")

        self.assertEqual([line.get_color() for line in ax.lines], ["green", "green"])
        self.assertEqual([line.get_label() for line in ax.lines], ["trace", "trace"])

    def test_add_shows_uses_same_style_and_unit_pipeline(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "data": [_plot_raw("mV"), _plot_raw("V")],
        }))
        fig, ax = plt.subplots()

        returned_ax = ds.add_shows(
            ax, "all", "current", "voltage",
            colors=["red", "blue"], labels=["milli", "base"],
        )

        self.assertIs(returned_ax, ax)
        self.assertEqual(list(ax.lines[1].get_ydata()), [1000, 2000])
        self.assertEqual([line.get_color() for line in ax.lines], ["red", "blue"])
        self.assertEqual(
            [text.get_text() for text in ax.get_legend().texts],
            ["milli", "base"],
        )

    def test_add_shows_continues_existing_matplotlib_cycle(self):
        ds = _plot_dataset(2)
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]

        ds.add_shows(ax, "all", "current", "voltage")

        self.assertEqual(
            [line.get_color() for line in ax.lines],
            cycle[:3],
        )

    def test_dataset_add_twin_shows_explicit_label_on_primary_axis(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a"],
            "data": [_plot_raw()],
        }))
        _, ax = plt.subplots()

        ax2 = ds.add_twin(
            ax, "a", "current", "voltage", label="twin voltage",
        )

        self.assertEqual(ax2.lines[0].get_label(), "twin voltage")
        self.assertEqual(
            [text.get_text() for text in ax.get_legend().texts],
            ["twin voltage"],
        )
        self.assertIsNone(ax2.get_legend())

    def test_dataset_add_twin_uses_right_side_ticks_only(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a"],
            "data": [_plot_raw()],
        }))
        fig, ax = plt.subplots()

        ax2 = ds.add_twin(ax, "a", "current", "voltage")
        fig.canvas.draw()

        for tick in ax2.yaxis.majorTicks + ax2.yaxis.minorTicks:
            self.assertFalse(tick.tick1line.get_visible())
            self.assertTrue(tick.tick2line.get_visible())

    def test_dataset_add_shows_legend_none_suppresses_labels(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "data": [_plot_raw(), _plot_raw()],
        }))
        _, ax = plt.subplots()

        ds.add_shows(
            ax, "all", "current", "voltage",
            labels=["A", "B"], legend=None,
        )

        self.assertIsNone(ax.get_legend())

    def test_style_length_mismatch_is_rejected(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "data": [_plot_raw(), _plot_raw()],
        }))

        with self.assertRaisesRegex(ValueError, "colors must contain 2 values"):
            ds.shows("all", "current", "voltage", colors=["red"])

    def test_custom_axis_labels_do_not_leak_to_matplotlib_line(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "data": [_plot_raw(), _plot_raw()],
        }))

        _, ax = ds.shows(
            "all", "current", "voltage",
            xlabel="Applied current", ylabel="Measured voltage",
        )

        self.assertIn("Applied current", ax.get_xlabel())
        self.assertIn("Measured voltage", ax.get_ylabel())


if __name__ == "__main__":
    unittest.main()
