import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data_analysis.basic.data_set import DataSet
from data_analysis.basic.raw_data import RawData


def _plot_raw(yunit="mV", yvalues=None):
    if yvalues is None:
        yvalues = [1, 2]
    return RawData(pd.DataFrame({
        "current (A)": [0, 1],
        f"voltage ({yunit})": yvalues,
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


if __name__ == "__main__":
    unittest.main()
