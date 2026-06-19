import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data_analysis.basic.raw_data import RawData


class TestRawDataPlotting(unittest.TestCase):
    def setUp(self):
        self.raw = RawData(pd.DataFrame({
            "current (A)": [0, 1],
            "voltage_a (mV)": [1, 2],
            "voltage_b (V)": [1, 2],
        }))

    def tearDown(self):
        plt.close("all")

    def test_show_normalizes_units_and_applies_per_curve_styles(self):
        _, ax = self.raw.show(
            ["current", "current"], ["voltage_a", "voltage_b"],
            colors=["red", "blue"], labels=["A", "B"],
        )

        self.assertEqual(list(ax.lines[1].get_ydata()), [1000, 2000])
        self.assertEqual([line.get_color() for line in ax.lines], ["red", "blue"])
        self.assertEqual([line.get_label() for line in ax.lines], ["A", "B"])
        self.assertIsNotNone(ax.get_legend())

    def test_plot_styles_do_not_update_column_metadata(self):
        self.raw.show("current", "voltage_a", color="red", label="temporary")
        position = self.raw._resolve_col("voltage_a")

        self.assertEqual(self.raw.columns.loc[position, "color"], "")
        self.assertEqual(self.raw.columns.loc[position, "label"], "")

    def test_add_show_returns_axis_and_accepts_plural_styles(self):
        fig, ax = plt.subplots()

        returned_ax = self.raw.add_show(
            ax,
            ["current", "current"], ["voltage_a", "voltage_b"],
            colors=["red", "blue"], labels=["A", "B"],
        )

        self.assertIs(returned_ax, ax)
        self.assertEqual(len(ax.lines), 2)
        self.assertEqual(
            [text.get_text() for text in ax.get_legend().texts],
            ["A", "B"],
        )

    def test_add_show_uses_stored_label_for_auto_legend(self):
        self.raw.set_label(self.raw._resolve_col("voltage_a"), "stored")
        _, ax = plt.subplots()

        self.raw.add_show(ax, "current", "voltage_a")

        self.assertEqual(
            [text.get_text() for text in ax.get_legend().texts],
            ["stored"],
        )

    def test_add_show_without_label_does_not_create_empty_legend(self):
        _, ax = plt.subplots()

        self.raw.add_show(ax, "current", "voltage_a")

        self.assertIsNone(ax.get_legend())

    def test_add_helpers_allow_explicit_legend_suppression(self):
        _, ax = plt.subplots()

        self.raw.add_show(
            ax, "current", "voltage_a", label="primary", legend=None,
        )
        ax2 = self.raw.add_twin(
            ax, "current", "voltage_b", label="twin", legend=None,
        )

        self.assertIsNone(ax.get_legend())
        self.assertIsNone(ax2.get_legend())

    def test_add_twin_consolidates_legend_on_primary_axis(self):
        _, ax = plt.subplots()
        self.raw.add_show(ax, "current", "voltage_a", label="primary")

        ax2 = self.raw.add_twin(
            ax, "current", "voltage_b", label="twin",
        )

        self.assertEqual(
            [text.get_text() for text in ax.get_legend().texts],
            ["primary", "twin"],
        )
        self.assertIsNone(ax2.get_legend())

    def test_show_legends_from_twin_resolves_primary_and_removes_stale_legend(self):
        _, ax = plt.subplots()
        self.raw.add_show(ax, "current", "voltage_a", label="primary")
        ax2 = self.raw.add_twin(
            ax, "current", "voltage_b", label="twin", legend=None,
        )
        ax2.legend()

        legend = self.raw.show_legends(ax2, loc="lower left")

        self.assertIs(legend, ax.get_legend())
        self.assertEqual(legend._loc, 3)
        self.assertIsNone(ax2.get_legend())
        self.assertEqual(
            [text.get_text() for text in legend.texts],
            ["primary", "twin"],
        )

    def test_combined_legend_deduplicates_labels_and_collects_multiple_twins(self):
        _, ax = plt.subplots()
        self.raw.add_show(ax, "current", "voltage_a", label="shared")
        first_twin = self.raw.add_twin(
            ax, "current", "voltage_b", label="shared",
        )
        second_twin = self.raw.add_twin(
            ax, "current", "voltage_b", label="second twin",
        )

        self.assertEqual(
            [text.get_text() for text in ax.get_legend().texts],
            ["shared", "second twin"],
        )
        self.assertIsNone(first_twin.get_legend())
        self.assertIsNone(second_twin.get_legend())

    def test_combined_legend_ignores_unrelated_axes(self):
        _, (ax, unrelated_ax) = plt.subplots(1, 2)
        unrelated_ax.plot([0, 1], [0, 1], label="unrelated")
        self.raw.add_show(ax, "current", "voltage_a", label="primary")
        self.raw.add_twin(ax, "current", "voltage_b", label="twin")

        self.assertEqual(
            [text.get_text() for text in ax.get_legend().texts],
            ["primary", "twin"],
        )
        self.assertIsNone(unrelated_ax.get_legend())

    def test_style_length_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "labels must contain 2 values"):
            self.raw.show(
                ["current", "current"], ["voltage_a", "voltage_b"],
                labels=["only one"],
            )


if __name__ == "__main__":
    unittest.main()
