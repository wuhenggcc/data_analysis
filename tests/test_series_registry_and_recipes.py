import unittest
from unittest.mock import patch

import pandas as pd

from data_analysis.basic import AbDataSeries
from data_analysis.basic.data_set import DataSet
from data_analysis.curves import IVSeries, IVnnSeries
from data_analysis.curves.plot_recipes import (
    AllMeasuresByRow,
    AllRowsByMeasure,
    PairMeasuresByRow,
    pair_measure_aliases,
)
from data_analysis.curves.registry import (
    register_auto_plot_strategy,
    register_series_type,
)


class TestSeriesRegistryAndRecipes(unittest.TestCase):
    def _dataset(self, subtype="IVnnT", type_value="IVnn"):
        return DataSet(pd.DataFrame({
            "subtype": [subtype],
            "type": [type_value],
            "temperature": [5],
            "field": [0],
            "source_alias": ["i89set"],
            "idx_source": [1],
            "measure_1_alias": ["v23x"],
            "measure_2_alias": ["v23y"],
            "measure_3_alias": ["v23xsh"],
            "measure_4_alias": ["v23ysh"],
        }))

    def test_ivnn_subtypes_resolve_exactly(self):
        t_series = self._dataset("IVnnT").as_series()
        h_series = self._dataset("IVnnH").as_series()

        self.assertIsInstance(t_series, IVnnSeries)
        self.assertEqual(t_series.base, "temperature")
        self.assertIsInstance(h_series, IVnnSeries)
        self.assertEqual(h_series.base, "field")

    def test_exact_subtype_registration_beats_generic_iv(self):
        series = self._dataset("IVnnT").as_series()

        self.assertIsInstance(series, IVnnSeries)
        self.assertNotIsInstance(series, IVSeries)

    def test_unknown_subtype_requires_explicit_registration(self):
        ds = self._dataset("UnknownT", "Unknown")

        with self.assertRaises(ValueError):
            ds.as_series()

    def test_runtime_series_registration(self):
        class MySeries(AbDataSeries):
            pass

        register_series_type(
            "MySeriesRuntimeTest",
            MySeries,
            subtypes={"MySeriesRuntimeTestT": "temperature"},
        )
        ds = self._dataset("MySeriesRuntimeTestT", "MySeriesRuntimeTest")

        series = ds.as_series()

        self.assertIsInstance(series, MySeries)
        self.assertEqual(series.base, "temperature")

    def test_auto_plot_strategy_registration(self):
        calls = []

        class StrategySeries(AbDataSeries):
            pass

        register_series_type("StrategyRuntimeTest", StrategySeries, default_base="field")

        def strategy(series, **kwargs):
            calls.append((series, kwargs))
            return "ok"

        register_auto_plot_strategy("StrategyRuntimeTest", strategy)
        series = self._dataset("IVH", "IV").as_series("StrategyRuntimeTest")

        result = series.run_auto_plot_strategy(answer=42)

        self.assertEqual(result, "ok")
        self.assertEqual(calls[0][0], series)
        self.assertEqual(calls[0][1], {"answer": 42})

    def test_missing_auto_plot_strategy_raises(self):
        class MissingStrategySeries(AbDataSeries):
            pass

        register_series_type("MissingStrategyRuntimeTest", MissingStrategySeries, default_base="field")
        series = self._dataset("IVH", "IV").as_series("MissingStrategyRuntimeTest")

        with self.assertRaises(ValueError):
            series.run_auto_plot_strategy()

    def test_dataset_auto_plot_dispatches_to_ivnn(self):
        ds = self._dataset("IVnnT")

        with patch.object(IVnnSeries, "auto_plot", return_value="ivnn") as auto_plot:
            result = ds.auto_plot()

        self.assertEqual(result, "ivnn")
        auto_plot.assert_called_once_with()

    def test_ivnn_auto_plot_uses_overrides(self):
        series = self._dataset("IVnnT").as_series()

        with patch.object(IVnnSeries, "run_plot_recipes", autospec=True) as run_recipes:
            run_recipes.side_effect = lambda _, recipes: recipes
            recipes = series.auto_plot(
                measures=["v23x", "v23y"],
                x="i89set",
                picpath="pics",
                include_pairs=True,
                include_all_measures=False,
            )

        self.assertEqual(len(recipes), 2)
        self.assertIsInstance(recipes[0], AllRowsByMeasure)
        self.assertIsInstance(recipes[1], PairMeasuresByRow)
        self.assertEqual(recipes[0].measures, ["v23x", "v23y"])
        self.assertEqual(recipes[0].x, "i89set")
        self.assertEqual(recipes[0].folder, "pics")

    def test_pair_measure_aliases(self):
        pairs = pair_measure_aliases(["v23x", "v23y", "v23xsh", "v23ysh", "v35xfoh", "v35yfoh"])

        self.assertEqual(pairs, [
            ("v23x", "v23y"),
            ("v23xsh", "v23ysh"),
            ("v35xfoh", "v35yfoh"),
        ])


class FakeSeries:
    def __init__(self):
        self.ds = pd.DataFrame({"label": ["5K", "10K"]})
        self.shows_calls = []
        self.show_calls = []
        self.saved = []

    def shows(self, rows, x, y, **kwargs):
        self.shows_calls.append((list(rows), x, y, kwargs))
        return "fig", "ax"

    def show(self, row, x, y, **kwargs):
        self.show_calls.append((row, x, y, kwargs))
        return "fig", "ax"

    def show_legend(self, ax):
        pass

    def save_fig(self, folder, filename):
        self.saved.append((folder, filename))


class TestPlotRecipes(unittest.TestCase):
    def test_all_rows_by_measure(self):
        series = FakeSeries()
        recipe = AllRowsByMeasure(
            measures=["v23x", "v23y"],
            x="i89set",
            folder="pics",
            filename_prefix="IVnnT",
            plot_kwargs={"marker": "o"},
        )

        recipe.run(series)

        self.assertEqual(len(series.shows_calls), 2)
        self.assertEqual(series.shows_calls[0], ([0, 1], "i89set", "v23x", {"marker": "o"}))
        self.assertEqual(series.saved[0], ("pics", "IVnnT_v23x"))

    def test_pair_measures_by_row(self):
        series = FakeSeries()
        recipe = PairMeasuresByRow(
            x="i89set",
            measures=["v23x", "v23y"],
            folder="pics",
            filename_prefix="IVnnT",
            plot_kwargs={"fillstyle": "none"},
        )

        recipe.run(series)

        self.assertEqual(len(series.show_calls), 2)
        self.assertEqual(series.show_calls[0], (
            0,
            ["i89set", "i89set"],
            ["v23x", "v23y"],
            {"labels": ["v23x", "v23y"], "fillstyle": "none"},
        ))
        self.assertEqual(series.saved[0], ("pics", "IVnnT_v23x_v23y_5K"))

    def test_all_measures_by_row_uses_labels_and_colors(self):
        series = FakeSeries()
        recipe = AllMeasuresByRow(
            x="i89set",
            measures=["v23x", "v23y"],
            folder="pics",
            filename_prefix="all",
        )

        recipe.run(series)

        self.assertEqual(len(series.show_calls), 2)
        self.assertEqual(series.show_calls[0][1], ["i89set", "i89set"])
        self.assertEqual(series.show_calls[0][2], ["v23x", "v23y"])
        self.assertEqual(series.show_calls[0][3]["labels"], ["v23x", "v23y"])
        self.assertEqual(len(series.show_calls[0][3]["colors"]), 2)
        self.assertEqual(series.saved[0], ("pics", "all_5K"))


if __name__ == "__main__":
    unittest.main()
