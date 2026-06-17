import unittest
from unittest.mock import patch

import pandas as pd

from data_analysis.basic.data_set import DataSet
from data_analysis.curves import IVSeries, MappingData, RHSeries, VISeries


class TestSeriesComposition(unittest.TestCase):
    def _dataset(self, subtype="IVH"):
        return DataSet(pd.DataFrame({
            "subtype": [subtype],
            "type": [subtype[:2]],
            "temperature": [2],
            "field": [0],
            "current": [1],
            "source": ["16"],
            "measure_1": ["23"],
            "measure_2": [""],
            "measure_3": [""],
            "idx_source": [0],
            "idx_measure_1": [1],
            "idx_measure_2": [""],
            "idx_measure_3": [""],
        }))

    def test_explicit_kind_returns_composed_series(self):
        ds = self._dataset("IVH")

        series = ds.as_series("IV", base="field")

        self.assertIsInstance(series, IVSeries)
        self.assertNotIsInstance(series, DataSet)
        self.assertIs(series.dataset, ds)
        self.assertIs(series.ds, ds.ds)
        self.assertEqual(series.base, "field")

    def test_subtype_infers_series_and_base(self):
        cases = [
            ("IVH", IVSeries, "field"),
            ("IVT", IVSeries, "temperature"),
            ("VIH", VISeries, "field"),
            ("VIT", VISeries, "temperature"),
            ("RHT", RHSeries, "temperature"),
            ("RHI", RHSeries, "current"),
            ("RnnH", RHSeries, "field"),
            ("RnhH", RHSeries, "field"),
            ("IVmapH", MappingData, "field"),
        ]

        for subtype, series_type, base in cases:
            with self.subTest(subtype=subtype):
                series = self._dataset(subtype).as_series()

                self.assertIsInstance(series, series_type)
                self.assertEqual(series.base, base)

    def test_mixed_subtypes_require_explicit_kind_and_base(self):
        ds = DataSet(pd.DataFrame({
            "subtype": ["IVH", "RHT"],
            "type": ["IV", "RH"],
        }))

        with self.assertRaises(ValueError):
            ds.as_series()

    def test_from_dataset_shares_underlying_dataset(self):
        ds = self._dataset("IVH")

        series = IVSeries.from_dataset(ds, "field")
        series.data_key = "label"

        self.assertIs(series.dataset, ds)
        self.assertEqual(ds.data_key, "label")

    def test_copy_creates_independent_underlying_dataset(self):
        ds = self._dataset("IVH")

        series = ds.as_series("IV", base="field", copy=True)
        series.ds.loc[0, "label"] = "copied"

        self.assertIsNot(series.dataset, ds)
        self.assertEqual(ds.ds.loc[0, "label"], "")
        self.assertEqual(series.ds.loc[0, "label"], "copied")

    def test_delegated_methods_mutate_underlying_dataset(self):
        ds = self._dataset("IVH")
        series = ds.as_series("IV", base="field")

        series.set_labels(0, ["delegated"])

        self.assertEqual(ds.ds.loc[0, "label"], "delegated")

    def test_dataset_auto_plot_dispatches_to_series(self):
        ds = self._dataset("IVH")

        with patch.object(IVSeries, "auto_plot", return_value="plotted") as auto_plot:
            result = ds.auto_plot(suffix="demo")

        self.assertEqual(result, "plotted")
        auto_plot.assert_called_once_with(suffix="demo")


if __name__ == "__main__":
    unittest.main()
