import unittest
import warnings
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_analysis.basic import DataSet, RawData
from data_analysis.curves import IVSeries, MappingData, VISeries


def _mapping_raw(scale=1.0, one_sided=False):
    source = [0, 1, 2] if one_sided else [0, 1, 2, 1, 0, -1, -2, -1, 0]
    source = [value * scale for value in source]
    return RawData(pd.DataFrame({
        "set_curr_89 (A)": source,
        "meas_volt_X_23 (V)": [2 * value for value in source],
        "meas_volt_Y_23 (V)": [3 * value for value in source],
        "meas_volt_X_35 (V)": [4 * value for value in source],
        "meas_volt_Y_35 (V)": [5 * value for value in source],
    }))


def _mapping_dataset(temperatures=(5, 10), scales=None):
    if scales is None:
        scales = [1.0] * len(temperatures)
    frame = {
        "file_id": [str(index) for index in range(len(temperatures))],
        "filename": [f"map_{index}" for index in range(len(temperatures))],
        "subtype": ["IVmapT"] * len(temperatures),
        "type": ["Mapping"] * len(temperatures),
        "temperature": list(temperatures),
        "field": [0] * len(temperatures),
        "source": ["89"] * len(temperatures),
        "source_alias": ["i89set"] * len(temperatures),
        "idx_source": [0] * len(temperatures),
        "data": [_mapping_raw(scale) for scale in scales],
    }
    aliases = ["v23x", "v23y", "v35x", "v35y"]
    for count, alias in enumerate(aliases, start=1):
        frame[f"measure_{count}"] = [alias] * len(temperatures)
        frame[f"measure_{count}_alias"] = [alias] * len(temperatures)
        frame[f"idx_measure_{count}"] = [count] * len(temperatures)
    return DataSet(pd.DataFrame(frame))


class TestMappingPreparation(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_prepare_outward_is_non_mutating_and_dynamic(self):
        ds = _mapping_dataset()
        original = ds.ds.loc[0, "data"].data.copy(deep=True)
        ds.ds.loc[0, "data"].set_label(1, "custom")
        active_key = ds.data_key

        mapping = MappingData(ds, "temperature").prepare()

        prepared = ds.ds.loc[0, "mapping_data"]
        self.assertEqual(ds.data_key, active_key)
        pd.testing.assert_frame_equal(ds.ds.loc[0, "data"].data, original)
        self.assertEqual(
            prepared.data.iloc[:, 0].tolist(),
            [-2, -1, 0, 1, 2],
        )
        self.assertEqual(prepared.columns.loc[1, "label"], "custom")
        self.assertEqual(mapping.measures, ["v23x", "v23y", "v35x", "v35y"])
        for count in range(1, 5):
            self.assertNotEqual(ds.ds.loc[0, f"idx_dvdi_{count}"], "")
            self.assertEqual(
                ds.ds.loc[0, f"idx_diff_{count}"],
                ds.ds.loc[0, f"idx_dvdi_{count}"],
            )

    def test_prepare_is_idempotent(self):
        ds = _mapping_dataset()
        mapping = MappingData(ds, "temperature")

        mapping.prepare()
        first_columns = ds.ds.loc[0, "mapping_data"].data.columns.tolist()
        mapping.prepare()
        second_columns = ds.ds.loc[0, "mapping_data"].data.columns.tolist()

        self.assertEqual(first_columns, second_columns)
        self.assertEqual(
            len([column for column in second_columns if column.startswith("dvdi_")]),
            4,
        )

    def test_one_sided_sweep_requires_opt_in(self):
        ds = _mapping_dataset(temperatures=(5,))
        ds.ds.at[0, "data"] = _mapping_raw(one_sided=True)
        mapping = MappingData(ds, "temperature")

        with self.assertRaisesRegex(ValueError, "positive and negative"):
            mapping.prepare()

        mapping.prepare(allow_partial=True)
        self.assertEqual(
            ds.ds.loc[0, "mapping_data"].data.iloc[:, 0].tolist(),
            [0, 1, 2],
        )

    def test_non_range_index_and_near_zero_are_supported(self):
        ds = _mapping_dataset()
        for position in ds.ds.index:
            raw = ds.ds.loc[position, "data"]
            raw.data.index = np.arange(10, 10 + len(raw.data))
            raw.data.iloc[[0, 4, 8], 0] = [1e-9, -1e-9, 2e-9]

        MappingData(ds, "temperature").prepare(tolerance=1e-8)

        prepared = ds.ds.loc[0, "mapping_data"]
        self.assertEqual(prepared.data.index.tolist(), list(range(len(prepared.data))))
        self.assertEqual(len(prepared.data), 5)

    def test_missing_requested_measure_has_row_context(self):
        mapping = MappingData(_mapping_dataset(), "temperature")

        with self.assertRaisesRegex(KeyError, "Mapping row 0.*missing"):
            mapping.prepare(measures=["missing"])

    def test_legacy_wrappers_warn_without_switching_data_key(self):
        ds = _mapping_dataset()
        mapping = MappingData(ds, "temperature")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mapping.create_mapping_data()
            mapping.cal_diff()

        self.assertEqual(ds.data_key, "data")
        self.assertGreaterEqual(len(caught), 2)
        self.assertTrue(all(item.category is DeprecationWarning for item in caught))


class TestMappingPlotting(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_plot_map_aligned_dvdi_and_voltage(self):
        ds = _mapping_dataset()
        mapping = MappingData(ds, "temperature").prepare()
        original = ds.ds.loc[0, "mapping_data"].data.copy(deep=True)

        fig, ax, colorbar = mapping.plot_map("v23x", grid="aligned")
        self.assertEqual(len(fig.axes), 2)
        self.assertIn("R", colorbar.ax.get_ylabel())

        fig2, _, colorbar2 = mapping.plot_map(
            "v23x",
            quantity="voltage",
            grid="aligned",
            value_unit="mV",
        )
        self.assertEqual(len(fig2.axes), 2)
        self.assertIn("m V", colorbar2.ax.get_ylabel())
        pd.testing.assert_frame_equal(ds.ds.loc[0, "mapping_data"].data, original)
        self.assertEqual(ds.data_key, "data")


class TestMappingIntegration(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_iv_and_vi_prepare_mapping_once(self):
        for series_type in (IVSeries, VISeries):
            with self.subTest(series=series_type.__name__):
                series = series_type(_mapping_dataset(), "temperature")
                with patch.object(
                    MappingData,
                    "prepare",
                    autospec=True,
                    return_value=None,
                ) as prepare:
                    series.init_mapping_data()

                prepare.assert_called_once_with(series.mapping_data)

    def test_peak_finder_uses_explicit_prepared_key(self):
        mapping = MappingData(_mapping_dataset(), "temperature").prepare(
            result_data_key="prepared_map",
        )

        peak_finder = mapping.init_peak_finder(data_key="prepared_map")

        self.assertEqual(peak_finder.data_key, "prepared_map")
        self.assertIn("peaks", mapping.ds.columns)

    def test_auto_grid_uses_strips_for_different_source_grids(self):
        ds = _mapping_dataset(scales=[1.0, 2.0])
        mapping = MappingData(ds, "temperature").prepare()

        fig, _, _ = mapping.plot_map("v23x", grid="auto")

        self.assertEqual(len(fig.axes), 2)

    def test_aligned_grid_rejects_different_source_grids(self):
        mapping = MappingData(
            _mapping_dataset(scales=[1.0, 2.0]),
            "temperature",
        ).prepare()

        with self.assertRaisesRegex(ValueError, "identical source grids"):
            mapping.plot_map("v23x", grid="aligned")

    def test_singleton_and_duplicate_base_values_raise(self):
        singleton = MappingData(
            _mapping_dataset(temperatures=(5,)),
            "temperature",
        ).prepare()
        with self.assertRaisesRegex(ValueError, "at least two"):
            singleton.plot_map("v23x")

        duplicate = MappingData(
            _mapping_dataset(temperatures=(5, 5)),
            "temperature",
        ).prepare()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            duplicate.plot_map("v23x")

    def test_dataset_show_accepts_explicit_data_key(self):
        ds = _mapping_dataset()
        MappingData(ds, "temperature").prepare()

        _, ax = ds.show(
            "0",
            "i89set",
            "v23x",
            data_key="mapping_data",
        )

        self.assertEqual(ax.lines[0].get_xdata().tolist(), [-2, -1, 0, 1, 2])
        self.assertEqual(ds.data_key, "data")


if __name__ == "__main__":
    unittest.main()
