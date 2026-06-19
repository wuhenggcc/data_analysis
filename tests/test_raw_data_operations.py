import unittest
from contextlib import redirect_stdout
from io import StringIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_analysis import SweepSegment
from data_analysis.basic.data_set import DataSet
from data_analysis.basic.raw_data import RawData


def _operation_raw():
    return RawData(pd.DataFrame({
        "meas_volt_76 (mV)": [0, 2, 4, 6],
        "set_current_16 (uA)": [0, 1, 2, 3],
        "field (T)": [0, 1, 2, 2],
    }))


def _sweep_raw():
    return RawData(pd.DataFrame({
        "field (T)": [0, 1, 2, 2, 1, 0, -1],
        "meas_volt_76 (mV)": [0, 1, 2, 3, 4, 5, 6],
    }))


def _cycled_sweep_raw():
    current = [0, 1, 2, 3, 2, 1, 0, -1, -2, -1, 0]
    return RawData(pd.DataFrame({
        "current (uA)": current,
        "voltage (mV)": list(range(len(current))),
    }, index=[100 + index for index in range(len(current))]))


class TestRawDataOperations(unittest.TestCase):
    def test_derivative_creates_unit_aware_column(self):
        rd = _operation_raw()

        result_col = rd.derivative("v76", "i16set", "dr")

        self.assertEqual(result_col, 3)
        self.assertIn("dr (kOhm)", rd.data.columns)
        self.assertEqual(rd.data["dr (kOhm)"].tolist(), [2.0, 2.0, 2.0, 2.0])
        self.assertEqual(str(rd.columns.loc[result_col, "unit"]), "kOhm")

    def test_cal_deri_delegates_to_derivative(self):
        rd = _operation_raw()

        result_col = rd.cal_deri("i16set", "v76", key="legacy")

        self.assertEqual(result_col, 3)
        self.assertIn("legacy (kOhm)", rd.data.columns)

    def test_legacy_column_methods_use_consistent_metadata(self):
        rd = _operation_raw()

        added_col = rd.add_column([1, 2, 3, 4], "extra", "V")
        norm_col = rd.norm_data("v76", normidx=1)
        rd.cal_res("v76", 1e-6, key="res")

        self.assertEqual(rd.columns.loc[added_col, "full"], "extra (V)")
        self.assertEqual(str(rd.columns.loc[added_col, "unit"]), "V")
        self.assertEqual(rd.columns.loc[norm_col, "full"], "norm_meas_volt_76 (%)")
        self.assertEqual(rd.columns.loc[norm_col, "variable"].var, "Norm")
        res_col = rd._resolve_col("res")
        self.assertEqual(rd.columns.loc[res_col, "full"], "res (mOhm)")
        self.assertEqual(str(rd.columns.loc[res_col, "unit"]), "mOhm")

    def test_sweep_runs_with_flat_points(self):
        rd = _sweep_raw()

        result = rd.sweep_runs("field")

        self.assertEqual(result["direction"].tolist(), ["up", "down"])
        self.assertEqual(result["start"].tolist(), [0, 3])
        self.assertEqual(result["end"].tolist(), [3, 6])
        self.assertEqual(result["n_points"].tolist(), [4, 4])
        self.assertEqual(result["x_start"].tolist(), [0, 2])
        self.assertEqual(result["x_end"].tolist(), [2, -1])

    def test_extract_sweep_preserves_units(self):
        rd = _sweep_raw()

        up = rd.extract_sweep("field", "up")
        down = rd.extract_sweep("field", "down")

        self.assertEqual(up.data["field (T)"].tolist(), [0, 1, 2, 2])
        self.assertEqual(down.data["field (T)"].tolist(), [2, 1, 0, -1])
        self.assertEqual(str(up.columns.loc[up._resolve_col("field"), "unit"]), "T")
        self.assertEqual(str(down.columns.loc[down._resolve_col("field"), "unit"]), "T")

    def test_extract_ordered_bounded_sweep_segments(self):
        rd = _cycled_sweep_raw()

        selected = rd.extract_sweep_segments("current", [
            SweepSegment("up", run=0, start=0, end=3),
            SweepSegment("down", run=0, start=0, end=-2),
        ])

        self.assertEqual(
            selected.data["current (uA)"].tolist(),
            [0, 1, 2, 3, 0, -1, -2],
        )
        self.assertEqual(selected.data.index.tolist(), [100, 101, 102, 103, 106, 107, 108])

    def test_extract_complete_descending_segment(self):
        rd = _cycled_sweep_raw()

        selected = rd.extract_sweep_segments(
            "current", SweepSegment("down", run="first"),
        )

        self.assertEqual(
            selected.data["current (uA)"].tolist(),
            [3, 2, 1, 0, -1, -2],
        )

    def test_segment_run_index_is_relative_to_direction(self):
        values = [0, 1, 2, 1, 0, -1, 0, 1, 2, 1, 0, -1]
        rd = RawData(pd.DataFrame({
            "current (A)": values,
            "sample (a.u.)": list(range(len(values))),
        }))

        first = rd.extract_sweep_segments(
            "current", SweepSegment("down", run=0),
        )
        second = rd.extract_sweep_segments(
            "current", SweepSegment("down", run=1),
        )

        self.assertEqual(first.data["sample (a.u.)"].tolist(), [2, 3, 4, 5])
        self.assertEqual(second.data["sample (a.u.)"].tolist(), [8, 9, 10, 11])

    def test_segment_bounds_are_inclusive_and_tolerance_aware(self):
        rd = _cycled_sweep_raw()

        without_tolerance = rd.extract_sweep_segments(
            "current", SweepSegment("up", start=0.4, end=2.6),
            min_points=1,
        )
        with_tolerance = rd.extract_sweep_segments(
            "current", SweepSegment("up", start=0.4, end=2.6),
            tolerance=0.5,
        )

        self.assertEqual(without_tolerance.data["current (uA)"].tolist(), [1, 2])
        self.assertEqual(with_tolerance.data["current (uA)"].tolist(), [0, 1, 2, 3])

    def test_symbolic_bounds_use_each_selected_run_extrema(self):
        values = [0, 2, 4, 2, 1, -1, -2, 0, 3, 6, 3, 1, -1, -5, 0]
        rd = RawData(pd.DataFrame({
            "current (A)": values,
            "sample (a.u.)": list(range(len(values))),
        }))

        first = rd.extract_sweep_segments(
            "current", SweepSegment("down", run=0, start="max", end="-max"),
        )
        second = rd.extract_sweep_segments(
            "current", SweepSegment("down", run=1, start="max", end="-max"),
        )

        self.assertEqual(first.data["current (A)"].tolist(), [4, 2, 1, -1, -2])
        self.assertEqual(second.data["current (A)"].tolist(), [6, 3, 1, -1, -5])

    def test_symbolic_min_bounds_select_nearest_nonzero_values(self):
        values = [0, 2, 4, 2, 1, 0, -1, -3, 0]
        rd = RawData(pd.DataFrame({"current (A)": values}))

        selected = rd.extract_sweep_segments(
            "current", SweepSegment("down", start="min", end="-min"),
        )

        self.assertEqual(selected.data["current (A)"].tolist(), [1, 0, -1])

    def test_symbolic_bounds_ignore_nan_and_zero(self):
        rd = RawData(pd.DataFrame({
            "current (A)": [0, 1, np.nan, 2, 1, 0, -1],
        }))

        selected = rd.extract_sweep_segments(
            "current", SweepSegment("up", start=0, end="max"),
        )

        self.assertEqual(selected.data["current (A)"].tolist(), [0, 1, 2])

    def test_symbolic_bound_validation_and_missing_sign_errors(self):
        with self.assertRaisesRegex(ValueError, "Unsupported end keyword"):
            SweepSegment("up", start=0, end="maximum")

        rd = RawData(pd.DataFrame({"current (A)": [0, -1, -2]}))
        with self.assertRaisesRegex(ValueError, "no nonzero positive values"):
            rd.extract_sweep_segments(
                "current", SweepSegment("down", start="max", end="-max"),
            )

    def test_segment_extraction_deduplicates_overlapping_source_rows(self):
        rd = _cycled_sweep_raw()
        segment = SweepSegment("up", run=0, start=0, end=3)

        selected = rd.extract_sweep_segments("current", [segment, segment])

        self.assertEqual(selected.data.index.tolist(), [100, 101, 102, 103])

    def test_segment_extraction_preserves_column_metadata(self):
        rd = _cycled_sweep_raw()
        voltage_col = rd._resolve_col("voltage")
        rd.set_label(voltage_col, "measured")
        rd.set_color(voltage_col, "red")

        selected = rd.extract_sweep_segments(
            "current", SweepSegment("down", run=0),
        )
        selected_voltage = selected._resolve_col("voltage")

        self.assertEqual(str(selected.columns.loc[selected_voltage, "unit"]), "mV")
        self.assertEqual(selected.columns.loc[selected_voltage, "label"], "measured")
        self.assertEqual(selected.columns.loc[selected_voltage, "color"], "red")

    def test_invalid_or_empty_sweep_segments_raise(self):
        rd = _cycled_sweep_raw()

        with self.assertRaisesRegex(ValueError, "start <= end"):
            SweepSegment("up", start=2, end=1)
        with self.assertRaisesRegex(ValueError, "available"):
            rd.extract_sweep_segments(
                "current", SweepSegment("down", run=4),
            )
        with self.assertRaisesRegex(ValueError, "after clipping"):
            rd.extract_sweep_segments(
                "current", SweepSegment("down", start=20, end=10),
            )
        with self.assertRaisesRegex(ValueError, "at least 2"):
            rd.extract_sweep_segments(
                "current", SweepSegment("down", start=0, end=0),
            )

    def test_plot_ivflip_handles_non_range_index(self):
        rd = RawData(pd.DataFrame({
            "current (A)": [-1, 0, 1, 0, -1],
            "voltage (V)": [-1, 0, 1, 0, -1],
        }, index=[10, 20, 30, 40, 50]))
        fig, ax = plt.subplots()

        rd.plot_ivflip(ax, "current", "voltage")

        self.assertGreaterEqual(len(ax.lines), 3)
        plt.close(fig)


class TestDataSetOperations(unittest.TestCase):
    def test_apply_raw_derivative_batches_over_rawdata(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "data": [_operation_raw(), _operation_raw()],
        }))

        result = ds.apply_raw_derivative("dr", "v76", "i16set")

        self.assertEqual(result.tolist(), [3, 3])
        self.assertEqual(ds.ds["idx_dr"].tolist(), [3, 3])
        self.assertIn("idx_dr", ds.info_columns)
        for raw_data in ds.ds["data"]:
            self.assertIn("dr (kOhm)", raw_data.data.columns)

    def test_analyze_and_extract_raw_sweeps(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "data": [_sweep_raw(), _sweep_raw()],
        }))

        sweeps = ds.analyze_raw_sweeps("field")
        extracted = ds.extract_raw_sweeps("field", "up")

        self.assertIn("sweeps_field", ds.ds.columns)
        self.assertEqual(sweeps.loc[0]["direction"].tolist(), ["up", "down"])
        self.assertIn("data_up", ds.ds.columns)
        self.assertIn("data_up", ds.meta["data_keys"])
        self.assertIsInstance(extracted.loc[0], RawData)
        self.assertEqual(ds.ds.loc[0, "data_up"].data["field (T)"].tolist(), [0, 1, 2, 2])
        self.assertEqual(ds.ds.loc[0, "data"].data["field (T)"].tolist(), [0, 1, 2, 2, 1, 0, -1])

    def test_extract_raw_sweep_segments_batches_without_mutating_source(self):
        first = _cycled_sweep_raw()
        second = _cycled_sweep_raw()
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "data": [first, second],
        }))
        segments = [
            SweepSegment("up", run=0, start=0, end="max"),
            SweepSegment("down", run=0, start=0, end="-max"),
        ]

        result = ds.extract_raw_sweep_segments(
            "current", segments, result_data_key="data_selected",
        )

        self.assertIn("data_selected", ds.meta["data_keys"])
        self.assertEqual(result.index.tolist(), [0, 1])
        self.assertEqual(
            ds.ds.loc[0, "data_selected"].data["current (uA)"].tolist(),
            [0, 1, 2, 3, 0, -1, -2],
        )
        self.assertEqual(
            ds.ds.loc[0, "data"].data["current (uA)"].tolist(),
            [0, 1, 2, 3, 2, 1, 0, -1, -2, -1, 0],
        )

    def test_batch_sweep_segment_error_includes_row_context(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a"],
            "filename": ["sweep_a"],
            "data": [_cycled_sweep_raw()],
        }))

        with self.assertRaisesRegex(ValueError, "row 0.*file_id=a.*sweep_a.*available"):
            ds.extract_raw_sweep_segments(
                "current", [SweepSegment("down", run=10)],
            )

    def test_batch_operation_missing_alias_raises_with_context(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a"],
            "filename": ["file_a"],
            "data": [_operation_raw()],
        }))

        with self.assertRaisesRegex(KeyError, "row 0.*file_id=a.*file_a.*missing"):
            ds.apply_raw_derivative("bad", "missing", "i16set")

    def test_get_column_does_not_print_by_default(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a"],
            "filename": ["file_a"],
            "data": [_operation_raw()],
        }))
        captured = StringIO()

        with redirect_stdout(captured):
            columns = ds.get_column("a")

        self.assertEqual(captured.getvalue(), "")
        self.assertEqual(columns.loc[0, "short"], "meas_volt_76")


if __name__ == '__main__':
    unittest.main()
