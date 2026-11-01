import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_analysis.basic.data_set import DataSet
from data_analysis.basic.raw_data import RawData
from data_analysis.quantity import PhysNum, PhysScalar


def _raw(voltage, current):
    return RawData(pd.DataFrame({
        "meas_volt_76 (mV)": voltage,
        "set_current_16 (uA)": current,
    }))


def _scaled_plot_dataset():
    return DataSet(pd.DataFrame({
        "file_id": ["a", "b"],
        "data": [
            RawData(pd.DataFrame({
                "set_current_56 (uA)": [0, 1],
                "meas_volt_12 (mV)": [1, 2],
            })),
            RawData(pd.DataFrame({
                "set_current_56 (uA)": [0, 1],
                "meas_volt_12 (mV)": [3, 4],
            })),
        ],
    }))


class TestDataSetRawExpr(unittest.TestCase):
    def test_scaled_derived_column_plots_both_rows_without_changing_voltage(self):
        ds = _scaled_plot_dataset()

        ds.apply_raw_expr("v12_x10", lambda raw: raw["v12"] * 10, file_ids=[0, 1])
        fig, ax = ds.shows([0, 1], "i56set", "v12_x10")
        try:
            np.testing.assert_allclose(ax.lines[0].get_ydata(), [10, 20])
            np.testing.assert_allclose(ax.lines[1].get_ydata(), [30, 40])
            for position, original in enumerate(([1, 2], [3, 4])):
                raw = ds.ds.loc[position, "data"]
                self.assertEqual(raw["v12"].series.tolist(), original)
                derived = raw._resolve_col("v12_x10")
                self.assertEqual(str(raw.columns.loc[derived, "unit"]), "mV")
        finally:
            plt.close(fig)

    def test_scaled_first_row_plots_beside_unscaled_second_row(self):
        ds = _scaled_plot_dataset()

        ds.apply_raw_expr("v12_x10", lambda raw: raw["v12"] * 10, file_ids=[0])
        fig, ax = ds.shows_array(
            [0, 1], ["i56set", "i56set"], ["v12_x10", "v12"],
            labels=["first x 10", "second"],
        )
        try:
            np.testing.assert_allclose(ax.lines[0].get_ydata(), [10, 20])
            np.testing.assert_allclose(ax.lines[1].get_ydata(), [3, 4])
            self.assertEqual(ds.ds.loc[0, "data"]["v12"].series.tolist(), [1, 2])
            self.assertEqual(ds.ds.loc[1, "data"]["v12"].series.tolist(), [3, 4])
            self.assertNotIn("v12_x10", ds.ds.loc[1, "data"].columns["short"].values)
            self.assertEqual([text.get_text() for text in ax.get_legend().texts],
                             ["first x 10", "second"])
        finally:
            plt.close(fig)

    def test_apply_raw_expr_creates_column_for_each_rawdata(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "filename": ["file_a", "file_b"],
            "data": [
                _raw([1, 2], [1, 1]),
                _raw([3, 6], [3, 2]),
            ],
        }))

        result = ds.apply_raw_expr("r76-17", lambda rd: rd["v76"] / rd["i16set"])

        self.assertEqual(result.tolist(), [2, 2])
        self.assertIn("idx_r76-17", ds.ds.columns)
        self.assertIn("idx_r76-17", ds.info_columns)
        self.assertEqual(ds.ds["idx_r76-17"].tolist(), [2, 2])
        for raw_data in ds.ds["data"]:
            self.assertIn("r76-17 (kOhm)", raw_data.data.columns)
            col = raw_data._resolve_col("r76-17")
            self.assertEqual(str(raw_data.columns.loc[col, "unit"]), "kOhm")

        self.assertEqual(ds.ds.loc[0, "data"].data["r76-17 (kOhm)"].tolist(), [1.0, 2.0])
        self.assertEqual(ds.ds.loc[1, "data"].data["r76-17 (kOhm)"].tolist(), [1.0, 3.0])

    def test_apply_raw_expr_rescales_explicit_unit_and_label(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a"],
            "data": [_raw([1, 2], [1, 1])],
        }))

        result = ds.apply_raw_expr(
            "r76-17 (Ohm)",
            lambda rd: rd["v76"] / rd["i16set"],
            idx_key="idx_res",
            label="R76-17",
        )

        raw_data = ds.ds.loc[0, "data"]
        self.assertEqual(result.tolist(), [2])
        self.assertEqual(ds.ds["idx_res"].tolist(), [2])
        self.assertEqual(raw_data.data["r76-17 (Ohm)"].tolist(), [1000.0, 2000.0])
        col = raw_data._resolve_col("r76-17")
        self.assertEqual(raw_data.columns.loc[col, "label"], "R76-17")

    def test_apply_raw_expr_selected_rows_only(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "data": [
                _raw([1, 2], [1, 1]),
                _raw([3, 6], [3, 2]),
            ],
        }))

        result = ds.apply_raw_expr("r76-17", lambda rd: rd["v76"] / rd["i16set"], file_ids=["b"])

        self.assertEqual(result.index.tolist(), [1])
        self.assertEqual(ds.ds["idx_r76-17"].tolist(), ["", 2])
        self.assertNotIn("r76-17 (kOhm)", ds.ds.loc[0, "data"].data.columns)
        self.assertIn("r76-17 (kOhm)", ds.ds.loc[1, "data"].data.columns)

    def test_apply_raw_expr_missing_alias_raises_with_context(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a"],
            "filename": ["file_a"],
            "data": [_raw([1, 2], [1, 1])],
        }))

        with self.assertRaisesRegex(KeyError, "row 0.*file_id=a.*file_a.*missing"):
            ds.apply_raw_expr("bad", lambda rd: rd["missing"] / rd["i16set"])

    def test_row_context_combines_physnum_prefix_with_dataset_unit(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "current": [PhysNum.from_str("1m"), PhysNum.from_str("2u")],
            "data": [_raw([1, 2], [1, 1]), _raw([3, 6], [1, 1])],
        }, index=[10, 20]))

        result = ds.apply_raw_expr(
            "resistance",
            lambda rd, row: rd["v76"] / row.scalar("current"),
        )

        self.assertEqual(result.index.tolist(), [10, 20])
        first = ds.ds.loc[10, "data"]
        second = ds.ds.loc[20, "data"]
        self.assertEqual(first.data["resistance (Ohm)"].tolist(), [1.0, 2.0])
        self.assertEqual(second.data["resistance (kOhm)"].tolist(), [1.5, 3.0])

    def test_row_context_exposes_position_file_id_and_raw_value(self):
        current = PhysNum.from_str("1m")
        ds = DataSet(pd.DataFrame({
            "file_id": ["file-a"],
            "current": [current],
            "data": [_raw([1, 2], [1, 1])],
        }, index=[42]))
        seen = []

        ds.apply_raw_expr(
            "resistance",
            lambda rd, row: (
                seen.append((row.position, row.file_id, row["current"])),
                rd["v76"] / row.scalar("current"),
            )[1],
        )

        self.assertEqual(seen, [(42, "file-a", current)])

    def test_plain_numeric_and_prefix_string_use_registered_unit(self):
        numeric_ds = DataSet(pd.DataFrame({
            "file_id": ["a"],
            "bias": [2.0],
            "data": [_raw([1, 2], [1, 1])],
        }))
        numeric_ds.reg_unit("bias", "uA")
        prefix_ds = DataSet(pd.DataFrame({
            "file_id": ["b"],
            "bias": ["2u"],
            "data": [_raw([1, 2], [1, 1])],
        }))
        prefix_ds.reg_unit("bias", "A")

        numeric_ds.apply_raw_expr(
            "result", lambda rd, row: rd["v76"] / row.scalar("bias"),
        )
        prefix_ds.apply_raw_expr(
            "result",
            lambda rd, row: rd["v76"] / row.scalar("bias"),
        )

        self.assertEqual(
            numeric_ds.ds.loc[0, "data"].data["result (kOhm)"].tolist(),
            [0.5, 1.0],
        )
        self.assertEqual(
            prefix_ds.ds.loc[0, "data"].data["result (kOhm)"].tolist(),
            [0.5, 1.0],
        )

    def test_physical_scalar_cell_takes_precedence_over_metadata(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a"],
            "current": [PhysScalar(2, "uA")],
            "data": [_raw([1, 2], [1, 1])],
        }))

        ds.apply_raw_expr(
            "resistance",
            lambda rd, row: rd["v76"] / row.scalar("current"),
        )

        self.assertEqual(
            ds.ds.loc[0, "data"].data["resistance (kOhm)"].tolist(),
            [0.5, 1.0],
        )

    def test_explicit_unit_override_and_unit_bearing_string(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a", "b"],
            "bias": [2.0, "2uA"],
            "data": [_raw([1, 2], [1, 1]), _raw([1, 2], [1, 1])],
        }))

        ds.apply_raw_expr(
            "result",
            lambda rd, row: rd["v76"] / row.scalar("bias", unit="uA"),
        )

        for raw_data in ds.ds["data"]:
            self.assertEqual(raw_data.data["result (kOhm)"].tolist(), [0.5, 1.0])

    def test_row_scalar_errors_include_dataset_context(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a"],
            "filename": ["file_a"],
            "bias": [2.0],
            "empty": [np.nan],
            "data": [_raw([1, 2], [1, 1])],
        }))

        with self.assertRaisesRegex(ValueError, "row 0.*file_id=a.*file_a.*no physical unit"):
            ds.apply_raw_expr("bad", lambda rd, row: rd["v76"] / row.scalar("bias"))
        with self.assertRaisesRegex(ValueError, "row 0.*file_id=a.*file_a.*empty"):
            ds.apply_raw_expr(
                "bad_empty",
                lambda rd, row: rd["v76"] / row.scalar("empty", unit="uA"),
            )
        with self.assertRaisesRegex(KeyError, "row 0.*file_id=a.*file_a.*missing"):
            ds.apply_raw_expr(
                "bad_missing",
                lambda rd, row: rd["v76"] / row.scalar("missing"),
            )

    def test_apply_raw_expr_rejects_unsupported_callback_signatures(self):
        ds = DataSet(pd.DataFrame({
            "file_id": ["a"],
            "data": [_raw([1, 2], [1, 1])],
        }))

        with self.assertRaisesRegex(TypeError, "one.*or two"):
            ds.apply_raw_expr("bad", lambda: 1)
        with self.assertRaisesRegex(TypeError, "one.*or two"):
            ds.apply_raw_expr("bad", lambda rd, row, extra: 1)


if __name__ == '__main__':
    unittest.main()
