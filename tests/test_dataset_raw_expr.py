import unittest

import pandas as pd

from data_analysis.basic.data_set import DataSet
from data_analysis.basic.raw_data import RawData


def _raw(voltage, current):
    return RawData(pd.DataFrame({
        "meas_volt_76 (mV)": voltage,
        "set_current_16 (uA)": current,
    }))


class TestDataSetRawExpr(unittest.TestCase):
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


if __name__ == '__main__':
    unittest.main()
