import unittest

import pandas as pd

from data_analysis.basic.raw_data import RawData, RawDataColumn
from data_analysis.quantity import PhysScalar


class TestRawDataUnitOps(unittest.TestCase):
    def test_getitem_returns_unit_column(self):
        rd = RawData(pd.DataFrame({"voltage (mV)": [1, 2]}))

        result = rd["voltage"]

        self.assertIsInstance(result, RawDataColumn)
        self.assertEqual(str(result.unit), "mV")
        self.assertEqual(result.series.tolist(), [1, 2])

    def test_division_creates_scaled_resistance_column(self):
        rd = RawData(pd.DataFrame({
            "voltage (mV)": [1, 2],
            "current (uA)": [1, 1],
        }))

        rd["resistance"] = rd["voltage"] / rd["current"]

        self.assertIn("resistance (kOhm)", rd.data.columns)
        self.assertEqual(rd.data["resistance (kOhm)"].tolist(), [1.0, 2.0])
        col = rd._resolve_col("resistance")
        self.assertEqual(str(rd.columns.loc[col, "unit"]), "kOhm")
        self.assertEqual(rd.columns.loc[col, "variable"].var, "resistance")

    def test_explicit_assignment_unit_rescales_values(self):
        rd = RawData(pd.DataFrame({
            "voltage (mV)": [1, 2],
            "current (uA)": [1, 1],
        }))

        rd["resistance (Ohm)"] = rd["voltage"] / rd["current"]

        self.assertEqual(rd.data["resistance (Ohm)"].tolist(), [1000.0, 2000.0])
        col = rd._resolve_col("resistance")
        self.assertEqual(str(rd.columns.loc[col, "unit"]), "Ohm")

    def test_addition_converts_right_operand_to_left_scale(self):
        rd = RawData(pd.DataFrame({
            "v1 (mV)": [1, 2],
            "v2 (V)": [1, 2],
        }))

        rd["sum_v"] = rd["v1"] + rd["v2"]

        self.assertIn("sum_v (mV)", rd.data.columns)
        self.assertEqual(rd.data["sum_v (mV)"].tolist(), [1001.0, 2002.0])
        col = rd._resolve_col("sum_v")
        self.assertEqual(str(rd.columns.loc[col, "unit"]), "mV")

    def test_scalar_arithmetic_keeps_unit(self):
        rd = RawData(pd.DataFrame({"voltage (mV)": [2, 4]}))

        rd["half_voltage"] = rd["voltage"] / 2

        self.assertEqual(rd.data["half_voltage (mV)"].tolist(), [1.0, 2.0])
        col = rd._resolve_col("half_voltage")
        self.assertEqual(str(rd.columns.loc[col, "unit"]), "mV")

    def test_unit_scalar_division_creates_resistance(self):
        rd = RawData(pd.DataFrame({"voltage (mV)": [1, 2]}))

        rd["resistance"] = rd["voltage"] / PhysScalar(1, "uA")

        self.assertIn("resistance (kOhm)", rd.data.columns)
        self.assertEqual(rd.data["resistance (kOhm)"].tolist(), [1.0, 2.0])
        col = rd._resolve_col("resistance")
        self.assertEqual(str(rd.columns.loc[col, "unit"]), "kOhm")

    def test_unit_scalar_from_str_and_explicit_assignment_unit(self):
        rd = RawData(pd.DataFrame({"voltage (mV)": [1, 2]}))
        current = PhysScalar.from_str("1uA")

        rd["resistance (Ohm)"] = rd["voltage"] / current

        self.assertEqual(current.value, 1.0)
        self.assertEqual(str(current.unit), "uA")
        self.assertEqual(current.rvalue, 1e-6)
        self.assertEqual(rd.data["resistance (Ohm)"].tolist(), [1000.0, 2000.0])

    def test_unit_scalar_addition_requires_matching_dimension(self):
        rd = RawData(pd.DataFrame({"voltage (mV)": [2, 4]}))

        with self.assertRaises(TypeError):
            rd["bad"] = rd["voltage"] + PhysScalar(1, "uA")

    def test_unit_scalar_addition_converts_to_column_scale(self):
        rd = RawData(pd.DataFrame({"voltage (mV)": [2, 4]}))

        rd["offset_voltage"] = rd["voltage"] + PhysScalar(1, "V")

        self.assertEqual(rd.data["offset_voltage (mV)"].tolist(), [1002.0, 1004.0])

    def test_plain_assignment_defaults_to_au_metadata(self):
        rd = RawData(pd.DataFrame({"voltage (mV)": [2, 4]}))

        rd["plain"] = [10, 20]

        self.assertIn("plain (a.u.)", rd.data.columns)
        col = rd._resolve_col("plain")
        self.assertEqual(str(rd.columns.loc[col, "unit"]), "a.u.")
        self.assertEqual(rd.data["plain (a.u.)"].tolist(), [10, 20])

    def test_unsupported_dimension_addition_raises(self):
        rd = RawData(pd.DataFrame({
            "voltage (V)": [1, 2],
            "temperature (K)": [3, 4],
        }))

        with self.assertRaises(TypeError):
            rd["bad"] = rd["voltage"] + rd["temperature"]


if __name__ == '__main__':
    unittest.main()
