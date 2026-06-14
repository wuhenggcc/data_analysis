import unittest
import pandas as pd

from data_analysis.quantity import PhysNum, PhysUnit, PhysVar, Scale

class TestPhysVar(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = pd.read_json("./data_analysis/constants/variable_map.json", orient="records", lines=True)
        self.phys_vars = [PhysVar(idx) for idx in self.temp.index]

    def test_from_var(self):
        for idx in self.temp.index:
            result = PhysVar.from_var(self.temp.loc[idx, "variable"])
            self.assertEqual(result.var, self.temp.loc[idx, "variable"])
        
    def test_latex(self):
        self.assertEqual(PhysVar.from_unit("Ohm").latex, "\\Omega")
        self.assertEqual(PhysVar.from_unit("%").latex, "\\%")
   
    def test_from_abvar(self):
        self.assertEqual(PhysVar.from_abvar("I").var, "current")
        self.assertEqual(PhysVar.from_abvar("V").unit, "V")
    
    def test_unit_division(self):
        result = PhysVar.from_var("voltage") / PhysVar.from_var("current")
        self.assertEqual(result.var, "resistance")

    def test_common_derived_unit_division(self):
        result = PhysVar.from_unit("V") / PhysVar.from_unit("A")
        self.assertEqual(result.var, "resistance")
        self.assertEqual(result.unit, "Ohm")

    def test_common_derived_unit_identities(self):
        self.assertEqual((PhysVar.from_unit("W") / PhysVar.from_unit("A")).unit, "V")
        self.assertEqual((PhysVar.from_unit("C") / PhysVar.from_unit("s")).unit, "A")
        self.assertEqual((PhysVar.from_unit("a.u.") / PhysVar.from_unit("s")).unit, "Hz")

    def test_physunit_prefixed_parsing_and_division(self):
        self.assertEqual(str(PhysUnit.from_str("Hz")), "Hz")
        self.assertEqual(str(PhysUnit.from_str("kHz")), "kHz")
        self.assertEqual(str(PhysUnit.from_str("MHz")), "MHz")
        self.assertEqual(str(PhysUnit.from_str("sec")), "sec")
        self.assertEqual(str(PhysUnit.from_str("T")), "T")
        self.assertEqual(str(PhysUnit.from_str("Oe")), "Oe")
        self.assertEqual(str(PhysUnit.from_str("%")), "%")
        self.assertEqual(str(PhysUnit.from_str("a.u.")), "a.u.")
        self.assertEqual(str(PhysUnit.from_str("V") / PhysUnit.from_str("A")), "Ohm")
        self.assertEqual(str(PhysUnit.from_str("mV") / PhysUnit.from_str("uA")), "kOhm")

    def test_unsupported_unit_calculation(self):
        with self.assertRaises(TypeError):
            PhysVar.from_unit("V") / PhysVar.from_unit("K")

    def test_physnum_rescale_updates_cached_ratio(self):
        result = PhysNum(1, Scale.from_prefix("k"))
        result.rescale("")
        self.assertEqual(result.value, 1000)
        self.assertEqual(result.ratio, 1)
        self.assertEqual(result.rvalue, 1000)

if __name__ == '__main__':
    unittest.main()
