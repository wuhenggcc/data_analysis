import unittest
import pandas as pd

from data_analysis.quantity import PhysVar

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

if __name__ == '__main__':
    unittest.main()
