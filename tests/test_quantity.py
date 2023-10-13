import unittest
import pandas as pd

from data_analysis.quantity import Scale

class TestScale(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = pd.read_json(".\data_analysis\constants\scale_map.json")
        self.scales = [Scale(idx) for idx in self.temp.index]

    def test_from_prefix(self):
        for idx in self.temp.index:
            result = Scale.from_prefix(self.temp.loc[idx, 'prefix'])
            self.assertEqual(result.ratio, self.temp.loc[idx, 'value'])
            self.assertEqual(result.scale, self.temp.loc[idx, 'prefix'])
        
    def test_latex(self):
        self.assertEqual(self.scales[3].latex, 'k')
        self.assertEqual(self.scales[6].latex, '\\mu')
   
    def test_greater(self):
        self.assertTrue(self.scales[3]>self.scales[5])
    
    def test_multiplication(self):
        result = self.scales[3]*self.scales[6]
        self.assertEqual(result.index, self.scales[5].index)

if __name__ == '__main__':
    unittest.main()