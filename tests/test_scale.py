import unittest

from data_analysis.quantity import Scale


class TestScale(unittest.TestCase):
    def test_from_prefix(self):
        cases = [
            (4, "T", 1e12),
            (3, "G", 1e9),
            (2, "M", 1e6),
            (1, "k", 1e3),
            (0, "", 1.0),
            (-1, "m", 1e-3),
            (-2, "u", 1e-6),
            (-3, "n", 1e-9),
            (-4, "p", 1e-12),
            (-5, "f", 1e-15),
            (-6, "a", 1e-18),
        ]
        for idx, prefix, ratio in cases:
            result = Scale.from_prefix(prefix)
            self.assertEqual(result.index, idx)
            self.assertEqual(result.ratio, ratio)
            self.assertEqual(result.scale, prefix)

    def test_from_power(self):
        self.assertEqual(Scale.from_power(3).scale, "k")
        self.assertEqual(Scale.from_power(-6).scale, "u")

    def test_invalid_scale(self):
        with self.assertRaises(ValueError):
            Scale(5)
        with self.assertRaises(ValueError):
            Scale.from_prefix("c")
        with self.assertRaises(ValueError):
            Scale.from_power(2)

    def test_latex(self):
        self.assertEqual(Scale.from_prefix("k").latex, "k")
        self.assertEqual(Scale.from_prefix("u").latex, "\\mu")

    def test_greater(self):
        self.assertTrue(Scale.from_prefix("k") > Scale.from_prefix("u"))

    def test_multiplication(self):
        result = Scale.from_prefix("k") * Scale.from_prefix("u")
        self.assertEqual(result.scale, "m")


if __name__ == '__main__':
    unittest.main()
