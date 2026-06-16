import unittest

from data_analysis.quantity import PhysNum, PhysUnit, PhysVar, Scale


class TestPhysVar(unittest.TestCase):
    def test_from_var(self):
        cases = [
            ("resistance", "Ohm"),
            ("field", "T"),
            ("Norm", "%"),
            ("time", "s"),
            ("current", "A"),
            ("voltage", "V"),
            ("frequency", "Hz"),
            ("temperature", "K"),
            ("a.u.", "a.u."),
            ("length", "m"),
            ("mass", "kg"),
        ]
        for variable, unit in cases:
            self.assertEqual(PhysVar.from_var(variable).unit, unit)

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
        self.assertEqual(str(PhysUnit.from_str("kg")), "kg")
        self.assertEqual(str(PhysUnit.from_str("m")), "m")
        self.assertEqual(str(PhysUnit.from_str("mol")), "mol")
        self.assertEqual(str(PhysUnit.from_str("Hz")), "Hz")
        self.assertEqual(str(PhysUnit.from_str("kHz")), "kHz")
        self.assertEqual(str(PhysUnit.from_str("MHz")), "MHz")
        self.assertEqual(str(PhysUnit.from_str("kOhm")), "kOhm")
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

    def test_physnum_from_str(self):
        cases = [
            ("1k", 1, "k", 1000),
            ("-3.2m", -3.2, "m", -0.0032),
            ("1e-3", 0.001, "", 0.001),
            ("1.2e3k", 1200, "k", 1200000),
        ]
        for text, value, scale, rvalue in cases:
            result = PhysNum.from_str(text)
            self.assertEqual(result.value, value)
            self.assertEqual(str(result.scale), scale)
            self.assertEqual(result.rvalue, rvalue)

    def test_physnum_from_str_invalid(self):
        for text in ("", "abc", "1kk"):
            with self.assertRaises(ValueError):
                PhysNum.from_str(text)

    def test_physnum_rescale_preserves_real_value(self):
        result = PhysNum(1, Scale.from_prefix("k"))
        result.rescale("")
        self.assertEqual(result.value, 1000)
        self.assertEqual(result.ratio, 1)
        self.assertEqual(result.rvalue, 1000)

    def test_physnum_multiplication_and_reflected_ops(self):
        result = PhysNum.from_str("2k") * 3
        self.assertEqual(result.rvalue, 6000)
        reflected = 3 * PhysNum.from_str("2k")
        self.assertEqual(reflected.rvalue, 6000)
        subtract = 3000 - PhysNum.from_str("2k")
        self.assertEqual(subtract.rvalue, 1000)


if __name__ == '__main__':
    unittest.main()
