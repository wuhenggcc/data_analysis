import os
import re
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class UnitDimension:
    powers: tuple[int, int, int, int, int, int, int]

    def __post_init__(self):
        if len(self.powers) != 7:
            raise ValueError("UnitDimension needs seven SI base powers.")

    def __mul__(self, other):
        if not isinstance(other, UnitDimension):
            return NotImplemented
        return UnitDimension(tuple(left + right for left, right in zip(self.powers, other.powers)))

    def __truediv__(self, other):
        if not isinstance(other, UnitDimension):
            return NotImplemented
        return UnitDimension(tuple(left - right for left, right in zip(self.powers, other.powers)))


DIMENSIONLESS = UnitDimension((0, 0, 0, 0, 0, 0, 0))
LENGTH = UnitDimension((1, 0, 0, 0, 0, 0, 0))
MASS = UnitDimension((0, 1, 0, 0, 0, 0, 0))
TIME = UnitDimension((0, 0, 1, 0, 0, 0, 0))
CURRENT = UnitDimension((0, 0, 0, 1, 0, 0, 0))
TEMPERATURE = UnitDimension((0, 0, 0, 0, 1, 0, 0))
AMOUNT = UnitDimension((0, 0, 0, 0, 0, 1, 0))
LUMINOUS_INTENSITY = UnitDimension((0, 0, 0, 0, 0, 0, 1))


COMMON_UNIT_REGISTRY = {
    "m": {
        "variable": "length",
        "abbr": "l",
        "unit": "m",
        "latex": "m",
        "dimension": LENGTH,
    },
    "kg": {
        "variable": "mass",
        "abbr": "m",
        "unit": "kg",
        "latex": "kg",
        "dimension": MASS,
    },
    "g": {
        "variable": "mass",
        "abbr": "m",
        "unit": "g",
        "latex": "g",
        "dimension": MASS,
    },
    "s": {
        "variable": "time",
        "abbr": "t",
        "unit": "s",
        "latex": "s",
        "dimension": TIME,
    },
    "sec": {
        "variable": "time",
        "abbr": "t",
        "unit": "sec",
        "latex": "s",
        "dimension": TIME,
    },
    "A": {
        "variable": "current",
        "abbr": "I",
        "unit": "A",
        "latex": "A",
        "dimension": CURRENT,
    },
    "K": {
        "variable": "temperature",
        "abbr": "T",
        "unit": "K",
        "latex": "K",
        "dimension": TEMPERATURE,
    },
    "mol": {
        "variable": "amount",
        "abbr": "n",
        "unit": "mol",
        "latex": "mol",
        "dimension": AMOUNT,
    },
    "cd": {
        "variable": "luminous_intensity",
        "abbr": "Iv",
        "unit": "cd",
        "latex": "cd",
        "dimension": LUMINOUS_INTENSITY,
    },
    "%": {
        "variable": "ratio",
        "abbr": "%",
        "unit": "%",
        "latex": "\\%",
        "dimension": DIMENSIONLESS,
    },
    "a.u.": {
        "variable": "a.u.",
        "abbr": "au",
        "unit": "a.u.",
        "latex": "",
        "dimension": DIMENSIONLESS,
    },
    "deg": {
        "variable": "phase",
        "abbr": "phase",
        "unit": "deg",
        "latex": "\\deg",
        "dimension": DIMENSIONLESS,
    },
    "deg.": {
        "variable": "phase",
        "abbr": "phase",
        "unit": "deg.",
        "latex": "\\deg",
        "dimension": DIMENSIONLESS,
    },
    "Hz": {
        "variable": "frequency",
        "abbr": "f",
        "unit": "Hz",
        "latex": "Hz",
        "dimension": UnitDimension((0, 0, -1, 0, 0, 0, 0)),
    },
    "N": {
        "variable": "force",
        "abbr": "F",
        "unit": "N",
        "latex": "N",
        "dimension": UnitDimension((1, 1, -2, 0, 0, 0, 0)),
    },
    "Pa": {
        "variable": "pressure",
        "abbr": "P",
        "unit": "Pa",
        "latex": "Pa",
        "dimension": UnitDimension((-1, 1, -2, 0, 0, 0, 0)),
    },
    "J": {
        "variable": "energy",
        "abbr": "E",
        "unit": "J",
        "latex": "J",
        "dimension": UnitDimension((2, 1, -2, 0, 0, 0, 0)),
    },
    "W": {
        "variable": "power",
        "abbr": "P",
        "unit": "W",
        "latex": "W",
        "dimension": UnitDimension((2, 1, -3, 0, 0, 0, 0)),
    },
    "C": {
        "variable": "charge",
        "abbr": "Q",
        "unit": "C",
        "latex": "C",
        "dimension": UnitDimension((0, 0, 1, 1, 0, 0, 0)),
    },
    "V": {
        "variable": "voltage",
        "abbr": "V",
        "unit": "V",
        "latex": "V",
        "dimension": UnitDimension((2, 1, -3, -1, 0, 0, 0)),
    },
    "Ohm": {
        "variable": "resistance",
        "abbr": "R",
        "unit": "Ohm",
        "latex": "\\Omega",
        "dimension": UnitDimension((2, 1, -3, -2, 0, 0, 0)),
    },
    "F": {
        "variable": "capacitance",
        "abbr": "C",
        "unit": "F",
        "latex": "F",
        "dimension": UnitDimension((-2, -1, 4, 2, 0, 0, 0)),
    },
    "H": {
        "variable": "inductance",
        "abbr": "L",
        "unit": "H",
        "latex": "H",
        "dimension": UnitDimension((2, 1, -2, -2, 0, 0, 0)),
    },
    "S": {
        "variable": "conductance",
        "abbr": "G",
        "unit": "S",
        "latex": "S",
        "dimension": UnitDimension((-2, -1, 3, 2, 0, 0, 0)),
    },
    "Wb": {
        "variable": "magnetic_flux",
        "abbr": "Phi",
        "unit": "Wb",
        "latex": "Wb",
        "dimension": UnitDimension((2, 1, -2, -1, 0, 0, 0)),
    },
    "T": {
        "variable": "field",
        "abbr": "B",
        "unit": "T",
        "latex": "T",
        "dimension": UnitDimension((0, 1, -2, -1, 0, 0, 0)),
    },
    "Oe": {
        "variable": "field",
        "abbr": "B",
        "unit": "Oe",
        "latex": "Oe",
        "dimension": UnitDimension((-1, 0, 0, 1, 0, 0, 0)),
    },
}


CANONICAL_UNIT_BY_DIMENSION = {
    DIMENSIONLESS: "a.u.",
    LENGTH: "m",
    MASS: "kg",
    TIME: "s",
    CURRENT: "A",
    TEMPERATURE: "K",
    AMOUNT: "mol",
    LUMINOUS_INTENSITY: "cd",
}
for unit in ("Hz", "N", "Pa", "J", "W", "C", "V", "Ohm", "F", "H", "S", "Wb", "T"):
    CANONICAL_UNIT_BY_DIMENSION[COMMON_UNIT_REGISTRY[unit]["dimension"]] = unit


def _build_var_map(path):
    var_map = pd.read_json(path, orient='records', lines=True)
    var_map["dimension"] = [COMMON_UNIT_REGISTRY.get(unit, {}).get("dimension") for unit in var_map["unit"]]
    known_units = set(var_map["unit"].values)
    new_rows = [
        unit_info
        for unit, unit_info in COMMON_UNIT_REGISTRY.items()
        if unit not in known_units
    ]
    if new_rows:
        var_map = pd.concat([var_map, pd.DataFrame(new_rows)], ignore_index=True)
    return var_map


def _dimension_to_physvar(dimension):
    unit = CANONICAL_UNIT_BY_DIMENSION.get(dimension)
    if unit is None:
        raise TypeError('Unsupported physical unit calculation!')
    return PhysVar.from_unit(unit)

class Scale():
    current_directory = os.path.dirname(os.path.abspath(__file__))
    scale_map_path = os.path.join(current_directory, '..', 'constants', 'scale_map.json')
    _scale_map = pd.read_json(scale_map_path)

    def __init__(self, idx: int) -> None:
        self._index = idx
        self._check()
        self._get_all()
    
    def _check(self):
        if self._index not in Scale._scale_map.index.values:
            raise ValueError(f"Can't convert {self._index} to Scale instance, only support [{Scale._scale_map.index.values}]")
    
    @classmethod
    def from_prefix(cls, prefix):
        if prefix in Scale._scale_map['prefix'].values:
            temp_idx = Scale._scale_map.loc[Scale._scale_map['prefix']==prefix].index.item()
            return cls(temp_idx)
        else:
            raise ValueError(f"Can't convert {prefix} to Scale instance, only support [{Scale._scale_map['prefix'].values}].")
    
    @classmethod
    def from_power(cls, power):
        if power in Scale._scale_map['power'].values:
            temp_idx = Scale._scale_map.loc[Scale._scale_map['power']==power].index.item()
            return cls(temp_idx)
        else:
            raise ValueError(f"Can't convert {power} to Scale instance, only support [{Scale._scale_map['power'].values}].")

    def _get_all(self):
        self._scale = Scale._scale_map.loc[self._index, 'prefix']
        self._ratio = Scale._scale_map.loc[self._index, 'value']

    @property
    def scale(self):
        return self._scale
    
    @property
    def ratio(self):
        return self._ratio
    
    @property
    def index(self):
        return self._index
    
    @property
    def latex(self):
        if self._index == -2:
            return '\\mu'
        else:
            return self._scale
    
    def __repr__(self) -> str:
        return self._scale
    
    def __add__(self, other):
        new_scale = self._index + other._index
        new_scale = Scale(new_scale)
        return new_scale

    def __sub__(self, other):
        new_scale = self._index - other._index
        new_scale = Scale(new_scale)
        return new_scale
    

    def __ge__(self, other):
        if self._index >= other._index:
            return True
        else:
            return False
    
    def __gt__(self, other):
        if self._index > other._index:
            return True
        else:
            return False
    
    def __eq__(self, other):
        if self._index == other._index:
            return True
        else:
            return False
    
    def __mul__(self, other):
        new_scale = self._index + other._index
        new_scale = Scale(new_scale)
        return new_scale
    
    def __truediv__(self, other):
        new_scale = self._index - other._index
        new_scale = Scale(new_scale)
        return new_scale

class PhysVar():
    current_directory = os.path.dirname(os.path.abspath(__file__))
    variable_map_path = os.path.join(current_directory, '..', 'constants', 'variable_map.json')
    _var_map = _build_var_map(variable_map_path)

    def __init__(self, idx) -> None:
        self._index = idx
        self._check()
        self._get_all()
    
    def _check(self):
        if self._index not in PhysVar._var_map.index.values:
            raise ValueError(f"Can't convert {self._index} to PhysVar, only support [{PhysVar._var_map.index.values}]")
    
    @classmethod
    def from_var(cls, var_str):
        if var_str in PhysVar._var_map['variable'].values:
            temp_idx = PhysVar._var_map.loc[PhysVar._var_map['variable']==var_str].index[0]
            return cls(temp_idx)
        else:
            raise ValueError(f"Can't convert {var_str} to PhysVar, only support [{PhysVar._var_map['variable'].values}]")
    
    @classmethod
    def from_abvar(cls, abvar_str):
        if abvar_str in PhysVar._var_map['abbr'].values:
            temp_idx = PhysVar._var_map.loc[PhysVar._var_map['abbr']==abvar_str].index[0]
            return cls(temp_idx)
        else:
            raise ValueError(f"Can't convert {abvar_str} to PhysVar, only support [{PhysVar._var_map['abbr'].values}]")
    
    @classmethod
    def from_unit(cls, unit_str):
        if unit_str in PhysVar._var_map['unit'].values:
            temp_idx = PhysVar._var_map.loc[PhysVar._var_map['unit']==unit_str].index[0]
            #print(temp_idx)
            return cls(temp_idx)
        else:
            raise ValueError(f"Can't convert {unit_str} to PhysVar, only support [{PhysVar._var_map['unit'].values}]")
    
    def _get_all(self):
        self._var = PhysVar._var_map['variable'][self._index]
        self._abvar = PhysVar._var_map['abbr'][self._index]
        self._unit = PhysVar._var_map['unit'][self._index]
        self._latex = PhysVar._var_map['latex'][self._index]
        self._dimension = PhysVar._var_map['dimension'][self._index]
    
    @property
    def var(self):
        return self._var
    
    @property
    def abvar(self):
        return self._abvar
    
    @property
    def unit(self):
        return self._unit
    
    @property
    def latex(self):
        return self._latex

    @property
    def dimension(self):
        return self._dimension
    
    def __eq__(self, other) -> bool:
        if self._var == other._var:
            return True
        else:
            return False
    
    def __truediv__(self, other):
        if not isinstance(other, PhysVar):
            return NotImplemented
        return _dimension_to_physvar(self._dimension / other._dimension)

    def __mul__(self, other):
        if not isinstance(other, PhysVar):
            return NotImplemented
        return _dimension_to_physvar(self._dimension * other._dimension)
    
    def __repr__(self) -> str:
        return self._var

class PhysUnit():
    """
    This is a class intended for physical units, including convertion between scales.
    """
    def __init__(self, scale: Scale, var: PhysVar) -> None:
        self._var = var
        self._scale = scale
    
    @property
    def scale(self):
        return self._scale
    
    @scale.setter
    def scale(self, new_scale):
        self._scale = new_scale
    
    @property
    def var(self):
        return self._var.var
    
    @property
    def abvar(self):
        return self._var.abvar

    @property
    def unit(self):
        return self._scale.scale+self._var.unit
    
    @property
    def latex(self):
        return self._scale.latex+ ' ' +self._var.latex

    @property
    def dimension(self):
        return self._var.dimension

    @classmethod
    def from_str(cls, unit_str: str):
        unit_str = str(unit_str).strip()
        try:
            temp_var = PhysVar.from_unit(unit_str)
            temp_scale = Scale(0)
        except ValueError:
            temp_scale, temp_var = cls._parse_prefixed_unit(unit_str)
        return cls(temp_scale, temp_var)

    @staticmethod
    def _parse_prefixed_unit(unit_str: str):
        prefixes = sorted(
            (prefix for prefix in Scale._scale_map['prefix'].values if prefix),
            key=len,
            reverse=True,
        )
        units = sorted(PhysVar._var_map['unit'].values, key=len, reverse=True)
        pattern = (
            r'^(?P<prefix>' + '|'.join(re.escape(prefix) for prefix in prefixes) + r')'
            r'(?P<unit>' + '|'.join(re.escape(unit) for unit in units) + r')$'
        )
        match = re.fullmatch(pattern, unit_str)
        if match is None:
            raise ValueError(f"Can't convert {unit_str} to PhysUnit.")
        return Scale.from_prefix(match.group('prefix')), PhysVar.from_unit(match.group('unit'))
    
    def __repr__(self) -> str:
        return str(self._scale) + self._var.unit
    
    def __eq__(self, other) -> bool:
        if (self._var == other._var) and (self._scale == other._scale):
            return True
        else:
            return False
    
    def __sub__(self, other):
        if self == other:
            new_scale = self._scale - other._scale
            new_var = self._var
            return PhysUnit(new_scale, new_var)
        else:
            raise ValueError(f"Can't calculate between different variables ({self._var}, {other._var})")
    
    def __truediv__(self, other):
        if not isinstance(other, PhysUnit):
            return NotImplemented
        new_scale = self._scale / other._scale
        new_unit = self._var / other._var
        return PhysUnit(new_scale, new_unit)

    def __mul__(self, other):
        if not isinstance(other, PhysUnit):
            return NotImplemented
        new_scale = self._scale * other._scale
        new_unit = self._var * other._var
        return PhysUnit(new_scale, new_unit)

class PhysNum():
    def __init__(self, value: float, scale: Scale) -> None:
        self._value = value
        self._scale = scale
        self._get_real_value()
    
    @property
    def value(self):
        return self._value
    
    @property
    def scale(self):
        return self._scale
    
    @property
    def rvalue(self):
        """
        return the real value of this instance
        """
        return self._rvalue
    
    @property
    def ratio(self):
        return self._ratio

    @classmethod
    def from_str(cls, value_str: str):
        """
        Create PhysNum instance from a string. e.g. "1k", "1.6M" or '1000'.
        """
        value_str = str(value_str)
        if not len(value_str):
            raise ValueError(f"Can't convert {value_str} to PhysNum.")
        try:
            temp_scale = Scale.from_prefix(value_str[-1])
            temp_value = float(value_str[:-1])
        except ValueError:
            try:
                temp_value = float(value_str)
                temp_scale = Scale.from_prefix('')
            except ValueError:
                raise ValueError(f"Can't convert {value_str} to PhysNum.")
        return cls(temp_value, temp_scale)
    
    def auto_scale(self):
        if self._value == 0:
            self._get_real_value()
            return
        current_index = self._scale.index
        while abs(self._value) >= 100:
            self._value /= 1000
            current_index += 1
        while abs(self._value) < 1:
            self._value *= 1000
            current_index -= 1
        self._scale = Scale(current_index)
        self._get_real_value()

    def rescale(self, new_scale):
        if not isinstance(new_scale, Scale):
            new_scale = Scale.from_prefix(new_scale)
        ratio_diff = new_scale - self._scale
        self._value /= ratio_diff.ratio
        self._scale = new_scale
        self._get_real_value()

    def output(self, new_scale=None, digits=None, prefix=None, suffix=None) -> str:
        output = PhysNum(self._value, self._scale)
        if new_scale is not None:
            output.rescale(new_scale)
        if digits is None:
            new_value = output.value
        else:
            if digits == 0:
                new_value = round(output.value)
            else:
                new_value = round(output.value, digits)
        if prefix is None:
            prefix = ''
        if suffix is None:
            suffix = ''
        return str(prefix)+str(new_value)+str(output.scale)+str(suffix)

    def _get_real_value(self):
        self._ratio = self._scale.ratio
        self._rvalue = self._value*self._ratio

    def __repr__(self) -> str:
        return str(self._value)+str(self._scale)

    def __str__(self) -> str:
        return str(self._value)+str(self._scale)

    def __float__(self) -> float:
        return self._rvalue

    def __gt__(self, other: object) -> bool:
        if isinstance(other, PhysNum):
            if self._rvalue > other._rvalue:
                return True
            else:
                return False
        else:
            if self._rvalue > other:
                return True
            else:
                return False
    
    def __lt__(self, other: object) -> bool:
        if isinstance(other, PhysNum):
            if self._rvalue < other._rvalue:
                return True
            else:
                return False
        else:
            if self._rvalue < other:
                return True
            else:
                return False

    def __ge__(self, other) -> bool:
        if isinstance(other, PhysNum):
            if self._rvalue >= other._rvalue:
                return True
            else:
                return False
        else:
            if self._rvalue >= other:
                return True
            else:
                return False

    def __eq__(self, other) -> bool:
        if isinstance(other, PhysNum):
            if self._rvalue == other._rvalue:
                return True
            else:
                return False
        else:
            if self._rvalue == other:
                return True
            else:
                return False
    
    def __add__(self, other):
        if isinstance(other, PhysNum):
            return PhysNum.from_str(str(self._rvalue + other._rvalue))
        elif isinstance(other, int|float):
            return PhysNum.from_str(str(self._rvalue + other))
    
    def __sub__(self, other):
        if isinstance(other, PhysNum):
            return PhysNum.from_str(str(self._rvalue - other._rvalue))
        elif isinstance(other, int|float):
            return PhysNum.from_str(str(self._rvalue - other))
    
    def __truediv__(self, other):
        if isinstance(other, PhysNum):
            return PhysNum.from_str(str(self._rvalue / other._rvalue))
        elif isinstance(other, int|float):
            return PhysNum.from_str(str(self._rvalue / other))

    def __hash__(self) -> int:
        return hash(self._rvalue)
    
    def __abs__(self): 
        return abs(self._rvalue)

def align_scale(physnum: PhysNum, physunit: PhysUnit, new_scale) -> None:
    if isinstance(new_scale, str):
        new_scale = Scale.from_prefix(new_scale)
