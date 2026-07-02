import re
from functools import total_ordering

from ._unit_registry import (
    parse_physnum,
    parse_prefixed_unit,
    scale_from_index,
    scale_from_power,
    scale_from_prefix,
    unit_from_index,
    unit_index_from_abbr,
    unit_index_from_dimension,
    unit_index_from_symbol,
    unit_index_from_variable,
)


@total_ordering
class Scale():
    def __init__(self, idx: int) -> None:
        self._definition = scale_from_index(idx)

    @classmethod
    def from_prefix(cls, prefix):
        definition = scale_from_prefix(prefix)
        return cls(definition.index)

    @classmethod
    def from_power(cls, power):
        definition = scale_from_power(power)
        return cls(definition.index)

    @property
    def scale(self):
        return self._definition.prefix

    @property
    def ratio(self):
        return self._definition.ratio

    @property
    def index(self):
        return self._definition.index

    @property
    def power(self):
        return self._definition.power

    @property
    def latex(self):
        return self._definition.latex

    def _combine(self, other, operator):
        if not isinstance(other, Scale):
            return NotImplemented
        if operator == "add":
            return Scale(self.index + other.index)
        if operator == "sub":
            return Scale(self.index - other.index)
        return NotImplemented

    def __repr__(self) -> str:
        return self.scale

    def __str__(self) -> str:
        return self.scale

    def __add__(self, other):
        return self._combine(other, "add")

    def __sub__(self, other):
        return self._combine(other, "sub")

    def __mul__(self, other):
        return self._combine(other, "add")

    def __truediv__(self, other):
        return self._combine(other, "sub")

    def __eq__(self, other):
        if not isinstance(other, Scale):
            return NotImplemented
        return self.index == other.index

    def __lt__(self, other):
        if not isinstance(other, Scale):
            return NotImplemented
        return self.index < other.index

    def __hash__(self):
        return hash(self.index)


class PhysVar():
    def __init__(self, idx) -> None:
        self._index = idx
        self._definition = unit_from_index(idx)

    @classmethod
    def from_var(cls, var_str):
        return cls(unit_index_from_variable(var_str))

    @classmethod
    def from_abvar(cls, abvar_str):
        return cls(unit_index_from_abbr(abvar_str))

    @classmethod
    def from_unit(cls, unit_str):
        return cls(unit_index_from_symbol(unit_str))

    @property
    def index(self):
        return self._index

    @property
    def var(self):
        return self._definition.variable

    @property
    def abvar(self):
        return self._definition.abbr

    @property
    def unit(self):
        return self._definition.unit

    @property
    def latex(self):
        return self._definition.latex

    @property
    def dimension(self):
        return self._definition.dimension

    def _combine(self, other, operator):
        if not isinstance(other, PhysVar):
            return NotImplemented
        if operator == "mul":
            return PhysVar(unit_index_from_dimension(self.dimension * other.dimension))
        if operator == "truediv":
            return PhysVar(unit_index_from_dimension(self.dimension / other.dimension))
        return NotImplemented

    def __eq__(self, other) -> bool:
        if not isinstance(other, PhysVar):
            return NotImplemented
        return self.var == other.var

    def __mul__(self, other):
        return self._combine(other, "mul")

    def __truediv__(self, other):
        return self._combine(other, "truediv")

    def __repr__(self) -> str:
        return self.var


class PhysUnit():
    """
    Physical unit with an SI prefix and a dimensional unit definition.
    """
    def __init__(self, scale: Scale, var: PhysVar) -> None:
        self._var = var
        self._scale = scale

    @property
    def scale(self):
        return self._scale

    @scale.setter
    def scale(self, new_scale):
        if not isinstance(new_scale, Scale):
            new_scale = Scale.from_prefix(new_scale)
        self._scale = new_scale

    @property
    def var(self):
        return self._var.var

    @property
    def abvar(self):
        return self._var.abvar

    @property
    def unit(self):
        return self._scale.scale + self._var.unit

    @property
    def latex(self):
        return self._scale.latex + ' ' + self._var.latex

    @property
    def dimension(self):
        return self._var.dimension

    @classmethod
    def from_str(cls, unit_str: str):
        scale_definition, unit_index = parse_prefixed_unit(unit_str)
        return cls(Scale(scale_definition.index), PhysVar(unit_index))

    def __repr__(self) -> str:
        return self.unit

    def __str__(self) -> str:
        return self.unit

    def __eq__(self, other) -> bool:
        if not isinstance(other, PhysUnit):
            return NotImplemented
        return self._var == other._var and self._scale == other._scale

    def __sub__(self, other):
        if not isinstance(other, PhysUnit):
            return NotImplemented
        if self == other:
            return PhysUnit(self._scale - other._scale, self._var)
        raise ValueError(f"Can't calculate between different variables ({self._var}, {other._var})")

    def __mul__(self, other):
        if not isinstance(other, PhysUnit):
            return NotImplemented
        return PhysUnit(self._scale * other._scale, self._var * other._var)

    def __truediv__(self, other):
        if not isinstance(other, PhysUnit):
            return NotImplemented
        return PhysUnit(self._scale / other._scale, self._var / other._var)


class PhysScalar():
    """
    Scalar numeric value with a physical unit.

    The stored value is expressed in the display scale of ``unit``. For
    example, ``PhysScalar(1, "uA")`` means 1 microampere.
    """
    def __init__(self, value: float, unit: str | PhysUnit) -> None:
        self._value = value
        if isinstance(unit, PhysUnit):
            self._unit = unit
        else:
            self._unit = PhysUnit.from_str(unit)

    @property
    def value(self):
        return self._value

    @property
    def unit(self):
        return self._unit

    @property
    def rvalue(self):
        return self._value * self._unit.scale.ratio

    @classmethod
    def from_str(cls, value_str: str):
        value_text = str(value_str).strip()
        pattern = r"^(?P<value>[+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][+-]?\d+)?)(?P<unit>.+)$"
        match = re.fullmatch(pattern, value_text)
        if match is None:
            raise ValueError(f"Can't convert {value_str} to PhysScalar.")
        return cls(float(match.group("value")), match.group("unit").strip())

    def __repr__(self) -> str:
        return f"{self._value}{self._unit}"

    def __str__(self) -> str:
        return f"{self._value}{self._unit}"


class PhysNum():
    def __init__(self, value: float, scale: Scale) -> None:
        self._value = value
        self._scale = scale

    @property
    def value(self):
        return self._value

    @property
    def scale(self):
        return self._scale

    @property
    def rvalue(self):
        """
        Return the real value represented by value * scale ratio.
        """
        return self._value * self._scale.ratio

    @property
    def ratio(self):
        return self._scale.ratio

    @classmethod
    def from_str(cls, value_str: str):
        """
        Create PhysNum instance from a string. e.g. "1k", "1.6M" or "1000".
        """
        value, scale_definition = parse_physnum(value_str)
        return cls(value, Scale(scale_definition.index))

    def auto_scale(self):
        if self._value == 0:
            return
        current_index = self._scale.index
        while abs(self._value) >= 100:
            self._value /= 1000
            current_index += 1
        while abs(self._value) < 1:
            self._value *= 1000
            current_index -= 1
        self._scale = Scale(current_index)

    def rescale(self, new_scale):
        if not isinstance(new_scale, Scale):
            new_scale = Scale.from_prefix(new_scale)
        real_value = self.rvalue
        self._scale = new_scale
        self._value = real_value / self._scale.ratio

    def output(self, new_scale=None, digits=None, prefix=None, suffix=None) -> str:
        output = PhysNum(self._value, self._scale)
        if new_scale is not None:
            output.rescale(new_scale)
        if digits is None:
            new_value = output.value
        elif digits == 0:
            new_value = round(output.value)
        else:
            new_value = round(output.value, digits)
        return str(prefix or '') + str(new_value) + str(output.scale) + str(suffix or '')

    def _coerce_numeric(self, other):
        if isinstance(other, PhysNum):
            return other.rvalue
        if isinstance(other, int|float):
            return other
        return NotImplemented

    def _new_from_real_value(self, real_value):
        return PhysNum.from_str(str(real_value))

    def __repr__(self) -> str:
        return str(self._value) + str(self._scale)

    def __str__(self) -> str:
        return str(self._value) + str(self._scale)

    def __float__(self) -> float:
        return self.rvalue

    def __gt__(self, other: object) -> bool:
        other_value = self._coerce_numeric(other)
        if other_value is NotImplemented:
            return NotImplemented
        return self.rvalue > other_value

    def __lt__(self, other: object) -> bool:
        other_value = self._coerce_numeric(other)
        if other_value is NotImplemented:
            return NotImplemented
        return self.rvalue < other_value

    def __ge__(self, other) -> bool:
        other_value = self._coerce_numeric(other)
        if other_value is NotImplemented:
            return NotImplemented
        return self.rvalue >= other_value

    def __eq__(self, other) -> bool:
        other_value = self._coerce_numeric(other)
        if other_value is NotImplemented:
            return NotImplemented
        return self.rvalue == other_value

    def __add__(self, other):
        other_value = self._coerce_numeric(other)
        if other_value is NotImplemented:
            return NotImplemented
        return self._new_from_real_value(self.rvalue + other_value)

    def __sub__(self, other):
        other_value = self._coerce_numeric(other)
        if other_value is NotImplemented:
            return NotImplemented
        return self._new_from_real_value(self.rvalue - other_value)

    def __mul__(self, other):
        other_value = self._coerce_numeric(other)
        if other_value is NotImplemented:
            return NotImplemented
        return self._new_from_real_value(self.rvalue * other_value)

    def __truediv__(self, other):
        other_value = self._coerce_numeric(other)
        if other_value is NotImplemented:
            return NotImplemented
        return self._new_from_real_value(self.rvalue / other_value)

    def __radd__(self, other):
        return self.__add__(other)

    def __rsub__(self, other):
        if not isinstance(other, int|float):
            return NotImplemented
        return self._new_from_real_value(other - self.rvalue)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __hash__(self) -> int:
        return hash(self.rvalue)

    def __abs__(self):
        return abs(self.rvalue)


def align_scale(physnum: PhysNum, physunit: PhysUnit, new_scale) -> None:
    if isinstance(new_scale, str):
        new_scale = Scale.from_prefix(new_scale)
