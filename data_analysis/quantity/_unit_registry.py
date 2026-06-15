import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ScaleDefinition:
    index: int
    prefix: str
    power: int
    ratio: float
    latex: str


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


@dataclass(frozen=True)
class UnitDefinition:
    variable: str
    abbr: str
    unit: str
    latex: str
    dimension: UnitDimension
    canonical: bool = False


DIMENSIONLESS = UnitDimension((0, 0, 0, 0, 0, 0, 0))
LENGTH = UnitDimension((1, 0, 0, 0, 0, 0, 0))
MASS = UnitDimension((0, 1, 0, 0, 0, 0, 0))
TIME = UnitDimension((0, 0, 1, 0, 0, 0, 0))
CURRENT = UnitDimension((0, 0, 0, 1, 0, 0, 0))
TEMPERATURE = UnitDimension((0, 0, 0, 0, 1, 0, 0))
AMOUNT = UnitDimension((0, 0, 0, 0, 0, 1, 0))
LUMINOUS_INTENSITY = UnitDimension((0, 0, 0, 0, 0, 0, 1))


SCALE_DEFINITIONS = (
    ScaleDefinition(4, "T", 12, 1e12, "T"),
    ScaleDefinition(3, "G", 9, 1e9, "G"),
    ScaleDefinition(2, "M", 6, 1e6, "M"),
    ScaleDefinition(1, "k", 3, 1e3, "k"),
    ScaleDefinition(0, "", 0, 1.0, ""),
    ScaleDefinition(-1, "m", -3, 1e-3, "m"),
    ScaleDefinition(-2, "u", -6, 1e-6, "\\mu"),
    ScaleDefinition(-3, "n", -9, 1e-9, "n"),
    ScaleDefinition(-4, "p", -12, 1e-12, "p"),
    ScaleDefinition(-5, "f", -15, 1e-15, "f"),
    ScaleDefinition(-6, "a", -18, 1e-18, "a"),
)

SCALES_BY_INDEX = {scale.index: scale for scale in SCALE_DEFINITIONS}
SCALES_BY_PREFIX = {scale.prefix: scale for scale in SCALE_DEFINITIONS}
SCALES_BY_POWER = {scale.power: scale for scale in SCALE_DEFINITIONS}
PREFIXES_BY_LENGTH = sorted(
    (scale.prefix for scale in SCALE_DEFINITIONS if scale.prefix),
    key=len,
    reverse=True,
)


UNIT_DEFINITIONS = (
    UnitDefinition("resistance", "R", "Ohm", "\\Omega", UnitDimension((2, 1, -3, -2, 0, 0, 0)), True),
    UnitDefinition("field", "B", "T", "T", UnitDimension((0, 1, -2, -1, 0, 0, 0)), True),
    UnitDefinition("field", "B", "Oe", "Oe", UnitDimension((-1, 0, 0, 1, 0, 0, 0))),
    UnitDefinition("Magnetoresistance", "MR", "%", "\\%", DIMENSIONLESS),
    UnitDefinition("Norm", "Norm", "%", "\\%", DIMENSIONLESS),
    UnitDefinition("time", "t", "s", "s", TIME, True),
    UnitDefinition("time", "t", "sec", "s", TIME),
    UnitDefinition("current", "I", "A", "A", CURRENT, True),
    UnitDefinition("voltage", "V", "V", "V", UnitDimension((2, 1, -3, -1, 0, 0, 0)), True),
    UnitDefinition("frequency", "f", "Hz", "Hz", UnitDimension((0, 0, -1, 0, 0, 0, 0)), True),
    UnitDefinition("phase", "phase", "deg", "\\deg", DIMENSIONLESS),
    UnitDefinition("phase", "phase", "deg.", "\\deg", DIMENSIONLESS),
    UnitDefinition("temperature", "T", "K", "K", TEMPERATURE, True),
    UnitDefinition("a.u.", "au", "a.u.", "", DIMENSIONLESS, True),
    UnitDefinition("length", "l", "m", "m", LENGTH, True),
    UnitDefinition("mass", "m", "kg", "kg", MASS, True),
    UnitDefinition("mass", "m", "g", "g", MASS),
    UnitDefinition("amount", "n", "mol", "mol", AMOUNT, True),
    UnitDefinition("luminous_intensity", "Iv", "cd", "cd", LUMINOUS_INTENSITY, True),
    UnitDefinition("force", "F", "N", "N", UnitDimension((1, 1, -2, 0, 0, 0, 0)), True),
    UnitDefinition("pressure", "P", "Pa", "Pa", UnitDimension((-1, 1, -2, 0, 0, 0, 0)), True),
    UnitDefinition("energy", "E", "J", "J", UnitDimension((2, 1, -2, 0, 0, 0, 0)), True),
    UnitDefinition("power", "P", "W", "W", UnitDimension((2, 1, -3, 0, 0, 0, 0)), True),
    UnitDefinition("charge", "Q", "C", "C", UnitDimension((0, 0, 1, 1, 0, 0, 0)), True),
    UnitDefinition("capacitance", "C", "F", "F", UnitDimension((-2, -1, 4, 2, 0, 0, 0)), True),
    UnitDefinition("inductance", "L", "H", "H", UnitDimension((2, 1, -2, -2, 0, 0, 0)), True),
    UnitDefinition("conductance", "G", "S", "S", UnitDimension((-2, -1, 3, 2, 0, 0, 0)), True),
    UnitDefinition("magnetic_flux", "Phi", "Wb", "Wb", UnitDimension((2, 1, -2, -1, 0, 0, 0)), True),
)

UNITS_BY_INDEX = {index: unit for index, unit in enumerate(UNIT_DEFINITIONS)}

UNITS_BY_SYMBOL = {}
for index, unit in UNITS_BY_INDEX.items():
    UNITS_BY_SYMBOL.setdefault(unit.unit, index)

UNITS_BY_VARIABLE = {}
for index, unit in UNITS_BY_INDEX.items():
    UNITS_BY_VARIABLE.setdefault(unit.variable, index)

UNITS_BY_ABBR = {}
for index, unit in UNITS_BY_INDEX.items():
    UNITS_BY_ABBR.setdefault(unit.abbr, index)

CANONICAL_UNITS_BY_DIMENSION = {
    unit.dimension: index
    for index, unit in UNITS_BY_INDEX.items()
    if unit.canonical
}

UNIT_SYMBOLS_BY_LENGTH = sorted(UNITS_BY_SYMBOL, key=len, reverse=True)


def scale_from_index(index):
    try:
        return SCALES_BY_INDEX[index]
    except KeyError:
        raise ValueError(f"Can't convert {index} to Scale instance, only support {list(SCALES_BY_INDEX)}.")


def scale_from_prefix(prefix):
    try:
        return SCALES_BY_PREFIX[prefix]
    except KeyError:
        raise ValueError(f"Can't convert {prefix} to Scale instance, only support {list(SCALES_BY_PREFIX)}.")


def scale_from_power(power):
    try:
        return SCALES_BY_POWER[power]
    except KeyError:
        raise ValueError(f"Can't convert {power} to Scale instance, only support {list(SCALES_BY_POWER)}.")


def unit_from_index(index):
    try:
        return UNITS_BY_INDEX[index]
    except KeyError:
        raise ValueError(f"Can't convert {index} to PhysVar, only support {list(UNITS_BY_INDEX)}.")


def unit_index_from_variable(variable):
    try:
        return UNITS_BY_VARIABLE[variable]
    except KeyError:
        raise ValueError(f"Can't convert {variable} to PhysVar, only support {list(UNITS_BY_VARIABLE)}.")


def unit_index_from_abbr(abbr):
    try:
        return UNITS_BY_ABBR[abbr]
    except KeyError:
        raise ValueError(f"Can't convert {abbr} to PhysVar, only support {list(UNITS_BY_ABBR)}.")


def unit_index_from_symbol(symbol):
    try:
        return UNITS_BY_SYMBOL[symbol]
    except KeyError:
        raise ValueError(f"Can't convert {symbol} to PhysVar, only support {list(UNITS_BY_SYMBOL)}.")


def unit_index_from_dimension(dimension):
    try:
        return CANONICAL_UNITS_BY_DIMENSION[dimension]
    except KeyError:
        raise TypeError("Unsupported physical unit calculation!")


def parse_prefixed_unit(unit_text):
    unit_text = str(unit_text).strip()
    if unit_text in UNITS_BY_SYMBOL:
        return SCALES_BY_PREFIX[""], UNITS_BY_SYMBOL[unit_text]

    pattern = (
        r"^(?P<prefix>" + "|".join(re.escape(prefix) for prefix in PREFIXES_BY_LENGTH) + r")"
        r"(?P<unit>" + "|".join(re.escape(unit) for unit in UNIT_SYMBOLS_BY_LENGTH) + r")$"
    )
    match = re.fullmatch(pattern, unit_text)
    if match is None:
        raise ValueError(f"Can't convert {unit_text} to PhysUnit.")
    return scale_from_prefix(match.group("prefix")), unit_index_from_symbol(match.group("unit"))


def parse_physnum(value_text):
    value_text = str(value_text).strip()
    if not value_text:
        raise ValueError(f"Can't convert {value_text} to PhysNum.")
    pattern = (
        r"^(?P<value>[+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][+-]?\d+)?)"
        r"(?P<prefix>" + "|".join(re.escape(prefix) for prefix in PREFIXES_BY_LENGTH) + r")?$"
    )
    match = re.fullmatch(pattern, value_text)
    if match is None:
        raise ValueError(f"Can't convert {value_text} to PhysNum.")
    prefix = match.group("prefix") or ""
    return float(match.group("value")), scale_from_prefix(prefix)
