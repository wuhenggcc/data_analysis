from numbers import Real

import numpy as np

from .physical_number import PhysNum, PhysScalar, PhysUnit


def _as_physical_value(value, unit=""):
    if isinstance(unit, PhysUnit):
        default_unit = unit
    elif unit:
        default_unit = PhysUnit.from_str(unit)
    else:
        default_unit = None

    if isinstance(value, PhysScalar):
        return value.rvalue, value.unit.dimension
    if isinstance(value, PhysNum):
        scale = default_unit.scale.ratio if default_unit is not None else 1
        dimension = default_unit.dimension if default_unit is not None else None
        return value.rvalue * scale, dimension
    if isinstance(value, Real) and not isinstance(value, bool):
        scale = default_unit.scale.ratio if default_unit is not None else 1
        dimension = default_unit.dimension if default_unit is not None else None
        return float(value) * scale, dimension
    if isinstance(value, str):
        try:
            scalar = PhysScalar.from_str(value)
            return scalar.rvalue, scalar.unit.dimension
        except (TypeError, ValueError):
            try:
                number = PhysNum.from_str(value)
            except (TypeError, ValueError):
                return None
            scale = default_unit.scale.ratio if default_unit is not None else 1
            dimension = default_unit.dimension if default_unit is not None else None
            return number.rvalue * scale, dimension
    return None


def values_match(actual, expected, unit=""):
    """Compare scalar values, respecting SI prefixes and physical units."""
    actual_physical = _as_physical_value(actual, unit)
    expected_physical = _as_physical_value(expected, unit)
    if actual_physical is not None or expected_physical is not None:
        if actual_physical is None or expected_physical is None:
            return False
        actual_value, actual_dimension = actual_physical
        expected_value, expected_dimension = expected_physical
        if (
            actual_dimension is not None
            and expected_dimension is not None
            and actual_dimension != expected_dimension
        ):
            raise TypeError(f"Can't compare values with incompatible units: {unit!s} and {expected!s}.")
        return bool(np.isclose(actual_value, expected_value, rtol=1e-9, atol=0.0))

    if actual is expected:
        return True
    try:
        result = actual == expected
        return bool(result) if isinstance(result, (bool, np.bool_)) else False
    except (TypeError, ValueError):
        return False
