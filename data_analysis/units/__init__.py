"""One physical-unit interface, retaining the established dimensional engine."""

from .physical_number import PhysNum, PhysScalar, PhysUnit, PhysVar, Scale
from .matching import values_match


def convert(values, source: str, target: str):
    left, right = PhysUnit.from_str(source), PhysUnit.from_str(target)
    if left.dimension != right.dimension:
        raise ValueError(f"Incompatible units: {source} and {target}.")
    return values * (left.scale.ratio / right.scale.ratio)


def quantity(unit: str) -> str:
    return PhysUnit.from_str(unit).var


def scaled_unit(unit: str, scale: Scale) -> str:
    target = PhysUnit.from_str(unit)
    return str(PhysUnit(target.scale * scale, PhysVar.from_var(target.var)))


def quotient_label(numerator: str, denominator: str) -> str:
    """Table-only unit label; unsupported dimensions remain explicit ratios."""
    try:
        return str(PhysUnit.from_str(numerator) / PhysUnit.from_str(denominator))
    except TypeError:
        return f"{numerator}/{denominator}"


__all__ = [
    "PhysNum",
    "PhysScalar",
    "PhysUnit",
    "PhysVar",
    "Scale",
    "convert",
    "quantity",
    "scaled_unit",
    "quotient_label",
    "values_match",
]
