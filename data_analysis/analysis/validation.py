"""Metadata-only inference used by validation and workflow composition."""

from ..model import Column, DomainError, MeasurementRecord, ScalarCondition
from ..units import PhysUnit, convert, quantity
from .specs import (
    ACPolar,
    ACPolarAuto,
    Calculate,
    ColumnOperand,
    ConditionOperand,
    CriticalFields,
    CriticalPair,
    Derivative,
    ExtractSegments,
    ExtractSweep,
    FindPeaks,
    LinearFit,
    Normalize,
    NumberOperand,
    OutwardSweep,
    Resistance,
    ScaleColumn,
    Statistics,
    Snapshot,
    SweepRuns,
    SubtractLinearBackground,
    peak_property_names,
)


def _operand_unit(record, spec):
    if isinstance(spec, ColumnOperand):
        return record.column(spec.alias).unit
    if isinstance(spec, ConditionOperand):
        return record.scalar(spec.key).unit
    if isinstance(spec, ScalarCondition):
        return spec.unit
    return "a.u."


def validate_operation(record, step):
    if isinstance(step, Snapshot):
        return record
    additions = []

    def column(alias):
        return record.column(alias)

    def add(alias, unit):
        if alias in [c.alias for c in record.columns] or alias in [c.alias for c in additions]:
            raise DomainError(
                "duplicate_column", "Choose a new result alias.", measurement=record.id, column=alias
            )
        additions.append(Column(alias=alias, unit=unit, quantity=quantity(unit)))

    if isinstance(step, ACPolarAuto):
        from . import discover_ac_pairs

        updated = record
        for stem, (x, y) in discover_ac_pairs(record).items():
            updated = validate_operation(
                updated, ACPolar(x=x, y=y, magnitude=f"{stem}_R", phase=f"{stem}_phase")
            )
        return updated
    if isinstance(step, Calculate):
        left, right = _operand_unit(record, step.left), _operand_unit(record, step.right)
        if step.operator in {"add", "subtract"}:
            if not isinstance(step.right, NumberOperand):
                convert(1.0, right, left)
            unit = left
        else:
            unit = (
                left
                if isinstance(step.right, NumberOperand)
                else str(
                    PhysUnit.from_str(left) * PhysUnit.from_str(right)
                    if step.operator == "multiply"
                    else PhysUnit.from_str(left) / PhysUnit.from_str(right)
                )
            )
        if step.unit:
            convert(1.0, unit, step.unit)
        add(step.result, step.unit or unit)
    elif isinstance(step, Resistance):
        left, right = column(step.voltage).unit, _operand_unit(record, step.current)
        convert(1.0, left, "V")
        convert(1.0, right, "A")
        unit = str(PhysUnit.from_str(left) / PhysUnit.from_str(right))
        if step.unit:
            convert(1.0, unit, step.unit)
        add(step.result, step.unit or unit)
    elif isinstance(step, ScaleColumn):
        add(step.result, column(step.column).unit)
    elif isinstance(step, Normalize):
        column(step.column)
        if step.at_column:
            column(step.at_column)
        if step.reference_value == 0:
            raise ValueError("Normalization reference cannot be zero.")
        add(step.result, "%" if step.representation == "percent" else "a.u.")
    elif isinstance(step, Derivative):
        add(step.result, str(PhysUnit.from_str(column(step.y).unit) / PhysUnit.from_str(column(step.x).unit)))
    elif isinstance(step, ACPolar):
        if step.x == step.y:
            raise ValueError("AC components must be distinct columns.")
        unit = column(step.x).unit
        convert(1.0, column(step.y).unit, unit)
        add(step.magnitude, unit)
        add(step.phase, "deg")
    elif isinstance(step, (SweepRuns, ExtractSweep, ExtractSegments, OutwardSweep, Statistics, CriticalPair)):
        column(step.column)
        if isinstance(step, CriticalPair) and step.prominence_column:
            column(step.prominence_column)
    elif isinstance(step, SubtractLinearBackground):
        column(step.x)
        add(step.result, column(step.y).unit)
    elif isinstance(step, (FindPeaks, CriticalFields, LinearFit)):
        column(step.x)
        column(step.y)
        if isinstance(step, FindPeaks) and step.select_samples:
            for key in peak_property_names(step):
                add(f"peak_{key}", "a.u.")
    else:
        raise ValueError("Unsupported operation.")
    return MeasurementRecord.model_validate({**record.model_dump(), "columns": (*record.columns, *additions)})
