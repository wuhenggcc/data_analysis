"""Pure numerical operations. No rendering, storage, or implicit metadata edits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import optimize, signal

from ..model import Column, DomainError, Measurement, Provenance, ScalarCondition, TableResult
from ..units import PhysScalar, PhysUnit, convert, quantity, quotient_label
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
    OutwardSweep,
    Resistance,
    ScaleColumn,
    Statistics,
    Snapshot,
    SweepRuns,
    SubtractLinearBackground,
)


@dataclass(frozen=True)
class QuantityArray:
    values: object
    unit: str

    def _binary(self, other, operator):
        if isinstance(other, PhysScalar):
            other = QuantityArray(other.value, str(other.unit))
        elif isinstance(other, ScalarCondition):
            other = QuantityArray(other.value, other.unit)
        if isinstance(other, QuantityArray):
            if operator in ("add", "subtract"):
                value = convert(other.values, other.unit, self.unit)
                unit = self.unit
            else:
                value = other.values
                left, right = PhysUnit.from_str(self.unit), PhysUnit.from_str(other.unit)
                unit = str(left * right if operator == "multiply" else left / right)
        else:
            value, unit = other, self.unit
        function = {"add": np.add, "subtract": np.subtract, "multiply": np.multiply, "divide": np.divide}[
            operator
        ]
        with np.errstate(divide="ignore", invalid="ignore"):
            result = function(self.values, value)
        return QuantityArray(result, unit)

    def __add__(self, other):
        return self._binary(other, "add")

    def __sub__(self, other):
        return self._binary(other, "subtract")

    def __mul__(self, other):
        return self._binary(other, "multiply")

    def __truediv__(self, other):
        return self._binary(other, "divide")

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return QuantityArray(other - self.values, self.unit)


def _provenance(measurement, step):
    return Provenance(
        operation=step.operation,
        measurement_ids=(measurement.record.id,),
        parameters=step.model_dump(mode="json", exclude={"file_ids"}),
    )


def operand(measurement, spec):
    if isinstance(spec, ColumnOperand):
        column = measurement.record.column(spec.alias)
        return QuantityArray(measurement[spec.alias], column.unit)
    if isinstance(spec, ConditionOperand):
        return measurement.record.scalar(spec.key)
    if isinstance(spec, ScalarCondition):
        return spec
    return spec.value


def _array_operand(measurement, spec):
    value = operand(measurement, spec)
    if isinstance(value, ScalarCondition):
        return QuantityArray(value.value, value.unit)
    if isinstance(value, (int, float)):
        return QuantityArray(value, "a.u.")
    return value


def discover_ac_pairs(record):
    grouped = {}
    used = set()
    for column in record.columns:
        if column.component in {"x", "y"} and column.channel:
            stem = f"v{column.channel}{column.harmonic}"
            grouped.setdefault(stem, {}).setdefault(column.component, []).append(column.alias)
            used.add(column.alias)
    import re

    for alias in record.roles.get("measures", ()):
        if alias in used:
            continue
        match = re.fullmatch(r"(.*?)([xy])(foh|fh|sh|th)?", alias, re.IGNORECASE)
        if match:
            stem = match[1].rstrip("_") + (match[3] or "")
            grouped.setdefault(stem, {}).setdefault(match[2].lower(), []).append(alias)
    pairs = {}
    for stem, components in grouped.items():
        if len(components.get("x", [])) != 1 or len(components.get("y", [])) != 1:
            raise DomainError(
                "ambiguous_ac_pair",
                "Incomplete or ambiguous X/Y components.",
                measurement=record.id,
                pair=stem,
            )
        pairs[stem] = (components["x"][0], components["y"][0])
    return pairs


def apply_expression(measurement: Measurement, result: str, expression: Callable, *, unit=None):
    """Advanced Python API. Callable receives an alias -> QuantityArray mapping."""
    from types import MappingProxyType

    columns = MappingProxyType(
        {c.alias: QuantityArray(measurement[c.alias], c.unit) for c in measurement.record.columns}
    )
    value = expression(columns)
    if not isinstance(value, QuantityArray):
        value = QuantityArray(value, unit or "a.u.")
    target = unit or value.unit
    values = convert(value.values, value.unit, target)
    if np.ndim(values) == 0:
        values = np.full(len(next(iter(measurement.values.values()))), values)
    return measurement.with_column(
        Column(alias=result, unit=target, quantity=quantity(target)),
        values,
        Provenance(
            operation="python_expression",
            measurement_ids=(measurement.record.id,),
            parameters={"result": result, "unit": target},
        ),
    )


def sweep_runs(values, *, direction="both", tolerance=0, min_points=2):
    if direction not in {"both", "up", "down"} or tolerance < 0 or min_points < 2:
        raise ValueError("Invalid sweep detection parameters.")
    values = np.asarray(values)
    runs, current, start = [], None, 0

    def append(end):
        if end - start + 1 >= min_points:
            runs.append(
                dict(
                    start=start,
                    end=end,
                    direction="up" if current > 0 else "down",
                    n_points=end - start + 1,
                    x_start=float(values[start]),
                    x_end=float(values[end]),
                )
            )

    for position, difference in enumerate(np.diff(values), 1):
        sign = 1 if difference > tolerance else -1 if difference < -tolerance else 0
        if not sign:
            continue
        if current is None:
            current, start = sign, position - 1
        elif sign != current:
            append(position - 1)
            current, start = sign, position - 1
    if current is not None:
        append(len(values) - 1)
    return [r for r in runs if direction == "both" or r["direction"] == direction]


def _select_runs(runs, run):
    if run == "all":
        return runs
    try:
        return [runs[0 if run == "first" else -1 if run == "last" else run]]
    except IndexError as exc:
        raise ValueError(f"Cannot select run {run!r}; {len(runs)} available.") from exc


def _bound(value, values):
    if not isinstance(value, str):
        return value
    candidates = values[np.isfinite(values) & (values > 0 if value in {"max", "min"} else values < 0)]
    if not len(candidates):
        raise ValueError(f"No nonzero values for symbolic bound {value!r}.")
    return (np.max if value in {"max", "-min"} else np.min)(candidates)


def _outward_positions(values, spec):
    runs = sweep_runs(values, tolerance=spec.tolerance, min_points=spec.min_points)
    selected = []
    for sign in (-1, 1):
        candidates = []
        for run in runs:
            if run["direction"] != ("up" if sign > 0 else "down"):
                continue
            segment = values[run["start"] : run["end"] + 1]
            zero_position = run["start"] + int(np.argmin(np.abs(segment)))
            positions = np.arange(zero_position, run["end"] + 1)
            if (
                len(positions) >= spec.min_points
                and sign * values[positions[-1]] > spec.tolerance
                and abs(values[positions[-1]]) > abs(values[positions[0]]) + spec.tolerance
            ):
                candidates.append(positions)
        if not candidates:
            if not spec.allow_partial:
                raise ValueError("Outward mapping requires positive and negative source branches.")
            continue
        positions = max(candidates, key=lambda p: (abs(values[p[-1]]) - abs(values[p[0]]), len(p)))
        if sign < 0:
            positions = positions[::-1]
        if (
            selected
            and len(positions)
            and np.isclose(values[selected[-1]], values[positions[0]], atol=spec.tolerance, rtol=0)
        ):
            positions = positions[1:]
        selected.extend(positions.tolist())
    if len(selected) < spec.min_points:
        raise ValueError("Prepared mapping has too few points.")
    return selected


def apply_operation(measurement: Measurement, step) -> tuple[Measurement, TableResult | None]:
    """Execute one operation; never change the supplied measurement."""
    provenance = _provenance(measurement, step)

    def add(alias, values, unit):
        return measurement.with_column(
            Column(alias=alias, unit=unit, quantity=quantity(unit)), values, provenance
        )

    def table(columns, rows):
        return measurement, TableResult(
            name=step.result, measurement_id=measurement.record.id, columns=columns, rows=tuple(rows)
        )

    try:
        if isinstance(step, Snapshot):
            return measurement, None
        if isinstance(step, ACPolarAuto):
            result = measurement
            for stem, (x, y) in discover_ac_pairs(measurement.record).items():
                result, _ = apply_operation(
                    result, ACPolar(x=x, y=y, magnitude=f"{stem}_R", phase=f"{stem}_phase")
                )
            return result, None
        if isinstance(step, Calculate):
            left = _array_operand(measurement, step.left)
            right = operand(measurement, step.right)
            result = left._binary(right, step.operator)
            target = step.unit or result.unit
            values = convert(result.values, result.unit, target)
            if np.ndim(values) == 0:
                values = np.full(len(next(iter(measurement.values.values()))), values)
            return add(step.result, values, target), None
        if isinstance(step, Resistance):
            from ..units._unit_registry import CURRENT

            voltage = measurement.record.column(step.voltage)
            if PhysUnit.from_str(voltage.unit).dimension != PhysUnit.from_str("V").dimension:
                raise ValueError("Resistance requires a voltage column.")
            current = _array_operand(measurement, step.current)
            if PhysUnit.from_str(current.unit).dimension != CURRENT:
                raise ValueError("Resistance requires a current with physical units.")
            result = QuantityArray(measurement[step.voltage], voltage.unit) / current
            target = step.unit or result.unit
            return add(step.result, convert(result.values, result.unit, target), target), None
        if isinstance(step, ScaleColumn):
            column = measurement.record.column(step.column)
            return add(step.result, measurement[step.column] * step.factor, column.unit), None
        if isinstance(step, Normalize):
            values = measurement[step.column]
            reference = step.reference_value
            if step.at_column is not None:
                reference = values[np.nanargmin(np.abs(measurement[step.at_column] - step.at_value))]
            if step.reference_index is not None:
                reference = values[step.reference_index]
            if not np.isfinite(reference) or reference == 0:
                raise ValueError("Normalization reference must be finite and nonzero.")
            factor = 100 if step.representation == "percent" else 1
            return add(step.result, values / reference * factor, "%" if factor == 100 else "a.u."), None
        if isinstance(step, Derivative):
            x, y = measurement[step.x], measurement[step.y]
            if len(x) < 2:
                raise ValueError("A derivative requires at least two samples.")
            unit = str(
                PhysUnit.from_str(measurement.record.column(step.y).unit)
                / PhysUnit.from_str(measurement.record.column(step.x).unit)
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                values = np.gradient(y) / np.gradient(x)
            return add(step.result, values, unit), None
        if isinstance(step, ACPolar):
            if step.x == step.y:
                raise ValueError("AC components must be distinct columns.")
            col = measurement.record.column(step.x)
            x, y = measurement[step.x], measurement.column_values(step.y, col.unit)
            magnitude = np.hypot(x, y)
            phase = np.degrees(np.arctan2(y, x))
            phase[~np.isfinite(x) | ~np.isfinite(y) | ((x == 0) & (y == 0))] = np.nan
            result = add(step.magnitude, magnitude, col.unit)
            return result.with_column(
                Column(alias=step.phase, unit="deg", quantity="angle"), phase, provenance
            ), None
        if isinstance(step, (SweepRuns, ExtractSweep, ExtractSegments, OutwardSweep)):
            values = measurement[step.column]
            direction = getattr(step, "direction", "both")
            runs = sweep_runs(
                values, direction=direction, tolerance=step.tolerance, min_points=step.min_points
            )
            if isinstance(step, SweepRuns):
                return table(
                    {
                        "start": "a.u.",
                        "end": "a.u.",
                        "direction": "text",
                        "n_points": "a.u.",
                        "x_start": measurement.record.column(step.column).unit,
                        "x_end": measurement.record.column(step.column).unit,
                    },
                    runs,
                )
            if isinstance(step, OutwardSweep):
                positions = _outward_positions(values, step)
                if step.deduplicate != "none":
                    selected = values[positions]
                    if step.deduplicate == "last":
                        _, indices = np.unique(selected[::-1], return_index=True)
                        indices = len(selected) - 1 - indices
                    else:
                        _, indices = np.unique(selected, return_index=True)
                    positions = [positions[index] for index in sorted(indices)]
            elif isinstance(step, ExtractSweep):
                positions = list(
                    dict.fromkeys(
                        p for run in _select_runs(runs, step.run) for p in range(run["start"], run["end"] + 1)
                    )
                )
            else:
                positions = []
                for segment in step.segments:
                    candidates = [r for r in runs if r["direction"] == segment.direction]
                    run = _select_runs(candidates, segment.run)[0]
                    segment_values = values[run["start"] : run["end"] + 1]
                    start = run["x_start"] if segment.start is None else _bound(segment.start, segment_values)
                    end = run["x_end"] if segment.end is None else _bound(segment.end, segment_values)
                    if (
                        segment.direction == "up"
                        and start > end
                        or segment.direction == "down"
                        and start < end
                    ):
                        raise ValueError("Segment bounds disagree with sweep direction.")
                    mask = (segment_values >= min(start, end) - step.tolerance) & (
                        segment_values <= max(start, end) + step.tolerance
                    )
                    clipped = np.arange(run["start"], run["end"] + 1)[mask]
                    if len(clipped) < step.min_points:
                        raise ValueError("Segment contains too few samples after clipping.")
                    positions.extend(clipped.tolist())
                positions = list(dict.fromkeys(positions))
            return measurement.take(positions, provenance), None
        if isinstance(step, FindPeaks):
            parameters = step.model_dump(
                exclude={"operation", "file_ids", "x", "y", "result", "select_samples"}
            )
            indices, properties = signal.find_peaks(measurement[step.y], **parameters)
            rows = [
                {
                    "index": int(index),
                    "x": float(measurement[step.x][index]),
                    "y": float(measurement[step.y][index]),
                    **{key: _finite(value[i]) for key, value in properties.items()},
                }
                for i, index in enumerate(indices)
            ]
            _, result_table = table(
                {
                    "index": "a.u.",
                    "x": measurement.record.column(step.x).unit,
                    "y": measurement.record.column(step.y).unit,
                    **{k: "a.u." for k in properties},
                },
                rows,
            )
            selected = measurement.take(indices, provenance) if step.select_samples else measurement
            if step.select_samples:
                for key, values in properties.items():
                    selected = selected.with_column(
                        Column(alias=f"peak_{key}", unit="a.u."), values, provenance
                    )
            return selected, result_table
        if isinstance(step, CriticalPair):
            values = measurement[step.column]
            if step.prominence_column is not None:
                scores = measurement[step.prominence_column]
                positive = negative = None
                candidates = np.flatnonzero((values > 0) & np.isfinite(values) & np.isfinite(scores))
                if len(candidates):
                    positive = float(values[candidates[np.argmax(np.abs(scores[candidates]))]])
                candidates = np.flatnonzero((values < 0) & np.isfinite(values) & np.isfinite(scores))
                if len(candidates):
                    negative = float(values[candidates[np.argmax(np.abs(scores[candidates]))]])
                if positive is None or negative is None:
                    positive = negative = None
            elif len(values) not in {0, 2}:
                raise ValueError("A critical pair requires exactly two samples (or an empty trace).")
            else:
                positive, negative = (
                    (float(np.max(values)), float(np.min(values))) if len(values) else (0.0, 0.0)
                )
            absolute = -negative if negative is not None else None
            efficiency = (
                (positive - absolute) / (positive + absolute) * 100
                if positive is not None and absolute is not None and positive + absolute
                else None
            )
            unit = measurement.record.column(step.column).unit
            return table(
                {"positive": unit, "negative": unit, "abs_negative": unit, "efficiency": "%", "delta": unit},
                [
                    dict(
                        positive=positive,
                        negative=negative,
                        abs_negative=absolute,
                        efficiency=efficiency,
                        delta=abs(positive - absolute)
                        if positive is not None and absolute is not None
                        else None,
                    )
                ],
            )
        if isinstance(step, CriticalFields):
            x, y = measurement[step.x], measurement[step.y]
            normal = step.normal_value if step.normal_value is not None else np.mean(y[x > step.normal_above])
            if not np.isfinite(normal):
                raise ValueError("Normal-state reference has no finite samples.")
            zero = int(np.nanargmin(np.abs(x)))
            if zero == 0:
                raise ValueError("Critical-field extraction requires samples on both sides of zero.")
            target = normal * step.ratio
            indices = [
                int(np.nanargmin(np.abs(y[:zero] - target))),
                zero + int(np.nanargmin(np.abs(y[zero:] - target))),
            ]
            return table(
                {
                    "index": "a.u.",
                    "field": measurement.record.column(step.x).unit,
                    "value": measurement.record.column(step.y).unit,
                },
                [{"index": index, "field": float(x[index]), "value": float(y[index])} for index in indices],
            )
        if isinstance(step, Statistics):
            column = measurement.record.column(step.column)
            values = measurement[step.column]
            if step.overload_threshold is not None:
                # Legacy threshold is expressed in unprefixed physical units.
                values = values[
                    values * PhysUnit.from_str(column.unit).scale.ratio <= step.overload_threshold
                ]
            finite = values[np.isfinite(values)]
            mean = float(np.mean(finite)) if len(finite) else None
            row = dict(
                mean=mean,
                error_plus=float(np.max(finite)) - mean if len(finite) else None,
                error_minus=mean - float(np.min(finite)) if len(finite) else None,
                count=len(finite),
            )
            return table(
                {"mean": column.unit, "error_plus": column.unit, "error_minus": column.unit, "count": "a.u."},
                [row],
            )
        if isinstance(step, (LinearFit, SubtractLinearBackground)):
            x, y = measurement[step.x], measurement[step.y]
            fitx, fity = x, y
            if isinstance(step, SubtractLinearBackground):
                if step.fit_indices is not None:
                    fitx, fity = x[list(step.fit_indices)], y[list(step.fit_indices)]
                elif step.fit_range is not None:
                    mask = (x >= step.fit_range[0]) & (x <= step.fit_range[1])
                    fitx, fity = x[mask], y[mask]
            if len(fitx) < 2:
                raise ValueError("A linear fit requires at least two selected samples.")
            fit, covariance = optimize.curve_fit(lambda x, a, b: a + b * x, fitx, fity)
            yunit = measurement.record.column(step.y).unit
            unit = quotient_label(yunit, measurement.record.column(step.x).unit)
            result_table = TableResult(
                name=step.result if isinstance(step, LinearFit) else f"{step.result}_fit",
                measurement_id=measurement.record.id,
                columns={"intercept": yunit, "slope": unit},
                rows=({"intercept": float(fit[0]), "slope": float(fit[1])},),
            )
            if isinstance(step, SubtractLinearBackground):
                return add(step.result, y - (fit[0] + fit[1] * x), yunit), result_table
            return measurement, result_table
        raise ValueError("Unsupported operation.")
    except DomainError:
        raise
    except (ValueError, TypeError, IndexError, KeyError, RuntimeError) as exc:
        raise DomainError(
            "analysis_error", str(exc), measurement=measurement.record.id, operation=step.operation
        ) from exc


def _finite(value):
    value = float(value)
    return value if np.isfinite(value) else None
