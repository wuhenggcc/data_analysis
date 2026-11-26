"""Declared measurement protocols compiled to ordinary operations and plot specs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Literal

from pydantic import Field

from .analysis.specs import (
    ACPolar,
    ConditionOperand,
    CriticalFields,
    CriticalPair,
    Derivative,
    FindPeaks,
    OutwardSweep,
    Resistance,
    Statistics,
    Snapshot,
)
from .model import DomainError, MeasurementRecord, Model
from .plotting.specs import MapSpec, PlotSpec, TraceSpec


class ProtocolCall(Model):
    name: str
    parameters: dict = Field(default_factory=dict)


class CurveParameters(Model):
    x: str | None = None
    measures: tuple[str, ...] | None = None
    base: str | None = None
    prefix: str = Field(default="curves", pattern=r"^[\w.-]+$")
    style: Literal["compact", "publication", "double_column"] = "compact"
    include_each: bool = True
    include_pairs: bool = False
    include_mapping: bool = False


class MappingParameters(Model):
    x: str | None = None
    measures: tuple[str, ...] | None = None
    base: str
    quantity: Literal["voltage", "dvdi"] = "dvdi"
    prepare: bool = True
    allow_partial: bool = False
    deduplicate: Literal["none", "first", "last"] = "none"
    grid: Literal["auto", "aligned", "strips"] = "auto"
    prefix: str = Field(default="mapping", pattern=r"^[\w.-]+$")
    cmap: str = "hot"


class ResistanceParameters(CurveParameters):
    x: str | None = "fmeas"
    current_condition: str = "current"
    current: float | None = None
    current_unit: str = "A"
    second_harmonic: bool = False
    temperature_column: str | None = None


class PeaksParameters(Model):
    x: str
    y: str
    prominence: float | None = None
    derivative: bool = False
    critical_pair: bool = False
    base: str | None = None
    prefix: str = "peaks"


class CriticalPairParameters(Model):
    column: str
    base: str | None = None
    prefix: str = "critical_pair"
    prominence_column: str | None = None


class CriticalFieldParameters(Model):
    x: str
    y: str
    normal_value: float | None = None
    normal_above: float | None = None
    ratio: float = 0.5
    prefix: str = "critical_fields"


class TimeParameters(Model):
    time: str = "etime"
    measures: tuple[str, ...] | None = None
    base: str | None = None
    overload_threshold: float | None = 1e35
    prefix: str = "time"


class ProbeParameters(CurveParameters):
    source_channels: tuple[str, ...] = ()
    measure_channels: tuple[str, ...] = ()
    source_range: str | None = None
    measure_range: str | None = None


@dataclass(frozen=True)
class Compilation:
    steps: tuple = ()
    plots: tuple[PlotSpec, ...] = ()
    summaries: tuple[tuple[str, str], ...] = ()  # table name, scalar base


@dataclass(frozen=True)
class WorkflowDefinition:
    parameters: type[Model]
    compiler: Callable
    description: str


_WORKFLOWS: dict[str, WorkflowDefinition] = {}


def register_workflow(name, parameters, compiler, description):
    if name in _WORKFLOWS:
        raise ValueError(f"Workflow {name!r} is already registered.")
    _WORKFLOWS[name] = WorkflowDefinition(parameters, compiler, description)


def describe_workflows(name=None):
    names = (name,) if name else tuple(_WORKFLOWS)
    return {
        key: {
            "description": _WORKFLOWS[key].description,
            "parameters": _WORKFLOWS[key].parameters.model_json_schema(),
        }
        for key in names
    }


def compile_protocol(call: ProtocolCall, records: tuple[MeasurementRecord, ...]):
    definition = _WORKFLOWS.get(call.name)
    if definition is None:
        raise DomainError(
            "unknown_workflow", "Unknown named workflow.", workflow=call.name, available=list(_WORKFLOWS)
        )
    return definition.compiler(definition.parameters.model_validate(call.parameters), records)


def expand_channel_range(label):
    if len(label) != 2:
        raise ValueError("A channel range must have two endpoints.")
    alphabet = "123456789abcdefghijklmnopqrstuvwxyz"
    start, end = (alphabet.index(c.lower()) for c in label)
    return tuple(alphabet[i : i + 2] for i in range(start, end))


def _source(record, requested=None):
    if requested:
        record.column(requested)
        return requested
    sources = record.roles.get("source", ())
    if len(sources) != 1:
        raise DomainError(
            "ambiguous_source", "Choose an explicit x column.", measurement=record.id, candidates=sources
        )
    return sources[0]


def _measures(records, requested=None):
    if requested is not None:
        if not requested:
            raise ValueError("Select at least one measured output.")
        for r in records:
            for alias in requested:
                r.column(alias)
        return tuple(requested)
    common = tuple(
        a
        for a in records[0].roles.get("measures", ())
        if all(a in r.roles.get("measures", ()) for r in records)
    )
    if not common:
        raise DomainError("ambiguous_measures", "Choose measured columns common to the selected files.")
    return common


def _label(record, base):
    if base:
        value = record.scalar(base)
        return f"{value.value:g} {value.unit}"
    return record.id


def _curves(parameters, records):
    measures = _measures(records, parameters.measures)
    view = "curves_" + re.sub(r"\W", "_", parameters.prefix)
    plots, steps = [], [Snapshot(name=view)]
    for measure in measures:
        traces = tuple(
            TraceSpec(
                measurement_id=r.id,
                data_key=view,
                x=_source(r, parameters.x),
                y=measure,
                label=_label(r, parameters.base),
            )
            for r in records
        )
        plots.append(
            PlotSpec(
                id=f"{parameters.prefix}_{measure}",
                kind="iv",
                traces=traces,
                style=parameters.style,
                legend="colorbar" if len(records) > 4 and parameters.base else "auto",
                colorby=parameters.base if len(records) > 4 else None,
            )
        )
    if parameters.include_each:
        for record in records:
            traces = tuple(
                TraceSpec(
                    measurement_id=record.id, data_key=view, x=_source(record, parameters.x), y=a, label=a
                )
                for a in measures
            )
            plots.append(
                PlotSpec(
                    id=f"{parameters.prefix}_{_safe(record.id)}_all",
                    traces=traces,
                    style=parameters.style,
                    kind="iv",
                )
            )
    if parameters.include_pairs:
        for record in records:
            for xcol in record.columns:
                if xcol.alias not in measures or xcol.component != "x":
                    continue
                partner = next(
                    (
                        c
                        for c in record.columns
                        if c.component == "y"
                        and c.channel == xcol.channel
                        and c.harmonic == xcol.harmonic
                        and c.alias in measures
                    ),
                    None,
                )
                if partner:
                    traces = tuple(
                        TraceSpec(
                            measurement_id=record.id,
                            data_key=view,
                            x=_source(record, parameters.x),
                            y=a,
                            label=a,
                        )
                        for a in (xcol.alias, partner.alias)
                    )
                    plots.append(
                        PlotSpec(
                            id=f"{parameters.prefix}_{_safe(record.id)}_{xcol.alias}_pair", traces=traces
                        )
                    )
    if parameters.include_mapping:
        if not parameters.base:
            raise ValueError("include_mapping requires a scalar base condition.")
        compiled = _mapping(
            MappingParameters(
                x=parameters.x, measures=measures, base=parameters.base, prefix=f"{parameters.prefix}_map"
            ),
            records,
        )
        steps.extend(compiled.steps)
        plots.extend(compiled.plots)
    return Compilation(tuple(steps), tuple(plots))


def _mapping(parameters, records):
    measures = _measures(records, parameters.measures)
    steps, plots = [], []
    for record in records:
        source = _source(record, parameters.x)
        if parameters.prepare:
            steps.append(
                OutwardSweep(
                    file_ids=(record.id,),
                    column=source,
                    allow_partial=parameters.allow_partial,
                    deduplicate=parameters.deduplicate,
                )
            )
        if parameters.quantity == "dvdi":
            for measure in measures:
                steps.append(
                    Derivative(file_ids=(record.id,), y=measure, x=source, result=f"d_{measure}_d_{source}")
                )
    for measure in measures:
        traces = tuple(
            TraceSpec(
                measurement_id=r.id,
                x=_source(r, parameters.x),
                y=measure
                if parameters.quantity == "voltage"
                else f"d_{measure}_d_{_source(r, parameters.x)}",
            )
            for r in records
        )
        plots.append(
            PlotSpec(
                id=f"{parameters.prefix}_{measure}",
                kind="map",
                traces=traces,
                mapping=MapSpec(base=parameters.base, grid=parameters.grid),
                cmap=parameters.cmap,
            )
        )
    return Compilation(tuple(steps), tuple(plots))


def _resistance(parameters, records):
    from .analysis.specs import QuantityOperand

    measures = _measures(records, parameters.measures)
    steps = []
    for record in records:
        current = (
            QuantityOperand(value=parameters.current, unit=parameters.current_unit)
            if parameters.current is not None
            else ConditionOperand(key=parameters.current_condition)
        )
        for measure in measures:
            steps.append(
                Resistance(file_ids=(record.id,), voltage=measure, current=current, result=f"res_{measure}")
            )
    # Build declarative plots against the post-transformation metadata.
    from .analysis.validation import validate_operation

    derived = {r.id: r for r in records}
    for step in steps:
        for measurement_id in step.file_ids:
            derived[measurement_id] = validate_operation(derived[measurement_id], step)
    x = parameters.x
    if x == "fmeas" and not all(any(c.alias == x for c in r.columns) for r in records):
        candidates = [r.conditions.get("field_measured") for r in records]
        if all(hasattr(c, "alias") for c in candidates):
            # Different aliases across files require explicit traces below.
            x = None
    plots = []
    for measure in measures:
        traces = []
        for record in records:
            field = x or record.conditions["field_measured"].alias
            traces.append(
                TraceSpec(
                    measurement_id=record.id,
                    x=field,
                    y=f"res_{measure}",
                    label=_label(record, parameters.base),
                )
            )
            if parameters.temperature_column:
                traces.append(
                    TraceSpec(
                        measurement_id=record.id,
                        x=field,
                        y=parameters.temperature_column,
                        axis="right",
                        label="temperature",
                    )
                )
        plots.append(
            PlotSpec(id=f"{parameters.prefix}_{measure}", traces=tuple(traces), style=parameters.style)
        )
    if parameters.second_harmonic:
        for record in records:
            for col in record.columns:
                if col.alias not in measures or col.component != "x" or col.harmonic != "sh":
                    continue
                partner = next(
                    (
                        c
                        for c in record.columns
                        if c.channel == col.channel and c.component == "y" and c.harmonic == "sh"
                    ),
                    None,
                )
                if partner:
                    steps.append(
                        ACPolar(
                            file_ids=(record.id,),
                            x=f"res_{col.alias}",
                            y=f"res_{partner.alias}",
                            magnitude=f"res_{col.channel}_R",
                            phase=f"res_{col.channel}_phase",
                        )
                    )
    return Compilation(tuple(steps), tuple(plots))


def _peaks(parameters, records):
    steps, plots, summaries = [], [], []
    for record in records:
        view = "peaks_" + re.sub(r"\W", "_", parameters.prefix)
        y = parameters.y
        if parameters.derivative:
            y = f"d_{y}_d_{parameters.x}"
            steps.append(Derivative(file_ids=(record.id,), y=parameters.y, x=parameters.x, result=y))
        steps.append(Snapshot(file_ids=(record.id,), name=view))
        steps.append(
            FindPeaks(
                file_ids=(record.id,),
                x=parameters.x,
                y=y,
                prominence=parameters.prominence
                if parameters.prominence is not None
                else (0 if parameters.critical_pair else None),
                result=parameters.prefix,
                select_samples=parameters.critical_pair,
            )
        )
        if parameters.critical_pair:
            steps.append(
                CriticalPair(
                    file_ids=(record.id,),
                    column=parameters.x,
                    result=f"{parameters.prefix}_pair",
                    prominence_column="peak_prominences",
                )
            )
        plots.append(
            PlotSpec(
                id=f"{parameters.prefix}_{_safe(record.id)}",
                traces=(
                    TraceSpec(measurement_id=record.id, data_key=view, x=parameters.x, y=y, label="signal"),
                    TraceSpec(
                        measurement_id=f"table:{parameters.prefix}:{record.id}",
                        x="x",
                        y="y",
                        marker="x",
                        linestyle="",
                        label="peaks",
                    ),
                ),
            )
        )
    if parameters.critical_pair and parameters.base:
        summaries.append((f"{parameters.prefix}_pair", parameters.base))
        plots.append(
            PlotSpec(
                id=f"{parameters.prefix}_efficiency",
                traces=(
                    TraceSpec(
                        measurement_id=f"summary:{parameters.prefix}_pair", x=parameters.base, y="efficiency"
                    ),
                ),
            )
        )
    return Compilation(tuple(steps), tuple(plots), tuple(summaries))


def _critical_pairs(parameters, records):
    steps = tuple(
        CriticalPair(
            file_ids=(r.id,),
            column=parameters.column,
            result=parameters.prefix,
            prominence_column=parameters.prominence_column,
        )
        for r in records
    )
    if not parameters.base:
        return Compilation(steps=steps)
    plots = tuple(
        PlotSpec(
            id=f"{parameters.prefix}_{value}",
            traces=(TraceSpec(measurement_id=f"summary:{parameters.prefix}", x=parameters.base, y=value),),
        )
        for value in ("positive", "negative", "abs_negative", "efficiency", "delta")
    )
    return Compilation(steps, plots, ((parameters.prefix, parameters.base),))


def _critical_fields(parameters, records):
    steps = tuple(
        CriticalFields(
            file_ids=(r.id,),
            x=parameters.x,
            y=parameters.y,
            normal_value=parameters.normal_value,
            normal_above=parameters.normal_above,
            ratio=parameters.ratio,
            result=parameters.prefix,
        )
        for r in records
    )
    return Compilation(steps=steps)


def _time(parameters, records):
    measures = _measures(records, parameters.measures)
    steps, plots, summaries = [], [], []
    for measure in measures:
        table = f"{parameters.prefix}_{measure}"
        for record in records:
            steps.append(
                Statistics(
                    file_ids=(record.id,),
                    column=measure,
                    result=table,
                    overload_threshold=parameters.overload_threshold,
                )
            )
        plots.append(
            PlotSpec(
                id=f"{parameters.prefix}_{measure}_traces",
                traces=tuple(
                    TraceSpec(
                        measurement_id=r.id, x=parameters.time, y=measure, label=_label(r, parameters.base)
                    )
                    for r in records
                ),
            )
        )
        if parameters.base:
            summaries.append((table, parameters.base))
            plots.append(
                PlotSpec(
                    id=f"{table}_summary",
                    traces=(
                        TraceSpec(
                            measurement_id=f"summary:{table}",
                            x=parameters.base,
                            y="mean",
                            yerr=("error_minus", "error_plus"),
                        ),
                    ),
                )
            )
    return Compilation(tuple(steps), tuple(plots), tuple(summaries))


def _probe(parameters, records):
    sources = set(parameters.source_channels)
    if parameters.source_range:
        sources.update(expand_channel_range(parameters.source_range))
    channels = set(parameters.measure_channels)
    if parameters.measure_range:
        channels.update(expand_channel_range(parameters.measure_range))
    selected = []
    for record in records:
        x = _source(record, parameters.x)
        if sources and record.column(x).channel not in sources:
            continue
        measures = tuple(
            a
            for a in (parameters.measures or record.roles.get("measures", ()))
            if not channels or record.column(a).channel in channels
        )
        if measures:
            selected.append((record, x, measures))
    if not selected:
        raise ValueError("No probe connections match the requested channels.")
    plots = tuple(
        PlotSpec(
            id=f"{parameters.prefix}_{_safe(r.id)}",
            kind="iv",
            style=parameters.style,
            traces=tuple(
                TraceSpec(
                    measurement_id=r.id, x=x, y=a, label=f"I{r.column(x).channel} V{r.column(a).channel}"
                )
                for a in measures
            ),
        )
        for r, x, measures in selected
    )
    return Compilation(plots=plots)


def _safe(value):
    return re.sub(r"[^\w.-]", "-", value)


for _name in ("IV", "VI", "IVnn"):
    register_workflow(
        _name,
        CurveParameters,
        _curves,
        "Overlay and per-file curves, optional component pairs and differential maps.",
    )
register_workflow(
    "mapping", MappingParameters, _mapping, "Outward sweeps with voltage or differential-resistance maps."
)
for _name in ("RH", "second_harmonic", "little_parks"):
    register_workflow(
        _name,
        ResistanceParameters,
        _resistance,
        "Resistance versus field, harmonic channels, optional temperature twin axis.",
    )
register_workflow("peaks", PeaksParameters, _peaks, "SciPy peaks of a measured or differential signal.")
register_workflow(
    "time", TimeParameters, _time, "Time traces and overload-masked means with asymmetric errors."
)
register_workflow(
    "critical_pairs",
    CriticalPairParameters,
    _critical_pairs,
    "Positive/negative critical values, asymmetry and efficiency summaries.",
)
register_workflow(
    "critical_fields",
    CriticalFieldParameters,
    _critical_fields,
    "Nearest sampled critical fields relative to a normal-state reference.",
)
for _name in ("two_probe", "four_probe"):
    register_workflow(
        _name, ProbeParameters, _probe, "Select source/measure connections and plot probe curves."
    )
