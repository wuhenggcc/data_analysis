"""Shared Python and JSON command services; independent of any LLM runtime."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field, TypeAdapter, ValidationError

from .analysis import apply_operation
from .analysis.specs import (
    OPERATION_TYPES,
    ACPolarAuto,
    CriticalPair,
    FindPeaks,
    Operation,
    Snapshot,
    Statistics,
)
from .analysis.validation import validate_operation
from .catalog import Catalog
from .model import (
    Column,
    Diagnostic,
    DomainError,
    Measurement,
    MeasurementRecord,
    Model,
    Provenance,
    Selection,
    Source,
    TableResult,
)
from .plotting.specs import Artifact, ExportSpec, PlotResult, PlotSpec
from .workflows import ProtocolCall, compile_protocol, describe_workflows


class WorkflowRequest(Model):
    selection: Selection = Field(default_factory=Selection)
    steps: tuple[Operation, ...] = ()
    protocols: tuple[ProtocolCall, ...] = ()
    plots: tuple[PlotSpec, ...] = ()
    export: ExportSpec | None = None


class ValidationResult(Model):
    valid: bool
    measurement_ids: tuple[str, ...] = ()
    resolved_steps: tuple[Operation, ...] = ()
    resolved_plots: tuple[PlotSpec, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()
    deferred_checks: tuple[str, ...] = ("Sample-dependent checks are performed during execution.",)


class RunResult(Model):
    measurement_ids: tuple[str, ...]
    request: WorkflowRequest
    records: tuple[MeasurementRecord, ...]
    tables: tuple[TableResult, ...]
    plots: tuple[PlotResult, ...]
    artifacts: tuple[Artifact, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()
    provenance: tuple[Provenance, ...] = ()
    data: Any = Field(exclude=True, repr=False)

    def close(self):
        for plot in self.plots:
            plot.close()


class DescribeDataParameters(Model):
    selection: Selection = Field(default_factory=Selection)
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=5, ge=1, le=100)
    detail: Literal["summary", "full"] = "summary"


class DescribeDataCommand(Model):
    command: Literal["describe_data"]
    parameters: DescribeDataParameters = Field(default_factory=DescribeDataParameters)


class FindMeasurementsCommand(Model):
    command: Literal["find_measurements"]
    selection: Selection = Field(default_factory=Selection)


class DescribeOperationsCommand(Model):
    command: Literal["describe_operations"]
    name: str | None = None


class ValidateWorkflowCommand(Model):
    command: Literal["validate_workflow"]
    request: WorkflowRequest


class RunWorkflowCommand(Model):
    command: Literal["run_workflow"]
    request: WorkflowRequest


Command = Annotated[
    DescribeDataCommand
    | FindMeasurementsCommand
    | DescribeOperationsCommand
    | ValidateWorkflowCommand
    | RunWorkflowCommand,
    Field(discriminator="command"),
]
COMMAND_ADAPTER = TypeAdapter(Command)


def command_schema():
    return COMMAND_ADAPTER.json_schema()


def describe_data(catalog: Catalog, selection=None, *, offset=0, limit=5, detail="summary"):
    parameters = DescribeDataParameters(selection=selection or {}, offset=offset, limit=limit, detail=detail)
    offset, limit = parameters.offset, parameters.limit
    selected = catalog.select(selection)
    records = selected.records

    def describe(record):
        if detail == "full":
            return record.model_dump(mode="json")
        return {
            "id": record.id,
            "filename": Path(record.source.path).name,
            "sample": record.sample,
            "kind": record.kind,
            "subtype": record.subtype,
            "device": record.device,
            "conditions": {k: v.model_dump(mode="json") for k, v in record.conditions.items()},
            "roles": record.model_dump(mode="json")["roles"],
            "tags": list(record.tags),
            "columns": [
                {
                    k: v
                    for k, v in column.model_dump().items()
                    if v and k in {"alias", "unit", "quantity", "channel", "component", "harmonic"}
                }
                for column in record.columns
            ],
        }

    return {
        "total": len(records),
        "offset": offset,
        "next_offset": offset + limit if offset + limit < len(records) else None,
        "measurements": [describe(record) for record in records[offset : offset + limit]],
    }


def find_measurements(catalog: Catalog, selection=None):
    return catalog.select(selection).ids


OPERATION_REQUIREMENTS = {
    "snapshot": "A unique view name; input and current are reserved.",
    "calculate": "Existing operands with compatible dimensions for addition and subtraction.",
    "scale": "An existing column and a dimensionless multiplier.",
    "normalize": "Exactly one nonzero reference; reference values use the source column's display unit.",
    "derivative": "At least two samples; the retained unit engine must support y/x dimensions.",
    "resistance": "A voltage column and an explicitly unit-bearing current operand.",
    "ac_polar": "Distinct X and Y columns with compatible units; zero-amplitude phase is undefined.",
    "ac_polar_auto": "Unambiguous X/Y pairs identified by channel, harmonic, or recorded aliases.",
    "sweep_runs": "A sampled column; tolerance is expressed in its display unit.",
    "extract_sweep": "A sampled column and an available monotonic branch.",
    "extract_segments": "Available runs and inclusive bounds in the selected column's display unit.",
    "outward_sweep": "Positive and negative outward branches unless allow_partial is enabled.",
    "find_peaks": "A sampled X/Y signal; SciPy height, threshold and prominence use Y display values.",
    "critical_pair": "Two critical values, or a prominence column to choose the strongest peak per sign.",
    "critical_fields": "Samples on both sides of zero and a normal reference or high-field threshold.",
    "statistics": "An existing column; overload_threshold is expressed in unprefixed physical units.",
    "linear_fit": "At least two finite X/Y samples for the existing ordinary linear-fit method.",
    "subtract_linear_background": "At least two fit samples, selected by indices or an inclusive X range.",
}


def describe_operations(name=None):
    operations = {cls.model_fields["operation"].default: cls for cls in OPERATION_TYPES}
    protocols = describe_workflows()
    if name is not None:
        if name not in operations and name not in protocols:
            raise DomainError("unknown_operation", "Unknown operation or workflow.", operation=name)
        operations = {key: value for key, value in operations.items() if key == name}
        protocols = {key: value for key, value in protocols.items() if key == name}
    return {
        "operations": {
            key: {
                "description": cls.__doc__ or key.replace("_", " "),
                "requirements": OPERATION_REQUIREMENTS[key],
                "parameters": cls.model_json_schema(),
            }
            for key, cls in operations.items()
        },
        "workflows": protocols,
    }


def _step_ids(step, records):
    ids = tuple(records) if step.file_ids == "all" else step.file_ids
    if len(set(ids)) != len(ids):
        raise ValueError("Operation measurement IDs must be unique.")
    for measurement_id in ids:
        if measurement_id not in records:
            raise DomainError(
                "unknown_step_input",
                "Operation refers to an unselected measurement.",
                measurement=measurement_id,
            )
    return ids


def _table_columns(record, step):
    if isinstance(step, Statistics):
        unit = record.column(step.column).unit
        return {"mean": unit, "error_minus": unit, "error_plus": unit, "count": "a.u."}
    if isinstance(step, CriticalPair):
        unit = record.column(step.column).unit
        return {"positive": unit, "negative": unit, "abs_negative": unit, "efficiency": "%", "delta": unit}
    if isinstance(step, FindPeaks):
        return {"index": "a.u.", "x": record.column(step.x).unit, "y": record.column(step.y).unit}
    return None


def _summary_record(name, base, ids, records, table_columns):
    first = records[ids[0]]
    base_unit = first.scalar(base).unit
    columns = table_columns[(name, ids[0])]
    for measurement_id in ids:
        record = records[measurement_id]
        record.scalar(base).to(base_unit)
        if (name, measurement_id) not in table_columns:
            raise ValueError("Summary requires one result table per measurement.")
        from .units import convert

        for key, unit in columns.items():
            convert(1.0, table_columns[(name, measurement_id)][key], unit)
    return MeasurementRecord(
        id=f"summary:{name}",
        source=Source(path="derived"),
        columns=tuple(Column(alias=k, unit=v) for k, v in {base: base_unit, **columns}.items()),
    )


def _resolve(catalog, request):
    selected = catalog.select(request.selection)
    if not selected.ids:
        raise DomainError("empty_selection", "No measurements match the selection.")
    records = {r.id: r for r in selected.records}
    steps, plots, summaries = [], [], []
    table_columns = {}
    table_records = {}
    snapshot_records = {f"input:{i}": record for i, record in records.items()}

    def include_steps(new_steps):
        for step in new_steps:
            if isinstance(step, Snapshot) and step.name in {"input", "current"}:
                raise ValueError("Snapshot names 'input' and 'current' are reserved.")
            changed = False
            for measurement_id in _step_ids(step, records):
                record = records[measurement_id]
                try:
                    records[measurement_id] = validate_operation(record, step)
                    if isinstance(step, Snapshot):
                        key = f"{step.name}:{measurement_id}"
                        if key in snapshot_records:
                            raise ValueError("Duplicate snapshot name.")
                        snapshot_records[key] = records[measurement_id]
                    changed = changed or records[measurement_id] != record
                    schema = _table_columns(record, step)
                    if schema is not None:
                        key = (step.result, measurement_id)
                        if key in table_columns:
                            raise ValueError("Duplicate result table name for a measurement.")
                        table_columns[key] = schema
                        table_id = f"table:{step.result}:{measurement_id}"
                        table_records[table_id] = MeasurementRecord(
                            id=table_id,
                            source=Source(path="derived"),
                            columns=tuple(Column(alias=k, unit=v) for k, v in schema.items()),
                        )
                except DomainError:
                    raise
                except (ValueError, TypeError, KeyError) as exc:
                    raise DomainError(
                        "invalid_step",
                        str(exc),
                        measurement=measurement_id,
                        step=len(steps),
                        operation=step.operation,
                    ) from exc
            if isinstance(step, ACPolarAuto) and not changed:
                raise ValueError("No complete AC X/Y pairs found in the selected measurements.")
            steps.append(step)

    include_steps(request.steps)
    for call in request.protocols:
        compiled = compile_protocol(call, tuple(records.values()))
        include_steps(compiled.steps)
        plots.extend(compiled.plots)
        summaries.extend(compiled.summaries)
    for name, base in summaries:
        record = _summary_record(name, base, selected.ids, records, table_columns)
        records[record.id] = record
    records.update(table_records)
    records.update(snapshot_records)
    plots.extend(request.plots)
    if len({p.id for p in plots}) != len(plots):
        raise ValueError("Plot IDs must be unique within a run.")
    from .plotting import validate_plot

    for plot in plots:
        try:
            validate_plot(plot, records)
        except DomainError:
            raise
        except (ValueError, TypeError, KeyError) as exc:
            raise DomainError("invalid_plot", str(exc), plot=plot.id) from exc
    return selected, steps, plots, summaries, records


def _diagnostic(exc):
    if isinstance(exc, DomainError):
        return exc.diagnostic
    if isinstance(exc, ValidationError):
        return Diagnostic(
            code="invalid_request",
            message="Request does not match its schema.",
            context={"errors": exc.errors(include_url=False, include_context=False)},
        )
    return Diagnostic(code="invalid_request", message=str(exc))


def validate_workflow(catalog: Catalog, request: WorkflowRequest | dict | str):
    try:
        request = _request(request)
        selected, steps, plots, _, _ = _resolve(catalog, request)
        return ValidationResult(
            valid=True, measurement_ids=selected.ids, resolved_steps=tuple(steps), resolved_plots=tuple(plots)
        )
    except (ValueError, TypeError, KeyError, OSError) as exc:
        return ValidationResult(valid=False, diagnostics=(_diagnostic(exc),))


def run_workflow(catalog: Catalog, request: WorkflowRequest | dict | str):
    request = _request(request)
    try:
        selected, steps, plot_specs, summaries, records = _resolve(catalog, request)
    except DomainError:
        raise
    except (ValueError, TypeError, KeyError) as exc:
        raise DomainError("invalid_request", str(exc)) from exc
    data = {i: selected.load(i) for i in selected.ids}
    data.update({f"input:{i}": data[i] for i in selected.ids})
    tables, plots, provenance = [], [], []
    try:
        for index, step in enumerate(steps):
            for measurement_id in _step_ids(step, {i: records[i] for i in selected.ids}):
                try:
                    transformed, table = apply_operation(data[measurement_id], step)
                except DomainError as exc:
                    raise DomainError(
                        exc.diagnostic.code, str(exc), **{**exc.diagnostic.context, "step": index}
                    ) from exc
                data[measurement_id] = transformed
                if isinstance(step, Snapshot):
                    data[f"{step.name}:{measurement_id}"] = transformed
                if table is not None:
                    tables.append(table)
                provenance.append(
                    Provenance(
                        operation=step.operation,
                        measurement_ids=(measurement_id,),
                        parameters=step.model_dump(mode="json"),
                    )
                )
        from .units import convert

        for table in tables:
            table_id = f"table:{table.name}:{table.measurement_id}"
            if table_id in records:
                record = records[table_id]
                data[table_id] = Measurement(
                    record,
                    {
                        c.alias: [row[c.alias] if row[c.alias] is not None else np.nan for row in table.rows]
                        for c in record.columns
                    },
                )
        for name, base in summaries:
            record = records[f"summary:{name}"]
            rows = []
            for measurement_id in selected.ids:
                table = next(t for t in tables if t.name == name and t.measurement_id == measurement_id)
                if len(table.rows) != 1:
                    raise ValueError("Summary requires exactly one row per input measurement.")
                row = {base: data[measurement_id].record.scalar(base).to(record.column(base).unit)}
                row.update(
                    {
                        key: float(convert(value, table.columns[key], record.column(key).unit))
                        if value is not None
                        else np.nan
                        for key, value in table.rows[0].items()
                    }
                )
                rows.append(row)
            rows.sort(key=lambda r: r[base])
            data[record.id] = Measurement(
                record, {c.alias: [r[c.alias] for r in rows] for c in record.columns}
            )
        from .plotting import render

        for spec in plot_specs:
            try:
                plots.append(render(spec, data))
            except (ValueError, TypeError, KeyError) as exc:
                raise DomainError("plot_error", str(exc), plot=spec.id) from exc
        artifacts = []
        if request.export:
            try:
                artifacts.extend(_export(request, plots, tables, selected.records))
            except (OSError, ValueError, TypeError) as exc:
                raise DomainError("export_error", str(exc), directory=request.export.directory) from exc
        return RunResult(
            measurement_ids=selected.ids,
            request=request,
            records=tuple(records[i] for i in selected.ids)
            + tuple(r for k, r in records.items() if k not in selected.ids and k == r.id),
            tables=tuple(tables),
            plots=tuple(plots),
            artifacts=tuple(artifacts),
            provenance=tuple(provenance),
            data=data,
        )
    except Exception:
        for plot in plots:
            plot.close()
        raise


def _request(value):
    return (
        WorkflowRequest.model_validate_json(value)
        if isinstance(value, str)
        else WorkflowRequest.model_validate(value)
    )


def _export(request, plots, tables, inputs):
    from .plotting import export_plot

    directory = Path(request.export.directory).resolve()
    artifacts = []
    for plot in plots:
        artifacts.extend(export_plot(plot, request.export, close=False))
    directory.mkdir(parents=True, exist_ok=True)
    if request.export.tables:
        used = set()
        for table in tables:
            name = re.sub(r"[^\w.-]", "-", f"{table.name}_{table.measurement_id or 'all'}")
            if name in used:
                raise ValueError("Table filenames collide; choose distinct result names.")
            used.add(name)
            path = directory / f"{name}.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table.columns))
                writer.writeheader()
                writer.writerows(table.rows)
            artifacts.append(Artifact(path=str(path), kind="table", result_id=table.name))
    manifest = directory / "workflow.json"
    manifest.write_text(
        json.dumps(
            {
                "request": request.model_dump(mode="json"),
                "inputs": [r.model_dump(mode="json") for r in inputs],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    artifacts.append(Artifact(path=str(manifest), kind="workflow", result_id="workflow"))
    return artifacts


def execute_command(catalog: Catalog, command: dict) -> dict:
    """JSON envelope used by the CLI and future local model adapter."""
    result = None
    try:
        parsed = COMMAND_ADAPTER.validate_python(command)
        if isinstance(parsed, DescribeDataCommand):
            value = describe_data(catalog, **parsed.parameters.model_dump())
        elif isinstance(parsed, FindMeasurementsCommand):
            value = find_measurements(catalog, parsed.selection)
        elif isinstance(parsed, DescribeOperationsCommand):
            value = describe_operations(parsed.name)
        elif isinstance(parsed, ValidateWorkflowCommand):
            value = validate_workflow(catalog, parsed.request).model_dump(mode="json")
        else:
            result = run_workflow(catalog, parsed.request)
            value = result.model_dump(mode="json")
        return {"ok": True, "result": value}
    except (ValueError, TypeError, KeyError, OSError) as exc:
        return {"ok": False, "diagnostics": [_diagnostic(exc).model_dump(mode="json")]}
    finally:
        if result is not None:
            result.close()


__all__ = [
    "WorkflowRequest",
    "RunResult",
    "ValidationResult",
    "describe_data",
    "find_measurements",
    "describe_operations",
    "validate_workflow",
    "run_workflow",
    "execute_command",
    "command_schema",
]
