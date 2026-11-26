"""Explicit, non-destructive importer for pre-0.2 JSONL inventories."""

from __future__ import annotations

import json
from pathlib import Path

from ..model import Column, ColumnCondition, Diagnostic, DomainError, MeasurementRecord
from . import fingerprint, read_record, scalar
from ..units import quantity


def _column(value, alias=None):
    unit = value.get("unit") or ("s" if value.get("kind") == "time" else "a.u.")
    known = {"idx", "raw", "alias", "kind", "unit", "channel", "role", "component", "harmonic", "label"}
    if set(value) - known:
        raise ValueError(f"Unsupported legacy column fields: {set(value) - known}.")
    return Column(
        alias=alias or value["alias"],
        unit=unit,
        quantity=quantity(unit),
        signal_kind=value.get("kind", "unknown"),
        source_index=int(value["idx"]),
        source_header=value.get("raw", ""),
        channel=value.get("channel", ""),
        role=value.get("role", ""),
        component=value.get("component", ""),
        harmonic=value.get("harmonic", ""),
        label=value.get("label", ""),
    )


def _condition(value):
    if value.get("kind") == "column":
        return ColumnCondition(
            alias=value["alias"], unit=value.get("unit") or "a.u.", source=value.get("source", "manual")
        )
    if value.get("kind") != "scalar":
        raise ValueError("Unknown legacy condition kind.")
    return scalar(value["value"], value.get("unit") or "a.u.", value.get("source", "manual"))


def _source_path(row, inventory):
    directory = Path(row["filedir"])
    filename = row["filename"] + ".dat"
    candidates = (
        [directory / filename]
        if directory.is_absolute()
        else [
            inventory.parent.parent / directory / filename,
            inventory.parent / directory / filename,
            directory / filename,
        ]
    )
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise ValueError(f"Cannot locate raw file {directory / filename}.")


def _record(row, inventory):
    value = json.loads(row["record"]) if isinstance(row["record"], str) else row["record"]
    if not isinstance(value, dict):
        raise ValueError("A parsed legacy record is required.")
    path = _source_path(row, inventory)
    columns = tuple(_column(column, alias) for alias, column in value["columns"].items())
    return MeasurementRecord(
        id=str(row["file_id"]),
        source=fingerprint(path),
        sample=value["sample"],
        order=value["order"],
        kind=value["curve_type"],
        subtype=value["subtype"],
        device=row.get("device", ""),
        local_id=row.get("local_file_id", ""),
        columns=columns,
        conditions={k: _condition(v) for k, v in value.get("conditions", {}).items()},
        roles={k: tuple(v) for k, v in value.get("roles", {}).items()},
        tags=tuple(value.get("tags", ())),
        filename_tokens=tuple(value.get("filename_tokens", ())),
        sidecar=value.get("sidecar", {}),
    )


def _event(value, measurement_id):
    from ..catalog import Correction

    operation, path, new = value["operation"], value["path"], value["new_value"]
    parts = path.split(".")
    if operation == "rename_alias":
        operation = "rename_alias"
        parameters = {"old": parts[1], "new": new["alias"]}
    elif operation == "set_condition":
        parameters = {"key": parts[1], "condition": _condition(new).model_dump()}
    elif operation == "set_role":
        parameters = {"role": parts[1], "aliases": new}
    elif operation == "set_column_field":
        operation = "update_column"
        field = {"idx": "source_index", "raw": "source_header", "kind": "signal_kind"}.get(parts[2], parts[2])
        parameters = {"alias": parts[1], "fields": {field: new}}
    elif operation == "set_record_field":
        operation = "update_record"
        field = {"record.sample": "sample", "type": "kind"}.get(path, path)
        parameters = {"fields": {field: new}}
    elif operation == "set_record_tag":
        operation = "set_tags"
        parameters = {"tags": new}
    else:
        raise ValueError(f"Unsupported legacy event {operation!r}.")
    return Correction(
        measurement_id=measurement_id,
        operation=operation,
        parameters=parameters,
        reason=value.get("reason", ""),
        timestamp=value.get("timestamp", ""),
    )


def _delta_events(base, target):
    """Retain snapshot corrections not represented by a legacy changelog."""
    from ..catalog import Correction, apply_correction

    events = []

    def apply(operation, **parameters):
        nonlocal base
        event = Correction(
            measurement_id=target.id,
            operation=operation,
            parameters=parameters,
            reason="Imported legacy snapshot metadata",
        )
        base = apply_correction(base, event)
        events.append(event)

    for column in target.columns:
        if column.source_index is None:
            continue
        existing = next((c for c in base.columns if c.source_index == column.source_index), None)
        if existing is None:
            raise ValueError(f"Legacy column {column.alias!r} has no matching raw source column.")
        if existing.alias != column.alias:
            apply("rename_alias", old=existing.alias, new=column.alias)
        existing = base.column(column.alias)
        fields = {
            key: value
            for key, value in column.model_dump().items()
            if key != "alias" and getattr(existing, key) != value
        }
        if fields:
            apply("update_column", alias=column.alias, fields=fields)
    for key, condition in target.conditions.items():
        if base.conditions.get(key) != condition:
            apply("set_condition", key=key, condition=condition.model_dump())
    for role, aliases in target.roles.items():
        if base.roles.get(role) != aliases:
            apply("set_role", role=role, aliases=list(aliases))
    fields = {
        key: getattr(target, key)
        for key in ("sample", "order", "kind", "subtype", "device", "sidecar")
        if getattr(target, key) != getattr(base, key)
    }
    if fields:
        apply("update_record", fields=fields)
    if base.tags != target.tags:
        apply("set_tags", tags=list(target.tags))
    return base, events


def import_legacy(sources, destination):
    """Import a path or {device: path} mapping. Any error aborts before writing."""
    from ..catalog import Catalog, apply_correction

    paths = sources if isinstance(sources, dict) else {None: sources}
    destination = Path(destination).resolve()
    if destination.exists():
        raise DomainError(
            "import_destination_exists", "Choose a new import destination.", path=str(destination)
        )
    catalogs = {}
    diagnostics = []
    for device, source in paths.items():
        path = Path(source).resolve()
        if path == destination:
            raise DomainError("import_destination", "Source and destination must differ.")
        records = []
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
        except OSError as exc:
            diagnostics.append(
                Diagnostic(code="import_read_error", message=str(exc), context={"source": str(path)})
            )
            continue
        for line_number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                records.append(_record(json.loads(line), path))
            except (ValueError, TypeError, KeyError, OSError) as exc:
                diagnostics.append(
                    Diagnostic(
                        code="import_record_error",
                        message=str(exc),
                        context={"source": str(path), "line": line_number},
                    )
                )
        if len({r.id for r in records}) != len(records):
            diagnostics.append(
                Diagnostic(
                    code="duplicate_id",
                    message="Duplicate legacy measurement IDs.",
                    context={"source": str(path)},
                )
            )
            continue
        raw = {}
        for record in records:
            try:
                raw[record.id] = read_record(record.source.path, record.id)
            except (ValueError, OSError) as exc:
                diagnostics.append(
                    Diagnostic(
                        code="import_source_error", message=str(exc), context={"measurement": record.id}
                    )
                )
        events, originals = [], []
        history_path = path.with_name("data_inventory_changelog.jsonl")
        if history_path.exists():
            for line_number, line in enumerate(history_path.read_text(encoding="utf-8-sig").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                    # Match paths before IDs, as in the original correction replay.
                    relpath = value.get("relpath", "")
                    matches = [
                        r.id
                        for r in records
                        if relpath and Path(relpath).resolve() == Path(r.source.path).resolve()
                    ]
                    measurement_id = matches[0] if len(matches) == 1 else str(value["file_id"])
                    if measurement_id not in raw:
                        raise ValueError("History refers to an unresolved measurement.")
                    event = _event(value, measurement_id)
                    raw[measurement_id] = apply_correction(raw[measurement_id], event)
                    events.append(event)
                    originals.append({"source_inventory": str(path), "line": line_number, "event": value})
                except (ValueError, TypeError, KeyError, IndexError) as exc:
                    diagnostics.append(
                        Diagnostic(
                            code="import_history_error",
                            message=str(exc),
                            context={"source": str(history_path), "line": line_number},
                        )
                    )
        final = []
        for record in records:
            if record.id not in raw:
                continue
            try:
                target = record
                # Replay events on the cached snapshot for fields that may have
                # changed after it was saved; resolve alias chains through raw.
                touched = [e for e in events if e.measurement_id == record.id]
                data = record.model_dump()
                replayed = raw[record.id]
                if any(e.operation in {"rename_alias", "update_column"} for e in touched):
                    data["columns"] = replayed.columns
                    data["roles"] = replayed.roles
                    data["conditions"] = {**record.conditions, **replayed.conditions}
                for event in touched:
                    p = event.parameters
                    if event.operation == "set_condition":
                        data["conditions"][p["key"]] = replayed.conditions[p["key"]]
                    elif event.operation == "set_role":
                        data["roles"][p["role"]] = replayed.roles[p["role"]]
                    elif event.operation == "set_tags":
                        data["tags"] = replayed.tags
                    elif event.operation == "update_record":
                        for key in p["fields"]:
                            data[key] = getattr(replayed, key)
                # Keep automatically generated elapsed time metadata from the reader.
                if not any(
                    c["alias"] == "etime" if isinstance(c, dict) else c.alias == "etime"
                    for c in data["columns"]
                ):
                    data["columns"] = tuple(data["columns"]) + tuple(
                        c for c in replayed.columns if c.alias == "etime"
                    )
                target = MeasurementRecord.model_validate(data)
                merged, additional = _delta_events(replayed, target)
                merged = merged.model_copy(update={"local_id": record.local_id, "device": record.device})
                events.extend(additional)
                final.append(merged)
            except (ValueError, TypeError, KeyError) as exc:
                diagnostics.append(
                    Diagnostic(
                        code="import_merge_error",
                        message=str(exc),
                        context={"measurement": record.id, "source": str(path)},
                    )
                )
        catalogs[device] = Catalog(final, history=events, legacy_history=originals)
    if diagnostics:
        raise DomainError(
            "legacy_import_failed",
            "Import aborted; no files were written.",
            diagnostics=[d.model_dump(mode="json") for d in diagnostics],
        )
    catalog = Catalog.combine(catalogs) if isinstance(sources, dict) else catalogs[None]
    catalog.save(destination)
    return catalog
