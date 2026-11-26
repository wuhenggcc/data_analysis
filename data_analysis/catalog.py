"""Metadata queries, lazy loading, and explicit correction persistence."""

from __future__ import annotations

import json
import hashlib
import copy
import operator
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .io import fingerprint, load_measurement, read_record, scalar
from .model import (
    ColumnCondition,
    DomainError,
    Filter,
    MeasurementRecord,
    Model,
    ScalarCondition,
    Selection,
)
from .units import values_match
from .units import convert

CONDITION_UNITS = {
    "temperature": "K",
    "field": "T",
    "current": "A",
    "voltage": "V",
    "frequency": "Hz",
    "gate": "V",
    "bottom_gate": "V",
}


class Correction(Model):
    measurement_id: str
    operation: str
    parameters: dict[str, Any]
    reason: str = ""
    timestamp: str = ""


class InventoryDocument(Model):
    version: int = 2
    records: tuple[MeasurementRecord, ...]
    history: str = "corrections.jsonl"
    legacy_history: str | None = None
    reserved_ids: tuple[str, ...] = ()


def apply_correction(record: MeasurementRecord, event: Correction) -> MeasurementRecord:
    data = record.model_dump()
    p = event.parameters
    if event.operation == "set_condition":
        key = p["key"]
        if key in MeasurementRecord.model_fields:
            raise ValueError("Use update_record for descriptive record fields.")
        old = record.conditions.get(key)
        expected = old.unit if old is not None else CONDITION_UNITS.get(key)
        if expected:
            convert(1.0, p["condition"]["unit"], expected)
        data["conditions"][p["key"]] = p["condition"]
    elif event.operation == "rename_alias":
        old, new = p["old"], p["new"]
        aliases = [c["alias"] for c in data["columns"]]
        if old == new or old not in aliases and new in aliases:
            return record
        if old not in aliases or new in aliases:
            raise ValueError(f"Cannot rename {old!r} to {new!r}.")
        for column in data["columns"]:
            if column["alias"] == old:
                column["alias"] = new
        data["roles"] = {k: [new if a == old else a for a in v] for k, v in data["roles"].items()}
        for condition in data["conditions"].values():
            if condition.get("alias") == old:
                condition["alias"] = new
    elif event.operation == "update_column":
        column = next((c for c in data["columns"] if c["alias"] == p["alias"]), None)
        if column is None:
            raise ValueError(f"Unknown column {p['alias']!r}.")
        if "alias" in p["fields"]:
            raise ValueError("Use rename_alias to change an alias.")
        column.update(p["fields"])
    elif event.operation == "set_role":
        data["roles"][p["role"]] = p["aliases"]
    elif event.operation == "set_tags":
        data["tags"] = p["tags"]
    elif event.operation == "update_record":
        if set(p["fields"]) - {"sample", "order", "kind", "subtype", "device", "sidecar"}:
            raise ValueError("Only descriptive record fields can be corrected.")
        data.update(p["fields"])
    else:
        raise ValueError(f"Unsupported correction {event.operation!r}.")
    return MeasurementRecord.model_validate(data)


class Catalog:
    """Owns record snapshots. Reading and selecting never write files."""

    def __init__(self, records=(), *, history=(), path=None, legacy_history=(), reserved_ids=()):
        records = tuple(records)
        self._records = {record.id: record.model_copy(deep=True) for record in records}
        if len(self._records) != len(records):
            raise DomainError("duplicate_id", "Measurement IDs must be unique.")
        self._history = [event.model_copy(deep=True) for event in history]
        self._path = Path(path) if path is not None else None
        self._legacy_history = copy.deepcopy(list(legacy_history))
        self._loaded = {}
        self._reserved_ids = set(reserved_ids) | set(self._records)

    @classmethod
    def scan(cls, directory, *, previous: Catalog | None = None):
        directory = Path(directory).resolve()
        if not directory.is_dir():
            raise DomainError("missing_directory", "Data directory does not exist.", path=str(directory))
        by_path = {r.source.path: r for r in previous.records} if previous is not None else {}
        if previous is not None and len(by_path) != len(previous.ids):
            raise DomainError("ambiguous_scan", "Refresh device catalogs individually before combining them.")
        used = set(previous._reserved_ids) if previous is not None else set()
        records = []
        for path in sorted(directory.rglob("*.dat")):
            path = path.resolve()
            old = by_path.get(str(path))
            if old is not None and old.source == fingerprint(path):
                records.append(old)
                continue
            if old is not None:
                measurement_id = old.id
            else:
                number = 1
                while f"{number:03d}" in used:
                    number += 1
                measurement_id = f"{number:03d}"
                used.add(measurement_id)
            record = read_record(path, measurement_id)
            if old is not None:
                record = record.model_copy(update={"device": old.device, "local_id": old.local_id})
                for event in previous._history:
                    if event.measurement_id == measurement_id:
                        try:
                            record = apply_correction(record, event)
                        except ValueError as exc:
                            raise DomainError(
                                "correction_conflict", str(exc), measurement=measurement_id
                            ) from exc
            records.append(record)
        return cls(
            records,
            history=previous._history if previous else (),
            legacy_history=previous._legacy_history if previous else (),
            reserved_ids=used,
        )

    @property
    def ids(self):
        return tuple(self._records)

    @property
    def records(self):
        return tuple(r.model_copy(deep=True) for r in self._records.values())

    @property
    def history(self):
        return tuple(e.model_copy(deep=True) for e in self._history)

    def record(self, measurement_id: str):
        if not isinstance(measurement_id, str) or measurement_id not in self._records:
            raise DomainError("unknown_id", "Unknown measurement ID.", measurement=measurement_id)
        return self._records[measurement_id].model_copy(deep=True)

    def load(self, measurement_id: str):
        record = self.record(measurement_id)
        if fingerprint(record.source.path) != record.source:
            raise DomainError(
                "stale_source",
                "Source changed; refresh the catalog before loading.",
                measurement=measurement_id,
            )
        if measurement_id not in self._loaded:
            self._loaded[measurement_id] = load_measurement(record)
        # Snapshot metadata cannot be mutated through a cached return value.
        from .model import Measurement

        cached = self._loaded[measurement_id]
        return Measurement(cached.record, cached.values, cached.provenance)

    def select(self, selection: Selection | dict | None = None):
        spec = Selection.model_validate(selection or {})
        ids = self.ids if spec.file_ids == "all" else spec.file_ids
        records = [self.record(i) for i in ids]
        for condition in spec.filters:
            key = condition.field.removeprefix("condition.")
            allowed = {
                "id",
                "sample",
                "order",
                "kind",
                "subtype",
                "device",
                "local_id",
                "filename",
                "tags",
                "alias",
            }
            known_conditions = {k for r in self._records.values() for k in r.conditions}
            known_roles = {"role." + k for r in self._records.values() for k in r.roles}
            if key not in allowed | known_conditions | known_roles:
                raise DomainError("unknown_filter", "Unknown metadata filter field.", field=condition.field)
            records = [r for r in records if _matches(r, condition)]
        selected = {r.id for r in records}
        return Catalog(
            records,
            history=[e for e in self._history if e.measurement_id in selected],
            legacy_history=self._legacy_history,
        )

    def correct(self, file_ids, operation, *, reason="", **parameters):
        ids = (
            self.ids if file_ids == "all" else ((file_ids,) if isinstance(file_ids, str) else tuple(file_ids))
        )
        updates = []
        for measurement_id in dict.fromkeys(ids):
            record = self.record(measurement_id)
            event = Correction(
                measurement_id=measurement_id,
                operation=operation,
                parameters=parameters,
                reason=reason,
                timestamp=datetime.now(timezone.utc).isoformat(),
            ).model_copy(deep=True)
            updates.append((apply_correction(record, event), event))
        # Validate the entire edit before changing any catalog record.
        for record, event in updates:
            self._records[record.id] = record
            self._loaded.pop(record.id, None)
            self._history.append(event)
        return self

    def set_condition(self, file_ids, key, value, unit=None, *, reason=""):
        if unit is None:
            ids = (
                self.ids
                if file_ids == "all"
                else ((file_ids,) if isinstance(file_ids, str) else tuple(file_ids))
            )
            file_ids = ids
            expected = {
                self.record(i).conditions[key].unit
                if key in self.record(i).conditions
                else CONDITION_UNITS.get(key, "a.u.")
                for i in ids
            }
            if len(expected) > 1:
                raise ValueError("An explicit unit is required for conditions with mixed display units.")
            unit = next(iter(expected), CONDITION_UNITS.get(key, "a.u."))
        return self.correct(
            file_ids, "set_condition", key=key, condition=scalar(value, unit).model_dump(), reason=reason
        )

    def set_condition_from_filename(self, file_ids, key, *, token=None, pattern=None, unit="a.u.", reason=""):
        if (token is None) == (pattern is None):
            raise ValueError("Provide exactly one of token or pattern.")
        selected = self.select(
            {
                "file_ids": file_ids
                if file_ids == "all"
                else ([file_ids] if isinstance(file_ids, str) else file_ids)
            }
        )
        updates = []
        for record in selected.records:
            if pattern is not None:
                match = re.search(pattern, Path(record.source.path).stem)
                if match is None or "value" not in match.groupdict():
                    raise ValueError("Pattern must match and contain a named value group.")
                value = match.group("value")
            else:
                value = record.filename_tokens[token]
            value = re.sub(r"^(?:ac|dc|gate)", "", value)
            condition = scalar(value, unit)
            apply_correction(
                record,
                Correction(
                    measurement_id=record.id,
                    operation="set_condition",
                    parameters={"key": key, "condition": condition.model_dump()},
                ),
            )
            updates.append((record.id, condition))
        for measurement_id, value in updates:
            self.set_condition(measurement_id, key, value, reason=reason)
        return self

    def save(self, path=None):
        destination = Path(path) if path is not None else self._path
        if destination is None:
            raise ValueError("An inventory destination is required.")
        destination = destination.resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        history_text = "".join(e.model_dump_json() + "\n" for e in self._history)
        digest = hashlib.sha256(history_text.encode()).hexdigest()[:16]
        history_path = destination.with_name(f"{destination.stem}.history-{digest}.jsonl")
        legacy_path = None
        _atomic_text(history_path, history_text)
        if self._legacy_history:
            legacy_text = "".join(json.dumps(e) + "\n" for e in self._legacy_history)
            digest = hashlib.sha256(legacy_text.encode()).hexdigest()[:16]
            legacy_path = destination.with_name(f"{destination.stem}.legacy-history-{digest}.jsonl")
            _atomic_text(
                legacy_path,
                legacy_text,
            )
        document = InventoryDocument(
            records=self.records,
            history=history_path.name,
            legacy_history=legacy_path.name if legacy_path else None,
            reserved_ids=tuple(sorted(self._reserved_ids)),
        )
        _atomic_text(destination, document.model_dump_json(indent=2))
        self._path = destination
        return destination

    @classmethod
    def open(cls, path):
        path = Path(path).resolve()
        document = InventoryDocument.model_validate_json(path.read_text(encoding="utf-8"))
        if document.version != 2:
            raise DomainError("inventory_version", "Unsupported inventory version.", version=document.version)
        if Path(document.history).name != document.history:
            raise ValueError("History must be a sibling file.")
        history_path = path.parent / document.history
        history = [
            Correction.model_validate_json(line)
            for line in history_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if document.legacy_history and Path(document.legacy_history).name != document.legacy_history:
            raise ValueError("Legacy history must be a sibling file.")
        legacy_path = path.parent / document.legacy_history if document.legacy_history else None
        legacy = (
            [json.loads(line) for line in legacy_path.read_text(encoding="utf-8").splitlines()]
            if legacy_path is not None and legacy_path.exists()
            else []
        )
        return cls(
            document.records,
            history=history,
            path=path,
            legacy_history=legacy,
            reserved_ids=document.reserved_ids,
        )

    @classmethod
    def combine(cls, catalogs: dict[str, Catalog]):
        records, events, legacy = [], [], []
        for device, catalog in catalogs.items():
            for record in catalog.records:
                local = record.local_id or record.id
                new_id = f"{device}:{local}"
                records.append(record.model_copy(update={"id": new_id, "device": device, "local_id": local}))
                events.extend(
                    e.model_copy(update={"measurement_id": new_id})
                    for e in catalog.history
                    if e.measurement_id == record.id
                )
            legacy.extend(catalog._legacy_history)
        return cls(records, history=events, legacy_history=legacy)


def _atomic_text(path, text):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _matches(record, condition):
    key, expected = condition.field, condition.value
    if key in {"id", "sample", "order", "kind", "subtype", "device", "local_id"}:
        actual = getattr(record, key)
    elif key == "filename":
        actual = Path(record.source.path).name
    elif key == "tags":
        actual = record.tags
    elif key == "alias":
        actual = tuple(c.alias for c in record.columns)
    elif key.startswith("role."):
        actual = record.roles.get(key[5:], ())
    else:
        key = key.removeprefix("condition.")
        actual = record.conditions.get(key)
        if actual is None:
            return False
    if condition.op == "in":
        if not isinstance(expected, (list, tuple)):
            raise ValueError("The 'in' filter requires a list.")
        return any(_matches(record, Filter(field=condition.field, value=v)) for v in expected)
    if condition.op == "contains":
        return expected in actual if isinstance(actual, (str, tuple, list)) else False
    if isinstance(actual, ScalarCondition):
        target = scalar(expected, actual.unit)
        other = target.to(actual.unit)
        if condition.op in {"eq", "ne"}:
            matched = values_match(actual.value, other, actual.unit)
            return matched if condition.op == "eq" else not matched
        actual, expected = actual.value, other
    elif isinstance(actual, ColumnCondition):
        raise DomainError(
            "column_condition", "Filter a scalar condition, not sampled column data.", condition=key
        )
    comparisons = {
        "eq": operator.eq,
        "ne": operator.ne,
        "lt": operator.lt,
        "le": operator.le,
        "gt": operator.gt,
        "ge": operator.ge,
    }
    return bool(comparisons[condition.op](actual, expected))
