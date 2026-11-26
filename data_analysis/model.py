"""Authoritative metadata and immutable measurement values (no plotting imports)."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator, model_validator

from .units import PhysUnit, convert


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class ScalarCondition(Model):
    kind: Literal["scalar"] = "scalar"
    value: float = Field(strict=True)
    unit: str = "a.u."
    source: str = "manual"

    @field_validator("unit")
    @classmethod
    def valid_unit(cls, value):
        PhysUnit.from_str(value)
        return value

    def to(self, unit: str) -> float:
        return float(convert(self.value, self.unit, unit))


class ColumnCondition(Model):
    kind: Literal["column"] = "column"
    alias: str = Field(min_length=1)
    unit: str
    source: str = "header"

    @field_validator("unit")
    @classmethod
    def valid_unit(cls, value):
        PhysUnit.from_str(value)
        return value


Condition = Annotated[ScalarCondition | ColumnCondition, Field(discriminator="kind")]


class Column(Model):
    alias: str = Field(min_length=1)
    unit: str = "a.u."
    quantity: str = "unknown"
    signal_kind: str = ""
    source_index: int | None = Field(default=None, ge=0)
    source_header: str = ""
    channel: str = ""
    role: str = ""
    component: str = ""
    harmonic: str = ""
    label: str = ""

    @field_validator("unit")
    @classmethod
    def valid_unit(cls, value):
        PhysUnit.from_str(value)
        return value


class Source(Model):
    path: str
    size: int = 0
    modified_ns: int = 0
    header_hash: str = ""
    parser_version: str = "2"


class MeasurementRecord(Model):
    id: StrictStr = Field(min_length=1)
    source: Source
    sample: str = ""
    order: str = ""
    kind: str = ""
    subtype: str = ""
    device: str = ""
    local_id: str = ""
    columns: tuple[Column, ...] = Field(min_length=1)
    conditions: dict[str, Condition] = Field(default_factory=dict)
    roles: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    tags: tuple[str, ...] = ()
    filename_tokens: tuple[str, ...] = ()
    sidecar: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def references_exist(self):
        aliases = [c.alias for c in self.columns]
        if len(set(aliases)) != len(aliases):
            raise ValueError("Column aliases must be unique within a measurement.")
        for role, refs in self.roles.items():
            if len(set(refs)) != len(refs):
                raise ValueError(f"Role {role!r} contains duplicate columns.")
            if set(refs) - set(aliases):
                raise ValueError(f"Role {role!r} refers to unknown columns.")
        for condition in self.conditions.values():
            if isinstance(condition, ColumnCondition) and condition.alias not in aliases:
                raise ValueError(f"Unknown condition column {condition.alias!r}.")
            if isinstance(condition, ColumnCondition):
                convert(1.0, condition.unit, self.column(condition.alias).unit)
        return self

    def column(self, alias: str) -> Column:
        for column in self.columns:
            if column.alias == alias:
                return column
        raise DomainError(
            "missing_column",
            f"Unknown column {alias!r}.",
            measurement=self.id,
            column=alias,
            available=[c.alias for c in self.columns],
        )

    def scalar(self, key: str) -> ScalarCondition:
        value = self.conditions.get(key)
        if not isinstance(value, ScalarCondition):
            raise DomainError(
                "missing_condition",
                f"A scalar {key!r} condition is required.",
                measurement=self.id,
                condition=key,
            )
        return value


class Diagnostic(Model):
    code: str
    message: str
    context: dict[str, Any] = Field(default_factory=dict)


class DomainError(ValueError):
    def __init__(self, code: str, message: str, **context):
        super().__init__(message)
        self.diagnostic = Diagnostic(code=code, message=message, context=context)


class Provenance(Model):
    operation: str
    measurement_ids: tuple[str, ...]
    parameters: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class Measurement:
    """Snapshot. Owns read-only arrays; transformations return new snapshots."""

    record: MeasurementRecord
    values: Any
    provenance: tuple[Provenance, ...] = ()

    def __post_init__(self):
        arrays = {}
        for column in self.record.columns:
            if column.alias not in self.values:
                raise DomainError("missing_data", "Column values are missing.", column=column.alias)
            array = np.array(self.values[column.alias], dtype=float, copy=True)
            if array.ndim != 1:
                raise ValueError("Measurement columns must be one dimensional.")
            # A bytes backing store prevents callers re-enabling write access.
            arrays[column.alias] = np.frombuffer(array.tobytes(), dtype=float)
        if len({len(a) for a in arrays.values()}) > 1:
            raise ValueError("All measurement columns must have the same length.")
        object.__setattr__(self, "record", self.record.model_copy(deep=True))
        object.__setattr__(self, "values", MappingProxyType(arrays))

    def __getitem__(self, alias: str) -> np.ndarray:
        self.record.column(alias)
        return self.values[alias]

    def column_values(self, alias: str, unit: str | None = None) -> np.ndarray:
        column = self.record.column(alias)
        return self[alias] if unit is None else convert(self[alias], column.unit, unit)

    def with_column(self, column: Column, values, provenance: Provenance) -> Measurement:
        if any(c.alias == column.alias for c in self.record.columns):
            raise DomainError("duplicate_column", "Choose a new result alias.", column=column.alias)
        data = dict(self.values)
        data[column.alias] = values
        record = MeasurementRecord.model_validate(
            {**self.record.model_dump(), "columns": (*self.record.columns, column)}
        )
        return Measurement(record, data, self.provenance + (provenance,))

    def take(self, positions, provenance: Provenance) -> Measurement:
        return Measurement(
            self.record, {k: v[positions] for k, v in self.values.items()}, self.provenance + (provenance,)
        )


class TableResult(Model):
    name: str
    measurement_id: str | None = None
    columns: dict[str, str]
    rows: tuple[dict[str, Any], ...]


class Filter(Model):
    field: str
    op: Literal["eq", "ne", "lt", "le", "gt", "ge", "contains", "in"] = "eq"
    value: str | float | tuple[str | float, ...] | ScalarCondition


class Selection(Model):
    file_ids: tuple[StrictStr, ...] | Literal["all"] = "all"
    filters: tuple[Filter, ...] = ()

    @field_validator("file_ids")
    @classmethod
    def unique_ids(cls, value):
        if value != "all" and len(set(value)) != len(value):
            raise ValueError("Measurement IDs must be unique.")
        return value
