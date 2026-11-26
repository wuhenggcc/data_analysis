"""Raw data and Meas_GUI parsing. No catalog or renderer dependency."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..model import (
    Column,
    ColumnCondition,
    DomainError,
    Measurement,
    MeasurementRecord,
    ScalarCondition,
    Source,
)
from ..units import PhysNum, PhysScalar, convert, quantity, scaled_unit
from .filenames import FilenameParser
from .headers import parse_header_columns

PARSER_VERSION = "2"


def fingerprint(path: str | Path) -> Source:
    path = Path(path).resolve()
    stat = path.stat()
    with path.open("rb") as stream:
        header = stream.readline()
    sidecar = path.with_suffix(".json")
    digest = hashlib.sha256(header + (sidecar.read_bytes() if sidecar.exists() else b"")).hexdigest()
    return Source(
        path=str(path),
        size=stat.st_size,
        modified_ns=stat.st_mtime_ns,
        header_hash=digest,
        parser_version=PARSER_VERSION,
    )


def scalar(value, unit="a.u.", source="manual") -> ScalarCondition:
    """Parse a quantity at a boundary; internal values always have explicit units."""
    if isinstance(value, ScalarCondition):
        return value.model_copy(update={"source": source})
    if isinstance(value, PhysScalar):
        return ScalarCondition(value=value.value, unit=str(value.unit), source=source)
    if isinstance(value, str):
        try:
            parsed = PhysScalar.from_str(value)
            if unit and unit != "a.u.":
                convert(1.0, str(parsed.unit), unit)
            return ScalarCondition(value=parsed.value, unit=str(parsed.unit), source=source)
        except ValueError:
            # Prefix-only numbers use the supplied unit. Complete compatible
            # quantities take precedence: '1T' is tesla, not a tera multiplier.
            number = PhysNum.from_str(value)
            combined = scaled_unit(unit or "a.u.", number.scale)
            return ScalarCondition(value=number.value, unit=combined, source=source)
    return ScalarCondition(value=float(value), unit=unit or "a.u.", source=source)


def read_record(path: str | Path, measurement_id: str) -> MeasurementRecord:
    path = Path(path).resolve()
    with path.open(encoding="utf-8-sig") as stream:
        headers = parse_header_columns(_headers(stream.readline()))
    parser = FilenameParser()
    tokens = path.stem.split("_")
    sample, order, subtype = (tokens + ["", "", ""])[:3]
    kind = parser._parse_curve_type(subtype)
    columns = tuple(
        Column(
            alias=c.alias,
            unit=c.unit or ("s" if c.kind == "time" else "a.u."),
            quantity=quantity(c.unit or ("s" if c.kind == "time" else "a.u.")),
            signal_kind=c.kind,
            source_index=c.idx,
            source_header=c.raw,
            channel=c.channel,
            role=c.role,
            component=c.component,
            harmonic=c.harmonic,
        )
        for c in headers
    )
    conditions = {}
    for key, info in parser._build_conditions(tokens, headers).items():
        if info.kind == "scalar":
            conditions[key] = scalar(info.value, info.unit, info.source)
        else:
            col = next(c for c in columns if c.alias == info.alias)
            conditions[key] = ColumnCondition(alias=info.alias, unit=col.unit, source=info.source)
    # Frequency was previously available only through manual extraction.
    for token in tokens[3:]:
        if token.endswith("Hz"):
            conditions["frequency"] = scalar(token, source="filename")
    roles = parser._build_roles(tokens, headers, kind)
    if kind == "VI":
        voltage_sources = [c.alias for c in columns if c.signal_kind == "voltage_source" and c.role == "set"]
        current_outputs = [c.alias for c in columns if c.signal_kind == "current_source" and c.role == "ret"]
        if voltage_sources:
            roles["source"] = voltage_sources
        if current_outputs:
            roles["measures"] = current_outputs
    if any(c.alias == "time" and c.signal_kind == "time" for c in columns) and not any(
        c.alias == "etime" for c in columns
    ):
        time_col = next(c for c in columns if c.alias == "time")
        if quantity(time_col.unit) != "time":
            raise DomainError("invalid_timestamp", "Timestamp must have a time unit.", path=str(path))
        columns += (Column(alias="etime", unit=time_col.unit, quantity="time", label="Elapsed time"),)
        roles["time"] = list(roles.get("time", [])) + ["etime"]
    sidecar_path = path.with_suffix(".json")
    sidecar = {}
    if sidecar_path.exists():
        try:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8-sig"))
            if not isinstance(sidecar, dict):
                raise ValueError("Sidecar must contain an object.")
        except (ValueError, OSError) as exc:
            raise DomainError("invalid_sidecar", str(exc), path=str(sidecar_path)) from exc
    return MeasurementRecord(
        id=measurement_id,
        source=fingerprint(path),
        sample=sample,
        order=order,
        kind=kind,
        subtype=subtype,
        columns=columns,
        conditions=conditions,
        roles={k: tuple(v) for k, v in roles.items()},
        tags=tuple(t for t in tokens[3:] if parser._parse_signal_token(t) is None),
        filename_tokens=tuple(tokens),
        sidecar=sidecar,
    )


def load_measurement(record: MeasurementRecord) -> Measurement:
    path = Path(record.source.path)
    try:
        with path.open(encoding="utf-8-sig") as stream:
            header = _headers(stream.readline())
            rows = []
            for line_number, line in enumerate(stream, 2):
                if not line.strip():
                    continue
                cells = line.rstrip("\r\n").split("\t")
                if len(cells) > len(header) and all(not cell.strip() for cell in cells[len(header) :]):
                    cells = cells[: len(header)]
                if len(cells) != len(header):
                    raise ValueError(f"Line {line_number}: expected {len(header)} cells, got {len(cells)}.")
                rows.append([float(cell) if cell.strip() else np.nan for cell in cells])
        data = np.asarray(rows, dtype=float).reshape((-1, len(header)))
        values = {c.alias: data[:, c.source_index] for c in record.columns if c.source_index is not None}
        for column in record.columns:
            if column.source_index is None:
                if column.alias == "etime" and "time" in values:
                    values["etime"] = values["time"] - values["time"][0] if len(data) else np.array([])
                else:
                    raise ValueError(f"No source for column {column.alias!r}.")
        return Measurement(record, values)
    except (OSError, ValueError, IndexError) as exc:
        raise DomainError("read_error", str(exc), measurement=record.id, path=str(path)) from exc


__all__ = ["read_record", "load_measurement", "fingerprint", "scalar"]


def _headers(line):
    cells = line.rstrip("\r\n").split("\t")
    while cells and not cells[-1].strip():
        cells.pop()
    if not cells:
        raise ValueError("A nonempty column header is required.")
    return cells
