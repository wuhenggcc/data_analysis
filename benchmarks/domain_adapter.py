"""Small domain intent schema compiled deterministically into package workflows."""

from __future__ import annotations

from typing import Literal
from data_analysis.model import Model


class Intent(Model):
    decision: Literal["plot", "clarify"]
    mode: (
        Literal["iv", "absolute_iv", "dvdi_map", "voltage_map", "components", "component_resistance", "phase"]
        | None
    ) = None
    files: tuple[str, ...] = ()
    signals: tuple[str, ...] = ()
    x: str | None = None
    xunit: str | None = None
    yunit: str | None = None
    value_unit: str | None = None
    clim: tuple[float, float] | None = None
    cmap: str | None = None
    question: str | None = None


def intent_from_previous(workflow):
    plot = workflow["plots"][0]
    derivative = next((s for s in workflow.get("steps", []) if s["operation"] == "derivative"), None)
    return {
        "decision": "plot",
        "mode": "dvdi_map" if derivative else "voltage_map",
        "files": workflow["selection"]["file_ids"],
        "signals": [derivative["y"] if derivative else plot["traces"][0]["y"]],
        "x": plot["traces"][0]["x"],
        "xunit": plot["mapping"]["base_unit"],
        "yunit": plot["mapping"]["source_unit"],
        "value_unit": plot["mapping"]["value_unit"],
        "clim": plot["mapping"].get("clim"),
        "cmap": plot.get("cmap", "rainbow"),
    }


def compile_intent(intent, catalog, previous=None):
    if previous:
        merged = intent_from_previous(previous)
        merged.update(intent.model_dump(exclude_unset=True))
        intent = Intent.model_validate(merged)
    if intent.decision == "clarify":
        if not intent.question:
            raise ValueError("Ask a specific clarification question.")
        return {"decision": "clarify", "question": intent.question}
    if not intent.files or not intent.signals or intent.mode is None:
        raise ValueError("A plot requires mode, files and measured signal aliases.")
    records = [catalog.record(i) for i in intent.files]
    for record in records:
        for alias in intent.signals:
            record.column(alias)
    mode = intent.mode
    is_map = mode in {"dvdi_map", "voltage_map"}
    if intent.x:
        x = intent.x
    elif mode in {"components", "component_resistance", "phase"}:
        x = records[0].conditions["field_measured"].alias
    else:
        sources = records[0].roles.get("source", ())
        if len(sources) != 1:
            raise ValueError("Select an unambiguous current source.")
        x = sources[0]
    steps = []
    ys = list(intent.signals)
    if is_map:
        if len(ys) != 1:
            raise ValueError("A map requires one voltage channel.")
        steps.append({"operation": "outward_sweep", "column": x, "deduplicate": "first"})
        if mode == "dvdi_map":
            steps.append({"operation": "derivative", "x": x, "y": ys[0], "result": "derived_dvdi"})
            ys = ["derived_dvdi"]
    elif mode == "component_resistance":
        for alias in ys:
            steps.append(
                {
                    "operation": "resistance",
                    "voltage": alias,
                    "current": {"kind": "condition", "key": "current"},
                    "result": "r_" + alias,
                }
            )
        ys = ["r_" + alias for alias in ys]
    elif mode == "phase":
        grouped = {}
        for alias in ys:
            column = records[0].column(alias)
            grouped.setdefault((column.channel, column.harmonic), {})[column.component] = alias
        ys = []
        for (channel, harmonic), pair in grouped.items():
            if set(pair) != {"x", "y"}:
                raise ValueError("A phase requires both X and Y for each harmonic.")
            stem = f"v{channel}{harmonic}"
            steps.append(
                {
                    "operation": "ac_polar",
                    "x": pair["x"],
                    "y": pair["y"],
                    "magnitude": stem + "_R",
                    "phase": stem + "_phase",
                }
            )
            ys.append(stem + "_phase")
    plot = {
        "id": "requested",
        "kind": "map" if is_map else "absolute_iv" if mode == "absolute_iv" else "line",
        "traces": [{"measurement_id": i, "x": x, "y": y, "label": y} for i in intent.files for y in ys],
    }
    if is_map:
        plot["mapping"] = {
            "base": "field",
            "base_unit": intent.xunit,
            "source_unit": intent.yunit,
            "value_unit": intent.value_unit,
            "clim": intent.clim,
        }
        if intent.cmap:
            plot["cmap"] = intent.cmap
    else:
        plot.update(xunit=intent.xunit, yunit=intent.yunit)
    return {
        "decision": "plot",
        "workflow": {"selection": {"file_ids": intent.files}, "steps": steps, "plots": [plot]},
    }


def prompt(catalog):
    import json
    from data_analysis.api import describe_data

    metadata = describe_data(catalog, limit=100)
    # This compact, fixed metadata is identical for all cases and both models.
    records = []
    for r in metadata["measurements"]:
        records.append({k: r[k] for k in ("id", "filename", "conditions", "roles", "columns")})
    return (
        """Translate the user's plotting request into a compact domain intent JSON object.
Available modes:
iv = ordinary current/voltage plot.
absolute_iv = overlay positive and negative IV branches using BOTH |I| and |V|. This is plotting, NOT extracting Ic, so no threshold is needed.
dvdi_map = outward-branch dV/dI field/current map; the host selects outward branches, deduplicates repeated current points keeping first, then differentiates.
voltage_map = outward field/current map colored by voltage, with no derivative.
components = overlay the requested raw FH/SH voltage signals versus measured field.
component_resistance = divide each selected voltage by the verified AC current condition, then plot versus measured field.
phase = atan2(Y,X) in degrees for the selected harmonic pairs; include both X and Y signal aliases for each requested harmonic.
files must contain exactly the requested file IDs. signals are existing voltage aliases, NOT names of derived data. x can be omitted: host uses current for IV/maps and measured field for RH. FH has harmonic empty; SH has harmonic sh. Do not confuse FH Y and SH X.
For IV/RH xunit and yunit are the display-axis units. For maps xunit=field unit, yunit=current unit, value_unit=color unit. clim is [min,max] in value_unit. Omit unspecified options.
decision=clarify with a specific question when a channel or Ic extraction criterion is missing, a file/alias does not exist, or requested physical units are incompatible. Extracting Ic DOES require a supplied criterion; plotting IV branches does NOT.
For a follow-up, previous_validated_intent is the saved plot state; preserve it and change only requested fields. Output the COMPLETE revised intent.
Dataset:\n"""
        + json.dumps(records, separators=(",", ":"))
        + "\nJSON schema:\n"
        + json.dumps(Intent.model_json_schema(), separators=(",", ":"))
    )


def grounded_schema(catalog):
    """Constrain identifiers to catalog metadata, without inspecting task text."""
    schema = Intent.model_json_schema()
    properties = schema["properties"]
    properties["files"].update(items={"type": "string", "enum": list(catalog.ids)}, maxItems=len(catalog.ids))
    voltages = sorted({c.alias for r in catalog.records for c in r.columns if c.quantity == "voltage"})
    properties["signals"].update(items={"type": "string", "enum": voltages}, maxItems=len(voltages))
    axes = sorted({c.alias for r in catalog.records for c in r.columns if c.quantity in {"current", "field"}})
    properties["x"]["anyOf"][0]["enum"] = axes
    return schema


def grounded_prompt(catalog):
    """Use the same candidates and intent compiler with less irrelevant metadata."""
    import json

    records = []
    for record in catalog.records:
        signals = [
            {
                "alias": c.alias,
                "unit": c.unit,
                "channel": c.channel,
                "component": c.component,
                "harmonic": c.harmonic or "FH/DC",
            }
            for c in record.columns
            if c.quantity == "voltage"
        ]
        records.append(
            {
                "id": record.id,
                "type": record.subtype,
                "current_source": list(record.roles.get("source", ())),
                "measured_field": list(record.roles.get("field_measured", ())),
                "signals": signals,
                "conditions": {
                    k: v.model_dump(include={"kind", "value", "unit"})
                    for k, v in record.conditions.items()
                    if v.kind == "scalar"
                },
            }
        )
    instructions = prompt(catalog).partition("Dataset:\n")[0]
    return (
        instructions
        + "Convert compatible display units automatically; A to uA, V to uV and T to mT require no clarification. "
        + "Select ONLY the requested voltage signals; current is the independent axis and never belongs in signals.\n"
        + "Dataset:\n"
        + json.dumps(records, separators=(",", ":"))
        + "\nJSON schema:\n"
        + json.dumps(grounded_schema(catalog), separators=(",", ":"))
    )
