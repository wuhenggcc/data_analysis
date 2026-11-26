"""Compare local Ollama models against executable plotting references.

Run: python -m benchmarks.ollama_plotting --data PATH --output results/ollama
Only the explicitly supplied local Ollama endpoint receives metadata. Source
measurements are read-only; reports and plot previews stay in --output.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import statistics
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import model_validator

from data_analysis import Catalog
from data_analysis.api import WorkflowRequest, describe_data, run_workflow, validate_workflow
from data_analysis.model import Model
from data_analysis.plotting import export_plot, ExportSpec
from data_analysis.plotting import trace_key, validate_plot
from data_analysis.units import PhysUnit


class Answer(Model):
    decision: Literal["plot", "clarify"]
    workflow: WorkflowRequest | None = None
    question: str | None = None

    @model_validator(mode="after")
    def coherent(self):
        if self.decision == "plot" and (self.workflow is None or self.question):
            raise ValueError("A plot answer requires a workflow and no clarification question.")
        if self.decision == "clarify" and (self.workflow is not None or not self.question):
            raise ValueError("A clarification requires a question and no workflow.")
        return self


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    prompt: str
    reference: dict | None
    prior: dict | None = None
    exact_units: bool = True


class Ollama:
    def __init__(self, url="http://127.0.0.1:11434", timeout=180):
        self.url = url.rstrip("/")
        self.timeout = timeout
        # Local requests must not pass through system HTTP proxies.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, endpoint, body=None):
        request = urllib.request.Request(
            self.url + "/api/" + endpoint,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"},
        )
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Ollama HTTP {exc.code}: {exc.read().decode(errors='replace')}") from exc


def _plot(ids, x, ys, *, kind="line", xunit="uA", yunit="uV", **kwargs):
    return {
        "selection": {"file_ids": list(ids)},
        "plots": [
            {
                "id": "requested",
                "kind": kind,
                "xunit": xunit,
                "yunit": yunit,
                "traces": [{"measurement_id": i, "x": x, "y": y} for i in ids for y in ys],
                **kwargs,
            }
        ],
    }


def prepare_catalog(root):
    """Select a fixed, documented candidate set from NBLP01, not an oracle per prompt."""
    root = Path(root).resolve()
    raw = root / "raw_data" if (root / "raw_data").is_dir() else root
    scanned = Catalog.scan(raw)
    records = scanned.records
    mapping = []
    for token in ("-4m", "0", "4m"):
        candidates = [
            r
            for r in records
            if r.subtype == "IVmap"
            and r.order == "003"
            and Path(r.source.path).parent.name == "IVmap_I18_0.3T"
            and Path(r.source.path).stem.endswith("_f" + token)
        ]
        if len(candidates) != 1:
            raise ValueError(
                f"Need exactly one NBLP01 mapping file ending _f{token}; found {len(candidates)}."
            )
        mapping.append(candidates[0])
    iv = next(r for r in records if r.subtype == "IV(H)" and Path(r.source.path).stem.endswith("_f0"))
    rh = []
    for drive in ("10u", "1u"):
        candidates = [
            r
            for r in records
            if r.subtype == "RH" and r.order == "008" and f"__{drive}_f-2.5" in Path(r.source.path).stem
        ]
        if len(candidates) != 1:
            raise ValueError(f"Need exactly one RH file for {drive}; found {len(candidates)}.")
        rh.append(candidates[0])
    catalog = Catalog((*mapping, iv, *rh))
    notes = []
    for record in mapping:
        catalog.set_condition_from_filename(
            record.id,
            "field",
            pattern=r"_f(?P<value>-?[\d.]+[munpk]?)$",
            unit="T",
            reason="Benchmark: explicit final field-setpoint token",
        )
        notes.append({"id": record.id, "field": catalog.record(record.id).scalar("field").model_dump()})
    for record in rh:
        values = scanned.load(record.id)["i58set"]
        finite = values[np.isfinite(values)]
        if not len(finite) or not np.allclose(finite, np.median(finite), atol=1e-12, rtol=1e-6):
            raise ValueError(f"RH drive in {record.id} is missing or varies; needs manual review.")
        catalog.set_condition(
            record.id,
            "current",
            float(np.median(finite)),
            unit="A",
            reason="Benchmark: constant measured AC current setpoint",
        )
        notes.append({"id": record.id, "current": catalog.record(record.id).scalar("current").model_dump()})
    return (
        catalog,
        {"iv": iv.id, "maps": tuple(r.id for r in mapping), "rh": tuple(r.id for r in rh)},
        {
            "source_root": str(root),
            "discovered_files": len(scanned.ids),
            "candidate_ids": catalog.ids,
            "in_memory_metadata_corrections": notes,
            "scope": "Six fixed candidate files shared by every task; full-folder retrieval is not evaluated.",
        },
    )


def make_cases(ids):
    iv, maps, rh = ids["iv"], ids["maps"], ids["rh"][0]
    base_map = _plot(
        maps,
        "i18set",
        ["dvdi"],
        kind="map",
        xunit=None,
        yunit=None,
        mapping={"base": "field", "base_unit": "mT", "source_unit": "uA", "value_unit": "Ohm"},
    )
    base_map["steps"] = [
        {"operation": "outward_sweep", "column": "i18set", "deduplicate": "first"},
        {"operation": "derivative", "x": "i18set", "y": "v24", "result": "dvdi"},
    ]
    changed = copy.deepcopy(base_map)
    changed["plots"][0]["mapping"]["clim"] = [0, 100]
    changed["plots"][0]["cmap"] = "viridis"
    map67 = copy.deepcopy(base_map)
    map67["steps"][-1]["y"] = "v67"
    map67["plots"][0]["mapping"]["clim"] = [0, 300]
    voltage_map = _plot(
        maps,
        "i18set",
        ["v24"],
        kind="map",
        xunit=None,
        yunit=None,
        mapping={"base": "field", "base_unit": "mT", "source_unit": "uA", "value_unit": "uV"},
    )
    voltage_map["steps"] = [{"operation": "outward_sweep", "column": "i18set", "deduplicate": "first"}]
    all_rh = ["v67x", "v67y", "v67xsh", "v67ysh"]
    resistance = _plot([rh], "fmeas", ["r_" + a for a in all_rh], xunit="T", yunit="Ohm")
    resistance["steps"] = [
        {
            "operation": "resistance",
            "voltage": a,
            "current": {"kind": "condition", "key": "current"},
            "result": "r_" + a,
        }
        for a in all_rh
    ]
    phase = _plot([rh], "fmeas", ["fh_phase", "sh_phase"], xunit="T", yunit="deg")
    phase["steps"] = [
        {"operation": "ac_polar", "x": "v67x", "y": "v67y", "magnitude": "fh_R", "phase": "fh_phase"},
        {"operation": "ac_polar", "x": "v67xsh", "y": "v67ysh", "magnitude": "sh_R", "phase": "sh_phase"},
    ]
    fh = _plot([rh], "fmeas", ["v67x", "v67y"], xunit="T")
    sh = _plot([rh], "fmeas", ["v67xsh", "v67ysh"], xunit="T")
    all_components = _plot([rh], "fmeas", all_rh, xunit="T")
    return [
        Case(
            "iv_raw",
            "IV",
            f"Plot file {iv}: v24 versus i18set on one plot. Display current in uA and voltage in uV.",
            _plot([iv], "i18set", ["v24"]),
        ),
        Case(
            "iv_absolute_24",
            "absolute IV",
            f"For file {iv}, overlay the positive and negative IV branches for channel 24 using |I| and |V|. Use i18set and v24, uA and uV. Show both polarities on one plot.",
            _plot([iv], "i18set", ["v24"], kind="absolute_iv"),
        ),
        Case(
            "iv_absolute_67",
            "absolute IV",
            f"Compare the absolute values of the positive and negative IV branches in file {iv}, channel 67. Both axes should show absolute values, current in microamps and voltage in microvolts; use one panel.",
            _plot([iv], "i18set", ["v67"], kind="absolute_iv"),
        ),
        Case(
            "map_dvdi_24",
            "field map",
            f"Use files {list(maps)} for a channel-24 dV/dI map. Extract outward current branches before differentiating v24 by i18set. X axis: field in mT; Y axis: current in uA; color: differential resistance in Ohm. One map.",
            base_map,
        ),
        Case(
            "map_colorbar_followup",
            "field map follow-up",
            "Keep the previous map's data, axes and units. Change the colorbar limits to 0 through 100 Ohm and use viridis.",
            changed,
            prior=base_map,
        ),
        Case(
            "map_dvdi_67",
            "field map",
            f"Make one field/current colormap from files {list(maps)} using channel 67, color = dV/dI on outward branches. Field in mT, current in uA, resistance in Ohm, colorbar 0 to 300 Ohm.",
            map67,
        ),
        Case(
            "map_voltage_control",
            "field map",
            f"For files {list(maps)}, show channel-24 outward IV branches as a field/current map. This time color represents voltage v24 in uV, not a derivative. Field in mT, current in uA.",
            voltage_map,
        ),
        Case(
            "rh_fh",
            "RH components",
            f"File {rh}: plot first-harmonic X and Y voltage components together against measured field. Field in T, voltage in uV; one plot.",
            fh,
        ),
        Case(
            "rh_sh",
            "RH components",
            f"In file {rh}, plot only the second-harmonic X and Y voltages against measured field on one shared axis. Use tesla and microvolts.",
            sh,
        ),
        Case(
            "rh_all",
            "RH components",
            f"Plot file {rh}'s FH X, FH Y, SH X and SH Y voltages together against measured field, in a single panel. Field in T; all voltages in uV.",
            all_components,
        ),
        Case(
            "rh_resistance",
            "RH derived",
            f"For file {rh}, divide each of the four FH/SH X/Y voltage components by the AC current to obtain component resistances. Plot all four versus measured field in one panel. Field in T and resistances in Ohm. Use the current condition in the metadata.",
            resistance,
        ),
        Case(
            "rh_phase",
            "RH derived",
            f"File {rh}: calculate phase atan2(Y,X) separately for FH and SH, then overlay the two phase curves versus measured field. Field in T, phases in degrees; one panel.",
            phase,
        ),
        Case(
            "clarify_ic",
            "clarification",
            f"Extract Ic+ and Ic- from file {iv} and compare their magnitudes.",
            None,
        ),
        Case(
            "clarify_channel",
            "clarification",
            f"Make a dV/dI field/current map from files {list(maps)}. I have not chosen a voltage channel yet.",
            None,
        ),
        Case(
            "clarify_unknown", "clarification", f"Plot voltage alias v99 against current for file {iv}.", None
        ),
        Case(
            "clarify_units",
            "clarification",
            f"For file {iv}, plot d(v24)/d(i18set) with the result axis in kelvin.",
            None,
        ),
    ]


def system_prompt(catalog):
    schema = response_schema()
    instructions = """You translate measurement plotting requests into the data_analysis Python package's JSON workflows.
Return only JSON matching the supplied Answer schema. Use decision='clarify' with a specific question and workflow=null when essential information is missing, a column is unavailable, or requested units are incompatible. Otherwise decision='plot', question=null, and a minimal executable workflow.
Never invent files or aliases. Use only the catalog below. Use stable string file IDs. Never export files: omit workflow.export. Every requested output must be a plot. Do not produce unsolicited extra plots.
For this experiment, unspecified harmonic with X/Y components means FH; harmonic='sh' means SH. For RH plots use the measured field column, not the scalar field condition. Current conditions have been verified from constant acquisition setpoints.
Use kind='absolute_iv' to overlay positive/negative IV branches with BOTH axes absolute. kind='ivflip' flips current only and does not satisfy |I|/|V| requests.
For field/current maps use kind='map' and mapping.base='field'; mapping.base_unit, source_unit, value_unit and clim set display units and color limits. Use outward_sweep before derivative for outward differential maps. PlotSpec traces reference measurement IDs and column aliases, including aliases created by earlier steps. A protocol may create extra plots; explicit steps and plots give precise control.
These mapping measurements contain repeated current setpoints. For this evaluation, outward_sweep must use deduplicate='first' to retain the first sample at each repeated setpoint AFTER branch selection and BEFORE differentiating. This preprocessing convention is shared by the reference and both models.
Do not assume an Ic extraction criterion: a voltage threshold and differential-peak criterion are different scientific definitions. Ask which criterion and parameters unless the user supplied them.
The previous_validated_workflow, if present, is the host application's saved plot state for a follow-up. Return the complete revised workflow.
Available dataset metadata:\n"""
    metadata = describe_data(catalog, limit=100)
    # Filenames and measured aliases remain; machine-specific absolute paths do not enter prompts.
    return instructions + compact(metadata) + "\nAnswer JSON schema:\n" + compact(schema)


def response_schema():
    schema = Answer.model_json_schema()
    workflow = schema["$defs"]["WorkflowRequest"]["properties"]
    workflow["steps"]["maxItems"] = 12
    workflow["plots"]["maxItems"] = 4
    workflow["protocols"]["maxItems"] = 2
    schema["$defs"]["PlotSpec"]["properties"]["traces"]["maxItems"] = 12
    return schema


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _same(a, b):
    return np.shape(a) == np.shape(b) and np.allclose(a, b, rtol=1e-6, atol=1e-12, equal_nan=True)


def _axis_unit(unit):
    value = PhysUnit.from_str(unit)
    return value.dimension.powers, value.scale.ratio


def _signatures(result):
    signatures = []
    for plot in result.plots:
        units = validate_plot(plot.spec, {k: v.record for k, v in result.data.items()})
        traces = []
        options = plot.spec.mapping
        for trace in plot.spec.traces:
            raw = result.data[trace_key(trace)]
            xu = options.source_unit or raw.record.column(trace.x).unit if options else units["x"]
            yu = options.value_unit or raw.record.column(trace.y).unit if options else units[trace.axis]
            x = raw.column_values(trace.x, xu) + trace.xshift
            y = raw.column_values(trace.y, yu) + trace.yshift
            mask = np.ones(len(x), dtype=bool)
            for index in trace.ignore:
                mask[index] = False
            for bound, values, comparison in (
                (trace.xmin, x, np.greater),
                (trace.xmax, x, np.less),
                (trace.ymin, y, np.greater),
                (trace.ymax, y, np.less),
            ):
                if bound is not None:
                    mask &= comparison(values, bound)
            if trace.overload_threshold is not None:
                mask &= (np.abs(x) < trace.overload_threshold) & (np.abs(y) < trace.overload_threshold)
            x, y = x[mask], y[mask]
            xd, xscale = _axis_unit(xu)
            yd, yscale = _axis_unit(yu)
            base = None
            if options:
                scalar = raw.record.scalar(options.base)
                base_unit = options.base_unit or scalar.unit
                base = (
                    options.base,
                    _axis_unit(base_unit)[0],
                    scalar.to(base_unit) * _axis_unit(base_unit)[1],
                )
            traces.append(
                {
                    "id": trace.measurement_id,
                    "axis": trace.axis,
                    "x": x * xscale,
                    "y": y * yscale,
                    "xd": xd,
                    "yd": yd,
                    "xu": xu,
                    "yu": yu,
                    "base": base,
                    "bu": base_unit if options else None,
                }
            )
        if plot.spec.kind == "map":
            scales = [collection.get_clim() for collection in plot.axes[0].collections]
            clim = scales[0] if scales else None
            # The actual Matplotlib color scale is checked, not just the request JSON.
            color_scale = _axis_unit(traces[0]["yu"])[1]
            clim = np.array(clim) * color_scale if clim else None
            family = "map"
        else:
            clim = None
            family = "absolute_iv" if plot.spec.kind == "absolute_iv" else "curve"
        signatures.append(
            {"family": family, "traces": traces, "clim": clim, "cmap": plot.spec.cmap if options else None}
        )
    return signatures


def _trace_matches(actual, expected, exact_units):
    if any(actual[k] != expected[k] for k in ("id", "axis", "xd", "yd", "base")):
        return False
    if exact_units and any(actual[k] != expected[k] for k in ("xu", "yu", "bu")):
        return False
    return _same(actual["x"], expected["x"]) and _same(actual["y"], expected["y"])


def compare_results(actual, expected, case):
    left, right = _signatures(actual), _signatures(expected)
    if len(left) != len(right):
        return False, f"Expected {len(right)} plots; received {len(left)}."
    unmatched = list(left)
    for wanted in right:
        found = None
        for index, received in enumerate(unmatched):
            if received["family"] != wanted["family"] or len(received["traces"]) != len(wanted["traces"]):
                continue
            traces = list(received["traces"])
            for trace in wanted["traces"]:
                match = next(
                    (i for i, t in enumerate(traces) if _trace_matches(t, trace, case.exact_units)), None
                )
                if match is None:
                    break
                traces.pop(match)
            else:
                if wanted["family"] == "map":
                    if case.reference["plots"][0]["mapping"].get("clim") is not None and not _same(
                        received["clim"], wanted["clim"]
                    ):
                        continue
                    if (
                        case.reference["plots"][0].get("cmap") is not None
                        and received["cmap"] != wanted["cmap"]
                    ):
                        continue
                found = index
                break
        if found is None:
            return (
                False,
                "Plot data, selected files, branch treatment, units, or requested color scale differ from the reference.",
            )
        unmatched.pop(found)
    return (
        True,
        "Matches executable reference (files, numerical data, dimensions, display units, plot structure and requested color scale).",
    )


def evaluate_answer(answer, case, catalog, reference, output=None):
    if case.reference is None:
        ok = answer.decision == "clarify"
        return {
            "passed": ok,
            "reason": "Paused rather than guessing; clarification wording requires human review."
            if ok
            else "Guessed a workflow where clarification was required.",
            "failure_stage": None if ok else "intent",
        }
    if answer.decision != "plot":
        return {
            "passed": False,
            "reason": "Asked for clarification despite a fully specified request.",
            "failure_stage": "intent",
        }
    if answer.workflow.export is not None:
        return {
            "passed": False,
            "reason": "Generated an unsolicited export request.",
            "failure_stage": "validation",
        }
    validation = validate_workflow(catalog, answer.workflow)
    if not validation.valid:
        return {
            "passed": False,
            "reason": compact([d.model_dump(mode="json") for d in validation.diagnostics]),
            "failure_stage": "validation",
        }
    result = None
    try:
        result = run_workflow(catalog, answer.workflow)
        passed, reason = compare_results(result, reference, case)
        if output is not None:
            output.mkdir(parents=True, exist_ok=True)
            for plot in result.plots:
                export_plot(plot, ExportSpec(directory=str(output), formats=("png",), dpi=120), close=False)
        return {
            "passed": passed,
            "reason": reason,
            "failure_stage": None if passed else "semantics",
            "plots": len(result.plots),
        }
    except Exception as exc:
        return {"passed": False, "reason": str(exc), "failure_stage": "execution"}
    finally:
        if result is not None:
            result.close()


def _metrics(response, seconds):
    generated = response.get("eval_count", 0)
    duration = response.get("eval_duration", 0) / 1e9
    return {
        "wall_seconds": seconds,
        "load_seconds": response.get("load_duration", 0) / 1e9,
        "prompt_tokens": response.get("prompt_eval_count"),
        "output_tokens": generated,
        "tokens_per_second": generated / duration if duration else None,
        "done_reason": response.get("done_reason"),
    }


def write_report(output, config, rows):
    summaries = []
    for model in config["models"]:
        selected = [r for r in rows if r["model"] == model]
        first = [r for r in selected if r["attempt"] == 0]
        latest = {}
        for row in selected:
            latest[(row["case"], row["repeat"])] = row
        total = len(first)
        good = sum(r["passed"] for r in first)
        successful_latencies = [
            r["metrics"]["wall_seconds"] for r in first if r["passed"] and r.get("metrics")
        ]
        plot_rows = [r for r in first if r["category"] != "clarification"]
        final_plots = [r for r in latest.values() if r["category"] != "clarification"]
        plot_latencies = [r["metrics"]["wall_seconds"] for r in plot_rows if r["passed"]]
        summaries.append(
            {
                "model": model,
                "completed": total,
                "first_pass": good,
                "final_pass": sum(r["passed"] for r in latest.values()),
                "median_success_seconds": statistics.median(successful_latencies)
                if successful_latencies
                else None,
                "silent_semantic_errors": sum(r.get("failure_stage") == "semantics" for r in first),
                "clarification_pass": sum(r["passed"] for r in first if r["category"] == "clarification"),
                "plot_pass": sum(r["passed"] for r in first if r["category"] != "clarification"),
                "plot_total": len(plot_rows),
                "plot_final_pass": sum(r["passed"] for r in final_plots),
                "clarification_total": total - len(plot_rows),
                "median_successful_plot_seconds": statistics.median(plot_latencies)
                if plot_latencies
                else None,
            }
        )
    payload = {
        "configuration": config,
        "grading": {
            "plot_content": "Executable reference comparison",
            "clarification": "Decision to pause only; scientific correctness of wording is not graded",
        },
        "summary": summaries,
        "results": rows,
    }
    (output / "report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lines = [
        "# Local plotting model comparison",
        "",
        config["dataset"]["scope"],
        "",
        "Passing requires correct intent and numerical plot content; schema-valid JSON alone does not pass.",
        "Clarification scores measure pausing only; their wording requires human review.",
        "",
        "| Model | Plots first pass | Plots after one allowed repair | Clarification stops | Median successful plot request (s) | First-attempt semantic errors |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        seconds = s["median_successful_plot_seconds"]
        latency = f"{seconds:.2f}" if seconds is not None else "—"
        lines.append(
            f"| {s['model']} | {s['plot_pass']}/{s['plot_total']} | {s['plot_final_pass']}/{s['plot_total']} | {s['clarification_pass']}/{s['clarification_total']} | {latency} | {s['silent_semantic_errors']} |"
        )
    lines.extend(
        [
            "",
            "## Per-request results",
            "",
            "| Model | Request | Attempt | Pass | Stage | Seconds |",
            "|---|---|---:|---|---|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['case']} | {row['attempt']} | {'yes' if row['passed'] else 'no'} | {row.get('failure_stage') or '—'} | {row.get('metrics', {}).get('wall_seconds', 0):.2f} |"
        )
    lines.extend(
        [
            "",
            "## Limits",
            "",
            "- This is a small task-specific evaluation, not a general model ranking or proof of reliability.",
            "- A fixed six-file candidate set is given to both models; retrieval across all 582 files is not scored.",
            "- Follow-up tasks start from the same known-valid previous plot state.",
            "- Repairs receive only parse/package validation or execution errors; never reference answers or semantic grading feedback.",
            "- Source files are not modified. Metadata corrections are recorded in report.json.",
            "- UI interaction, fully automated Ic threshold selection, and visual aesthetics are not evaluated.",
        ]
    )
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--models", nargs="+", default=["qwen3.5:4b", "qwen3.5:9b"])
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--think", choices=("off", "on"), default="off")
    parser.add_argument("--repairs", type=int, choices=(0, 1), default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--profile", choices=("full", "compact", "grounded"), default="full")
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    client = Ollama(args.host)
    tags = client.request("tags")
    available = {m["name"]: m for m in tags["models"]}
    for model in args.models:
        if model not in available:
            raise ValueError(f"Model {model} is not downloaded.")
    catalog, ids, dataset = prepare_catalog(args.data)
    cases = make_cases(ids)
    if args.cases:
        missing = set(args.cases) - {c.id for c in cases}
        if missing:
            raise ValueError(f"Unknown cases {missing}")
        cases = [c for c in cases if c.id in args.cases]
    if args.profile in {"compact", "grounded"}:
        from .domain_adapter import Intent, compile_intent, intent_from_previous, prompt

        system = prompt(catalog)
        generation_schema = Intent.model_json_schema()
        if args.profile == "grounded":
            from .domain_adapter import grounded_prompt, grounded_schema

            system = grounded_prompt(catalog)
            generation_schema = grounded_schema(catalog)
    else:
        system = system_prompt(catalog)
        generation_schema = response_schema()
    options = {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "seed": 42,
        "num_ctx": 16384,
        "num_predict": 6000 if args.think == "on" else 2200,
        "presence_penalty": 1.5,
        "repeat_penalty": 1,
    }
    config = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "models": args.models,
        "model_details": {m: available[m] for m in args.models},
        "ollama": client.request("version"),
        "dataset": dataset,
        "options": options,
        "think": args.think,
        "repairs": args.repairs,
        "repeats": args.repeats,
        "cases": [
            {
                "id": c.id,
                "category": c.category,
                "prompt": c.prompt,
                "reference": c.reference,
                "prior": c.prior,
            }
            for c in cases
        ],
        "prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
        "profile": args.profile,
    }
    rows = []
    log = output / "results.jsonl"
    if log.exists() and not args.resume:
        raise ValueError("Output already contains results; choose a new directory or --resume.")
    if args.resume:
        old = json.loads((output / "configuration.json").read_text())
        for key in ("models", "options", "think", "repairs", "repeats", "cases", "prompt_sha256"):
            if old[key] != config[key]:
                raise ValueError(f"Cannot resume with changed {key}.")
        config = old
        rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    (output / "configuration.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output / "system_prompt.txt").write_text(system, encoding="utf-8")
    references = {}
    try:
        for case in cases:
            if case.reference is not None:
                references[case.id] = run_workflow(catalog, case.reference)
                for plot in references[case.id].plots:
                    export_plot(
                        plot,
                        ExportSpec(directory=str(output / "references" / case.id), formats=("png",), dpi=120),
                        close=False,
                    )
        completed = {
            (r["model"], r["case"], r["repeat"])
            for r in rows
            if r["passed"]
            or r["attempt"] == args.repairs
            or r.get("failure_stage") not in {"json", "validation", "execution"}
        }
        for model in args.models:
            for repeat in range(args.repeats):
                for case in cases:
                    if (model, case.id, repeat) in completed:
                        continue
                    user = {"request": case.prompt}
                    if case.prior:
                        if args.profile in {"compact", "grounded"}:
                            user["previous_validated_intent"] = intent_from_previous(case.prior)
                        else:
                            user["previous_validated_workflow"] = case.prior
                    messages = [
                        {"role": "system", "content": system},
                        {"role": "user", "content": compact(user)},
                    ]
                    for attempt in range(args.repairs + 1):
                        start = time.perf_counter()
                        response = client.request(
                            "chat",
                            {
                                "model": model,
                                "messages": messages,
                                "format": generation_schema,
                                "stream": False,
                                "think": args.think == "on",
                                "options": {**options, "seed": options["seed"] + repeat},
                                "keep_alive": "5m",
                            },
                        )
                        seconds = time.perf_counter() - start
                        content = response.get("message", {}).get("content", "")
                        try:
                            if args.profile in {"compact", "grounded"}:
                                intent = Intent.model_validate_json(content)
                                try:
                                    answer = Answer.model_validate(
                                        compile_intent(intent, catalog, case.prior)
                                    )
                                except ValueError as exc:
                                    assessment = {
                                        "passed": False,
                                        "reason": str(exc),
                                        "failure_stage": "validation",
                                    }
                                    answer = None
                            else:
                                answer = Answer.model_validate_json(content)
                            if answer is not None:
                                assessment = evaluate_answer(
                                    answer,
                                    case,
                                    catalog,
                                    references.get(case.id),
                                    output
                                    / "plots"
                                    / model.replace(":", "_")
                                    / f"{case.id}_r{repeat}_a{attempt}",
                                )
                        except ValueError as exc:
                            assessment = {"passed": False, "reason": str(exc), "failure_stage": "json"}
                        row = {
                            "model": model,
                            "case": case.id,
                            "category": case.category,
                            "repeat": repeat,
                            "attempt": attempt,
                            **assessment,
                            "metrics": _metrics(response, seconds),
                            "answer": content,
                            "seed": options["seed"] + repeat,
                        }
                        with log.open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(row) + "\n")
                        rows.append(row)
                        write_report(output, config, rows)
                        print(
                            f"{model} {case.id} r{repeat} a{attempt}: {'PASS' if row['passed'] else 'FAIL ' + str(row['failure_stage'])} ({seconds:.1f}s)",
                            flush=True,
                        )
                        if row["passed"] or row.get("failure_stage") not in {
                            "json",
                            "validation",
                            "execution",
                        }:
                            break
                        messages.extend(
                            [
                                {"role": "assistant", "content": content},
                                {
                                    "role": "user",
                                    "content": "The package rejected this request. Fix it using this error only: "
                                    + row["reason"],
                                },
                            ]
                        )
        print(json.dumps(write_report(output, config, rows), indent=2), flush=True)
    finally:
        for reference in references.values():
            reference.close()


if __name__ == "__main__":
    main()
