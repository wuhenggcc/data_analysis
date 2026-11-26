# data_analysis

Unit-aware analysis of Meas_GUI measurement files, with the same execution
services available through Python and structured JSON. Version 0.2 intentionally
replaces the old `DataInventory` / `DataSet` / series-class APIs.

The package discovers data, validates requests, performs scientific operations,
and renders plots. An LLM only needs to select measurements and describe a
workflow. No model runtime or chat UI is required for this release.

## Install

Python 3.10 or later:

```powershell
uv sync --extra dev
```

Or install into an existing environment:

```powershell
python -m pip install -e ".[dev]"
```

## Discover and plot from Python

```python
from data_analysis import Catalog
from data_analysis.api import describe_data, run_workflow, validate_workflow

catalog = Catalog.scan("examples/data")  # headers and metadata; numeric arrays stay unloaded
print(describe_data(catalog, limit=5))

request = {
    "selection": {"file_ids": ["001", "002"]},
    "steps": [
        {
            "operation": "derivative",
            "x": "i16set",
            "y": "v23xfh",
            "result": "dvdi",
        }
    ],
    "plots": [
        {
            "id": "differential_resistance",
            "traces": [
                {"measurement_id": "001", "x": "i16set", "y": "dvdi", "label": "2 K"},
                {"measurement_id": "002", "x": "i16set", "y": "dvdi", "label": "4 K"},
            ],
            "xunit": "uA",
            "yunit": "kOhm",
            "style": "publication",
        }
    ],
    "export": {"directory": "results", "formats": ["png", "pdf"]},
}

validation = validate_workflow(catalog, request)
if not validation.valid:
    raise ValueError(validation.diagnostics)

result = run_workflow(catalog, request)
print(result.artifacts)
print(result.data["001"]["dvdi"])
# In a notebook: display(result.plots[0].figure)
result.close()
```

Validation resolves IDs, columns, dimensions, protocol parameters, and plot
references without loading numeric arrays or writing files. Sample-dependent
checks, such as sweep availability and mapping grids, happen during execution.

Omit `export` to keep all results in memory. Importing the package, querying a
catalog, calculating values, and rendering a figure do not create output files.
Figures have explicit ownership: call `result.close()` when finished. For a
standalone figure, `export_plot(result, options)` closes it by default.

## JSON and the command line

```powershell
uv run data-analysis describe_operations --name derivative
uv run data-analysis schema
uv run data-analysis --data examples/data describe_data
uv run data-analysis --data examples/data validate_workflow --request examples/workflow.json
uv run data-analysis --data examples/data run_workflow --request examples/workflow.json
uv run python examples/plot_workflow.py
```

The workflow commands also accept JSON on stdin. Commands return a JSON
`{"ok": true, "result": ...}` envelope or `{"ok": false, "diagnostics": ...}`.
Invalid requests and failed validation return a nonzero exit status.

An embedding application can call `execute_command(catalog, command)` with
`describe_data`, `find_measurements`, `describe_operations`, `validate_workflow`,
or `run_workflow`. `WorkflowRequest.model_json_schema()` returns the complete
request schema. `describe_operations(name)` returns only the selected operation
or named workflow's schema, keeping model context small. Unknown fields and
operation names are rejected; JSON requests never contain executable Python.
`command_schema()` describes the five command envelopes. Discovery defaults to
five compact metadata summaries per page; request `detail="full"` for source and
sidecar details.

## Selection, quantities, and corrections

All selectors use stable **string** file IDs, including namespaced IDs such as
`deviceA:001`. Numeric positions are not accepted. Filters are ANDed:

```python
selected = catalog.select({
    "filters": [
        {"field": "subtype", "value": "IVnnT"},
        {"field": "temperature", "op": "ge", "value": "2000mK"},
        {"field": "alias", "op": "contains", "value": "v23xfh"},
    ]
})
raw = selected.load(selected.ids[0])
print(raw.record.columns)
print(raw.record.scalar("temperature"))
```

Supported comparisons are `eq`, `ne`, `lt`, `le`, `gt`, `ge`, `contains`, and
`in`. Scalar conditions carry units; column-backed conditions hold references
to sampled columns. Unknown filter fields fail explicitly. IDs retain the
requested order, and IDs of removed files remain reserved after a save/reload.

Corrections affect the catalog only. Previously loaded measurements and
selections retain their snapshots. Numeric arrays are read-only; analysis
operations return independent results.

```python
catalog.set_condition("all", "field", "300mT", reason="corrected field")
catalog.correct("001", "rename_alias", old="v23xfh", new="signal")
catalog.correct("001", "set_role", role="measures", aliases=["signal"])
catalog.correct("001", "update_column", alias="signal", fields={"component": "y"})
catalog.correct("001", "set_tags", tags=["checked"])
catalog.correct("001", "update_record", fields={"sample": "device_B"})
catalog.set_condition_from_filename("all", "bias", token=-1, unit="A")
catalog.save("inventory.json")

loaded = Catalog.open("inventory.json")
refreshed = Catalog.scan("examples/data", previous=loaded)
```

`set_condition_from_filename` accepts either a token index or a regex containing
a named `value` group. Prefixes such as `300m` combine with an explicit unit;
complete quantities such as `300mT` retain their units. Condition corrections
must preserve established physical dimensions. Raw `.dat` files are never edited.

## Scientific operations and named workflows

Operations include arithmetic, resistance, derivatives, scaling, normalization,
AC magnitude/phase, automatic AC pairing, sweep detection, branch/segment
extraction, outward sweep preparation, SciPy peak finding, critical pairs,
critical fields, time statistics, linear fitting, and linear background subtraction.

Named workflows compile to those same operations and plot specifications:

```python
result = run_workflow(catalog, {
    "protocols": [{
        "name": "IVnn",
        "parameters": {
            "base": "temperature",
            "include_pairs": True,
            "include_mapping": True,
        },
    }]
})
result.close()
```

Available workflows: `IV`, `VI`, `IVnn`, `RH`, `mapping`, `two_probe`,
`four_probe`, `time`, `second_harmonic`, `little_parks`, `peaks`,
`critical_pairs`, and `critical_fields`. Inspect their parameter schemas before
calling them. Repeated protocol calls in one request need distinct prefixes.

`PlotSpec` handles overlays, twin axes, error bars, colorbars, IV branch
flipping, absolute IV overlays (`kind="absolute_iv"`, both |I| and |V|), and
aligned or unequal-grid maps. Styles are `compact` (60 mm),
`publication` (89 mm), and `double_column` (183 mm); they are applied within
a Matplotlib context rather than changing global defaults. Export formats
are PNG, PDF, SVG, and EPS; raster export defaults to 600 dpi.

An ordered workflow operates on the current measurement values. Use
`{"operation": "snapshot", "name": "before_selection"}` to retain an
intermediate view; plot it with a trace's `data_key: "before_selection"`.
`data_key: "input"` refers to the unmodified input. Curve protocols retain
their full curves separately from subsequent mapping preparation.

For advanced Python expressions, `analysis.apply_expression` takes a callable
receiving an alias-to-`QuantityArray` mapping. Custom protocols register a
parameter model and a compiler using `workflows.register_workflow`.

Numerical conventions are documented in [the capability checklist](docs/capabilities.md).

## Import saved inventories

The legacy importer writes to a new destination and preserves IDs, corrections,
aliases, roles, conditions, tags, and original history events:

```python
from data_analysis.io.legacy import import_legacy

catalog = import_legacy("data_inventory/data_inventory.json", "v2/inventory.json")

# Import multiple devices with explicit namespaces:
combined = import_legacy({
    "deviceA": "deviceA/data_inventory/data_inventory.json",
    "deviceB": "deviceB/data_inventory/data_inventory.json",
}, "v2/combined.json")
```

Malformed records, unknown history operations, unresolved raw files, and ID
conflicts abort the import before any output is written. Error diagnostics
identify the source and line. Original inventories and raw data remain untouched.

The new inventory is a versioned JSON manifest referencing sibling JSONL history
files. The manifest is replaced only after its referenced files are written.
Keep these files together when moving an inventory. Raw source paths are absolute.
Cache refresh checks file size, modification time, header/sidecar fingerprints,
and parser version, then reapplies corrections. Refresh individual device
catalogs before combining them when they share raw paths.

## Development

```powershell
uv run pytest
uv run ruff check data_analysis tests examples benchmarks
uv run ruff format --check data_analysis tests examples benchmarks
```

See [architecture](docs/architecture.md) for data flow and extension boundaries,
and [capabilities](docs/capabilities.md) for the migration and verification map.

## Test local plotting models

The source checkout includes a reproducible Ollama evaluation on NBLP01 data.
It compares executed plots against handwritten scientific workflows, including
display units, channel selection, absolute IV overlays and mapping color limits.
It sends metadata to the local Ollama service; Python performs all calculations.

```powershell
uv run python -m benchmarks.ollama_plotting --data "D:\path\to\NBLP01" --output results/my_evaluation --models qwen3.5:4b qwen3.5:9b --profile grounded --think off --repeats 3
```

This is an evaluation harness with a prototype domain adapter, not a chat UI.
See [the evaluation notes](docs/local_llm_evaluation.md) for results, scope and
the distinction between valid JSON and scientifically correct plots.

## License

MIT. See [LICENSE](LICENSE).
