# Architecture and execution contracts

The public Python and JSON entry points share one resolver and executor. There
is no dependency on Ollama, a hosted model, or a UI.

```text
raw .dat + filename + optional sidecar
          ↓ io
MeasurementRecord → Catalog → Selection
          ↓ lazy load
Measurement → ordered analysis steps → named snapshots + result tables
                                      ↓
                                 PlotSpec → PlotResult → explicit export
```

## Dependency boundaries

- `units` retains the established SI-prefix and dimensional registry.
- `model` owns metadata, conditions, immutable numeric snapshots, diagnostics,
  provenance, selection types, and table results.
- `io` reads headers, filenames, sidecars, and numeric data. `io.legacy` imports
  old inventories through an explicit entry point.
- `catalog` owns record snapshots, corrections, queries, caching, and persistence.
- `analysis` has pure functions; `analysis.specs` declares operation schemas and
  `analysis.validation` infers output metadata without reading arrays.
- `plotting.specs` declares plots and exports. `plotting.render` imports
  Matplotlib only when invoked. Calculation and discovery never import it.
- `workflows` compiles typed protocol parameters into operations and plots.
- `api` resolves and executes requests for both Python and JSON callers.

Pandas remains an installed scientific dependency, but DataFrames are no longer
the authoritative metadata store. Units and numeric arrays are separate from
human-readable input header strings.

## Execution

1. Validate the request against its Pydantic schema.
2. Resolve ordered string IDs and metadata filters.
3. Infer output columns and units for each operation. Compile named protocols
   using the metadata available at their point in the pipeline.
4. Validate all plot references, snapshots, dimensions, and scalar bases.
5. Load only the selected measurements. Reject stale source fingerprints.
6. Execute immutable transformations and collect tables and provenance.
7. Render all plots. On failure, release previously rendered figures.
8. Export only when an explicit destination was supplied.

Metadata validation cannot establish sample counts, monotonicity, peak counts,
or finite mapping values. `ValidationResult.deferred_checks` states this boundary.
Runtime failures include operation, measurement, and step context when available.

`RunResult.data` contains Python runtime measurements and is excluded from JSON.
Plot figures and axes are also excluded. JSON returns resolved metadata, tables,
plot specifications, provenance, artifact paths, and diagnostics.

## Ownership

Catalogs return deep metadata snapshots. Arrays have immutable bytes backing
stores, so consumers cannot turn write access back on. A transformation returns
a new measurement and leaves its input intact. Catalog corrections neither
reach into existing selections nor alter previously returned measurements.

Snapshots name intermediate pipeline values. The current data is available by
file ID, the original by `input:<file_id>`, and explicit snapshots by
`<snapshot_name>:<file_id>`. Plot traces retain a stable measurement ID and
choose their snapshot with `data_key`.

Tables used by protocols are addressable as `table:<name>:<file_id>`;
cross-measurement summaries are `summary:<name>`. These are derived result
references, not catalog file selectors.

Matplotlib figures are created without pyplot's global figure registry. Returned
results own their figures; `close()` clears their axes. `export_plot` closes by
default, while workflow exports retain figures until the caller closes the run.

## Storage

A version 2 manifest contains typed records, reserved IDs, and sibling history
references. History filenames contain a content digest. Save writes history
before atomically replacing the manifest. A failed manifest write leaves the
previous snapshot valid; in-memory corrections remain available for retry.
Unreferenced history generations can remain after interrupted saves.

The legacy importer first parses and validates all sources and histories, then
replays known events and reconciles saved snapshot corrections. It preserves the
original event objects in an audit history. Import diagnostics abort before save.
Import requires accessible raw files and a destination that does not exist.

## Extending scientific workflows

Add a Pydantic parameter model and a compiler returning `Compilation(steps,
plots, summaries)`, then call `register_workflow(name, model, compiler,
description)`. Parameter schemas become discoverable automatically. Compilers
must not read arrays, render, write files, or perform calculations.

New primitive operations need a schema, metadata inference, numerical execution,
and scientific acceptance tests. Keep callable Python expressions outside the
JSON vocabulary; models submit structured operands and named operations.
