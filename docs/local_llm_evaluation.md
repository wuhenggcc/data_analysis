# Local LLM plotting evaluation

This evaluation asks whether the downloaded Ollama models can translate the
user's scientific plotting requests into executable package workflows. It tests
the package and adapter together, rather than asking a model to write arbitrary
Python or to calculate numerical results itself.

## Data and scientific conventions

The local NBLP01 folder contains 582 measurement files. Each request sees the same
six candidates: IV-map IDs `003`, `006`, `069`; IV ID `098`; and RH IDs `499`,
`501`. Correct IDs are supplied in the task text. Finding the right experiment
among all 582 files is **not tested**. Passing this easier selection task would
not establish reliable folder-wide discovery.

Map filenames contain both a nominal field range and a final field setpoint.
The measured field column is nonfinite in these map files. The evaluation
therefore explicitly reads the final `_f...` filename token for the three map
setpoints, -4, 0 and 4 mT. For the RH files it verifies that `i58set` is constant
and records its median as the AC drive condition. These corrections are kept in
memory and logged in the report. No inventory or raw measurement is overwritten.

Map references select the largest outward excursion of each current polarity,
retain the first sample at each repeated current setpoint after selection, and
then use the package's existing numerical derivative. Retaining first samples
is an explicit evaluation convention; choosing or averaging repeated samples is
a scientific preprocessing decision, not something inferred by the LLM.

Absolute IV comparisons plot both |I| and |V| for each polarity. They do not
extract critical currents. No voltage threshold, peak prominence or other Ic
criterion is invented. Ic extraction is represented by a clarification case
until the user specifies a criterion.

## Cases and grading

The suite has 12 fully specified plotting tasks:

- Raw IV and two absolute IV channel comparisons.
- Two dV/dI maps, a color-limit/cmap follow-up and a voltage-map control.
- FH, SH and combined X/Y overlays, AC resistance and harmonic phases.

Four additional requests require pausing: missing Ic criterion, unspecified
voltage channel, a nonexistent channel and dimensionally incompatible units.
Their score measures the decision to pause only. It does not establish that the
question identifies the correct scientific issue. Manual review found questions
that asked for already specified information or confused derivatives with maps.

Handwritten workflows execute successfully on the real data and provide the
references. The grader checks selected IDs, numerical arrays after unit
conversion, requested display units, plot count/family, axis assignment, mapping
setpoints and specified Matplotlib color limits/cmap. It permits equivalent
derived-column names. It does not score titles, typography or aesthetics.
Focused tests verify the grader rejects wrong channels, units and map options.

Each model gets at most one repair after a syntax, package-validation or
execution error. The retry receives the actual error only. A valid but
scientifically wrong plot receives no reference feedback and no retry. Examples
include selecting SH when FH was requested, or plotting phase when raw X/Y
components were requested. These failures demonstrate why valid JSON alone is
insufficient.

## Interfaces and settings

The `full` profile exposes the general workflow schema and metadata. `compact`
uses seven domain modes compiled into package operations. `grounded` uses the
same compiler, removes irrelevant metadata and constrains file/voltage aliases
to catalog-derived enum choices. Candidate selection is identical across tasks;
the compiler never sees task text or the reference answer. No few-shot examples,
fine-tuning, external model or cloud inference are used.

Ollama 0.40.17 serves the installed `qwen3.5:4b` (4.2B) and `qwen3.5:9b` (9.0B),
both Q4_K_M. Context is 16,384 tokens. Non-thinking runs allow 2,200 output tokens;
thinking runs allow 6,000 including reasoning. Sampling uses temperature 0.7,
top-p 0.8, top-k 20, presence penalty 1.5 and repeat penalty 1 for both models.
Repeated runs use seeds 42, 43 and 44. Thinking is a controlled toggle with the
same sampling settings, not an exhaustive search for the best reasoning preset.

A preliminary greedy 4B request repeated an operation until the output limit.
It is retained as a setup diagnostic, rather than included in the comparison.
The broader API and subsequent adapter versions are reported separately; this
is an iterative engineering evaluation, not a blind held-out benchmark.

## Recorded results: 2026-11-23

These counts include **only the fully specified plotting cases**, after at most
one error-driven repair. Parentheses show first-attempt success. Clarification
stops are excluded, so frequent requests for clarification cannot inflate the
plotting score.

| Interface | Reasoning | Seeds | 4B correct plots | 9B correct plots |
|---|---|---:|---:|---:|
| Full workflow schema | Off | 1 | 0/12 (0) | 0/12 (0) |
| Compact domain intent | Off | 3 | 13/36 (11) | 15/36 (12) |
| Compact domain intent | On | 1 | 7/12 (7) | 10/12 (8) |
| Constrained choices and shorter metadata | Off | 3 | 19/36 (19) | 14/36 (14) |

Three seeds repeat the same 12 task types; they are not 36 independent scientific
tasks. Across the four configurations there are 256 model/task runs: 192 plotting
requests and 64 clarification requests, plus any permitted repairs. Both models
paused on all clarification cases in the compact and constrained profiles, but
the question wording remains a separate, ungraded concern.

4B is useful for some templates, but these results do not support trusting it
with arbitrary plotting instructions. In the constrained profile it passed raw
IV, channel-24 absolute IV, combined FH/SH overlays and saved-map color changes
in all three seeds. It failed every fresh dV/dI map request. 9B with reasoning
was the strongest observed configuration, yet still failed 2 of 12 plotting
tasks after repair. The constrained non-thinking profile helped 4B and hurt 9B;
there is no consistent model-size-only solution in this evaluation.

Observed problems include adding current aliases as voltage signals, choosing
the current-return column instead of the source, using field as the sweep column
inside a current/field map, and replacing a requested X/Y overlay with phase.
The compact 4B run also produced a valid SH overlay when FH was requested.
Validation catches many failures but cannot infer that a valid channel is the
wrong channel for the user's intention. In the constrained runs, 4B produced two
and 9B one numerically incorrect but executable final plots.

The practical next adapter should use mode-specific schemas and let the host
resolve protocol axes from roles. For example, the map protocol should own its
current sweep column and field condition, rather than exposing an ambiguous `x`
choice. The LLM should choose a named protocol and requested voltage channels;
the host should retain validated plot state for follow-ups. These are further
interface changes to test, not a claim that 4B has already passed acceptance.
For reviewed experiments, 9B with reasoning is the better starting point among
the tested configurations. Neither model is established as reliable for
unattended scientific plotting.

In the separately run constrained profile, median first-answer latency for
successful plots was 0.60 s for 4B and 0.91 s for 9B. These are Ollama request
times, excluding Python calculation/render/export. The end of the earlier
compact run overlapped the beginning of the reasoning run for about 101 seconds,
so their latency figures are not a clean speed comparison. No inference runs
overlapped the constrained profile. Do not interpret these task-specific timing
samples as general hardware benchmarks.

Raw artifacts are in the ignored local results directories:

- `results/ollama_nblp01_20261123`: full schema.
- `results/ollama_compact_20261123`: compact, three seeds.
- `results/ollama_thinking_20261123`: compact with reasoning, one seed.
- `results/ollama_grounded_20261123`: constrained choices, three seeds.

Each contains `report.md`, `report.json`, `results.jsonl`, `configuration.json`,
`system_prompt.txt`, reference plots and executable model-generated plots. These
files contain local experiment metadata and are intentionally not versioned.

## Reproduce and inspect

From the source checkout, run:

```powershell
uv run python -m benchmarks.ollama_plotting --data "D:\path\to\NBLP01" --output results/my_run --models qwen3.5:4b qwen3.5:9b --profile grounded --think off --repeats 3
```

Use a fresh output directory for each configuration. `--profile full` and
`--profile compact` select the earlier interfaces; `--think on --repeats 1`
selects the reasoning comparison. Each directory contains exact prompts, model
digests, seeds, responses, diagnostics, executable reference specifications and
PNG plots. `report.json` contains machine-readable results; `report.md` gives
per-case results. Keep failed responses when tuning the adapter.

The dataset adapter is specific to NBLP01. Other experiments need a separately
reviewed candidate set and executable references. Generalizing metadata
discovery and choosing Ic extraction criteria remain separate acceptance tasks.
