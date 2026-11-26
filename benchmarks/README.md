# Local plotting evaluation

Run from the source checkout with the package dependencies installed and Ollama
running locally. No Ollama Python client is required.

```powershell
uv run python -m benchmarks.ollama_plotting --data "D:\path\to\NBLP01" --output results/comparison --models qwen3.5:4b qwen3.5:9b --profile grounded --think off --repeats 3
```

`--profile full` gives the model the general workflow schema. `compact` uses a
small domain intent compiled deterministically into the same execution API.
`grounded` additionally shortens metadata and constrains identifier choices to
the catalog. All profiles use the same six candidates and executable references;
the compiler does not inspect the natural-language request or grading reference.
`--think on` enables Ollama reasoning. `--cases` selects named cases for debugging;
use the complete suite for comparisons. `--repairs 1` allows one retry only after
a syntax, validation or execution error. Wrong scientific results receive no
reference feedback. `--resume` requires an unchanged configuration.

The current dataset adapter deliberately targets NBLP01's filenames and protocols.
It is not a generic data-folder benchmark. Raw measurement files are read-only;
metadata corrections remain in memory. Outputs include configuration, exact
prompts, raw responses, failure reasons, JSON/Markdown reports and PNG previews.
Choose a fresh output directory for every configuration.

Scores for plotting require numerical agreement, correct files, requested units,
plot structure and specified color limits. Clarification cases test whether the
model pauses rather than guesses; their wording needs human review and is not
scientifically graded. This limitation matters when interpreting aggregate scores.

See [evaluation notes](../docs/local_llm_evaluation.md) for the recorded comparison
and scientific preprocessing conventions.
