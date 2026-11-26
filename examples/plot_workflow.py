"""Run the bundled mapping example from any working directory."""

import json
from pathlib import Path

from data_analysis import Catalog
from data_analysis.api import run_workflow, validate_workflow


def main():
    examples = Path(__file__).resolve().parent
    catalog = Catalog.scan(examples / "data")
    request = json.loads((examples / "workflow.json").read_text(encoding="utf-8"))
    request["export"]["directory"] = str(examples.parent / "results/example")
    validation = validate_workflow(catalog, request)
    if not validation.valid:
        raise ValueError(validation.diagnostics)
    result = run_workflow(catalog, request)
    try:
        for artifact in result.artifacts:
            print(artifact.path)
    finally:
        result.close()


if __name__ == "__main__":
    main()
