"""data-analysis --data RAW_DIR command --request FILE.json (or stdin)."""

import argparse
import json
import sys
from pathlib import Path

from .api import WorkflowRequest, describe_operations, execute_command
from .catalog import Catalog
from .model import DomainError


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", help="Raw measurement directory (header-only scan).")
    source.add_argument("--inventory", help="Version 2 inventory JSON.")
    parser.add_argument(
        "command",
        choices=(
            "describe_data",
            "find_measurements",
            "describe_operations",
            "validate_workflow",
            "run_workflow",
            "schema",
            "save_inventory",
            "import_legacy",
        ),
    )
    parser.add_argument("--request", help="JSON request file; defaults to stdin for workflow commands.")
    parser.add_argument("--output", help="Explicit inventory destination for save/import commands.")
    parser.add_argument("--legacy", help="Legacy inventory path for import_legacy.")
    parser.add_argument("--name", help="Return only one operation/workflow schema.")
    args = parser.parse_args(argv)
    try:
        if args.command == "schema":
            result = {"ok": True, "result": WorkflowRequest.model_json_schema()}
        elif args.command == "describe_operations":
            result = {"ok": True, "result": describe_operations(args.name)}
        elif args.command == "import_legacy":
            if not args.legacy or not args.output:
                parser.error("import_legacy requires --legacy and --output")
            from .io.legacy import import_legacy

            catalog = import_legacy(args.legacy, args.output)
            result = {"ok": True, "result": {"measurement_ids": catalog.ids, "inventory": str(catalog._path)}}
        else:
            if not args.data and not args.inventory:
                parser.error("This command requires --data or --inventory")
            catalog = Catalog.scan(args.data) if args.data else Catalog.open(args.inventory)
            if args.command == "save_inventory":
                if not args.output:
                    parser.error("save_inventory requires --output")
                result = {"ok": True, "result": {"inventory": str(catalog.save(args.output))}}
            else:
                command = {"command": args.command}
                if args.command in {"validate_workflow", "run_workflow"}:
                    text = (
                        Path(args.request).read_text(encoding="utf-8") if args.request else sys.stdin.read()
                    )
                    command["request"] = json.loads(text)
                elif args.request:
                    with open(args.request, encoding="utf-8") as stream:
                        command.update(json.load(stream))
                result = execute_command(catalog, command)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return (
            0
            if result["ok"] and not (args.command == "validate_workflow" and not result["result"]["valid"])
            else 1
        )
    except (ValueError, OSError, KeyError) as exc:
        diagnostic = (
            exc.diagnostic.model_dump(mode="json")
            if isinstance(exc, DomainError)
            else {"code": "command_error", "message": str(exc)}
        )
        print(json.dumps({"ok": False, "diagnostics": [diagnostic]}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
