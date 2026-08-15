"""CLI for importing and inspecting ORBITGUARD experiments."""
from __future__ import annotations

import argparse
import json

from backend.experiment_import_service import experiment_import_service
from backend.experiment_registry import experiment_registry
from backend.experiment_service import experiment_service


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    sub.add_parser("list")
    import_parser = sub.add_parser("import")
    import_parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()

    if args.command == "status":
        result = experiment_service.status()
    elif args.command == "list":
        result = experiment_registry.list()
    else:
        result = experiment_import_service.import_all(replace=args.replace)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
