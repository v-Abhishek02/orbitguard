"""CLI for Phase 8C.2.1 GNN leakage and shortcut auditing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from backend.gnn_audit_service import run_leakage_audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-dataset-id", required=True)
    parser.add_argument("--split-indices", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run_leakage_audit(
        graph_dataset_id=args.graph_dataset_id,
        split_indices_path=args.split_indices,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
