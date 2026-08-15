"""CLI for governed Phase 8C.2 GNN training."""
from __future__ import annotations

import argparse
import json

from backend.gnn_training_service import train_gnn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-dataset-id", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seeds", default="42,123,2026")
    args = parser.parse_args()
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    result = train_gnn(
        graph_dataset_id=args.graph_dataset_id,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seeds=seeds,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
