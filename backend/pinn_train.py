"""CLI for governed ORBITGUARD PINN training."""
from __future__ import annotations

import argparse
import json

from backend.pinn_training_service import train_pinn


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Phase 8A orbital-consistency PINN.")
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seeds", default="42,123,2026")
    parser.add_argument("--physics-weight", type=float, default=None)
    parser.add_argument("--no-j2", action="store_true")
    args = parser.parse_args()
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    result = train_pinn(
        dataset_id=args.dataset_id,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seeds=seeds,
        physics_weight=args.physics_weight,
        use_j2=not args.no_j2,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
