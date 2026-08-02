"""CLI for final governed ORBITGUARD CNN-BiLSTM experiments."""
from __future__ import annotations

import argparse
import json

from backend.ai_training_service import train_dataset_engine


def _parse_seeds(raw: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in raw.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("At least one seed is required.")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("Seeds must be unique.")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and compare governed CNN-BiLSTM candidates on a versioned Dataset Engine dataset"
    )
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seeds", type=_parse_seeds, default=(42, 123, 2026))
    parser.add_argument(
        "--loss", choices=("focal", "class_weight"), default="focal"
    )
    parser.add_argument(
        "--activate", action="store_true",
        help="Intentionally rejected: activation requires explicit post-training operator review.",
    )
    args = parser.parse_args()
    result = train_dataset_engine(
        dataset_id=args.dataset_id,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seeds=args.seeds,
        loss_mode=args.loss,
        activate=args.activate,
    )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
