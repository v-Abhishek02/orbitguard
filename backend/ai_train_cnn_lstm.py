"""Command-line training entry point for ORBITGUARD Phase 7C."""
from __future__ import annotations

import argparse
import json

from backend.ai_training_service import train


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the governed ORBITGUARD CNN-BiLSTM risk classifier"
    )
    parser.add_argument("--hours", type=int, default=2160)
    parser.add_argument("--limit", type=int, default=3000)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--loss",
        choices=("focal", "class_weight"),
        default="focal",
        help="Use focal loss for severe imbalance or class-weighted cross entropy.",
    )
    parser.add_argument("--activate", action="store_true")
    args = parser.parse_args()
    result = train(
        hours=args.hours,
        limit=args.limit,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        activate=args.activate,
        loss_mode=args.loss,
    )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
