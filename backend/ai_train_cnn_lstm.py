"""Command-line entry point for Phase 7B CNN-LSTM training."""
from __future__ import annotations
import argparse, json
from backend.ai_training_service import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the ORBITGUARD CNN-LSTM risk classifier")
    parser.add_argument("--hours", type=int, default=2160)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--activate", action="store_true")
    args = parser.parse_args()
    result = train(hours=args.hours, limit=args.limit, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, activate=args.activate)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
