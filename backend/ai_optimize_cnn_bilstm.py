"""CLI for Phase 7E.1 validation-only CNN-BiLSTM decision optimization."""
from __future__ import annotations

import argparse
import json

from backend.ai_threshold_optimizer import optimize_saved_candidates


def _experiments(raw: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in raw.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("At least one source experiment is required.")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optimize LOW/MED/HIGH decision weights using validation data only."
    )
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--source-experiments", required=True, type=_experiments)
    parser.add_argument("--low-min", type=float, default=0.80)
    parser.add_argument("--low-max", type=float, default=1.30)
    parser.add_argument("--med-min", type=float, default=0.80)
    parser.add_argument("--med-max", type=float, default=1.45)
    parser.add_argument("--high-min", type=float, default=0.90)
    parser.add_argument("--high-max", type=float, default=1.10)
    parser.add_argument("--step", type=float, default=0.025)
    parser.add_argument(
        "--activate",
        action="store_true",
        help="Rejected: activation requires explicit post-optimization operator review.",
    )
    args = parser.parse_args()
    if args.activate:
        raise RuntimeError(
            "Automatic activation is disabled. Inspect the test report and activate through the protected API."
        )
    result = optimize_saved_candidates(
        dataset_id=args.dataset_id,
        source_experiments=args.source_experiments,
        low_min=args.low_min,
        low_max=args.low_max,
        med_min=args.med_min,
        med_max=args.med_max,
        high_min=args.high_min,
        high_max=args.high_max,
        step=args.step,
    )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
