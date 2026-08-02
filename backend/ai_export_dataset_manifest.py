"""Export an exact, versioned ORBITGUARD dataset manifest."""
from __future__ import annotations

import argparse

from backend.ai_dataset_service import ai_dataset_service


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=int, default=2160)
    parser.add_argument("--limit", type=int, default=3000)
    parser.add_argument("--unbalanced", action="store_true")
    args = parser.parse_args()

    path = ai_dataset_service.export_manifest(
        hours=args.hours,
        limit=args.limit,
        balanced=not args.unbalanced,
    )
    print(path)


if __name__ == "__main__":
    main()
