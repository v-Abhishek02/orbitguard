"""CLI for Phase 8C.1.5 temporal orbital-neighbourhood graph construction."""
from __future__ import annotations

import argparse
import json

from backend.gnn_graph_dataset import graph_dataset_builder, graph_dataset_registry


def main() -> None:
    parser = argparse.ArgumentParser(description="ORBITGUARD temporal graph dataset engine")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build")
    build.add_argument("--dataset-id")
    build.add_argument("--max-nodes", type=int, default=32)
    build.add_argument("--max-edges", type=int, default=128)
    build.add_argument("--max-graphs", type=int, default=5000)
    build.add_argument("--min-graphs", type=int, default=500)
    build.add_argument("--min-unique-groups", type=int, default=100)
    build.add_argument("--epoch-window-minutes", type=float)
    build.add_argument("--neighbourhood-radius-km", type=float)
    build.add_argument("--min-nodes-per-graph", type=int)
    build.add_argument("--min-graphs-per-class", type=int)
    build.add_argument("--min-groups-per-class", type=int)
    build.add_argument("--min-secondary-positive-rate", type=float)
    build.add_argument(
        "--require-chronological-coverage",
        action=argparse.BooleanOptionalAction,
        default=None,
    )

    sub.add_parser("status")

    inspect = sub.add_parser("inspect")
    inspect.add_argument("--graph-dataset-id", required=True)

    args = parser.parse_args()
    if args.command == "build":
        result = graph_dataset_builder.build(
            dataset_id=args.dataset_id,
            max_nodes=args.max_nodes,
            max_edges=args.max_edges,
            max_graphs=args.max_graphs,
            min_graphs=args.min_graphs,
            min_unique_groups=args.min_unique_groups,
            epoch_window_minutes=args.epoch_window_minutes,
            neighbourhood_radius_km=args.neighbourhood_radius_km,
            min_nodes_per_graph=args.min_nodes_per_graph,
            min_graphs_per_class=args.min_graphs_per_class,
            min_groups_per_class=args.min_groups_per_class,
            min_secondary_positive_rate=args.min_secondary_positive_rate,
            require_chronological_coverage=args.require_chronological_coverage,
        )
    elif args.command == "status":
        result = graph_dataset_registry.read()
    else:
        path = graph_dataset_registry.paths_for(args.graph_dataset_id).manifest
        if not path.exists():
            raise SystemExit(f"Unknown graph dataset: {args.graph_dataset_id}")
        result = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
