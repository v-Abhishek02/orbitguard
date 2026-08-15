"""Phase 8C.1.5 governed temporal orbital-neighbourhood graph engine.

The builder converts the accepted ORBITGUARD 20x18 pair-sequence dataset into
multi-object temporal ego-graphs. It does not fabricate, interpolate, or
propagate additional trajectories. Neighbour states are selected from real
accepted sequences inside a configurable temporal window around the primary
assessment epoch.
"""
from __future__ import annotations

import hashlib
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from backend.ai_feature_schema import LABEL_TO_RISK, SEQUENCE_LENGTH
from backend.config import settings
from backend.dataset_registry import DatasetRegistry, canonical_json

GRAPH_SCHEMA_VERSION = "temporal-orbital-neighbourhood-graph-v3.1-leakage-safe-hybrid-temporal"
TARGET_DERIVED_FEATURE_BLACKLIST = frozenset({
    "incident_high_fraction",
    "incident_med_fraction",
    "risk_label_scaled",
})
NODE_FEATURE_NAMES = (
    "x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s",
    "incident_degree_norm", "is_primary_object",
    "epoch_offset_norm", "local_density_norm",
)
EDGE_FEATURE_NAMES = (
    "relative_x_km", "relative_y_km", "relative_z_km",
    "relative_vx_km_s", "relative_vy_km_s", "relative_vz_km_s",
    "distance_km", "closing_velocity_projection_km_s",
    "observed_pair_edge", "epoch_offset_norm",
)


def _assert_leakage_safe_feature_contract() -> None:
    present = TARGET_DERIVED_FEATURE_BLACKLIST.intersection(
        set(NODE_FEATURE_NAMES) | set(EDGE_FEATURE_NAMES)
    )
    if present:
        raise RuntimeError(
            "Target-derived graph features are forbidden: " + ", ".join(sorted(present))
        )


def _closing_velocity_projection(relative_state: np.ndarray) -> float:
    position = np.asarray(relative_state[0:3], dtype=np.float64)
    velocity = np.asarray(relative_state[3:6], dtype=np.float64)
    distance = float(np.linalg.norm(position))
    if distance <= 1e-9:
        return 0.0
    # Negative means closing; positive means separating.
    return float(np.dot(position, velocity) / distance)


def _target_coverage(y_primary: np.ndarray, y_secondary: np.ndarray, idx: np.ndarray) -> bool:
    return (
        len(idx) > 0
        and set(np.unique(y_primary[idx]).tolist()) == {0, 1, 2}
        and set(np.unique(y_secondary[idx]).tolist()) == {0, 1}
    )


def _hybrid_temporal_split_plan(
    y_primary: np.ndarray,
    y_secondary: np.ndarray,
    epochs: np.ndarray,
    groups: np.ndarray,
    *,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.20,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray] | None, dict[str, Any]]:
    """Create group-isolated development splits plus a strictly future test.

    The latest assessment epochs are reserved for an untouched chronological
    test. Train/validation are selected only from the earlier development era
    and are isolated by primary NORAD-pair group. Exact epochs are never shared
    with the future test.
    """
    epoch_values = np.asarray(epochs).astype(str)
    group_values = np.asarray(groups).astype(str)
    unique_epochs = sorted(set(epoch_values.tolist()))
    n_epochs = len(unique_epochs)

    if n_epochs < 5:
        return None, {
            "available": False,
            "mode": "HYBRID_TEMPORAL_GOVERNANCE",
            "future_test_epoch_isolated": False,
            "full_target_coverage": False,
            "primary_group_isolated": False,
            "reason": "Too few distinct epochs for hybrid temporal governance.",
        }

    best = None
    best_score = float("inf")
    min_test_epochs = max(1, int(round(n_epochs * test_fraction)))
    candidate_test_starts = range(
        max(2, n_epochs - max(min_test_epochs * 2, 2)),
        n_epochs - 1,
    )

    rng = np.random.default_rng(seed)

    for test_start in candidate_test_starts:
        development_epochs = set(unique_epochs[:test_start])
        test_epochs = set(unique_epochs[test_start:])
        development = np.flatnonzero(np.isin(epoch_values, list(development_epochs)))
        raw_test = np.flatnonzero(np.isin(epoch_values, list(test_epochs)))
        if len(development) < 3 or len(raw_test) < 1:
            continue
        if not _target_coverage(y_primary, y_secondary, raw_test):
            continue

        test_groups = set(group_values[raw_test].tolist())
        development = development[
            np.asarray([g not in test_groups for g in group_values[development]], dtype=bool)
        ]
        if not _target_coverage(y_primary, y_secondary, development):
            continue

        dev_groups = sorted(set(group_values[development].tolist()))
        for attempt in range(200):
            shuffled = np.asarray(dev_groups, dtype=object).copy()
            np.random.default_rng(seed + attempt).shuffle(shuffled)
            val_group_count = max(1, int(round(len(shuffled) * validation_fraction)))
            val_groups = set(shuffled[:val_group_count].tolist())
            validation = development[
                np.asarray([g in val_groups for g in group_values[development]], dtype=bool)
            ]
            train = development[
                np.asarray([g not in val_groups for g in group_values[development]], dtype=bool)
            ]
            if not _target_coverage(y_primary, y_secondary, train):
                continue
            if not _target_coverage(y_primary, y_secondary, validation):
                continue

            split = {
                "train": np.asarray(train, dtype=np.int64),
                "validation": np.asarray(validation, dtype=np.int64),
                "test": np.asarray(raw_test, dtype=np.int64),
            }
            sizes = np.asarray([len(train), len(validation), len(raw_test)], dtype=float)
            ratios = sizes / sizes.sum()
            target = np.asarray([1.0 - validation_fraction - test_fraction, validation_fraction, test_fraction])
            score = float(np.sum(np.abs(ratios - target)))
            if score < best_score:
                best = split
                best_score = score

    report: dict[str, Any] = {
        "available": best is not None,
        "mode": "HYBRID_TEMPORAL_GOVERNANCE",
        "development_group_isolated": best is not None,
        "future_test_epoch_isolated": best is not None,
        "full_target_coverage": best is not None,
        "primary_group_isolated": best is not None,
        "validation_fraction": float(validation_fraction),
        "test_fraction": float(test_fraction),
    }
    if best is not None:
        report["sizes"] = {name: int(len(idx)) for name, idx in best.items()}
        report["epoch_ranges"] = {
            name: {
                "earliest": min(epoch_values[idx].tolist()),
                "latest": max(epoch_values[idx].tolist()),
            }
            for name, idx in best.items()
        }
        report["primary_distribution"] = {
            name: {risk: int(np.sum(y_primary[idx] == label)) for label, risk in enumerate(("LOW", "MED", "HIGH"))}
            for name, idx in best.items()
        }
        report["secondary_distribution"] = {
            name: {"NEGATIVE": int(np.sum(y_secondary[idx] == 0)), "POSITIVE": int(np.sum(y_secondary[idx] == 1))}
            for name, idx in best.items()
        }
        report["test_starts_after_development"] = (
            report["epoch_ranges"]["train"]["latest"] < report["epoch_ranges"]["test"]["earliest"]
            and report["epoch_ranges"]["validation"]["latest"] < report["epoch_ranges"]["test"]["earliest"]
        )
    return best, report


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise RuntimeError(f"Invalid JSON object at {path}:{line_number}.")
            rows.append(row)
    return rows


def _parse_epoch(value: str) -> datetime:
    text = str(value).strip().replace("Z", "+00:00")
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _epoch_seconds(value: str) -> float:
    return _parse_epoch(value).timestamp()


def _risk_weight(label: int) -> float:
    return {0: 1.0, 1: 2.0, 2: 4.0}.get(int(label), 0.0)


def _evenly_spaced(values: list[int], limit: int) -> list[int]:
    if limit <= 0 or not values:
        return []
    if len(values) <= limit:
        return values.copy()
    positions = np.linspace(0, len(values) - 1, num=limit)
    selected: list[int] = []
    used: set[int] = set()
    for raw in positions:
        position = int(round(float(raw)))
        position = max(0, min(len(values) - 1, position))
        if position not in used:
            selected.append(values[position])
            used.add(position)
    if len(selected) < limit:
        for position, value in enumerate(values):
            if position not in used:
                selected.append(value)
                used.add(position)
            if len(selected) >= limit:
                break
    return selected[:limit]


def _round_robin_class_selection(
    by_class: dict[int, list[int]],
    max_graphs: int,
) -> list[int]:
    """Select a near-balanced, deterministic primary-sample schedule."""
    labels = (0, 1, 2)
    base = max_graphs // len(labels)
    remainder = max_graphs % len(labels)
    selected_by_class: dict[int, list[int]] = {}
    for offset, label in enumerate(labels):
        target = base + (1 if offset < remainder else 0)
        selected_by_class[label] = _evenly_spaced(by_class.get(label, []), target)

    schedule: list[int] = []
    cursor = 0
    while len(schedule) < max_graphs:
        added = False
        for label in labels:
            rows = selected_by_class[label]
            if cursor < len(rows):
                schedule.append(rows[cursor])
                added = True
                if len(schedule) >= max_graphs:
                    break
        if not added:
            break
        cursor += 1

    # If a class could not fill its quota, backfill from unused candidates.
    used = set(schedule)
    if len(schedule) < max_graphs:
        leftovers: list[int] = []
        for label in labels:
            leftovers.extend(index for index in by_class.get(label, []) if index not in used)
        leftovers.sort()
        schedule.extend(leftovers[: max_graphs - len(schedule)])
    return schedule


@dataclass(frozen=True)
class GraphDatasetPaths:
    graph_id: str
    root: Path
    version_dir: Path
    manifest: Path
    arrays: Path
    samples: Path
    card: Path


class TemporalGraphDatasetRegistry:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root or settings.gnn_dataset_root)
        self.registry_path = self.root / "registry.json"

    def paths_for(self, graph_id: str) -> GraphDatasetPaths:
        version_dir = self.root / graph_id
        return GraphDatasetPaths(
            graph_id=graph_id,
            root=self.root,
            version_dir=version_dir,
            manifest=version_dir / "graph_dataset_manifest.json",
            arrays=version_dir / "graph_arrays.npz",
            samples=version_dir / "graphs.jsonl",
            card=version_dir / "GRAPH_DATASET_CARD.md",
        )

    def read(self) -> dict[str, Any]:
        if not self.registry_path.exists():
            return {"schema_version": "temporal-graph-registry-v1", "datasets": []}
        return json.loads(self.registry_path.read_text(encoding="utf-8"))

    def register(self, manifest: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        registry = self.read()
        datasets = [
            item for item in registry.get("datasets", [])
            if item.get("graph_dataset_id") != manifest["graph_dataset_id"]
        ]
        datasets.append({
            "graph_dataset_id": manifest["graph_dataset_id"],
            "source_dataset_id": manifest["source_dataset_id"],
            "created_at_utc": manifest["created_at_utc"],
            "accepted_graphs": manifest["accepted_graphs"],
            "unique_primary_groups": manifest["unique_primary_groups"],
            "class_distribution": manifest["class_distribution"],
            "average_node_count": manifest["neighbourhood_statistics"]["average_node_count"],
            "secondary_risk_positive_rate": manifest["secondary_risk_positive_rate"],
            "quality_score": manifest["quality"]["score"],
            "training_eligible": manifest["training_eligibility"]["eligible"],
            "manifest_path": str(self.paths_for(manifest["graph_dataset_id"]).manifest),
        })
        datasets.sort(key=lambda item: item["created_at_utc"])
        registry["datasets"] = datasets
        registry["updated_at_utc"] = utc_now_iso()
        self.registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    def latest(self) -> dict[str, Any] | None:
        rows = self.read().get("datasets", [])
        return rows[-1] if rows else None


class TemporalGraphDatasetBuilder:
    def __init__(self) -> None:
        self.source_registry = DatasetRegistry(settings.dataset_engine_root)
        self.registry = TemporalGraphDatasetRegistry()

    def _resolve_source(self, dataset_id: str | None) -> tuple[str, Path, Path, Path, dict[str, Any]]:
        if dataset_id:
            source_id = dataset_id
        else:
            best = self.source_registry.best()
            if not best:
                raise RuntimeError("No governed Dataset Engine dataset is registered.")
            source_id = str(best["dataset_id"])

        dataset_dir = Path(self.source_registry.root) / "datasets" / source_id
        arrays_path = dataset_dir / "dataset_arrays.npz"
        samples_path = dataset_dir / "samples.jsonl"
        manifest_path = dataset_dir / "dataset_manifest.json"
        missing = [path.name for path in (arrays_path, samples_path, manifest_path) if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"Source dataset artifacts are incomplete for {source_id}; missing: {', '.join(missing)}."
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return source_id, arrays_path, samples_path, manifest_path, manifest

    @staticmethod
    def _node_state_from_pair(sequence: np.ndarray, sample: dict[str, Any], norad_id: int) -> np.ndarray:
        if int(sample["object1_norad_id"]) == norad_id:
            return sequence[:, 0:6]
        if int(sample["object2_norad_id"]) == norad_id:
            return sequence[:, 6:12]
        raise KeyError(norad_id)

    @staticmethod
    def _window_indices(
        sorted_epoch_seconds: list[float],
        sorted_indices: list[int],
        anchor_seconds: float,
        window_seconds: float,
    ) -> list[int]:
        left = bisect_left(sorted_epoch_seconds, anchor_seconds - window_seconds)
        right = bisect_right(sorted_epoch_seconds, anchor_seconds + window_seconds)
        return sorted_indices[left:right]

    def build(
        self,
        *,
        dataset_id: str | None = None,
        max_nodes: int = 32,
        max_edges: int = 128,
        max_graphs: int = 5000,
        min_graphs: int = 500,
        min_unique_groups: int = 100,
        epoch_window_minutes: float | None = None,
        neighbourhood_radius_km: float | None = None,
        min_nodes_per_graph: int | None = None,
        min_graphs_per_class: int | None = None,
        min_groups_per_class: int | None = None,
        min_secondary_positive_rate: float | None = None,
        require_chronological_coverage: bool | None = None,
    ) -> dict[str, Any]:
        _assert_leakage_safe_feature_contract()
        if max_nodes < 3:
            raise ValueError("max_nodes must be at least 3 for a neighbourhood graph.")
        if max_edges < 2:
            raise ValueError("max_edges must be at least 2.")
        if max_graphs <= 0:
            raise ValueError("max_graphs must be positive.")

        epoch_window_minutes = float(
            settings.gnn_epoch_window_minutes if epoch_window_minutes is None else epoch_window_minutes
        )
        neighbourhood_radius_km = float(
            settings.gnn_neighbourhood_radius_km if neighbourhood_radius_km is None else neighbourhood_radius_km
        )
        min_nodes_per_graph = int(
            settings.gnn_min_nodes_per_graph if min_nodes_per_graph is None else min_nodes_per_graph
        )
        min_graphs_per_class = int(
            settings.gnn_min_graphs_per_class if min_graphs_per_class is None else min_graphs_per_class
        )
        min_groups_per_class = int(
            settings.gnn_min_groups_per_class if min_groups_per_class is None else min_groups_per_class
        )
        min_secondary_positive_rate = float(
            settings.gnn_min_secondary_positive_rate
            if min_secondary_positive_rate is None
            else min_secondary_positive_rate
        )
        require_chronological_coverage = (
            settings.gnn_require_chronological_coverage
            if require_chronological_coverage is None
            else bool(require_chronological_coverage)
        )
        if epoch_window_minutes <= 0:
            raise ValueError("epoch_window_minutes must be positive.")
        if neighbourhood_radius_km <= 0:
            raise ValueError("neighbourhood_radius_km must be positive.")
        if not 3 <= min_nodes_per_graph <= max_nodes:
            raise ValueError("min_nodes_per_graph must be between 3 and max_nodes.")

        source_id, arrays_path, samples_path, source_manifest_path, source_manifest = self._resolve_source(dataset_id)
        bundle = np.load(arrays_path, allow_pickle=False)
        required_keys = {"X", "y", "assessment_epoch_utc"}
        missing_keys = sorted(required_keys.difference(bundle.files))
        if missing_keys:
            raise RuntimeError(f"Source dataset NPZ is missing keys: {', '.join(missing_keys)}.")
        X = np.asarray(bundle["X"], dtype=np.float32)
        y = np.asarray(bundle["y"], dtype=np.int64)
        epochs = np.asarray(bundle["assessment_epoch_utc"]).astype(str)
        samples = _load_jsonl(samples_path)
        if not (len(X) == len(y) == len(epochs) == len(samples)):
            raise RuntimeError("Source arrays and samples.jsonl have inconsistent lengths.")
        if X.shape[1:] != (SEQUENCE_LENGTH, 18):
            raise RuntimeError(f"Expected source shape (*,20,18), received {X.shape}.")

        epoch_seconds = [_epoch_seconds(epoch) for epoch in epochs]
        sorted_indices = sorted(range(len(samples)), key=lambda index: (epoch_seconds[index], index))
        sorted_epoch_seconds = [epoch_seconds[index] for index in sorted_indices]
        by_class: dict[int, list[int]] = defaultdict(list)
        for index in sorted_indices:
            by_class[int(y[index])].append(index)
        primary_schedule = _round_robin_class_selection(by_class, max_graphs)

        graph_rows: list[dict[str, Any]] = []
        node_tensors: list[np.ndarray] = []
        node_masks: list[np.ndarray] = []
        edge_indices: list[np.ndarray] = []
        edge_attributes: list[np.ndarray] = []
        edge_masks: list[np.ndarray] = []
        primary_edges: list[np.ndarray] = []
        labels: list[int] = []
        secondary_labels: list[int] = []
        congestion_scores: list[float] = []
        groups: list[str] = []
        graph_epochs: list[str] = []
        rejection = Counter()
        class_counts = Counter()
        unique_groups: set[str] = set()
        groups_by_class: dict[str, set[str]] = defaultdict(set)
        node_counts: list[int] = []
        edge_counts: list[int] = []
        temporal_skews: list[float] = []
        radius_backfill_total = 0
        graphs_above_two_nodes = 0
        window_seconds = epoch_window_minutes * 60.0

        for primary_idx in primary_schedule:
            if len(graph_rows) >= max_graphs:
                break
            primary = samples[primary_idx]
            primary_epoch = str(epochs[primary_idx])
            primary_seconds = epoch_seconds[primary_idx]
            window_indices = self._window_indices(
                sorted_epoch_seconds, sorted_indices, primary_seconds, window_seconds
            )
            if primary_idx not in window_indices:
                window_indices.append(primary_idx)

            primary_a = int(primary["object1_norad_id"])
            primary_b = int(primary["object2_norad_id"])
            primary_pos_a = X[primary_idx, -1, 0:3]
            primary_pos_b = X[primary_idx, -1, 6:9]
            midpoint = (primary_pos_a + primary_pos_b) / 2.0

            # Choose the closest-in-time real state sequence for every object in the window.
            state_choice: dict[int, tuple[float, int]] = {}
            incident_labels: dict[int, list[int]] = defaultdict(list)
            pair_candidates: dict[tuple[int, int], list[int]] = defaultdict(list)
            for idx in window_indices:
                sample = samples[idx]
                a = int(sample["object1_norad_id"])
                b = int(sample["object2_norad_id"])
                offset = abs(epoch_seconds[idx] - primary_seconds)
                for node in (a, b):
                    existing = state_choice.get(node)
                    candidate = (offset, idx)
                    if existing is None or candidate < existing:
                        state_choice[node] = candidate
                    incident_labels[node].append(int(y[idx]))
                pair_candidates[(min(a, b), max(a, b))].append(idx)

            # Primary states must come from the exact primary sample.
            state_choice[primary_a] = (0.0, primary_idx)
            state_choice[primary_b] = (0.0, primary_idx)

            final_positions: dict[int, np.ndarray] = {}
            final_states: dict[int, np.ndarray] = {}
            for node, (_offset, source_idx) in state_choice.items():
                state = self._node_state_from_pair(X[source_idx], samples[source_idx], node)
                final_states[node] = state[-1]
                final_positions[node] = state[-1, 0:3]

            ranked_nodes = sorted(
                final_positions,
                key=lambda node: (
                    0 if node in (primary_a, primary_b) else 1,
                    float(np.linalg.norm(final_positions[node] - midpoint)),
                    state_choice[node][0],
                    node,
                ),
            )
            selected_nodes = [
                node for node in ranked_nodes
                if node in (primary_a, primary_b)
                or float(np.linalg.norm(final_positions[node] - midpoint)) <= neighbourhood_radius_km
            ][:max_nodes]

            # Backfill with nearest real observed nodes when the strict radius is sparse.
            backfill_count = 0
            if len(selected_nodes) < min_nodes_per_graph:
                selected_set = set(selected_nodes)
                for node in ranked_nodes:
                    if node in selected_set:
                        continue
                    selected_nodes.append(node)
                    selected_set.add(node)
                    backfill_count += 1
                    if len(selected_nodes) >= min(min_nodes_per_graph, max_nodes):
                        break
            selected_nodes = selected_nodes[:max_nodes]
            if primary_a not in selected_nodes or primary_b not in selected_nodes:
                rejection["primary_pair_not_selected"] += 1
                continue
            if len(selected_nodes) < min_nodes_per_graph:
                rejection["insufficient_neighbour_nodes"] += 1
                continue
            radius_backfill_total += backfill_count
            node_to_local = {node: position for position, node in enumerate(selected_nodes)}

            node_tensor = np.zeros(
                (SEQUENCE_LENGTH, max_nodes, len(NODE_FEATURE_NAMES)), dtype=np.float32
            )
            node_mask = np.zeros((max_nodes,), dtype=np.float32)
            local_density = min(1.0, (len(selected_nodes) - 1) / max(1, max_nodes - 1))
            graph_skews: list[float] = []
            for node in selected_nodes:
                local = node_to_local[node]
                offset_seconds, source_idx = state_choice[node]
                state = self._node_state_from_pair(X[source_idx], samples[source_idx], node)
                edge_labels = incident_labels[node] or [0]
                degree_norm = min(1.0, len(edge_labels) / max(1, max_nodes - 1))
                context = np.asarray([
                    degree_norm,
                    1.0 if node in (primary_a, primary_b) else 0.0,
                    min(1.0, float(offset_seconds) / window_seconds),
                    local_density,
                ], dtype=np.float32)
                node_tensor[:, local, 0:6] = state
                node_tensor[:, local, 6:10] = context
                node_mask[local] = 1.0
                graph_skews.append(float(offset_seconds))

            # One observed edge per NORAD pair, selecting the sample closest to anchor epoch.
            observed_edges: dict[tuple[int, int], tuple[int, int, np.ndarray, int, bool, float]] = {}
            for pair, indices in pair_candidates.items():
                a, b = pair
                if a not in node_to_local or b not in node_to_local:
                    continue
                idx = min(indices, key=lambda item: (abs(epoch_seconds[item] - primary_seconds), item))
                sample = samples[idx]
                object1 = int(sample["object1_norad_id"])
                object2 = int(sample["object2_norad_id"])
                label = int(y[idx])
                rel = X[idx, -1, 12:18].astype(np.float32)
                if (object1, object2) != (a, b):
                    rel = -rel
                distance = float(np.linalg.norm(rel[0:3]))
                offset_norm = min(1.0, abs(epoch_seconds[idx] - primary_seconds) / window_seconds)
                is_primary = pair == (min(primary_a, primary_b), max(primary_a, primary_b))
                observed_edges[pair] = (a, b, rel, label, is_primary, offset_norm)

            # Add geometric k-nearest links so multi-object neighbourhoods are connected.
            geometric_pairs: set[tuple[int, int]] = set(observed_edges)
            neighbour_k = min(3, max(1, len(selected_nodes) - 1))
            for a in selected_nodes:
                candidates = sorted(
                    (b for b in selected_nodes if b != a),
                    key=lambda b: (float(np.linalg.norm(final_positions[b] - final_positions[a])), b),
                )[:neighbour_k]
                for b in candidates:
                    geometric_pairs.add((min(a, b), max(a, b)))

            directed_edges: list[tuple[int, int, np.ndarray, int, bool, bool]] = []
            secondary_present = False
            weighted_risk = 0.0
            undirected_count = 0
            for pair in sorted(geometric_pairs):
                a, b = pair
                if pair in observed_edges:
                    _oa, _ob, rel, label, is_primary, offset_norm = observed_edges[pair]
                    observed = True
                else:
                    state_a = final_states[a]
                    state_b = final_states[b]
                    rel = (state_b - state_a).astype(np.float32)
                    label = 0
                    is_primary = False
                    observed = False
                    offset_norm = min(
                        1.0,
                        max(state_choice[a][0], state_choice[b][0]) / window_seconds,
                    )
                distance = float(np.linalg.norm(rel[0:3]))
                closing_projection = _closing_velocity_projection(rel)
                forward = np.concatenate([
                    rel,
                    np.asarray([distance, closing_projection, 1.0 if observed else 0.0, offset_norm], dtype=np.float32),
                ])
                reverse = np.concatenate([
                    -rel,
                    np.asarray([distance, closing_projection, 1.0 if observed else 0.0, offset_norm], dtype=np.float32),
                ])
                directed_edges.append((node_to_local[a], node_to_local[b], forward, label, is_primary, observed))
                directed_edges.append((node_to_local[b], node_to_local[a], reverse, label, is_primary, observed))
                undirected_count += 1
                if observed:
                    weighted_risk += _risk_weight(label)
                    if not is_primary and label >= 1:
                        secondary_present = True

            directed_edges.sort(
                key=lambda item: (0 if item[4] else 1, 0 if item[5] else 1, -item[3], item[0], item[1])
            )
            directed_edges = directed_edges[:max_edges]
            if len(directed_edges) < 2:
                rejection["insufficient_edges"] += 1
                continue

            edge_index = np.zeros((2, max_edges), dtype=np.int64)
            edge_attr = np.zeros((max_edges, len(EDGE_FEATURE_NAMES)), dtype=np.float32)
            edge_mask = np.zeros((max_edges,), dtype=np.float32)
            primary_local: tuple[int, int] | None = None
            for edge_position, (src, dst, attrs, _label, is_primary, _observed) in enumerate(directed_edges):
                edge_index[:, edge_position] = (src, dst)
                edge_attr[edge_position] = attrs
                edge_mask[edge_position] = 1.0
                if is_primary and primary_local is None:
                    primary_local = (src, dst)
            if primary_local is None:
                rejection["primary_edge_truncated"] += 1
                continue

            group_id = f"{min(primary_a, primary_b)}:{max(primary_a, primary_b)}"
            graph_identity = {
                "schema": GRAPH_SCHEMA_VERSION,
                "source_dataset_id": source_id,
                "source_sample_id": primary.get("sample_id"),
                "epoch": primary_epoch,
                "primary_group": group_id,
                "selected_nodes": selected_nodes,
                "window_minutes": epoch_window_minutes,
                "radius_km": neighbourhood_radius_km,
            }
            graph_id = f"graph-{_sha256(graph_identity)[:20]}"
            observed_edge_count = len(observed_edges)
            congestion = float(weighted_risk / max(1.0, 4.0 * observed_edge_count))
            maximum_skew = max(graph_skews) if graph_skews else 0.0
            row = {
                "graph_id": graph_id,
                "assessment_epoch_utc": primary_epoch,
                "primary_group_id": group_id,
                "primary_object1_norad_id": primary_a,
                "primary_object2_norad_id": primary_b,
                "primary_risk": LABEL_TO_RISK[int(y[primary_idx])],
                "primary_label": int(y[primary_idx]),
                "node_count": len(selected_nodes),
                "directed_edge_count": len(directed_edges),
                "observed_pair_edge_count": observed_edge_count,
                "node_norad_ids": selected_nodes,
                "secondary_risk_present": bool(secondary_present),
                "graph_congestion_score": congestion,
                "source_sample_id": primary.get("sample_id"),
                "epoch_window_minutes": epoch_window_minutes,
                "maximum_neighbour_epoch_skew_seconds": maximum_skew,
                "radius_backfill_count": backfill_count,
            }
            graph_rows.append(row)
            node_tensors.append(node_tensor)
            node_masks.append(node_mask)
            edge_indices.append(edge_index)
            edge_attributes.append(edge_attr)
            edge_masks.append(edge_mask)
            primary_edges.append(np.asarray(primary_local, dtype=np.int64))
            labels.append(int(y[primary_idx]))
            secondary_labels.append(int(secondary_present))
            congestion_scores.append(congestion)
            groups.append(group_id)
            graph_epochs.append(primary_epoch)
            risk_name = LABEL_TO_RISK[int(y[primary_idx])]
            class_counts[risk_name] += 1
            unique_groups.add(group_id)
            groups_by_class[risk_name].add(group_id)
            node_counts.append(len(selected_nodes))
            edge_counts.append(len(directed_edges))
            temporal_skews.append(maximum_skew)
            if len(selected_nodes) > 2:
                graphs_above_two_nodes += 1

        identity = {
            "schema": GRAPH_SCHEMA_VERSION,
            "source_dataset_id": source_id,
            "source_dataset_identity": source_manifest.get("identity", {}),
            "max_nodes": max_nodes,
            "max_edges": max_edges,
            "max_graphs": max_graphs,
            "epoch_window_minutes": epoch_window_minutes,
            "neighbourhood_radius_km": neighbourhood_radius_km,
            "min_nodes_per_graph": min_nodes_per_graph,
            "split_governance": "HYBRID_TEMPORAL_DEVELOPMENT_GROUP_ISOLATED_FUTURE_TEST",
            "accepted_graph_ids": sorted(row["graph_id"] for row in graph_rows),
        }
        graph_dataset_id = f"orbitguard-graph-{_sha256(identity)[:16]}"
        paths = self.registry.paths_for(graph_dataset_id)
        paths.version_dir.mkdir(parents=True, exist_ok=True)

        graph_count = len(graph_rows)
        y_primary_array = np.asarray(labels, dtype=np.int64)
        y_secondary_array = np.asarray(secondary_labels, dtype=np.int64)
        epoch_array = np.asarray(graph_epochs)
        hybrid_split, hybrid_report = _hybrid_temporal_split_plan(
            y_primary_array, y_secondary_array, epoch_array, np.asarray(groups)
        )
        max_node_ids = np.zeros((graph_count, max_nodes), dtype=np.int64)
        for graph_position, row in enumerate(graph_rows):
            ids = np.asarray(row["node_norad_ids"], dtype=np.int64)[:max_nodes]
            max_node_ids[graph_position, : len(ids)] = ids
        if graph_count:
            save_payload = dict(
                node_features=np.stack(node_tensors),
                node_mask=np.stack(node_masks),
                edge_index=np.stack(edge_indices),
                edge_features=np.stack(edge_attributes),
                edge_mask=np.stack(edge_masks),
                primary_edge=np.stack(primary_edges),
                y_primary=y_primary_array,
                y_secondary=y_secondary_array,
                graph_congestion=np.asarray(congestion_scores, dtype=np.float32),
                groups=np.asarray(groups),
                assessment_epoch_utc=epoch_array,
                node_norad_ids=max_node_ids,
                node_feature_names=np.asarray(NODE_FEATURE_NAMES),
                edge_feature_names=np.asarray(EDGE_FEATURE_NAMES),
            )
            if hybrid_split is not None:
                save_payload.update({f"hybrid_{name}": idx for name, idx in hybrid_split.items()})
            np.savez_compressed(paths.arrays, **save_payload)
        else:
            np.savez_compressed(
                paths.arrays,
                node_features=np.empty((0, SEQUENCE_LENGTH, max_nodes, len(NODE_FEATURE_NAMES)), dtype=np.float32),
                node_mask=np.empty((0, max_nodes), dtype=np.float32),
                edge_index=np.empty((0, 2, max_edges), dtype=np.int64),
                edge_features=np.empty((0, max_edges, len(EDGE_FEATURE_NAMES)), dtype=np.float32),
                edge_mask=np.empty((0, max_edges), dtype=np.float32),
                primary_edge=np.empty((0, 2), dtype=np.int64),
                y_primary=np.empty((0,), dtype=np.int64),
                y_secondary=np.empty((0,), dtype=np.int64),
                graph_congestion=np.empty((0,), dtype=np.float32),
                groups=np.asarray([], dtype=str),
                assessment_epoch_utc=np.asarray([], dtype=str),
                node_norad_ids=np.empty((0, max_nodes), dtype=np.int64),
                node_feature_names=np.asarray(NODE_FEATURE_NAMES),
                edge_feature_names=np.asarray(EDGE_FEATURE_NAMES),
            )
        with paths.samples.open("w", encoding="utf-8") as handle:
            for row in graph_rows:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")

        represented = len([risk for risk in ("LOW", "MED", "HIGH") if class_counts[risk] > 0]) / 3.0
        group_coverage = min(1.0, len(unique_groups) / max(1, min_unique_groups))
        graph_coverage = min(1.0, graph_count / max(1, min_graphs))
        secondary_rate = float(np.mean(secondary_labels)) if secondary_labels else 0.0
        multi_node_rate = float(graphs_above_two_nodes / graph_count) if graph_count else 0.0
        average_nodes = float(np.mean(node_counts)) if node_counts else 0.0
        average_edges = float(np.mean(edge_counts)) if edge_counts else 0.0
        average_skew = float(np.mean(temporal_skews)) if temporal_skews else 0.0
        maximum_skew = float(np.max(temporal_skews)) if temporal_skews else 0.0
        secondary_balance_score = min(1.0, secondary_rate / max(min_secondary_positive_rate, 1e-9))
        node_richness_score = min(1.0, average_nodes / max(1, min_nodes_per_graph))
        quality_score = round(
            0.20 * graph_coverage
            + 0.20 * represented
            + 0.20 * group_coverage
            + 0.20 * secondary_balance_score
            + 0.20 * node_richness_score,
            6,
        )

        blockers: list[str] = []
        if graph_count < min_graphs:
            blockers.append(f"Only {graph_count} graphs; need {min_graphs}.")
        if len(unique_groups) < min_unique_groups:
            blockers.append(f"Only {len(unique_groups)} unique primary groups; need {min_unique_groups}.")
        for risk in ("LOW", "MED", "HIGH"):
            if class_counts[risk] < min_graphs_per_class:
                blockers.append(
                    f"{risk} has {class_counts[risk]} graphs; need {min_graphs_per_class}."
                )
            if len(groups_by_class[risk]) < min_groups_per_class:
                blockers.append(
                    f"{risk} has {len(groups_by_class[risk])} unique groups; need {min_groups_per_class}."
                )
        if average_nodes < min_nodes_per_graph:
            blockers.append(
                f"Average node count is {average_nodes:.2f}; need at least {min_nodes_per_graph}."
            )
        if multi_node_rate < 0.90:
            blockers.append(
                f"Only {multi_node_rate:.1%} of graphs contain more than two nodes; need 90%."
            )
        if secondary_rate < min_secondary_positive_rate:
            blockers.append(
                f"Secondary-risk positive rate is {secondary_rate:.3f}; need at least {min_secondary_positive_rate:.3f}."
            )
        if secondary_rate >= 0.95:
            blockers.append("Secondary-risk target is nearly all-positive; require both classes.")
        if require_chronological_coverage and not hybrid_report["available"]:
            blockers.append(
                "Could not create hybrid temporal governance partitions with a group-isolated development validation and a strictly future untouched test with full target coverage."
            )

        manifest = {
            "graph_dataset_id": graph_dataset_id,
            "created_at_utc": utc_now_iso(),
            "schema_version": GRAPH_SCHEMA_VERSION,
            "source_dataset_id": source_id,
            "source_dataset_manifest": str(source_manifest_path),
            "source_mode": "GOVERNED_PAIR_SEQUENCES_TO_TEMPORAL_ORBITAL_NEIGHBOURHOODS",
            "sequence_length": SEQUENCE_LENGTH,
            "max_nodes": max_nodes,
            "max_directed_edges": max_edges,
            "epoch_window_minutes": epoch_window_minutes,
            "neighbourhood_radius_km": neighbourhood_radius_km,
            "minimum_nodes_per_graph": min_nodes_per_graph,
            "node_feature_count": len(NODE_FEATURE_NAMES),
            "edge_feature_count": len(EDGE_FEATURE_NAMES),
            "node_feature_names": list(NODE_FEATURE_NAMES),
            "edge_feature_names": list(EDGE_FEATURE_NAMES),
            "target_derived_feature_blacklist": sorted(TARGET_DERIVED_FEATURE_BLACKLIST),
            "leakage_safe_feature_contract": True,
            "hybrid_temporal_split_plan": hybrid_report,
            "chronological_split_plan": hybrid_report,
            "require_chronological_coverage": require_chronological_coverage,
            "accepted_graphs": graph_count,
            "unique_primary_groups": len(unique_groups),
            "unique_groups_by_class": {
                risk: len(groups_by_class[risk]) for risk in ("LOW", "MED", "HIGH")
            },
            "unique_epochs": len(set(graph_epochs)),
            "class_distribution": {
                risk: int(class_counts[risk]) for risk in ("LOW", "MED", "HIGH")
            },
            "secondary_risk_distribution": {
                "NEGATIVE": int(secondary_labels.count(0)),
                "POSITIVE": int(secondary_labels.count(1)),
            },
            "secondary_risk_positive_rate": secondary_rate,
            "neighbourhood_statistics": {
                "average_node_count": average_nodes,
                "minimum_node_count": int(min(node_counts)) if node_counts else 0,
                "maximum_node_count": int(max(node_counts)) if node_counts else 0,
                "graphs_above_two_nodes": graphs_above_two_nodes,
                "graphs_above_two_nodes_rate": multi_node_rate,
                "average_directed_edge_count": average_edges,
                "average_maximum_epoch_skew_seconds": average_skew,
                "maximum_epoch_skew_seconds": maximum_skew,
                "radius_backfill_nodes": radius_backfill_total,
            },
            "rejected_graphs": int(sum(rejection.values())),
            "rejection_reasons": dict(rejection),
            "quality": {"score": quality_score},
            "training_eligibility": {
                "eligible": not blockers,
                "minimum_graphs": min_graphs,
                "minimum_unique_primary_groups": min_unique_groups,
                "minimum_graphs_per_class": min_graphs_per_class,
                "minimum_groups_per_class": min_groups_per_class,
                "minimum_secondary_positive_rate": min_secondary_positive_rate,
                "minimum_average_nodes": min_nodes_per_graph,
                "blockers": blockers,
            },
            "governance": {
                "primary_selection": "Near-balanced deterministic sampling across LOW/MED/HIGH.",
                "group_key": "sorted primary NORAD pair",
                "chronological_key": "assessment_epoch_utc",
                "neighbour_state_rule": "Closest real accepted sequence inside the temporal window; no interpolation.",
                "geometric_edge_rule": "K-nearest links derived from observed final states; observed conjunction edges are flagged separately.",
                "no_synthetic_trajectories": True,
                "no_interpolation": True,
                "secondary_target_definition": "Any observed non-primary MED/HIGH conjunction edge anywhere in the selected temporal neighbourhood.",
                "target_derived_features_removed": True,
                "hybrid_temporal_split_embedded": hybrid_report["available"],
                "future_test_epoch_isolated": hybrid_report["available"],
                "closing_velocity_projection_definition": "Dot(relative_position, relative_velocity) / distance; negative values indicate closing geometry.",
                "intended_use": "Offline temporal edge-aware GNN research and operator decision support only.",
            },
            "artifacts": {
                "graph_arrays_npz": str(paths.arrays),
                "graphs_jsonl": str(paths.samples),
                "graph_dataset_card": str(paths.card),
            },
            "identity": identity,
        }
        paths.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        paths.card.write_text(self.render_card(manifest), encoding="utf-8")
        self.registry.register(manifest)
        return manifest

    @staticmethod
    def render_card(manifest: dict[str, Any]) -> str:
        classes = "\n".join(
            f"- **{risk}:** {manifest['class_distribution'][risk]:,} graphs / "
            f"{manifest['unique_groups_by_class'][risk]:,} unique groups"
            for risk in ("LOW", "MED", "HIGH")
        )
        blockers = "\n".join(
            f"- {item}" for item in manifest["training_eligibility"]["blockers"]
        ) or "- None"
        neighbourhood = manifest["neighbourhood_statistics"]
        return f"""# ORBITGUARD Temporal Orbital-Neighbourhood Graph Dataset Card

## Identity

- **Graph dataset ID:** `{manifest['graph_dataset_id']}`
- **Source pair dataset:** `{manifest['source_dataset_id']}`
- **Created (UTC):** {manifest['created_at_utc']}
- **Schema:** `{manifest['schema_version']}`

## Tensor contract

- **Temporal steps:** {manifest['sequence_length']}
- **Maximum nodes:** {manifest['max_nodes']}
- **Maximum directed edges:** {manifest['max_directed_edges']}
- **Node features:** {manifest['node_feature_count']}
- **Edge features:** {manifest['edge_feature_count']}

## Neighbourhood construction

- **Temporal window:** ±{manifest['epoch_window_minutes']:.1f} minutes
- **Spatial radius:** {manifest['neighbourhood_radius_km']:.1f} km
- **Minimum nodes:** {manifest['minimum_nodes_per_graph']}
- **Average nodes:** {neighbourhood['average_node_count']:.2f}
- **Graphs with >2 nodes:** {neighbourhood['graphs_above_two_nodes_rate']:.1%}
- **Average directed edges:** {neighbourhood['average_directed_edge_count']:.2f}
- **Average maximum temporal skew:** {neighbourhood['average_maximum_epoch_skew_seconds']:.1f} s

## Coverage

- **Accepted graphs:** {manifest['accepted_graphs']:,}
- **Unique primary NORAD groups:** {manifest['unique_primary_groups']:,}
- **Unique epochs:** {manifest['unique_epochs']:,}
- **Secondary-risk positive rate:** {manifest['secondary_risk_positive_rate']:.3f}

## Primary risk distribution

{classes}

## Governance

Every node trajectory is copied from an accepted real Space-Track GP History + SGP4 sequence. Neighbour states use the closest accepted sequence inside the declared temporal window. No trajectory is fabricated or interpolated. Geometric K-nearest edges are distinguished from observed conjunction edges. Risk-derived node/edge inputs are excluded by an enforced blacklist. The artifact embeds a hybrid temporal split when feasible: group-isolated train/validation from an earlier development era and a strictly future untouched test.

## Training readiness

- **Eligible:** {manifest['training_eligibility']['eligible']}

### Blockers

{blockers}

## Intended use

Offline temporal edge-aware GNN development, orbital-neighbourhood congestion analysis, secondary-conjunction screening research, and operator decision support. This artifact must not authorize spacecraft maneuvers.
"""


graph_dataset_builder = TemporalGraphDatasetBuilder()
graph_dataset_registry = TemporalGraphDatasetRegistry()
