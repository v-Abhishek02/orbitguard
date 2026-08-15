"""Scientific leakage and shortcut audit for ORBITGUARD temporal graph datasets."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier

from backend.config import settings

RISK_DERIVED_TOKENS = (
    "risk", "label", "target", "high_fraction", "med_fraction",
    "secondary", "incident_high", "incident_med",
)


@dataclass
class AuditDataset:
    root: Path
    arrays: dict[str, np.ndarray]
    rows: list[dict[str, Any]]
    node_feature_names: list[str]
    edge_feature_names: list[str]


def _jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise RuntimeError(f"Invalid graph row at {path}:{line_number}")
            rows.append(row)
    return rows


def load_audit_dataset(graph_dataset_id: str) -> AuditDataset:
    root = Path(settings.gnn_dataset_root) / graph_dataset_id
    arrays_path = root / "graph_arrays.npz"
    rows_path = root / "graphs.jsonl"
    if not arrays_path.exists() or not rows_path.exists():
        raise FileNotFoundError(f"Incomplete graph dataset: {graph_dataset_id}")
    loaded = np.load(arrays_path, allow_pickle=False)
    arrays = {name: loaded[name] for name in loaded.files}
    rows = _jsonl(rows_path)
    graph_count = int(arrays["y_primary"].shape[0])
    if len(rows) != graph_count:
        raise RuntimeError(
            f"graphs.jsonl row count ({len(rows)}) does not match arrays ({graph_count})."
        )
    return AuditDataset(
        root=root,
        arrays=arrays,
        rows=rows,
        node_feature_names=[str(x) for x in arrays["node_feature_names"].tolist()],
        edge_feature_names=[str(x) for x in arrays["edge_feature_names"].tolist()],
    )


def target_derived_features(dataset: AuditDataset) -> dict[str, list[dict[str, Any]]]:
    def classify(names: list[str]) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        for index, name in enumerate(names):
            lowered = name.lower()
            matches = sorted({token for token in RISK_DERIVED_TOKENS if token in lowered})
            if matches:
                output.append({"index": index, "name": name, "matched_tokens": matches})
        return output
    return {
        "node": classify(dataset.node_feature_names),
        "edge": classify(dataset.edge_feature_names),
    }


def _graph_aggregate_features(dataset: AuditDataset, *, geometry_only: bool) -> np.ndarray:
    arrays = dataset.arrays
    node = arrays["node_features"].astype(np.float64)
    edge = arrays["edge_features"].astype(np.float64)
    node_mask = arrays["node_mask"] > 0.5
    edge_mask = arrays["edge_mask"] > 0.5

    node_keep = np.ones(node.shape[-1], dtype=bool)
    edge_keep = np.ones(edge.shape[-1], dtype=bool)
    if geometry_only:
        flagged = target_derived_features(dataset)
        for item in flagged["node"]:
            node_keep[item["index"]] = False
        for item in flagged["edge"]:
            edge_keep[item["index"]] = False

    node = node[..., node_keep]
    edge = edge[..., edge_keep]
    features: list[np.ndarray] = []
    for graph_index in range(node.shape[0]):
        valid_nodes = node[graph_index, :, node_mask[graph_index], :]
        valid_edges = edge[graph_index, edge_mask[graph_index], :]
        if valid_nodes.size:
            node_flat = valid_nodes.reshape(-1, valid_nodes.shape[-1])
            node_summary = np.concatenate([
                np.nanmean(node_flat, axis=0),
                np.nanstd(node_flat, axis=0),
                np.nanmin(node_flat, axis=0),
                np.nanmax(node_flat, axis=0),
            ])
        else:
            node_summary = np.zeros(int(np.sum(node_keep)) * 4, dtype=np.float64)
        if valid_edges.size:
            edge_summary = np.concatenate([
                np.nanmean(valid_edges, axis=0),
                np.nanstd(valid_edges, axis=0),
                np.nanmin(valid_edges, axis=0),
                np.nanmax(valid_edges, axis=0),
            ])
        else:
            edge_summary = np.zeros(int(np.sum(edge_keep)) * 4, dtype=np.float64)
        features.append(np.concatenate([node_summary, edge_summary]))
    return np.nan_to_num(np.asarray(features), nan=0.0, posinf=0.0, neginf=0.0)


def _group_split(groups: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(groups))
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train, test = next(splitter.split(indices, groups=groups))
    return train, test


def shortcut_baselines(dataset: AuditDataset, *, seed: int = 42) -> dict[str, Any]:
    groups = dataset.arrays["groups"].astype(str)
    y_primary = dataset.arrays["y_primary"].astype(int)
    y_secondary = dataset.arrays["y_secondary"].astype(int)
    train, test = _group_split(groups, seed)

    def evaluate(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=seed)
        model.fit(x[train], y[train])
        pred = model.predict(x[test])
        return {
            "macro_f1": float(f1_score(y[test], pred, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y[test], pred)),
        }

    full = _graph_aggregate_features(dataset, geometry_only=False)
    geometry = _graph_aggregate_features(dataset, geometry_only=True)
    rng = np.random.default_rng(seed)
    permuted_primary = rng.permutation(y_primary)
    permuted_secondary = rng.permutation(y_secondary)

    return {
        "split": {"train": int(len(train)), "test": int(len(test)), "group_isolated": True},
        "full_features": {
            "primary": evaluate(full, y_primary),
            "secondary": evaluate(full, y_secondary),
        },
        "geometry_only": {
            "primary": evaluate(geometry, y_primary),
            "secondary": evaluate(geometry, y_secondary),
        },
        "label_permutation_sanity": {
            "primary": evaluate(geometry, permuted_primary),
            "secondary": evaluate(geometry, permuted_secondary),
        },
    }


def exact_duplicate_audit(dataset: AuditDataset) -> dict[str, Any]:
    arrays = dataset.arrays
    hashes: list[str] = []
    for index in range(len(dataset.rows)):
        digest = hashlib.sha256()
        for key in ("node_features", "node_mask", "edge_index", "edge_features", "edge_mask", "primary_edge"):
            digest.update(np.ascontiguousarray(arrays[key][index]).tobytes())
        hashes.append(digest.hexdigest())
    counts = Counter(hashes)
    duplicate_groups = [count for count in counts.values() if count > 1]
    return {
        "graphs": len(hashes),
        "unique_tensor_hashes": len(counts),
        "duplicate_graphs": int(sum(count - 1 for count in duplicate_groups)),
        "duplicate_clusters": len(duplicate_groups),
        "maximum_cluster_size": max(duplicate_groups, default=1),
    }


def split_overlap_audit(dataset: AuditDataset, split_indices_path: Path | None) -> dict[str, Any]:
    if split_indices_path is None or not split_indices_path.exists():
        return {"available": False}
    split = np.load(split_indices_path, allow_pickle=False)
    groups = dataset.arrays["groups"].astype(str)
    epochs = dataset.arrays["assessment_epoch_utc"].astype(str)
    object_sets = [set(map(int, row.get("node_norad_ids", []))) for row in dataset.rows]

    def overlap(a: str, b: str, values: np.ndarray) -> int:
        return len(set(values[split[a]]) & set(values[split[b]]))

    def objects(name: str) -> set[int]:
        result: set[int] = set()
        for idx in split[name]:
            result.update(object_sets[int(idx)])
        return result

    train_objects, val_objects, test_objects = objects("train"), objects("validation"), objects("test")
    ranges: dict[str, dict[str, str]] = {}
    for name in ("train", "validation", "test"):
        ordered = sorted(epochs[split[name]].tolist())
        ranges[name] = {"earliest": ordered[0], "latest": ordered[-1]}
    return {
        "available": True,
        "group_overlap": {
            "train_validation": overlap("train", "validation", groups),
            "train_test": overlap("train", "test", groups),
            "validation_test": overlap("validation", "test", groups),
        },
        "exact_epoch_overlap": {
            "train_validation": overlap("train", "validation", epochs),
            "train_test": overlap("train", "test", epochs),
            "validation_test": overlap("validation", "test", epochs),
        },
        "norad_object_overlap": {
            "train_validation": len(train_objects & val_objects),
            "train_test": len(train_objects & test_objects),
            "validation_test": len(val_objects & test_objects),
        },
        "unique_objects": {
            "train": len(train_objects), "validation": len(val_objects), "test": len(test_objects),
        },
        "epoch_ranges": ranges,
    }


def chronological_holdout_audit(dataset: AuditDataset) -> dict[str, Any]:
    epochs = dataset.arrays["assessment_epoch_utc"].astype(str)
    order = np.argsort(epochs)
    n = len(order)
    train = order[: int(n * 0.70)]
    validation = order[int(n * 0.70): int(n * 0.85)]
    test = order[int(n * 0.85):]
    y_primary = dataset.arrays["y_primary"].astype(int)
    y_secondary = dataset.arrays["y_secondary"].astype(int)

    def summary(idx):
        selected_epochs = [
            str(value)
            for value in epochs[idx].tolist()
        ]

        return {
            "samples": int(len(idx)),
            "earliest": min(selected_epochs),
            "latest": max(selected_epochs),
        }
    return {
        "train": summary(train),
        "validation": summary(validation),
        "test": summary(test),
        "full_target_coverage": all(
            len(np.unique(y_primary[idx])) == 3 and len(np.unique(y_secondary[idx])) == 2
            for idx in (train, validation, test)
        ),
    }



def embedded_hybrid_split_audit(dataset: AuditDataset) -> dict[str, Any]:
    arrays = dataset.arrays
    required = {"hybrid_train", "hybrid_validation", "hybrid_test"}
    if not required.issubset(set(arrays.files)):
        return {"available": False}
    split = {name: arrays[f"hybrid_{name}"].astype(int) for name in ("train", "validation", "test")}
    epochs = arrays["assessment_epoch_utc"].astype(str)
    groups = arrays["groups"].astype(str)
    y_primary = arrays["y_primary"].astype(int)
    y_secondary = arrays["y_secondary"].astype(int)

    def coverage(idx: np.ndarray) -> bool:
        return set(np.unique(y_primary[idx]).tolist()) == {0, 1, 2} and set(np.unique(y_secondary[idx]).tolist()) == {0, 1}

    dev_epochs = set(epochs[split["train"]]) | set(epochs[split["validation"]])
    test_epochs = set(epochs[split["test"]])
    group_sets = {name: set(groups[idx]) for name, idx in split.items()}
    return {
        "available": True,
        "sizes": {name: int(len(idx)) for name, idx in split.items()},
        "full_target_coverage": all(coverage(idx) for idx in split.values()),
        "future_test_epoch_isolated": not bool(dev_epochs & test_epochs),
        "test_strictly_later": max(dev_epochs) < min(test_epochs),
        "primary_group_isolated": (
            group_sets["train"].isdisjoint(group_sets["validation"] | group_sets["test"])
            and group_sets["validation"].isdisjoint(group_sets["test"])
        ),
    }

def object_component_audit(dataset: AuditDataset) -> dict[str, Any]:
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for row in dataset.rows:
        objects = [int(value) for value in row.get("node_norad_ids", [])]
        for obj in objects:
            parent.setdefault(obj, obj)
        for obj in objects[1:]:
            union(objects[0], obj)

    components: dict[int, set[int]] = defaultdict(set)
    for obj in parent:
        components[find(obj)].add(obj)
    sizes = sorted((len(values) for values in components.values()), reverse=True)
    total_objects = sum(sizes)
    largest_fraction = (sizes[0] / total_objects) if sizes and total_objects else 0.0
    return {
        "unique_objects": total_objects,
        "connected_components": len(sizes),
        "largest_component_objects": sizes[0] if sizes else 0,
        "largest_component_fraction": float(largest_fraction),
        "top_component_sizes": sizes[:10],
        "strict_three_way_object_component_split_feasible": len(sizes) >= 3 and largest_fraction < 0.85,
    }


def run_leakage_audit(
    *, graph_dataset_id: str, split_indices_path: str | None = None, seed: int = 42
) -> dict[str, Any]:
    dataset = load_audit_dataset(graph_dataset_id)
    split_path = Path(split_indices_path) if split_indices_path else None
    derived = target_derived_features(dataset)
    baselines = shortcut_baselines(dataset, seed=seed)
    duplicates = exact_duplicate_audit(dataset)
    overlap = split_overlap_audit(dataset, split_path)
    chronological = chronological_holdout_audit(dataset)
    hybrid = embedded_hybrid_split_audit(dataset)
    components = object_component_audit(dataset)

    full_primary = baselines["full_features"]["primary"]["macro_f1"]
    geom_primary = baselines["geometry_only"]["primary"]["macro_f1"]
    full_secondary = baselines["full_features"]["secondary"]["macro_f1"]
    geom_secondary = baselines["geometry_only"]["secondary"]["macro_f1"]
    perm_primary = baselines["label_permutation_sanity"]["primary"]["macro_f1"]
    perm_secondary = baselines["label_permutation_sanity"]["secondary"]["macro_f1"]

    checks = {
        "no_target_derived_features": not derived["node"] and not derived["edge"],
        "no_exact_duplicate_graphs": duplicates["duplicate_graphs"] == 0,
        "permuted_primary_near_chance": perm_primary <= 0.45,
        "permuted_secondary_near_chance": perm_secondary <= 0.60,
        "geometry_primary_retains_signal": geom_primary >= 0.55,
        "geometry_secondary_retains_signal": geom_secondary >= 0.55,
        "chronological_target_coverage": (
            hybrid.get("full_target_coverage", False)
            if hybrid.get("available", False)
            else chronological["full_target_coverage"]
        ),
        "hybrid_temporal_split_available": hybrid.get("available", False),
        "hybrid_temporal_full_target_coverage": hybrid.get("full_target_coverage", False),
        "hybrid_future_test_epoch_isolated": hybrid.get("future_test_epoch_isolated", False),
        "hybrid_future_test_strictly_later": hybrid.get("test_strictly_later", False),
        "hybrid_primary_group_isolated": hybrid.get("primary_group_isolated", False),
    }
    if overlap.get("available"):
        checks["no_primary_group_overlap"] = all(value == 0 for value in overlap["group_overlap"].values())
    blockers = [name for name, passed in checks.items() if not passed]

    report = {
        "schema_version": "orbitguard-gnn-leakage-audit-v1",
        "graph_dataset_id": graph_dataset_id,
        "feature_names": {
            "node": dataset.node_feature_names,
            "edge": dataset.edge_feature_names,
        },
        "target_derived_features": derived,
        "shortcut_baselines": baselines,
        "shortcut_deltas": {
            "primary_full_minus_geometry_macro_f1": float(full_primary - geom_primary),
            "secondary_full_minus_geometry_macro_f1": float(full_secondary - geom_secondary),
        },
        "duplicates": duplicates,
        "existing_split_overlap": overlap,
        "chronological_holdout": chronological,
        "hybrid_temporal_governance": hybrid,
        "object_components": components,
        "audit_checks": checks,
        "strict_audit_passed": all(checks.values()),
        "blockers": blockers,
        "interpretation": {
            "operational_approval": False,
            "recommended_model_mode": "RESEARCH_BASELINE_UNTIL_AUDIT_BLOCKERS_RESOLVED",
            "risk_derived_features_must_be_removed_before_final_training": bool(derived["node"] or derived["edge"]),
        },
    }
    output = dataset.root / "gnn_leakage_audit.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(output)
    return report
