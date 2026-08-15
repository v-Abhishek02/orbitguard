"""Governed multi-task training for the temporal edge-aware GAT."""
from __future__ import annotations

import json
import random
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from backend.config import settings
from backend.gnn_evaluation_service import activation_gates, evaluate_predictions
from backend.gnn_model import build_temporal_edge_gat


@dataclass
class GraphBundle:
    inputs: dict[str, np.ndarray]
    y_primary: np.ndarray
    y_secondary: np.ndarray
    congestion: np.ndarray
    groups: np.ndarray
    epochs: np.ndarray
    node_norad_ids: np.ndarray | None
    manifest: dict[str, Any]
    dataset_dir: Path


def _dataset_dir(graph_dataset_id: str) -> Path:
    path = settings.gnn_dataset_root / graph_dataset_id
    if not path.exists():
        raise FileNotFoundError(f"Unknown graph dataset: {graph_dataset_id}")
    return path


def load_graph_bundle(graph_dataset_id: str) -> GraphBundle:
    root = _dataset_dir(graph_dataset_id)
    manifest = json.loads((root / "graph_dataset_manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("training_eligibility", {}).get("eligible", False):
        raise RuntimeError("Graph dataset is not training eligible.")
    data = np.load(root / "graph_arrays.npz", allow_pickle=False)
    node_names = set(data["node_feature_names"].astype(str).tolist())
    edge_names = set(data["edge_feature_names"].astype(str).tolist())
    forbidden = {"incident_high_fraction", "incident_med_fraction", "risk_label_scaled"}
    present = forbidden & (node_names | edge_names)
    if settings.gnn_remove_target_derived_features and present:
        raise RuntimeError(
            "Graph dataset contains target-derived features: " + ", ".join(sorted(present))
        )
    return GraphBundle(
        inputs={
            "node_features": data["node_features"].astype(np.float32),
            "node_mask": data["node_mask"].astype(np.float32),
            "edge_index": data["edge_index"].astype(np.int32),
            "edge_features": data["edge_features"].astype(np.float32),
            "edge_mask": data["edge_mask"].astype(np.float32),
        },
        y_primary=data["y_primary"].astype(np.int64),
        y_secondary=data["y_secondary"].astype(np.int64),
        congestion=data["graph_congestion"].astype(np.float32),
        groups=data["groups"].astype(str),
        epochs=data["assessment_epoch_utc"].astype(str),
        node_norad_ids=(data["node_norad_ids"].astype(np.int64) if "node_norad_ids" in data.files else None),
        manifest=manifest,
        dataset_dir=root,
    )


def hybrid_temporal_governed_split(bundle: GraphBundle) -> dict[str, np.ndarray] | None:
    keys = {
        "train": "hybrid_train",
        "validation": "hybrid_validation",
        "test": "hybrid_test",
    }
    data = np.load(bundle.dataset_dir / "graph_arrays.npz", allow_pickle=False)
    if not all(key in data.files for key in keys.values()):
        return None
    split = {name: np.asarray(data[key], dtype=np.int64) for name, key in keys.items()}
    if not all(len(idx) > 0 for idx in split.values()):
        return None

    test_epochs = set(bundle.epochs[split["test"]].tolist())
    development_epochs = set(bundle.epochs[split["train"]].tolist()) | set(
        bundle.epochs[split["validation"]].tolist()
    )
    if development_epochs & test_epochs:
        raise RuntimeError("Embedded hybrid split contains development/test epoch overlap.")
    if max(development_epochs) >= min(test_epochs):
        raise RuntimeError("Embedded hybrid split test is not strictly later than development.")

    train_groups = set(bundle.groups[split["train"]].tolist())
    validation_groups = set(bundle.groups[split["validation"]].tolist())
    test_groups = set(bundle.groups[split["test"]].tolist())
    if train_groups & validation_groups or train_groups & test_groups or validation_groups & test_groups:
        raise RuntimeError("Embedded hybrid split contains primary-group leakage.")
    return split


def grouped_split(bundle: GraphBundle, seed: int) -> dict[str, np.ndarray]:
    indices = np.arange(len(bundle.y_primary))
    for attempt in range(100):
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed + attempt)
        train, holdout = next(splitter.split(indices, bundle.y_primary, bundle.groups))
        splitter2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1000 + attempt)
        val_rel, test_rel = next(splitter2.split(holdout, bundle.y_primary[holdout], bundle.groups[holdout]))
        val, test = holdout[val_rel], holdout[test_rel]
        if all(len(np.unique(bundle.y_primary[idx])) == 3 for idx in (train, val, test)) and all(
            len(np.unique(bundle.y_secondary[idx])) == 2 for idx in (train, val, test)
        ):
            split = {"train": train, "validation": val, "test": test}
            train_groups, val_groups, test_groups = map(lambda x: set(bundle.groups[x]), (train, val, test))
            if train_groups.isdisjoint(val_groups | test_groups) and val_groups.isdisjoint(test_groups):
                return split
    raise RuntimeError("Could not produce group-isolated splits with full target coverage. Build a larger graph dataset.")


def _fit_scalers(bundle: GraphBundle, train: np.ndarray) -> tuple[StandardScaler, StandardScaler, dict[str, np.ndarray]]:
    node = bundle.inputs["node_features"].copy()
    edge = bundle.inputs["edge_features"].copy()
    node_mask = bundle.inputs["node_mask"]
    edge_mask = bundle.inputs["edge_mask"]
    node_scaler = StandardScaler()
    edge_scaler = StandardScaler()
    train_node = node[train].transpose(0, 2, 1, 3).reshape(-1, node.shape[-1])
    repeated_node_mask = np.repeat(node_mask[train].reshape(-1), node.shape[1]) > 0.5
    node_scaler.fit(train_node[repeated_node_mask])
    train_edge = edge[train].reshape(-1, edge.shape[-1])
    edge_scaler.fit(train_edge[edge_mask[train].reshape(-1) > 0.5])
    flat_node = node.transpose(0, 2, 1, 3).reshape(-1, node.shape[-1])
    flat_node = node_scaler.transform(flat_node).reshape(node.shape[0], node.shape[2], node.shape[1], node.shape[3]).transpose(0, 2, 1, 3)
    flat_edge = edge_scaler.transform(edge.reshape(-1, edge.shape[-1])).reshape(edge.shape)
    transformed = dict(bundle.inputs)
    transformed["node_features"] = flat_node.astype(np.float32) * node_mask[:, None, :, None]
    transformed["edge_features"] = flat_edge.astype(np.float32) * edge_mask[..., None]
    return node_scaler, edge_scaler, transformed


def _slice(inputs: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    return {key: value[idx] for key, value in inputs.items()}


def _targets(bundle: GraphBundle, idx: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "primary_risk": tf.keras.utils.to_categorical(bundle.y_primary[idx], 3),
        "secondary_risk": bundle.y_secondary[idx].astype(np.float32),
        "graph_congestion": bundle.congestion[idx].astype(np.float32),
    }


def _prediction(model: tf.keras.Model, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    raw = model.predict(inputs, verbose=0)
    if isinstance(raw, dict):
        return raw
    return {name: value for name, value in zip(model.output_names, raw)}


def train_gnn(
    *, graph_dataset_id: str, epochs: int, batch_size: int, seeds: list[int]
) -> dict[str, Any]:
    bundle = load_graph_bundle(graph_dataset_id)
    experiment_id = f"gnn-final-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    experiment_dir = settings.ai_model_dir / experiment_id
    experiment_dir.mkdir(parents=True, exist_ok=False)
    candidates: list[dict[str, Any]] = []

    for seed in seeds:
        tf.keras.utils.set_random_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        split = None
        if settings.gnn_require_chronological_coverage or settings.gnn_require_epoch_isolation:
            split = hybrid_temporal_governed_split(bundle)
            if split is None:
                raise RuntimeError(
                    "Leakage-safe GNN training requires an embedded hybrid temporal split. "
                    "Rebuild the graph dataset with Phase 8C.2.2A governance."
                )
        else:
            split = grouped_split(bundle, seed)
        node_scaler, edge_scaler, inputs = _fit_scalers(bundle, split["train"])
        model = build_temporal_edge_gat(
            sequence_length=bundle.inputs["node_features"].shape[1],
            max_nodes=bundle.inputs["node_features"].shape[2],
            max_edges=bundle.inputs["edge_features"].shape[1],
            node_feature_count=bundle.inputs["node_features"].shape[3],
            edge_feature_count=bundle.inputs["edge_features"].shape[2],
            temporal_units=settings.gnn_temporal_units,
            graph_units=settings.gnn_graph_units,
            dropout=settings.gnn_dropout,
            l2_strength=settings.gnn_l2_strength,
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(settings.gnn_learning_rate, clipnorm=settings.gnn_gradient_clip_norm),
            loss={
                "primary_risk": tf.keras.losses.CategoricalCrossentropy(),
                "secondary_risk": tf.keras.losses.BinaryCrossentropy(),
                "graph_congestion": tf.keras.losses.Huber(),
                "node_importance": None,
                "edge_attention_1": None,
                "edge_attention_2": None,
            },
            # loss_weights={"primary_risk": 1.0, "secondary_risk": 1.0, "graph_congestion": 0.35},
            loss_weights={
                "primary_risk": 1.0,
                "secondary_risk": 1.0,
                "graph_congestion": 0.35,
                "node_importance": 0.0,
                "edge_attention_1": 0.0,
                "edge_attention_2": 0.0,
            },
            metrics={
                "primary_risk": ["accuracy"],
                "secondary_risk": [tf.keras.metrics.BinaryAccuracy(name="accuracy")],
                "graph_congestion": [tf.keras.metrics.MeanAbsoluteError(name="mae")],
            },
        )
        seed_dir = experiment_dir / f"seed-{seed}"
        seed_dir.mkdir(parents=True)
        checkpoint = seed_dir / "best_model.keras"
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=settings.gnn_early_stopping_patience, restore_best_weights=True, verbose=1),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", mode="min", patience=settings.gnn_reduce_lr_patience, factor=0.5, min_lr=1e-6, verbose=1),
            tf.keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", mode="min", save_best_only=True, verbose=1),
        ]
        history = model.fit(
            _slice(inputs, split["train"]), _targets(bundle, split["train"]),
            validation_data=(_slice(inputs, split["validation"]), _targets(bundle, split["validation"])),
            epochs=epochs, batch_size=batch_size, callbacks=callbacks, verbose=2,
        )
        model = tf.keras.models.load_model(checkpoint, compile=False, safe_mode=False)
        val_pred = _prediction(model, _slice(inputs, split["validation"]))
        val_metrics = evaluate_predictions(
            bundle.y_primary[split["validation"]], val_pred["primary_risk"],
            bundle.y_secondary[split["validation"]], val_pred["secondary_risk"],
            bundle.congestion[split["validation"]], val_pred["graph_congestion"],
        )
        score = val_metrics["primary"]["macro_f1"] + val_metrics["secondary"]["macro_f1"] - val_metrics["congestion"]["rmse"]
        metadata = {
            "seed": seed,
            "validation_metrics": val_metrics,
            "selection_score": float(score),
            "split_sizes": {k: int(len(v)) for k, v in split.items()},
            "split_class_distribution": {
                k: {name: int(np.sum(bundle.y_primary[v] == i)) for i, name in enumerate(("LOW", "MED", "HIGH"))}
                for k, v in split.items()
            },
            "history": {k: [float(x) for x in values] for k, values in history.history.items()},
        }
        model.save(seed_dir / "model.keras")
        joblib.dump(node_scaler, seed_dir / "node_scaler.joblib")
        joblib.dump(edge_scaler, seed_dir / "edge_scaler.joblib")
        np.savez_compressed(seed_dir / "split_indices.npz", **split)
        (seed_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        candidates.append({"seed": seed, "score": float(score), "seed_dir": seed_dir, "metadata": metadata, "split": split})

    selected = max(candidates, key=lambda item: item["score"])
    selected_dir = experiment_dir / "selected_model"
    shutil.copytree(selected["seed_dir"], selected_dir)
    selected_model = tf.keras.models.load_model(selected_dir / "model.keras", compile=False, safe_mode=False)
    node_scaler = joblib.load(selected_dir / "node_scaler.joblib")
    edge_scaler = joblib.load(selected_dir / "edge_scaler.joblib")
    _, _, transformed = _fit_scalers(bundle, selected["split"]["train"])
    test_idx = selected["split"]["test"]
    test_pred = _prediction(selected_model, _slice(transformed, test_idx))
    test_metrics = evaluate_predictions(
        bundle.y_primary[test_idx], test_pred["primary_risk"], bundle.y_secondary[test_idx],
        test_pred["secondary_risk"], bundle.congestion[test_idx], test_pred["graph_congestion"],
    )
    train_groups = set(bundle.groups[selected["split"]["train"]])
    val_groups = set(bundle.groups[selected["split"]["validation"]])
    test_groups = set(bundle.groups[test_idx])
    leakage_free = train_groups.isdisjoint(val_groups | test_groups) and val_groups.isdisjoint(test_groups)
    gates = activation_gates(test_metrics, leakage_free=leakage_free)
    summary = {
        "experiment_id": experiment_id,
        "model_type": "TEMPORAL_EDGE_AWARE_GAT_MULTITASK",
        "graph_dataset_id": graph_dataset_id,
        "candidate_seeds": seeds,
        "selected_seed": selected["seed"],
        "selection_score": selected["score"],
        "validation_metrics": selected["metadata"]["validation_metrics"],
        "untouched_test_metrics": test_metrics,
        "activation_gates": gates,
        "split_sizes": selected["metadata"]["split_sizes"],
        "split_class_distribution": selected["metadata"]["split_class_distribution"],
        "group_leakage_free": leakage_free,
        "split_mode": (
            "HYBRID_TEMPORAL_DEVELOPMENT_GROUP_ISOLATED_FUTURE_TEST"
            if settings.gnn_require_chronological_coverage or settings.gnn_require_epoch_isolation
            else "PAIR_GROUP_ISOLATED"
        ),
        "artifact_dir": str(selected_dir),
        "simulation_only": True,
        "operator_approval_required": True,
    }
    (experiment_dir / "experiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (selected_dir / "metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
