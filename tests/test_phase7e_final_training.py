from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from backend.ai_training_service import (
    activation_gates,
    grouped_stratified_holdout,
    load_dataset_engine_bundle,
)
from types import SimpleNamespace

import backend.ai_training_service as training_service


def test_grouped_stratified_holdout_has_no_leakage_and_all_classes() -> None:
    y = []
    groups = []
    epochs = []
    for label in range(3):
        for group_index in range(12):
            group = f"{label}:{group_index}"
            for sample_index in range(4):
                y.append(label)
                groups.append(group)
                epochs.append(f"2026-01-{1 + group_index:02d}T00:0{sample_index}:00+00:00")

    y_array = np.asarray(y, dtype=np.int64)
    group_array = np.asarray(groups)
    epoch_array = np.asarray(epochs)
    split = grouped_stratified_holdout(y_array, group_array, epoch_array)

    train_groups = set(group_array[split.train])
    val_groups = set(group_array[split.validation])
    test_groups = set(group_array[split.test])
    assert not (train_groups & val_groups)
    assert not (train_groups & test_groups)
    assert not (val_groups & test_groups)
    for indices in (split.train, split.validation, split.test):
        assert set(np.unique(y_array[indices]).tolist()) == {0, 1, 2}


def test_activation_gates_block_unsafe_high_recall() -> None:
    gates = activation_gates(
        {
            "macro_f1": 0.90,
            "balanced_accuracy": 0.90,
            "per_class_recall": {"LOW": 0.95, "MED": 0.90, "HIGH": 0.20},
            "expected_calibration_error": 0.05,
        }
    )
    assert gates["passed"] is False
    assert gates["checks"]["high_recall_at_least_0_85"] is False


def test_dataset_engine_bundle_contract(tmp_path: Path, monkeypatch) -> None:
    dataset_id = "orbitguard-dataset-test"
    root = tmp_path / "dataset_engine"
    dataset_dir = root / "datasets" / dataset_id
    dataset_dir.mkdir(parents=True)

    groups = []
    labels = []
    epochs = []
    rows = []
    for label, name in enumerate(("LOW", "MED", "HIGH")):
        for group_index in range(20):
            group = f"{label}:{group_index}"
            groups.append(group)
            labels.append(label)
            epochs.append(f"2026-01-{1 + group_index:02d}T00:00:00+00:00")
            rows.append(np.full((20, 18), label + group_index / 100.0, dtype=np.float32))

    np.savez_compressed(
        dataset_dir / "dataset_arrays.npz",
        X=np.stack(rows),
        y=np.asarray(labels, dtype=np.int64),
        groups=np.asarray(groups),
        assessment_epoch_utc=np.asarray(epochs),
        feature_names=np.asarray([f"f{i}" for i in range(18)]),
    )
    manifest = {
        "dataset_id": dataset_id,
        "accepted_sequences": 60,
        "class_distribution": {"LOW": 20, "MED": 20, "HIGH": 20},
        "unique_groups_by_class": {"LOW": 20, "MED": 20, "HIGH": 20},
        "propagated_state_rows": 1000,
        "rejected_sequences": 0,
        "propagation_rejections": {"stale_or_missing": 0},
    }
    (dataset_dir / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    monkeypatch.setattr(
        training_service,
        "settings",
        SimpleNamespace(
            dataset_engine_root=root,
            dataset_engine_min_samples_per_class=20,
            dataset_engine_min_groups_per_class=20,
        ),
    )
    bundle = load_dataset_engine_bundle(dataset_id)
    assert bundle.X.shape == (60, 20, 18)
    assert set(np.unique(bundle.y).tolist()) == {0, 1, 2}
    assert len(np.unique(bundle.groups)) == 60
