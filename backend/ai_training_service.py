"""Governed CNN-LSTM training for ORBITGUARD Phase 7C.

This module refuses scientifically invalid three-class training when any class
is missing or when grouped validation/test splits lack class coverage. It
supports focal loss for severe imbalance, training-only scaling, group leakage
checks, early stopping, learning-rate reduction, L2 regularization, dropout,
gradient clipping and untouched-test evaluation.
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)
from sklearn.preprocessing import StandardScaler

from backend.ai_dataset_service import ai_dataset_service
from backend.ai_registry_service import ai_registry_service
from backend.config import settings

LABELS = ["LOW", "MED", "HIGH"]
REQUIRED_CLASS_IDS = {0, 1, 2}


def _tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is not installed. Run: pip install -r backend/requirements.txt"
        ) from exc
    return tf


def _seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf = _tensorflow()
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def grouped_chronological_split(
    samples: list[dict[str, Any]],
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
) -> dict[str, list[dict[str, Any]]]:
    """Create leakage-safe grouped splits with class-aware chronological repair.

    The initial assignment is chronological by whole NORAD-pair groups. If a
    minority class is absent from validation or test, entire groups are moved
    from another split. A group is moved only when the donor split keeps all
    three classes, so leakage is never introduced and class coverage is never
    repaired by duplicating rows.
    """
    if not samples:
        raise RuntimeError("Cannot split an empty dataset.")
    if not (0.0 < train_fraction < 1.0):
        raise ValueError("train_fraction must be between 0 and 1.")
    if not (0.0 < val_fraction < 1.0 - train_fraction):
        raise ValueError("val_fraction must be positive and leave room for test data.")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        grouped[str(sample["group_id"])].append(sample)

    def group_epoch(rows: list[dict[str, Any]]) -> str:
        return min(str(row["assessment_epoch_utc"]) for row in rows)

    def labels_in(rows: list[dict[str, Any]]) -> set[int]:
        return {int(row["label"]) for row in rows}

    # A three-way grouped evaluation requires at least three distinct groups
    # carrying every class. Otherwise no leakage-free train/validation/test
    # allocation can represent that class in all three splits.
    groups_by_class: dict[int, set[str]] = {label: set() for label in REQUIRED_CLASS_IDS}
    for group_id, rows in grouped.items():
        for label in labels_in(rows):
            if label in groups_by_class:
                groups_by_class[label].add(group_id)
    insufficient = {
        LABELS[label]: len(group_ids)
        for label, group_ids in groups_by_class.items()
        if len(group_ids) < 3
    }
    if insufficient:
        details = ", ".join(f"{name}={count} groups" for name, count in insufficient.items())
        raise RuntimeError(
            "Grouped three-way splitting requires at least three distinct NORAD-pair "
            f"groups per class; insufficient coverage: {details}."
        )

    ordered_groups = sorted(grouped.items(), key=lambda item: group_epoch(item[1]))
    total = sum(len(rows) for _, rows in ordered_groups)
    train_target = total * train_fraction
    val_target = total * (train_fraction + val_fraction)

    assignments: dict[str, str] = {}
    count = 0
    for group_id, rows in ordered_groups:
        bucket = "train" if count < train_target else "validation" if count < val_target else "test"
        assignments[group_id] = bucket
        count += len(rows)

    split_names = ("train", "validation", "test")

    def split_group_ids(name: str) -> list[str]:
        return [group_id for group_id, bucket in assignments.items() if bucket == name]

    def split_rows(name: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for group_id in split_group_ids(name):
            rows.extend(grouped[group_id])
        return rows

    def split_label_counts(name: str) -> Counter:
        return Counter(int(row["label"]) for row in split_rows(name))

    group_order = {group_id: index for index, (group_id, _) in enumerate(ordered_groups)}
    ideal_center = {
        "train": int(len(ordered_groups) * train_fraction / 2),
        "validation": int(len(ordered_groups) * (train_fraction + val_fraction / 2)),
        "test": int(len(ordered_groups) * (train_fraction + val_fraction + (1.0 - train_fraction - val_fraction) / 2)),
    }

    # Repair missing classes by moving whole groups. Prefer groups temporally
    # closest to the target split and never remove a donor's last example of
    # any represented class.
    for _ in range(20):
        missing_by_split = {
            name: REQUIRED_CLASS_IDS - set(split_label_counts(name)) for name in split_names
        }
        if all(not missing for missing in missing_by_split.values()):
            break

        progress = False
        for target_name in split_names:
            for missing_label in sorted(missing_by_split[target_name]):
                candidates: list[tuple[tuple[int, int, int, str], str, str]] = []

                for donor_name in split_names:
                    if donor_name == target_name:
                        continue
                    donor_counts = split_label_counts(donor_name)
                    for group_id in split_group_ids(donor_name):
                        rows = grouped[group_id]
                        group_counts = Counter(int(row["label"]) for row in rows)
                        if group_counts[missing_label] == 0:
                            continue
                        # Donor must retain every class after moving this group.
                        if any(
                            donor_counts[label] - group_counts[label] <= 0
                            for label in REQUIRED_CLASS_IDS
                        ):
                            continue
                        # Prefer temporally appropriate, smaller moves from adjacent splits.
                        adjacency_penalty = abs(
                            split_names.index(donor_name) - split_names.index(target_name)
                        )
                        temporal_penalty = abs(
                            group_order[group_id] - ideal_center[target_name]
                        )
                        score = (adjacency_penalty, temporal_penalty, len(rows), group_epoch(rows))
                        candidates.append((score, group_id, donor_name))

                if not candidates:
                    continue
                _, chosen_group, _ = min(candidates, key=lambda item: item[0])
                assignments[chosen_group] = target_name
                progress = True

        if not progress:
            break

    splits: dict[str, list[dict[str, Any]]] = {
        name: sorted(split_rows(name), key=lambda row: str(row["assessment_epoch_utc"]))
        for name in split_names
    }

    group_sets = {name: {str(row["group_id"]) for row in rows} for name, rows in splits.items()}
    if (
        group_sets["train"] & group_sets["validation"]
        or group_sets["train"] & group_sets["test"]
        or group_sets["validation"] & group_sets["test"]
    ):
        raise RuntimeError("Group leakage detected while splitting dataset.")

    for name, rows in splits.items():
        if not rows:
            raise RuntimeError(f"{name} split is empty after grouped allocation.")
        present = {int(row["label"]) for row in rows}
        missing = REQUIRED_CLASS_IDS - present
        if missing:
            missing_names = [LABELS[index] for index in sorted(missing)]
            group_summary = {
                LABELS[label]: len(groups_by_class[label]) for label in sorted(REQUIRED_CLASS_IDS)
            }
            raise RuntimeError(
                f"{name} split lacks required classes: {', '.join(missing_names)}. "
                "A leakage-free class-aware repair was attempted but could not satisfy "
                f"coverage. Distinct groups by class: {group_summary}."
            )

    return splits

def _arrays(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    if not rows:
        return np.empty((0, 20, 18), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return (
        np.stack([sample["sequence"] for sample in rows]).astype(np.float32),
        np.asarray([sample["label"] for sample in rows], dtype=np.int64),
    )


def _fit_scaler(x_train: np.ndarray) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(x_train.reshape(-1, x_train.shape[-1]))
    return scaler


def _scale(scaler: StandardScaler, x: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return x
    shape = x.shape
    return scaler.transform(x.reshape(-1, shape[-1])).reshape(shape).astype(np.float32)


def _class_weights(y: np.ndarray) -> dict[int, float]:
    counts = Counter(int(value) for value in y)
    missing = REQUIRED_CLASS_IDS - set(counts)
    if missing:
        raise RuntimeError("Cannot compute three-class weights when a class is missing.")
    n = len(y)
    return {label: n / (len(REQUIRED_CLASS_IDS) * count) for label, count in counts.items()}


def _focal_alpha(y: np.ndarray) -> np.ndarray:
    weights = _class_weights(y)
    values = np.asarray([weights[index] for index in range(3)], dtype=np.float32)
    return values / values.sum() * 3.0


def sparse_categorical_focal_loss(alpha: np.ndarray, gamma: float = 2.0):
    tf = _tensorflow()
    alpha_tensor = tf.constant(alpha, dtype=tf.float32)

    def loss(y_true, y_pred):
        y_true_int = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred_clipped = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1.0)
        indices = tf.stack([tf.range(tf.shape(y_true_int)[0]), y_true_int], axis=1)
        p_t = tf.gather_nd(y_pred_clipped, indices)
        alpha_t = tf.gather(alpha_tensor, y_true_int)
        return tf.reduce_mean(-alpha_t * tf.pow(1.0 - p_t, gamma) * tf.math.log(p_t))

    loss.__name__ = "sparse_categorical_focal_loss"
    return loss


def build_model(
    input_shape: tuple[int, int] = (20, 18),
    num_classes: int = 3,
    *,
    loss_mode: str = "focal",
    focal_alpha: np.ndarray | None = None,
):
    tf = _tensorflow()
    regularizer = tf.keras.regularizers.l2(1e-4)
    inputs = tf.keras.Input(shape=input_shape, name="orbit_sequence")
    x = tf.keras.layers.Conv1D(
        64, 3, padding="same", activation="relu", kernel_regularizer=regularizer
    )(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.Conv1D(
        96, 3, padding="same", activation="relu", kernel_regularizer=regularizer
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(64, return_sequences=True, kernel_regularizer=regularizer)
    )(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    x = tf.keras.layers.LSTM(48, kernel_regularizer=regularizer)(x)
    x = tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=regularizer)(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(
        num_classes, activation="softmax", name="risk_probabilities"
    )(x)
    model = tf.keras.Model(inputs, outputs, name="orbitguard_cnn_bilstm")

    normalized_mode = loss_mode.strip().lower()
    if normalized_mode == "focal":
        alpha = focal_alpha if focal_alpha is not None else np.ones(3, dtype=np.float32)
        loss = sparse_categorical_focal_loss(alpha=alpha, gamma=2.0)
    elif normalized_mode == "class_weight":
        loss = "sparse_categorical_crossentropy"
    else:
        raise ValueError("loss_mode must be 'focal' or 'class_weight'.")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0),
        loss=loss,
        metrics=["accuracy"],
    )
    return model


def evaluate(model, x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    if len(x) == 0:
        return {"samples": 0}
    probabilities = model.predict(x, verbose=0)
    predicted = probabilities.argmax(axis=1)
    report = classification_report(
        y,
        predicted,
        labels=[0, 1, 2],
        target_names=LABELS,
        zero_division=0,
        output_dict=True,
    )
    result: dict[str, Any] = {
        "samples": int(len(y)),
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, predicted, average="weighted", zero_division=0)),
        "matthews_correlation_coefficient": float(matthews_corrcoef(y, predicted)),
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1, 2]).tolist(),
        "classification_report": report,
        "per_class_recall": {name: float(report[name]["recall"]) for name in LABELS},
        "per_class_precision": {name: float(report[name]["precision"]) for name in LABELS},
        "per_class_f1": {name: float(report[name]["f1-score"]) for name in LABELS},
    }
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score

        one_hot = np.eye(3)[y]
        result["roc_auc_ovr_macro"] = float(
            roc_auc_score(one_hot, probabilities, multi_class="ovr", average="macro")
        )
        result["pr_auc_macro"] = float(
            average_precision_score(one_hot, probabilities, average="macro")
        )
        result["pr_auc_per_class"] = {
            LABELS[index]: float(average_precision_score(one_hot[:, index], probabilities[:, index]))
            for index in range(3)
        }
    except ValueError:
        result["roc_auc_ovr_macro"] = None
        result["pr_auc_macro"] = None
        result["pr_auc_per_class"] = None

    confidence = probabilities.max(axis=1)
    correctness = (predicted == y).astype(int)
    result["mean_confidence"] = float(np.mean(confidence))
    if len(np.unique(correctness)) > 1:
        observed, predicted_confidence = calibration_curve(
            correctness,
            confidence,
            n_bins=min(10, len(y)),
            strategy="uniform",
        )
        result["calibration"] = {
            "mean_confidence": predicted_confidence.tolist(),
            "observed_accuracy": observed.tolist(),
        }
    return result


def _activation_gates(metrics: dict[str, Any]) -> dict[str, Any]:
    test = metrics["test"]
    recall = test.get("per_class_recall", {})
    checks = {
        "macro_f1_at_least_0_60": (test.get("macro_f1") or 0.0) >= 0.60,
        "balanced_accuracy_at_least_0_60": (test.get("balanced_accuracy") or 0.0) >= 0.60,
        "high_recall_at_least_0_80": recall.get("HIGH", 0.0) >= 0.80,
        "med_recall_at_least_0_40": recall.get("MED", 0.0) >= 0.40,
        "low_recall_at_least_0_40": recall.get("LOW", 0.0) >= 0.40,
    }
    return {"passed": all(checks.values()), "checks": checks}


def train(
    hours: int = 2160,
    limit: int = 3000,
    epochs: int = 80,
    batch_size: int = 32,
    seed: int = 42,
    activate: bool = False,
    loss_mode: str = "focal",
) -> dict[str, Any]:
    _seed_everything(seed)
    built = ai_dataset_service.build_samples(
        hours=hours,
        limit=limit,
        include_sequence=True,
        balanced=True,
    )
    if not built.get("ready_for_training"):
        raise RuntimeError(built.get("training_blocker") or "Dataset is not ready for training.")

    samples = built["samples"]
    splits = grouped_chronological_split(samples)
    x_train, y_train = _arrays(splits["train"])
    x_val, y_val = _arrays(splits["validation"])
    x_test, y_test = _arrays(splits["test"])

    scaler = _fit_scaler(x_train)
    x_train, x_val, x_test = (_scale(scaler, array) for array in (x_train, x_val, x_test))

    alpha = _focal_alpha(y_train)
    model = build_model(loss_mode=loss_mode, focal_alpha=alpha)
    tf = _tensorflow()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    version = f"cnn-bilstm-{timestamp}-s{seed}"
    artifact_dir = Path(settings.ai_model_dir) / version
    artifact_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = artifact_dir / "best_model.keras"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=12, min_delta=1e-4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6
        ),
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint, monitor="val_loss", save_best_only=True
        ),
        tf.keras.callbacks.TerminateOnNaN(),
    ]

    fit_kwargs: dict[str, Any] = {}
    if loss_mode.strip().lower() == "class_weight":
        fit_kwargs["class_weight"] = _class_weights(y_train)

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
        **fit_kwargs,
    )
    model = tf.keras.models.load_model(
        checkpoint,
        custom_objects={
            "sparse_categorical_focal_loss": sparse_categorical_focal_loss(alpha=alpha)
        },
    )

    metrics = {
        "validation": evaluate(model, x_val, y_val),
        "test": evaluate(model, x_test, y_test),
    }
    activation_gates = _activation_gates(metrics)

    model.save(artifact_dir / "model.keras")
    joblib.dump(scaler, artifact_dir / "scaler.joblib")
    metadata = {
        "model_name": "ORBITGUARD CNN-BiLSTM",
        "model_version": version,
        "seed": seed,
        "hours": hours,
        "sample_limit": limit,
        "epochs_requested": epochs,
        "epochs_completed": len(history.history.get("loss", [])),
        "batch_size": batch_size,
        "loss_mode": loss_mode,
        "focal_alpha": alpha.tolist(),
        "split_sizes": {name: len(rows) for name, rows in splits.items()},
        "split_groups": {
            name: len({sample["group_id"] for sample in rows})
            for name, rows in splits.items()
        },
        "split_class_distribution": {
            name: dict(Counter(sample["risk"] for sample in rows))
            for name, rows in splits.items()
        },
        "dataset_class_distribution": built["class_distribution"],
        "dataset_imbalance_ratio": built.get("class_imbalance_ratio"),
        "feature_schema_version": "phase7c-20x18-v2",
        "metrics": metrics,
        "activation_gates": activation_gates,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (artifact_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    registered = ai_registry_service.register(
        {
            "model_name": "ORBITGUARD CNN-BiLSTM",
            "model_version": version,
            "model_type": "CNN_BILSTM",
            "artifact_path": str(artifact_dir),
            "metrics": metrics,
            "training_metadata": metadata,
        }
    )
    if activate:
        if not activation_gates["passed"]:
            raise RuntimeError(
                "Model was trained and registered but cannot be activated because "
                "the untouched-test activation gates did not pass."
            )
        registered = ai_registry_service.activate(registered["model_id"])

    return {
        "artifact_dir": str(artifact_dir),
        "registered_model": registered,
        "metrics": metrics,
        "activation_gates": activation_gates,
        "metadata": metadata,
    }
