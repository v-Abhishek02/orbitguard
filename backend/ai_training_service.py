"""CNN-LSTM training pipeline for ORBITGUARD Phase 7B."""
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
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from backend.ai_dataset_service import ai_dataset_service
from backend.ai_registry_service import ai_registry_service
from backend.config import settings

LABELS = ["LOW", "MED", "HIGH"]


def _tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is not installed. Run: pip install -r backend/requirements.txt") from exc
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


def grouped_chronological_split(samples: list[dict[str, Any]], train_fraction: float = .70, val_fraction: float = .15):
    """Assign complete NORAD-pair groups in chronological group order."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        grouped[sample["group_id"]].append(sample)
    ordered_groups = sorted(grouped.items(), key=lambda item: min(s["assessment_epoch_utc"] for s in item[1]))
    total = sum(len(rows) for _, rows in ordered_groups)
    train_target, val_target = total * train_fraction, total * (train_fraction + val_fraction)
    splits = {"train": [], "validation": [], "test": []}
    count = 0
    for _, rows in ordered_groups:
        bucket = "train" if count < train_target else "validation" if count < val_target else "test"
        splits[bucket].extend(sorted(rows, key=lambda s: s["assessment_epoch_utc"]))
        count += len(rows)
    group_sets = {name: {s["group_id"] for s in rows} for name, rows in splits.items()}
    if group_sets["train"] & group_sets["validation"] or group_sets["train"] & group_sets["test"] or group_sets["validation"] & group_sets["test"]:
        raise RuntimeError("Group leakage detected while splitting dataset.")
    return splits


def _arrays(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    if not rows:
        return np.empty((0, 20, 18), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.stack([s["sequence"] for s in rows]).astype(np.float32), np.asarray([s["label"] for s in rows], dtype=np.int64)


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
    counts = Counter(int(v) for v in y)
    n, classes = len(y), max(1, len(counts))
    return {label: n / (classes * count) for label, count in counts.items() if count > 0}


def build_model(input_shape=(20, 18), num_classes: int = 3):
    tf = _tensorflow()
    reg = tf.keras.regularizers.l2(1e-4)
    inputs = tf.keras.Input(shape=input_shape, name="orbit_sequence")
    x = tf.keras.layers.Conv1D(64, 3, padding="same", activation="relu", kernel_regularizer=reg)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Dropout(.25)(x)
    x = tf.keras.layers.Conv1D(96, 3, padding="same", activation="relu", kernel_regularizer=reg)(x)
    x = tf.keras.layers.LSTM(96, return_sequences=True, kernel_regularizer=reg)(x)
    x = tf.keras.layers.Dropout(.30)(x)
    x = tf.keras.layers.LSTM(48, kernel_regularizer=reg)(x)
    x = tf.keras.layers.Dense(48, activation="relu", kernel_regularizer=reg)(x)
    x = tf.keras.layers.Dropout(.30)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="risk_probabilities")(x)
    model = tf.keras.Model(inputs, outputs, name="orbitguard_cnn_lstm")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def evaluate(model, x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    if len(x) == 0:
        return {"samples": 0}
    probabilities = model.predict(x, verbose=0)
    predicted = probabilities.argmax(axis=1)
    report = classification_report(y, predicted, labels=[0, 1, 2], target_names=LABELS, zero_division=0, output_dict=True)
    result = {
        "samples": int(len(y)), "accuracy": float(accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, predicted, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1, 2]).tolist(),
        "classification_report": report,
    }
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        one_hot = np.eye(3)[y]
        result["roc_auc_ovr_macro"] = float(roc_auc_score(one_hot, probabilities, multi_class="ovr", average="macro"))
        result["pr_auc_macro"] = float(average_precision_score(one_hot, probabilities, average="macro"))
    except ValueError:
        result["roc_auc_ovr_macro"] = None
        result["pr_auc_macro"] = None
    confidence = probabilities.max(axis=1)
    correctness = (predicted == y).astype(int)
    if len(np.unique(correctness)) > 1:
        prob_true, prob_pred = calibration_curve(correctness, confidence, n_bins=min(10, len(y)), strategy="uniform")
        result["calibration"] = {"mean_confidence": prob_pred.tolist(), "observed_accuracy": prob_true.tolist()}
    return result


def train(hours: int = 2160, limit: int = 1000, epochs: int = 60, batch_size: int = 32, seed: int = 42, activate: bool = False) -> dict[str, Any]:
    _seed_everything(seed)
    built = ai_dataset_service.build_samples(hours=hours, limit=limit, include_sequence=True)
    if not built.get("ready_for_training"):
        raise RuntimeError(built.get("training_blocker") or "Dataset is not ready for training.")
    samples = built["samples"]
    splits = grouped_chronological_split(samples)
    x_train, y_train = _arrays(splits["train"])
    x_val, y_val = _arrays(splits["validation"])
    x_test, y_test = _arrays(splits["test"])
    if min(len(x_train), len(x_val), len(x_test)) == 0:
        raise RuntimeError("Grouped split produced an empty train, validation or test split. Collect more unique NORAD-pair groups.")
    scaler = _fit_scaler(x_train)
    x_train, x_val, x_test = (_scale(scaler, x) for x in (x_train, x_val, x_test))
    model = build_model()
    tf = _tensorflow()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    version = f"cnn-lstm-{timestamp}-s{seed}"
    artifact_dir = Path(settings.ai_model_dir) / version
    artifact_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = artifact_dir / "best_model.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=.5, patience=4, min_lr=1e-6),
        tf.keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True),
    ]
    history = model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=epochs, batch_size=batch_size,
                        class_weight=_class_weights(y_train), callbacks=callbacks, verbose=2)
    model = tf.keras.models.load_model(checkpoint)
    metrics = {"validation": evaluate(model, x_val, y_val), "test": evaluate(model, x_test, y_test)}
    model.save(artifact_dir / "model.keras")
    joblib.dump(scaler, artifact_dir / "scaler.joblib")
    metadata = {
        "model_name": "ORBITGUARD CNN-LSTM", "model_version": version, "seed": seed,
        "hours": hours, "event_limit": limit, "epochs_requested": epochs,
        "epochs_completed": len(history.history.get("loss", [])), "batch_size": batch_size,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "split_groups": {k: len({s['group_id'] for s in v}) for k, v in splits.items()},
        "class_distribution": built["class_distribution"], "feature_schema_version": "phase7a-20x18-v1",
        "metrics": metrics, "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    registered = ai_registry_service.register({
        "model_name": "ORBITGUARD CNN-LSTM", "model_version": version, "model_type": "CNN_LSTM",
        "artifact_path": str(artifact_dir), "metrics": metrics, "training_metadata": metadata,
    })
    if activate:
        registered = ai_registry_service.activate(registered["model_id"])
    return {"artifact_dir": str(artifact_dir), "registered_model": registered, "metrics": metrics, "metadata": metadata}
