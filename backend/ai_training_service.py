"""Final governed CNN-BiLSTM training for ORBITGUARD Phase 7E.

The final trainer consumes an immutable Dataset Engine artifact rather than
rebuilding samples from the operational database. Complete NORAD-pair groups
remain isolated across train, validation and untouched test partitions. Model
selection uses validation data only; the selected candidate is evaluated on the
test set exactly once.
"""
from __future__ import annotations

import json
import os
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from backend.config import settings
from backend.dataset_quality_service import DatasetQualityService, QualityThresholds
from backend.dataset_registry import DatasetRegistry
from backend.training_card_service import write_training_card

LABELS = ["LOW", "MED", "HIGH"]
REQUIRED_CLASS_IDS = {0, 1, 2}
FEATURE_SCHEMA_VERSION = "dataset-engine-20x18-v1"


@dataclass(frozen=True)
class DatasetBundle:
    dataset_id: str
    dataset_dir: Path
    manifest: dict[str, Any]
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    assessment_epoch_utc: np.ndarray
    feature_names: list[str]


@dataclass(frozen=True)
class SplitIndices:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def _tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is not installed. Run: python -m pip install -r backend/requirements.txt"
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


def _decode_strings(values: np.ndarray) -> np.ndarray:
    return np.asarray([
        value.decode("utf-8") if isinstance(value, (bytes, bytearray)) else str(value)
        for value in values
    ])


def resolve_dataset_dir(dataset_id: str) -> Path:
    dataset_id = str(dataset_id).strip()
    if not dataset_id:
        raise ValueError("dataset_id is required.")
    directory = settings.dataset_engine_root / "datasets" / dataset_id
    if not directory.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {directory}")
    return directory


def load_dataset_engine_bundle(dataset_id: str) -> DatasetBundle:
    dataset_dir = resolve_dataset_dir(dataset_id)
    manifest_path = dataset_dir / "dataset_manifest.json"
    arrays_path = dataset_dir / "dataset_arrays.npz"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Dataset manifest is missing: {manifest_path}")
    if not arrays_path.exists():
        raise FileNotFoundError(f"Dataset arrays are missing: {arrays_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset_id") != dataset_id:
        raise RuntimeError("Dataset directory and manifest dataset_id do not match.")

    payload = np.load(arrays_path, allow_pickle=False)
    required = {"X", "y", "groups", "assessment_epoch_utc", "feature_names"}
    missing = required - set(payload.files)
    if missing:
        raise RuntimeError(f"Dataset NPZ is missing arrays: {sorted(missing)}")

    X = np.asarray(payload["X"], dtype=np.float32)
    y = np.asarray(payload["y"], dtype=np.int64).reshape(-1)
    groups = _decode_strings(np.asarray(payload["groups"]).reshape(-1))
    epochs = _decode_strings(np.asarray(payload["assessment_epoch_utc"]).reshape(-1))
    feature_names = _decode_strings(np.asarray(payload["feature_names"]).reshape(-1)).tolist()

    if X.ndim != 3 or tuple(X.shape[1:]) != (20, 18):
        raise RuntimeError(f"Expected X shape (N, 20, 18), received {X.shape}.")
    n = len(X)
    if not (len(y) == len(groups) == len(epochs) == n):
        raise RuntimeError("X, y, groups and assessment epochs have inconsistent lengths.")
    if set(np.unique(y).tolist()) != REQUIRED_CLASS_IDS:
        raise RuntimeError(
            f"Final training requires labels 0/1/2; found {sorted(np.unique(y).tolist())}."
        )
    if not np.isfinite(X).all():
        raise RuntimeError("Dataset contains NaN or infinite feature values.")
    if len(feature_names) != 18:
        raise RuntimeError(f"Expected 18 feature names, received {len(feature_names)}.")

    quality = DatasetQualityService(
        QualityThresholds(
            min_samples_per_class=settings.dataset_engine_min_samples_per_class,
            min_groups_per_class=settings.dataset_engine_min_groups_per_class,
        )
    ).evaluate(manifest)
    if not quality["training_ready"]:
        raise RuntimeError(
            "Dataset governance requirements failed: "
            + "; ".join(quality["readiness"]["blockers"])
        )

    return DatasetBundle(
        dataset_id=dataset_id,
        dataset_dir=dataset_dir,
        manifest=manifest,
        X=X,
        y=y,
        groups=groups,
        assessment_epoch_utc=epochs,
        feature_names=feature_names,
    )


def _group_overlap(*group_arrays: np.ndarray) -> set[str]:
    sets = [set(map(str, values.tolist())) for values in group_arrays]
    overlap: set[str] = set()
    for i, first in enumerate(sets):
        for second in sets[i + 1 :]:
            overlap |= first & second
    return overlap


def _class_counts(y: np.ndarray) -> dict[str, int]:
    counts = Counter(int(value) for value in y)
    return {LABELS[index]: int(counts.get(index, 0)) for index in range(3)}


def _group_counts_by_class(y: np.ndarray, groups: np.ndarray) -> dict[str, int]:
    result: dict[str, set[str]] = {label: set() for label in LABELS}
    for label, group in zip(y, groups):
        result[LABELS[int(label)]].add(str(group))
    return {label: len(values) for label, values in result.items()}


def _select_fold(
    y: np.ndarray,
    groups: np.ndarray,
    epochs: np.ndarray,
    *,
    n_splits: int,
    target_fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Choose the stratified group fold closest to target size and latest time.

    All candidate folds are leakage-safe. Among similarly sized folds, a small
    chronological preference selects the fold with the latest median epoch so
    validation/test remain later than training where the group distribution
    permits it.
    """
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=False)
    candidates: list[tuple[tuple[float, float], np.ndarray, np.ndarray]] = []
    epoch_order = np.argsort(epochs)
    rank = np.empty(len(epochs), dtype=float)
    rank[epoch_order] = np.arange(len(epochs), dtype=float) / max(1, len(epochs) - 1)

    dummy = np.zeros(len(y), dtype=np.float32)
    for train_idx, holdout_idx in splitter.split(dummy, y, groups):
        classes = set(np.unique(y[holdout_idx]).tolist())
        if classes != REQUIRED_CLASS_IDS:
            continue
        fraction_error = abs(len(holdout_idx) / len(y) - target_fraction)
        latest_preference = -float(np.median(rank[holdout_idx]))
        candidates.append(((fraction_error, latest_preference), train_idx, holdout_idx))

    if not candidates:
        raise RuntimeError(
            "Could not construct a leakage-free holdout containing LOW, MED and HIGH."
        )
    _, train_idx, holdout_idx = min(candidates, key=lambda item: item[0])
    return np.asarray(train_idx), np.asarray(holdout_idx)


def grouped_stratified_holdout(
    y: np.ndarray,
    groups: np.ndarray,
    epochs: np.ndarray,
    *,
    test_fraction: float = 0.15,
    validation_fraction: float = 0.15,
) -> SplitIndices:
    if len(y) == 0:
        raise RuntimeError("Cannot split an empty dataset.")
    if not (0 < test_fraction < 0.5 and 0 < validation_fraction < 0.5):
        raise ValueError("validation_fraction and test_fraction must be between 0 and 0.5.")

    unique_groups_per_class = _group_counts_by_class(y, groups)
    insufficient = {
        label: count for label, count in unique_groups_per_class.items() if count < 3
    }
    if insufficient:
        raise RuntimeError(
            "At least three unique groups per class are required for train/validation/test: "
            + json.dumps(insufficient)
        )

    test_splits = max(3, round(1.0 / test_fraction))
    development_idx, test_idx = _select_fold(
        y, groups, epochs, n_splits=test_splits, target_fraction=test_fraction
    )

    remaining_val_fraction = validation_fraction / (1.0 - test_fraction)
    val_splits = max(3, round(1.0 / remaining_val_fraction))
    dev_train_local, val_local = _select_fold(
        y[development_idx],
        groups[development_idx],
        epochs[development_idx],
        n_splits=val_splits,
        target_fraction=remaining_val_fraction,
    )
    train_idx = development_idx[dev_train_local]
    val_idx = development_idx[val_local]

    overlap = _group_overlap(groups[train_idx], groups[val_idx], groups[test_idx])
    if overlap:
        raise RuntimeError(f"Group leakage detected for {len(overlap)} NORAD pairs.")

    for name, idx in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
        present = set(np.unique(y[idx]).tolist())
        if present != REQUIRED_CLASS_IDS:
            raise RuntimeError(f"{name} split lacks required classes: {present}.")
        if len(np.unique(groups[idx])) < 3:
            raise RuntimeError(f"{name} split has insufficient group diversity.")

    return SplitIndices(
        train=np.asarray(sorted(train_idx)),
        validation=np.asarray(sorted(val_idx)),
        test=np.asarray(sorted(test_idx)),
    )


# ---------------------------------------------------------------------------
# Backward-compatible sample-list splitter retained for Phase 7B/7C callers.
# The final Phase 7E pipeline uses grouped_stratified_holdout() directly on
# immutable Dataset Engine arrays.
# ---------------------------------------------------------------------------
def grouped_chronological_split(
    samples: list[dict[str, Any]],
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> dict[str, list[dict[str, Any]]]:
    """Split legacy sample dictionaries without NORAD-pair leakage.

    This adapter preserves the public API used by the Phase 7B and Phase 7C
    tests while delegating the actual group-aware holdout construction to the
    Phase 7E splitter. Complete ``group_id`` values remain isolated across
    train, validation, and test partitions, and every partition must contain
    LOW, MED, and HIGH.
    """
    if not samples:
        raise RuntimeError("Cannot split an empty dataset.")

    total_fraction = train_fraction + validation_fraction + test_fraction
    if not np.isclose(total_fraction, 1.0, atol=1e-8):
        raise ValueError("train, validation and test fractions must sum to 1.0.")
    if not (0.0 < validation_fraction < 0.5 and 0.0 < test_fraction < 0.5):
        raise ValueError("validation_fraction and test_fraction must be between 0 and 0.5.")

    required_fields = {"group_id", "assessment_epoch_utc", "label"}
    for index, sample in enumerate(samples):
        missing = required_fields - set(sample)
        if missing:
            raise RuntimeError(
                f"Sample {index} is missing required fields: {sorted(missing)}."
            )

    y = np.asarray([int(sample["label"]) for sample in samples], dtype=np.int64)
    groups = np.asarray([str(sample["group_id"]) for sample in samples], dtype=str)
    epochs = np.asarray(
        [str(sample["assessment_epoch_utc"]) for sample in samples], dtype=str
    )

    present_classes = set(np.unique(y).tolist())
    if present_classes != REQUIRED_CLASS_IDS:
        raise RuntimeError(
            "Legacy grouped splitting requires LOW, MED and HIGH; "
            f"found class IDs {sorted(present_classes)}."
        )

    group_counts = _group_counts_by_class(y, groups)
    insufficient = {
        label: count for label, count in group_counts.items() if count < 3
    }
    if insufficient:
        raise RuntimeError(
            "Each class requires at least three distinct NORAD-pair groups "
            "for train/validation/test splitting: "
            + json.dumps(insufficient, sort_keys=True)
        )

    split = grouped_stratified_holdout(
        y,
        groups,
        epochs,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
    )

    return {
        "train": [samples[int(index)] for index in split.train],
        "validation": [samples[int(index)] for index in split.validation],
        "test": [samples[int(index)] for index in split.test],
    }

def _fit_scaler(x_train: np.ndarray) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(x_train.reshape(-1, x_train.shape[-1]))
    return scaler


def _scale(scaler: StandardScaler, x: np.ndarray) -> np.ndarray:
    shape = x.shape
    return scaler.transform(x.reshape(-1, shape[-1])).reshape(shape).astype(np.float32)


def _class_weights(y: np.ndarray) -> dict[int, float]:
    counts = Counter(int(value) for value in y)
    missing = REQUIRED_CLASS_IDS - set(counts)
    if missing:
        raise RuntimeError(f"Cannot calculate class weights; missing classes: {missing}.")
    n = len(y)
    return {label: n / (3.0 * counts[label]) for label in REQUIRED_CLASS_IDS}


def _focal_alpha(y: np.ndarray) -> np.ndarray:
    values = np.asarray([_class_weights(y)[index] for index in range(3)], dtype=np.float32)
    return values / values.sum() * 3.0


def sparse_categorical_focal_loss(alpha: np.ndarray, gamma: float = 2.0):
    tf = _tensorflow()
    alpha_tensor = tf.constant(alpha, dtype=tf.float32)

    def loss(y_true, y_pred):
        y_true_int = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        clipped = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1.0)
        indices = tf.stack([tf.range(tf.shape(y_true_int)[0]), y_true_int], axis=1)
        p_t = tf.gather_nd(clipped, indices)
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
    learning_rate: float = 1e-3,
    l2_strength: float = 1e-4,
):
    tf = _tensorflow()
    regularizer = tf.keras.regularizers.l2(l2_strength)
    inputs = tf.keras.Input(shape=input_shape, name="orbit_sequence")
    x = tf.keras.layers.Conv1D(64, 3, padding="same", activation="relu", kernel_regularizer=regularizer)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.Conv1D(96, 3, padding="same", activation="relu", kernel_regularizer=regularizer)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(64, return_sequences=True, kernel_regularizer=regularizer)
    )(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    x = tf.keras.layers.LSTM(48, kernel_regularizer=regularizer)(x)
    x = tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=regularizer)(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="risk_probabilities")(x)
    model = tf.keras.Model(inputs, outputs, name="orbitguard_final_cnn_bilstm")

    mode = loss_mode.strip().lower()
    if mode == "focal":
        loss = sparse_categorical_focal_loss(
            alpha=focal_alpha if focal_alpha is not None else np.ones(3, dtype=np.float32)
        )
    elif mode == "class_weight":
        loss = "sparse_categorical_crossentropy"
    else:
        raise ValueError("loss_mode must be 'focal' or 'class_weight'.")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0),
        loss=loss,
        metrics=["accuracy"],
    )
    return model


def _expected_calibration_error(y: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = (predicted == y).astype(float)
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lower, upper in zip(boundaries[:-1], boundaries[1:]):
        mask = (confidence > lower) & (confidence <= upper)
        if not np.any(mask):
            continue
        ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    return float(ece)


def evaluate_probabilities(y: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    predicted = probabilities.argmax(axis=1)
    report = classification_report(
        y, predicted, labels=[0, 1, 2], target_names=LABELS,
        zero_division=0, output_dict=True,
    )
    one_hot = np.eye(3, dtype=np.float32)[y]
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
        "mean_confidence": float(probabilities.max(axis=1).mean()),
        "expected_calibration_error": _expected_calibration_error(y, probabilities),
        "multiclass_brier_score": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
    }
    try:
        result["roc_auc_ovr_macro"] = float(
            roc_auc_score(one_hot, probabilities, multi_class="ovr", average="macro")
        )
        result["pr_auc_macro"] = float(average_precision_score(one_hot, probabilities, average="macro"))
        result["pr_auc_per_class"] = {
            LABELS[index]: float(average_precision_score(one_hot[:, index], probabilities[:, index]))
            for index in range(3)
        }
    except ValueError:
        result["roc_auc_ovr_macro"] = None
        result["pr_auc_macro"] = None
        result["pr_auc_per_class"] = None
    return result


def evaluate_model(model, x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    return evaluate_probabilities(y, model.predict(x, verbose=0))


def activation_gates(metrics: dict[str, Any]) -> dict[str, Any]:
    recall = metrics.get("per_class_recall", {})
    checks = {
        "macro_f1_at_least_0_70": (metrics.get("macro_f1") or 0.0) >= 0.70,
        "balanced_accuracy_at_least_0_70": (metrics.get("balanced_accuracy") or 0.0) >= 0.70,
        "high_recall_at_least_0_85": recall.get("HIGH", 0.0) >= 0.85,
        "med_recall_at_least_0_65": recall.get("MED", 0.0) >= 0.65,
        "low_recall_at_least_0_65": recall.get("LOW", 0.0) >= 0.65,
        "ece_at_most_0_15": (metrics.get("expected_calibration_error") or 1.0) <= 0.15,
    }
    return {"passed": all(checks.values()), "checks": checks}


def _candidate_score(metrics: dict[str, Any]) -> float:
    recall = metrics.get("per_class_recall", {})
    return float(
        0.35 * (metrics.get("macro_f1") or 0.0)
        + 0.25 * (metrics.get("balanced_accuracy") or 0.0)
        + 0.25 * recall.get("HIGH", 0.0)
        + 0.10 * recall.get("MED", 0.0)
        + 0.05 * recall.get("LOW", 0.0)
    )


def _split_summary(bundle: DatasetBundle, split: SplitIndices) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, idx in (("train", split.train), ("validation", split.validation), ("test", split.test)):
        result[name] = {
            "samples": int(len(idx)),
            "class_distribution": _class_counts(bundle.y[idx]),
            "unique_groups": int(len(np.unique(bundle.groups[idx]))),
            "unique_groups_by_class": _group_counts_by_class(bundle.y[idx], bundle.groups[idx]),
            "earliest_epoch_utc": min(str(value) for value in bundle.assessment_epoch_utc[idx] if str(value).strip()),
            "latest_epoch_utc": max(str(value) for value in bundle.assessment_epoch_utc[idx] if str(value).strip()),
        }
    return result


def _train_candidate(
    *,
    bundle: DatasetBundle,
    split: SplitIndices,
    scaler: StandardScaler,
    seed: int,
    epochs: int,
    batch_size: int,
    loss_mode: str,
    run_root: Path,
) -> dict[str, Any]:
    _seed_everything(seed)
    tf = _tensorflow()
    candidate_dir = run_root / f"seed-{seed}"
    candidate_dir.mkdir(parents=True, exist_ok=False)

    x_train = _scale(scaler, bundle.X[split.train])
    x_val = _scale(scaler, bundle.X[split.validation])
    y_train = bundle.y[split.train]
    y_val = bundle.y[split.validation]
    alpha = _focal_alpha(y_train)
    model = build_model(loss_mode=loss_mode, focal_alpha=alpha)
    checkpoint = candidate_dir / "best_model.keras"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=settings.ai_early_stopping_patience,
            min_delta=1e-4, restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=settings.ai_reduce_lr_patience, min_lr=1e-6,
        ),
        tf.keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.TerminateOnNaN(),
    ]
    fit_kwargs: dict[str, Any] = {}
    if loss_mode == "class_weight":
        fit_kwargs["class_weight"] = _class_weights(y_train)

    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
        **fit_kwargs,
    )
    custom = {"sparse_categorical_focal_loss": sparse_categorical_focal_loss(alpha=alpha)}
    model = tf.keras.models.load_model(checkpoint, custom_objects=custom)
    validation_metrics = evaluate_model(model, x_val, y_val)
    model.save(candidate_dir / "model.keras")
    candidate = {
        "seed": seed,
        "epochs_completed": len(history.history.get("loss", [])),
        "validation_metrics": validation_metrics,
        "selection_score": _candidate_score(validation_metrics),
        "artifact_dir": str(candidate_dir),
        "focal_alpha": alpha.tolist(),
        "history": {key: [float(value) for value in values] for key, values in history.history.items()},
    }
    (candidate_dir / "candidate_metrics.json").write_text(
        json.dumps(candidate, indent=2), encoding="utf-8"
    )
    return candidate


def train_dataset_engine(
    *,
    dataset_id: str,
    epochs: int = 80,
    batch_size: int = 32,
    seeds: Iterable[int] = (42, 123, 2026),
    loss_mode: str = "focal",
    activate: bool = False,
) -> dict[str, Any]:
    if activate:
        raise RuntimeError(
            "Automatic activation is disabled for final training. Train, inspect the untouched-test "
            "report, then activate explicitly through the protected API."
        )
    bundle = load_dataset_engine_bundle(dataset_id)
    split = grouped_stratified_holdout(bundle.y, bundle.groups, bundle.assessment_epoch_utc)
    scaler = _fit_scaler(bundle.X[split.train])

    quality = DatasetQualityService(
        QualityThresholds(
            min_samples_per_class=settings.dataset_engine_min_samples_per_class,
            min_groups_per_class=settings.dataset_engine_min_groups_per_class,
        )
    ).evaluate(bundle.manifest)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    experiment_id = f"cnn-bilstm-final-{timestamp}"
    run_root = Path(settings.ai_model_dir) / experiment_id
    run_root.mkdir(parents=True, exist_ok=False)
    joblib.dump(scaler, run_root / "scaler.joblib")
    (run_root / "split_indices.npz").write_bytes(b"")
    np.savez_compressed(
        run_root / "split_indices.npz",
        train=split.train, validation=split.validation, test=split.test,
    )

    candidate_results = [
        _train_candidate(
            bundle=bundle, split=split, scaler=scaler, seed=int(seed),
            epochs=epochs, batch_size=batch_size, loss_mode=loss_mode,
            run_root=run_root,
        )
        for seed in seeds
    ]
    selected = max(candidate_results, key=lambda item: item["selection_score"])

    # The untouched test set is loaded and evaluated only after validation-based
    # candidate selection has completed.
    tf = _tensorflow()
    selected_dir = Path(selected["artifact_dir"])
    alpha = np.asarray(selected["focal_alpha"], dtype=np.float32)
    model = tf.keras.models.load_model(
        selected_dir / "best_model.keras",
        custom_objects={"sparse_categorical_focal_loss": sparse_categorical_focal_loss(alpha=alpha)},
    )
    x_test = _scale(scaler, bundle.X[split.test])
    test_metrics = evaluate_model(model, x_test, bundle.y[split.test])
    gates = activation_gates(test_metrics)

    final_dir = run_root / "selected_model"
    final_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(selected_dir / "best_model.keras", final_dir / "best_model.keras")
    model.save(final_dir / "model.keras")
    shutil.copy2(run_root / "scaler.joblib", final_dir / "scaler.joblib")

    version = f"cnn-bilstm-{dataset_id}-{timestamp}-s{selected['seed']}"
    metadata = {
        "model_name": "ORBITGUARD Final CNN-BiLSTM",
        "model_version": version,
        "model_type": "CNN_BILSTM",
        "dataset_id": dataset_id,
        "dataset_manifest_path": str(bundle.dataset_dir / "dataset_manifest.json"),
        "dataset_quality_score": quality["score"],
        "dataset_quality_grade": quality["grade"],
        "dataset_training_eligible": quality["training_ready"],
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "input_shape": [20, 18],
        "loss_mode": loss_mode,
        "epochs_requested": epochs,
        "batch_size": batch_size,
        "candidate_seeds": [int(value) for value in seeds],
        "selected_seed": int(selected["seed"]),
        "candidate_validation_results": candidate_results,
        "selected_validation_metrics": selected["validation_metrics"],
        "untouched_test_metrics": test_metrics,
        "activation_gates": gates,
        "split_summary": _split_summary(bundle, split),
        "test_evaluated_after_model_selection": True,
        "operator_approval_required": True,
        "autonomous_maneuver_execution": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (final_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    write_training_card(
        final_dir,
        {
            "model_name": metadata["model_name"],
            "model_version": version,
            "dataset_id": dataset_id,
            "dataset_quality_score": quality["score"],
            "dataset_quality_grade": quality["grade"],
            "dataset_training_eligible": quality["training_ready"],
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "seed": selected["seed"],
            "candidate_seeds": metadata["candidate_seeds"],
            "epochs_requested": epochs,
            "epochs_completed": selected["epochs_completed"],
            "batch_size": batch_size,
            "loss": loss_mode,
            "optimizer": "Adam(learning_rate=1e-3, clipnorm=1.0)",
            "metrics": test_metrics,
            "activation_decision": "ELIGIBLE_FOR_MANUAL_REVIEW" if gates["passed"] else "BLOCKED",
            "activation_gates": gates,
        },
    )

    from backend.ai_registry_service import ai_registry_service

    registered = ai_registry_service.register(
        {
            "model_name": metadata["model_name"],
            "model_version": version,
            "model_type": "CNN_BILSTM",
            "artifact_path": str(final_dir),
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "input_shape": [20, 18],
            "metrics": {"validation": selected["validation_metrics"], "test": test_metrics},
            "training_metadata": metadata,
        }
    )

    result = {
        "experiment_id": experiment_id,
        "dataset_id": dataset_id,
        "selected_seed": selected["seed"],
        "selected_validation_metrics": selected["validation_metrics"],
        "untouched_test_metrics": test_metrics,
        "activation_gates": gates,
        "registered_model": registered,
        "artifact_dir": str(final_dir),
        "active": False,
    }
    (run_root / "experiment_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


# Compatibility alias used by older imports. Final Phase 7E callers must pass a
# Dataset Engine ID rather than hours/limit from the operational database.
def train(**kwargs: Any) -> dict[str, Any]:
    dataset_id = kwargs.pop("dataset_id", None)
    if not dataset_id:
        raise RuntimeError(
            "Phase 7E training requires --dataset-id. Operational-database training is retired."
        )
    return train_dataset_engine(dataset_id=dataset_id, **kwargs)
