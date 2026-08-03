"""Governed Phase 8A PINN training on immutable Dataset Engine artifacts."""
from __future__ import annotations

import json
import os
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from backend.ai_registry_service import ai_registry_service
from backend.ai_training_service import grouped_stratified_holdout, load_dataset_engine_bundle
from backend.config import settings
from backend.pinn_evaluation_service import activation_gates, evaluate_pinn_predictions, make_trust_envelope
from backend.pinn_model import (
    FeatureGather,
    InverseStandardization,
    LastTimeStep,
    PairPhysicsPropagation,
    Standardization,
    build_pinn_model,
)
from backend.pinn_physics import propagate_pair_numpy
from backend.training_card_service import write_training_card

PINN_SCHEMA_VERSION = "pinn-pair-state-19x18-v1"


def _tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required for PINN training.") from exc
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


def _scale_sequences(scaler: StandardScaler, values: np.ndarray) -> np.ndarray:
    shape = values.shape
    return scaler.transform(values.reshape(-1, shape[-1])).reshape(shape).astype(np.float32)


def _inverse_targets(scaler: StandardScaler, values: np.ndarray) -> np.ndarray:
    return scaler.inverse_transform(values).astype(np.float64)


def _prediction(model, x: np.ndarray) -> np.ndarray:
    output = model.predict(x, verbose=0)
    return np.asarray(output[0] if isinstance(output, list) else output)


def _selection_score(metrics: dict[str, Any]) -> float:
    position = metrics["position_rmse_km"]
    velocity = metrics["velocity_rmse_km_s"]
    baseline_position = max(metrics["two_body_baseline_position_rmse_km"], 1e-9)
    baseline_velocity = max(metrics["two_body_baseline_velocity_rmse_km_s"], 1e-9)
    improvement = 0.5 * (position / baseline_position) + 0.5 * (velocity / baseline_velocity)
    residual = metrics["physics_residual_norm"]["p95"]
    return float(improvement + 1e-6 * residual)


def train_pinn(
    *,
    dataset_id: str,
    epochs: int = 60,
    batch_size: int = 64,
    seeds: Iterable[int] = (42, 123, 2026),
    physics_weight: float | None = None,
    use_j2: bool | None = None,
) -> dict[str, Any]:
    tf = _tensorflow()
    bundle = load_dataset_engine_bundle(dataset_id)
    split = grouped_stratified_holdout(bundle.y, bundle.groups, bundle.assessment_epoch_utc)
    dt_seconds = float(bundle.manifest.get("source_summary", {}).get("step_seconds", settings.pinn_dt_seconds))
    physics_weight = float(settings.pinn_physics_loss_weight if physics_weight is None else physics_weight)
    use_j2 = settings.pinn_use_j2 if use_j2 is None else bool(use_j2)

    X_history = bundle.X[:, :19, :]
    y_next = bundle.X[:, 19, :12]
    previous_pair = bundle.X[:, 18, :12]

    input_scaler = StandardScaler().fit(X_history[split.train].reshape(-1, 18))
    target_scaler = StandardScaler().fit(y_next[split.train])
    X_scaled = _scale_sequences(input_scaler, X_history)
    y_scaled = target_scaler.transform(y_next).astype(np.float32)

    zero_position = np.zeros((len(bundle.X), 6), dtype=np.float32)
    zero_velocity = np.zeros((len(bundle.X), 6), dtype=np.float32)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    experiment_dir = settings.ai_model_dir / f"pinn-final-{timestamp}"
    experiment_dir.mkdir(parents=True, exist_ok=False)

    candidates: list[dict[str, Any]] = []
    for seed in [int(value) for value in seeds]:
        _seed_everything(seed)
        candidate_dir = experiment_dir / f"seed-{seed}"
        candidate_dir.mkdir(parents=True, exist_ok=True)
        model = build_pinn_model(
            input_mean=input_scaler.mean_,
            input_scale=input_scaler.scale_,
            target_mean=target_scaler.mean_,
            target_scale=target_scaler.scale_,
            dt_seconds=dt_seconds,
            dropout=settings.pinn_dropout,
            l2_strength=settings.pinn_l2_strength,
            use_j2=use_j2,
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=settings.pinn_learning_rate,
                clipnorm=settings.pinn_gradient_clip_norm,
            ),
            loss={
                "next_pair_state_scaled": "mse",
                "position_physics_residual": "mse",
                "velocity_physics_residual": "mse",
            },
            loss_weights={
                "next_pair_state_scaled": 1.0,
                "position_physics_residual": physics_weight,
                "velocity_physics_residual": physics_weight,
            },
        )
        best_path = candidate_dir / "best_model.keras"
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_next_pair_state_scaled_loss",
                mode="min",
                patience=settings.pinn_early_stopping_patience,
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_next_pair_state_scaled_loss",
                mode="min",
                patience=settings.pinn_reduce_lr_patience,
                factor=0.5,
                min_lr=1e-6,
                verbose=1,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                best_path,
                monitor="val_next_pair_state_scaled_loss",
                mode="min",
                save_best_only=True,
                verbose=1,
            ),
        ]
        history = model.fit(
            X_scaled[split.train],
            {
                "next_pair_state_scaled": y_scaled[split.train],
                "position_physics_residual": zero_position[split.train],
                "velocity_physics_residual": zero_velocity[split.train],
            },
            validation_data=(
                X_scaled[split.validation],
                {
                    "next_pair_state_scaled": y_scaled[split.validation],
                    "position_physics_residual": zero_position[split.validation],
                    "velocity_physics_residual": zero_velocity[split.validation],
                },
            ),
            epochs=int(epochs),
            batch_size=int(batch_size),
            callbacks=callbacks,
            verbose=2,
        )
        predicted_validation = _inverse_targets(target_scaler, _prediction(model, X_scaled[split.validation]))
        validation_metrics = evaluate_pinn_predictions(
            y_true_pair=y_next[split.validation],
            y_pred_pair=predicted_validation,
            previous_pair=previous_pair[split.validation],
            labels=bundle.y[split.validation],
            dt_seconds=dt_seconds,
            use_j2=use_j2,
        )
        model.save(candidate_dir / "model.keras")
        candidates.append(
            {
                "seed": seed,
                "epochs_completed": len(history.history.get("loss", [])),
                "selection_score": _selection_score(validation_metrics),
                "validation_metrics": validation_metrics,
                "history": {key: [float(value) for value in values] for key, values in history.history.items()},
                "artifact_dir": str(candidate_dir),
            }
        )
        tf.keras.backend.clear_session()

    selected = min(candidates, key=lambda item: item["selection_score"])
    source_dir = Path(selected["artifact_dir"])
    selected_dir = experiment_dir / "selected_model"
    selected_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_dir / "model.keras", selected_dir / "model.keras")
    if (source_dir / "best_model.keras").exists():
        shutil.copy2(source_dir / "best_model.keras", selected_dir / "best_model.keras")
    joblib.dump(input_scaler, selected_dir / "input_scaler.joblib")
    joblib.dump(target_scaler, selected_dir / "target_scaler.joblib")

    selected_model = tf.keras.models.load_model(
        selected_dir / "model.keras",
        compile=False,
        safe_mode=False,
        custom_objects={
            "LastTimeStep": LastTimeStep,
            "InverseStandardization": InverseStandardization,
            "Standardization": Standardization,
            "PairPhysicsPropagation": PairPhysicsPropagation,
            "FeatureGather": FeatureGather,
        },
    )
    validation_prediction = _inverse_targets(target_scaler, _prediction(selected_model, X_scaled[split.validation]))
    test_prediction = _inverse_targets(target_scaler, _prediction(selected_model, X_scaled[split.test]))
    validation_metrics = evaluate_pinn_predictions(
        y_true_pair=y_next[split.validation], y_pred_pair=validation_prediction,
        previous_pair=previous_pair[split.validation], labels=bundle.y[split.validation],
        dt_seconds=dt_seconds, use_j2=use_j2,
    )
    test_metrics = evaluate_pinn_predictions(
        y_true_pair=y_next[split.test], y_pred_pair=test_prediction,
        previous_pair=previous_pair[split.test], labels=bundle.y[split.test],
        dt_seconds=dt_seconds, use_j2=use_j2,
    )
    validation_physics = propagate_pair_numpy(previous_pair[split.validation], dt_seconds, use_j2=use_j2)
    residual_scores = np.linalg.norm(validation_prediction - validation_physics, axis=-1)
    trust_envelope = make_trust_envelope(residual_scores)
    (selected_dir / "trust_envelope.json").write_text(json.dumps(trust_envelope, indent=2), encoding="utf-8")

    train_groups = set(bundle.groups[split.train].tolist())
    validation_groups = set(bundle.groups[split.validation].tolist())
    test_groups = set(bundle.groups[split.test].tolist())
    leakage_free = not (train_groups & validation_groups or train_groups & test_groups or validation_groups & test_groups)
    gates = activation_gates(test_metrics, leakage_free=leakage_free)
    version = f"pinn-{dataset_id}-{timestamp}-s{selected['seed']}"
    metadata = {
        "model_name": "ORBITGUARD Orbital-Consistency PINN",
        "model_version": version,
        "model_type": "PINN_ORBITAL_CONSISTENCY",
        "dataset_id": dataset_id,
        "dataset_quality_grade": bundle.manifest.get("quality", {}).get("grade", "A+"),
        "feature_schema_version": PINN_SCHEMA_VERSION,
        "input_shape": [19, 18],
        "target_shape": [12],
        "force_model": {"two_body": True, "j2": use_j2, "dt_seconds": dt_seconds},
        "loss": {"data_weight": 1.0, "physics_weight": physics_weight},
        "candidate_seeds": [item["seed"] for item in candidates],
        "selected_seed": selected["seed"],
        "candidate_validation_results": candidates,
        "selected_validation_metrics": validation_metrics,
        "untouched_test_metrics": test_metrics,
        "trust_envelope": trust_envelope,
        "activation_gates": gates,
        "test_evaluated_after_model_selection": True,
        "group_leakage_free": leakage_free,
        "operator_approval_required": True,
        "autonomous_maneuver_execution": False,
        "limitations": [
            "Initial force model includes central gravity and optional J2 only.",
            "Atmospheric drag, SRP, third-body forces and maneuvers are not inferred unless represented in observations.",
            "PINN output is an operator-assistance consistency assessment, not an autonomous maneuver command.",
        ],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (selected_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_training_card(selected_dir, metadata)
    summary = {"experiment_id": experiment_dir.name, **metadata, "artifact_dir": str(selected_dir)}
    (experiment_dir / "experiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    registered = ai_registry_service.register(
        {
            "model_name": metadata["model_name"],
            "model_version": version,
            "model_type": metadata["model_type"],
            "artifact_path": str(selected_dir),
            "feature_schema_version": PINN_SCHEMA_VERSION,
            "input_shape": [19, 18],
            "metrics": {"validation": validation_metrics, "test": test_metrics},
            "training_metadata": metadata,
        }
    )
    return {**summary, "registered_model": registered, "active": False}
