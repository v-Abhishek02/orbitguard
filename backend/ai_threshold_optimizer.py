"""Validation-only decision-boundary optimization for ORBITGUARD Phase 7E.1."""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support

from backend.ai_decision_policy import DecisionPolicy
from backend.ai_training_service import (
    FEATURE_SCHEMA_VERSION,
    _scale,
    _tensorflow,
    activation_gates,
    evaluate_probabilities,
    grouped_stratified_holdout,
    load_dataset_engine_bundle,
)
from backend.config import settings
from backend.dataset_quality_service import DatasetQualityService, QualityThresholds
from backend.training_card_service import write_training_card


@dataclass(frozen=True)
class SourceModel:
    experiment_id: str
    experiment_dir: Path
    artifact_dir: Path
    metadata: dict[str, Any]


def _resolve_experiment(experiment: str | Path) -> SourceModel:
    raw = Path(experiment)
    experiment_dir = raw if raw.is_absolute() else settings.ai_model_dir / raw
    experiment_dir = experiment_dir.resolve()
    artifact_dir = experiment_dir / "selected_model"
    metadata_path = artifact_dir / "metadata.json"
    model_path = artifact_dir / "model.keras"
    scaler_path = artifact_dir / "scaler.joblib"
    missing = [str(path) for path in (metadata_path, model_path, scaler_path) if not path.exists()]
    if missing:
        raise FileNotFoundError("Incomplete source experiment: " + ", ".join(missing))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return SourceModel(
        experiment_id=experiment_dir.name,
        experiment_dir=experiment_dir,
        artifact_dir=artifact_dir,
        metadata=metadata,
    )


def _policy_metrics(y: np.ndarray, probabilities: np.ndarray, policy: DecisionPolicy) -> dict[str, Any]:
    return evaluate_probabilities(y, policy.apply(probabilities))


def _fast_policy_metrics(
    y: np.ndarray, probabilities: np.ndarray, policy: DecisionPolicy
) -> dict[str, Any]:
    adjusted = policy.apply(probabilities)
    predicted = adjusted.argmax(axis=1)
    precision, recall, per_class_f1, _ = precision_recall_fscore_support(
        y, predicted, labels=[0, 1, 2], zero_division=0
    )
    return {
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "per_class_recall": {
            label: float(recall[index]) for index, label in enumerate(("LOW", "MED", "HIGH"))
        },
        "per_class_precision": {
            label: float(precision[index]) for index, label in enumerate(("LOW", "MED", "HIGH"))
        },
        "per_class_f1": {
            label: float(per_class_f1[index]) for index, label in enumerate(("LOW", "MED", "HIGH"))
        },
    }


def _validation_score(metrics: dict[str, Any]) -> float:
    recall = metrics.get("per_class_recall", {})
    return float(
        0.35 * metrics.get("macro_f1", 0.0)
        + 0.25 * metrics.get("balanced_accuracy", 0.0)
        + 0.20 * recall.get("HIGH", 0.0)
        + 0.10 * recall.get("MED", 0.0)
        + 0.10 * recall.get("LOW", 0.0)
    )


def _validation_constraints(metrics: dict[str, Any]) -> dict[str, bool]:
    recall = metrics.get("per_class_recall", {})
    return {
        "macro_f1_at_least_0_70": metrics.get("macro_f1", 0.0) >= 0.70,
        "balanced_accuracy_at_least_0_70": metrics.get("balanced_accuracy", 0.0) >= 0.70,
        "high_recall_at_least_0_85": recall.get("HIGH", 0.0) >= 0.85,
        "med_recall_at_least_0_65": recall.get("MED", 0.0) >= 0.65,
        "low_recall_at_least_0_65": recall.get("LOW", 0.0) >= 0.65,
    }


def search_policies(
    y_validation: np.ndarray,
    probabilities: np.ndarray,
    *,
    low_weights: Iterable[float],
    med_weights: Iterable[float],
    high_weights: Iterable[float],
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for low in low_weights:
        for med in med_weights:
            for high in high_weights:
                policy = DecisionPolicy(float(low), float(med), float(high))
                metrics = _fast_policy_metrics(y_validation, probabilities, policy)
                constraints = _validation_constraints(metrics)
                candidates.append(
                    {
                        "policy": policy,
                        "validation_metrics": metrics,
                        "validation_constraints": constraints,
                        "constraints_passed": all(constraints.values()),
                        "selection_score": _validation_score(metrics),
                    }
                )
    candidates.sort(
        key=lambda item: (
            int(item["constraints_passed"]),
            item["selection_score"],
            item["validation_metrics"].get("macro_f1", 0.0),
            item["validation_metrics"].get("balanced_accuracy", 0.0),
        ),
        reverse=True,
    )
    return candidates


def optimize_saved_candidates(
    *,
    dataset_id: str,
    source_experiments: Iterable[str | Path],
    low_min: float = 0.80,
    low_max: float = 1.30,
    med_min: float = 0.80,
    med_max: float = 1.45,
    high_min: float = 0.90,
    high_max: float = 1.10,
    step: float = 0.025,
) -> dict[str, Any]:
    if step <= 0:
        raise ValueError("step must be greater than zero.")
    sources = [_resolve_experiment(value) for value in source_experiments]
    if not sources:
        raise ValueError("At least one source experiment is required.")

    bundle = load_dataset_engine_bundle(dataset_id)
    split = grouped_stratified_holdout(bundle.y, bundle.groups, bundle.assessment_epoch_utc)
    y_validation = bundle.y[split.validation]
    y_test = bundle.y[split.test]
    tf = _tensorflow()

    low_grid = np.arange(low_min, low_max + step / 2.0, step)
    med_grid = np.arange(med_min, med_max + step / 2.0, step)
    high_grid = np.arange(high_min, high_max + step / 2.0, step)

    all_ranked: list[dict[str, Any]] = []
    source_summaries: list[dict[str, Any]] = []
    loaded: dict[str, tuple[Any, Any, np.ndarray, np.ndarray]] = {}

    for source in sources:
        source_dataset = source.metadata.get("dataset_id")
        if source_dataset != dataset_id:
            raise RuntimeError(
                f"Source {source.experiment_id} was trained on {source_dataset}, not {dataset_id}."
            )
        scaler = joblib.load(source.artifact_dir / "scaler.joblib")
        model = tf.keras.models.load_model(source.artifact_dir / "model.keras", compile=False)
        x_validation = _scale(scaler, bundle.X[split.validation])
        x_test = _scale(scaler, bundle.X[split.test])
        validation_probabilities = model.predict(x_validation, verbose=0)
        test_probabilities = model.predict(x_test, verbose=0)
        loaded[source.experiment_id] = (model, scaler, validation_probabilities, test_probabilities)

        baseline_metrics = evaluate_probabilities(y_validation, validation_probabilities)
        ranked = search_policies(
            y_validation,
            validation_probabilities,
            low_weights=low_grid,
            med_weights=med_grid,
            high_weights=high_grid,
        )
        for item in ranked:
            item["source"] = source
        all_ranked.extend(ranked)
        source_summaries.append(
            {
                "experiment_id": source.experiment_id,
                "model_version": source.metadata.get("model_version"),
                "loss_mode": source.metadata.get("loss_mode"),
                "baseline_validation_metrics": baseline_metrics,
                "best_policy_validation": {
                    "policy": ranked[0]["policy"].to_dict(),
                    "metrics": ranked[0]["validation_metrics"],
                    "constraints": ranked[0]["validation_constraints"],
                    "constraints_passed": ranked[0]["constraints_passed"],
                },
            }
        )

    all_ranked.sort(
        key=lambda item: (
            int(item["constraints_passed"]),
            item["selection_score"],
            item["validation_metrics"].get("macro_f1", 0.0),
        ),
        reverse=True,
    )
    selected = all_ranked[0]
    source: SourceModel = selected["source"]
    policy: DecisionPolicy = selected["policy"]
    _, _, selected_validation_probabilities, test_probabilities = loaded[source.experiment_id]
    selected_validation_metrics = _policy_metrics(
        y_validation, selected_validation_probabilities, policy
    )
    selected_validation_constraints = _validation_constraints(selected_validation_metrics)

    # The policy and source model are selected exclusively from validation data.
    # The test probabilities are consumed only after that selection is frozen.
    test_metrics = _policy_metrics(y_test, test_probabilities, policy)
    gates = activation_gates(test_metrics)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    experiment_id = f"cnn-bilstm-optimized-{timestamp}"
    run_root = settings.ai_model_dir / experiment_id
    final_dir = run_root / "selected_model"
    final_dir.mkdir(parents=True, exist_ok=False)
    for name in ("model.keras", "best_model.keras", "scaler.joblib"):
        source_path = source.artifact_dir / name
        if source_path.exists():
            shutil.copy2(source_path, final_dir / name)
    policy.save(final_dir / "decision_policy.json")

    quality = DatasetQualityService(
        QualityThresholds(
            min_samples_per_class=settings.dataset_engine_min_samples_per_class,
            min_groups_per_class=settings.dataset_engine_min_groups_per_class,
        )
    ).evaluate(bundle.manifest)
    version = f"cnn-bilstm-opt-{dataset_id}-{timestamp}-{source.experiment_id}"
    metadata = {
        "model_name": "ORBITGUARD Optimized CNN-BiLSTM",
        "model_version": version,
        "model_type": "CNN_BILSTM_OPTIMIZED",
        "dataset_id": dataset_id,
        "dataset_manifest_path": str(bundle.dataset_dir / "dataset_manifest.json"),
        "dataset_quality_score": quality["score"],
        "dataset_quality_grade": quality["grade"],
        "dataset_training_eligible": quality["training_ready"],
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "input_shape": [20, 18],
        "optimization_mode": "VALIDATION_ONLY_DECISION_POLICY",
        "source_experiment_id": source.experiment_id,
        "source_model_version": source.metadata.get("model_version"),
        "source_loss_mode": source.metadata.get("loss_mode"),
        "decision_policy": policy.to_dict(),
        "selected_validation_metrics": selected_validation_metrics,
        "selected_validation_constraints": selected_validation_constraints,
        "validation_constraints_passed": all(selected_validation_constraints.values()),
        "untouched_test_metrics": test_metrics,
        "activation_gates": gates,
        "source_comparison": source_summaries,
        "search_space": {
            "low_weight": [low_min, low_max],
            "med_weight": [med_min, med_max],
            "high_weight": [high_min, high_max],
            "step": step,
            "candidate_policies_evaluated": len(all_ranked),
        },
        "test_evaluated_after_policy_selection": True,
        "operator_approval_required": True,
        "autonomous_maneuver_execution": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (final_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (run_root / "optimization_report.json").write_text(
        json.dumps(
            {
                "experiment_id": experiment_id,
                "dataset_id": dataset_id,
                "source_comparison": source_summaries,
                "selected_source_experiment": source.experiment_id,
                "selected_policy": policy.to_dict(),
                "validation_metrics": selected_validation_metrics,
                "test_metrics": test_metrics,
                "activation_gates": gates,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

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
            "seed": source.metadata.get("selected_seed"),
            "candidate_seeds": source.metadata.get("candidate_seeds"),
            "epochs_requested": source.metadata.get("epochs_requested"),
            "epochs_completed": None,
            "batch_size": source.metadata.get("batch_size"),
            "loss": f"{source.metadata.get('loss_mode')} + validation decision policy",
            "optimizer": "Inherited frozen source model",
            "decision_policy": policy.to_dict(),
            "source_experiment_id": source.experiment_id,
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
            "model_type": metadata["model_type"],
            "artifact_path": str(final_dir),
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "input_shape": [20, 18],
            "metrics": {
                "validation": selected_validation_metrics,
                "test": test_metrics,
            },
            "training_metadata": metadata,
        }
    )
    result = {
        "experiment_id": experiment_id,
        "dataset_id": dataset_id,
        "selected_source_experiment": source.experiment_id,
        "selected_policy": policy.to_dict(),
        "selected_validation_metrics": selected_validation_metrics,
        "untouched_test_metrics": test_metrics,
        "activation_gates": gates,
        "registered_model": registered,
        "artifact_dir": str(final_dir),
        "active": False,
    }
    (run_root / "experiment_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
