"""Evaluation and trust-envelope utilities for Phase 8A PINN."""
from __future__ import annotations

from typing import Any

import numpy as np

from backend.pinn_physics import propagate_pair_numpy, relative_state_from_pair

LABELS = ["LOW", "MED", "HIGH"]


def _rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def evaluate_pinn_predictions(
    *,
    y_true_pair: np.ndarray,
    y_pred_pair: np.ndarray,
    previous_pair: np.ndarray,
    labels: np.ndarray,
    dt_seconds: float,
    use_j2: bool,
) -> dict[str, Any]:
    truth = np.asarray(y_true_pair, dtype=np.float64)
    predicted = np.asarray(y_pred_pair, dtype=np.float64)
    previous = np.asarray(previous_pair, dtype=np.float64)
    errors = predicted - truth
    physics = propagate_pair_numpy(previous, dt_seconds, use_j2=use_j2)
    physics_residual = predicted - physics
    baseline_error = physics - truth

    position_indices = [0, 1, 2, 6, 7, 8]
    velocity_indices = [3, 4, 5, 9, 10, 11]
    predicted_relative = relative_state_from_pair(predicted)
    true_relative = relative_state_from_pair(truth)
    relative_error = predicted_relative - true_relative
    residual_norm = np.linalg.norm(physics_residual, axis=-1)

    result: dict[str, Any] = {
        "samples": int(len(truth)),
        "position_rmse_km": _rmse(errors[:, position_indices]),
        "velocity_rmse_km_s": _rmse(errors[:, velocity_indices]),
        "relative_position_rmse_km": _rmse(relative_error[:, :3]),
        "relative_velocity_rmse_km_s": _rmse(relative_error[:, 3:]),
        "physics_position_residual_rmse_km": _rmse(physics_residual[:, position_indices]),
        "physics_velocity_residual_rmse_km_s": _rmse(physics_residual[:, velocity_indices]),
        "two_body_baseline_position_rmse_km": _rmse(baseline_error[:, position_indices]),
        "two_body_baseline_velocity_rmse_km_s": _rmse(baseline_error[:, velocity_indices]),
        "physics_residual_norm": {
            "median": float(np.median(residual_norm)),
            "p90": float(np.percentile(residual_norm, 90)),
            "p95": float(np.percentile(residual_norm, 95)),
            "p99": float(np.percentile(residual_norm, 99)),
        },
        "per_risk_class": {},
    }
    for index, name in enumerate(LABELS):
        mask = np.asarray(labels) == index
        if not np.any(mask):
            continue
        result["per_risk_class"][name] = {
            "samples": int(np.sum(mask)),
            "position_rmse_km": _rmse(errors[mask][:, position_indices]),
            "velocity_rmse_km_s": _rmse(errors[mask][:, velocity_indices]),
            "physics_residual_median": float(np.median(residual_norm[mask])),
        }
    return result


def make_trust_envelope(residual_scores: np.ndarray) -> dict[str, float]:
    values = np.asarray(residual_scores, dtype=np.float64)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    robust_scale = max(1e-9, 1.4826 * mad)
    return {
        "median": median,
        "mad": mad,
        "robust_scale": robust_scale,
        "caution_threshold": float(median + 3.0 * robust_scale),
        "anomalous_threshold": float(median + 6.0 * robust_scale),
    }


def classify_consistency(score: float, envelope: dict[str, float]) -> dict[str, Any]:
    caution = float(envelope["caution_threshold"])
    anomalous = float(envelope["anomalous_threshold"])
    if score >= anomalous:
        label = "ANOMALOUS"
    elif score >= caution:
        label = "CAUTION"
    else:
        label = "CONSISTENT"
    robust_z = (float(score) - float(envelope["median"])) / max(float(envelope["robust_scale"]), 1e-9)
    return {"label": label, "score": float(score), "robust_z": float(robust_z)}


def activation_gates(metrics: dict[str, Any], *, leakage_free: bool) -> dict[str, Any]:
    checks = {
        "group_leakage_free": bool(leakage_free),
        "position_beats_two_body_baseline": metrics["position_rmse_km"] <= metrics["two_body_baseline_position_rmse_km"],
        "velocity_beats_two_body_baseline": metrics["velocity_rmse_km_s"] <= metrics["two_body_baseline_velocity_rmse_km_s"],
        "finite_physics_residual": bool(np.isfinite(metrics["physics_residual_norm"]["p95"])),
        "all_risk_classes_evaluated": set(metrics["per_risk_class"]) == {"LOW", "MED", "HIGH"},
    }
    return {"passed": all(checks.values()), "checks": checks}
