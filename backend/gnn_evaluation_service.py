"""Evaluation helpers and activation gates for the Phase 8C.2 GNN."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    roc_auc_score,
)


def _jsonable_report(report: dict[str, Any]) -> dict[str, Any]:
    return report


def evaluate_predictions(
    y_primary: np.ndarray,
    primary_prob: np.ndarray,
    y_secondary: np.ndarray,
    secondary_prob: np.ndarray,
    congestion_true: np.ndarray,
    congestion_pred: np.ndarray,
) -> dict[str, Any]:
    primary_pred = np.argmax(primary_prob, axis=1)
    secondary_pred = (secondary_prob.reshape(-1) >= 0.5).astype(np.int64)
    labels = [0, 1, 2]
    names = ["LOW", "MED", "HIGH"]
    secondary_auc = None
    if len(np.unique(y_secondary)) == 2:
        secondary_auc = float(roc_auc_score(y_secondary, secondary_prob.reshape(-1)))
    precision, recall, _ = precision_recall_curve(y_secondary, secondary_prob.reshape(-1))
    pr_auc = float(np.trapz(precision[::-1], recall[::-1]))
    return {
        "samples": int(len(y_primary)),
        "primary": {
            "accuracy": float(accuracy_score(y_primary, primary_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_primary, primary_pred)),
            "macro_f1": float(f1_score(y_primary, primary_pred, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y_primary, primary_pred, labels=labels).tolist(),
            "classification_report": _jsonable_report(classification_report(
                y_primary, primary_pred, labels=labels, target_names=names, output_dict=True, zero_division=0
            )),
        },
        "secondary": {
            "accuracy": float(accuracy_score(y_secondary, secondary_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_secondary, secondary_pred)),
            "macro_f1": float(f1_score(y_secondary, secondary_pred, average="macro", zero_division=0)),
            "roc_auc": secondary_auc,
            "pr_auc": pr_auc,
            "confusion_matrix": confusion_matrix(y_secondary, secondary_pred, labels=[0, 1]).tolist(),
            "classification_report": classification_report(
                y_secondary, secondary_pred, labels=[0, 1], target_names=["NEGATIVE", "POSITIVE"], output_dict=True, zero_division=0
            ),
        },
        "congestion": {
            "mae": float(mean_absolute_error(congestion_true, congestion_pred.reshape(-1))),
            "rmse": float(mean_squared_error(congestion_true, congestion_pred.reshape(-1)) ** 0.5),
        },
    }


def activation_gates(metrics: dict[str, Any], *, leakage_free: bool) -> dict[str, Any]:
    checks = {
        "group_leakage_free": bool(leakage_free),
        "primary_macro_f1_at_least_0_55": metrics["primary"]["macro_f1"] >= 0.55,
        "primary_balanced_accuracy_at_least_0_60": metrics["primary"]["balanced_accuracy"] >= 0.60,
        "secondary_macro_f1_at_least_0_60": metrics["secondary"]["macro_f1"] >= 0.60,
        "secondary_balanced_accuracy_at_least_0_60": metrics["secondary"]["balanced_accuracy"] >= 0.60,
        "congestion_rmse_at_most_0_20": metrics["congestion"]["rmse"] <= 0.20,
    }
    return {"passed": all(checks.values()), "checks": checks}
