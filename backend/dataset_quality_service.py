"""Dataset quality grading and readiness diagnostics for ORBITGUARD."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

REQUIRED_CLASSES = ("LOW", "MED", "HIGH")


@dataclass(frozen=True)
class QualityThresholds:
    min_samples_per_class: int = 200
    min_groups_per_class: int = 20
    target_samples_per_class: int = 2000
    target_groups_per_class: int = 50
    max_stale_fraction: float = 0.25


class DatasetQualityService:
    def __init__(self, thresholds: QualityThresholds | None = None) -> None:
        self.thresholds = thresholds or QualityThresholds()

    def readiness(self, manifest: dict[str, Any]) -> dict[str, Any]:
        classes = manifest.get("class_distribution", {}) or {}
        groups = manifest.get("unique_groups_by_class", {}) or {}
        blockers: list[str] = []
        gaps: dict[str, Any] = {}
        for label in REQUIRED_CLASSES:
            samples = int(classes.get(label, 0) or 0)
            unique_groups = int(groups.get(label, 0) or 0)
            sample_gap = max(0, self.thresholds.min_samples_per_class - samples)
            group_gap = max(0, self.thresholds.min_groups_per_class - unique_groups)
            gaps[label] = {
                "samples": samples,
                "unique_groups": unique_groups,
                "additional_samples_required": sample_gap,
                "additional_groups_required": group_gap,
            }
            if sample_gap:
                blockers.append(f"{label} needs {sample_gap} additional samples.")
            if group_gap:
                blockers.append(f"{label} needs {group_gap} additional unique pair groups.")

        propagation = manifest.get("propagation_rejections", {}) or {}
        propagated = int(manifest.get("propagated_state_rows", 0) or 0)
        stale = int(propagation.get("stale_or_missing", 0) or 0)
        denominator = propagated + stale
        stale_fraction = stale / denominator if denominator else 0.0

        return {
            "eligible": not blockers,
            "blockers": blockers,
            "class_gaps": gaps,
            "stale_or_missing_fraction": round(stale_fraction, 6),
            "minimum_samples_per_class": self.thresholds.min_samples_per_class,
            "minimum_groups_per_class": self.thresholds.min_groups_per_class,
        }

    def score(self, manifest: dict[str, Any]) -> float:
        classes = manifest.get("class_distribution", {}) or {}
        groups = manifest.get("unique_groups_by_class", {}) or {}
        accepted = int(manifest.get("accepted_sequences", 0) or 0)
        rejected = int(manifest.get("rejected_sequences", 0) or 0)

        sample_scores = [
            min(1.0, int(classes.get(label, 0) or 0) / self.thresholds.target_samples_per_class)
            for label in REQUIRED_CLASSES
        ]
        group_scores = [
            min(1.0, int(groups.get(label, 0) or 0) / self.thresholds.target_groups_per_class)
            for label in REQUIRED_CLASSES
        ]
        integrity_score = accepted / (accepted + rejected) if accepted + rejected else 0.0

        propagation = manifest.get("propagation_rejections", {}) or {}
        stale = int(propagation.get("stale_or_missing", 0) or 0)
        propagated = int(manifest.get("propagated_state_rows", 0) or 0)
        coverage = propagated / (propagated + stale) if propagated + stale else 0.0

        score = (
            0.35 * sum(sample_scores) / len(sample_scores)
            + 0.35 * sum(group_scores) / len(group_scores)
            + 0.15 * integrity_score
            + 0.15 * coverage
        )
        return round(max(0.0, min(1.0, score)), 6)

    @staticmethod
    def grade(score: float, eligible: bool) -> str:
        if eligible and score >= 0.85:
            return "A+"
        if eligible and score >= 0.75:
            return "A"
        if score >= 0.65:
            return "B"
        if score >= 0.50:
            return "C"
        if score >= 0.35:
            return "D"
        return "F"

    def evaluate(self, manifest: dict[str, Any]) -> dict[str, Any]:
        readiness = self.readiness(manifest)
        score = self.score(manifest)
        return {
            "dataset_id": manifest.get("dataset_id"),
            "score": score,
            "grade": self.grade(score, readiness["eligible"]),
            "training_ready": readiness["eligible"],
            "readiness": readiness,
            "accepted_sequences": int(manifest.get("accepted_sequences", 0) or 0),
            "class_distribution": manifest.get("class_distribution", {}),
            "unique_groups_by_class": manifest.get("unique_groups_by_class", {}),
        }

    def compare(self, candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
        candidate_eval = self.evaluate(candidate)
        baseline_eval = self.evaluate(baseline)
        return {
            "candidate_dataset_id": candidate_eval["dataset_id"],
            "baseline_dataset_id": baseline_eval["dataset_id"],
            "candidate_score": candidate_eval["score"],
            "baseline_score": baseline_eval["score"],
            "score_delta": round(candidate_eval["score"] - baseline_eval["score"], 6),
            "candidate_grade": candidate_eval["grade"],
            "baseline_grade": baseline_eval["grade"],
            "candidate_training_ready": candidate_eval["training_ready"],
            "baseline_training_ready": baseline_eval["training_ready"],
            "recommended": (
                candidate_eval["training_ready"] and not baseline_eval["training_ready"]
            ) or (
                candidate_eval["training_ready"] == baseline_eval["training_ready"]
                and candidate_eval["score"] >= baseline_eval["score"]
            ),
        }
