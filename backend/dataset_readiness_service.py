"""Load versioned datasets and produce actionable AI-readiness reports."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.dataset_quality_service import DatasetQualityService, QualityThresholds


class DatasetReadinessService:
    def __init__(
        self,
        dataset_root: Path,
        *,
        min_samples_per_class: int = 200,
        min_groups_per_class: int = 20,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.quality = DatasetQualityService(
            QualityThresholds(
                min_samples_per_class=min_samples_per_class,
                min_groups_per_class=min_groups_per_class,
            )
        )

    def manifest_path(self, dataset_id: str) -> Path:
        return self.dataset_root / dataset_id / "dataset_manifest.json"

    def load_manifest(self, dataset_id: str) -> dict[str, Any]:
        path = self.manifest_path(dataset_id)
        if not path.exists():
            raise FileNotFoundError(f"Dataset manifest not found: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def report(self, dataset_id: str) -> dict[str, Any]:
        manifest = self.load_manifest(dataset_id)
        result = self.quality.evaluate(manifest)
        result["manifest_path"] = str(self.manifest_path(dataset_id))
        result["recommended_next_action"] = self._next_action(result)
        return result

    @staticmethod
    def _next_action(report: dict[str, Any]) -> str:
        if report["training_ready"]:
            return "Proceed to governed grouped CNN-BiLSTM training."
        gaps = report["readiness"]["class_gaps"]
        high_gap = gaps["HIGH"]["additional_groups_required"]
        if high_gap:
            return f"Run risk-aware historical expansion targeting at least {high_gap} additional HIGH groups."
        return "Expand the underrepresented classes shown in class_gaps before training."
