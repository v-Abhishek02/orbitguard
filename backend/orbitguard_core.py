"""Central orchestration snapshot for ORBITGUARD subsystems.

The Core is intentionally read-mostly. It consolidates mission, dataset and AI
readiness without tightly coupling the individual engines.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.dataset_quality_service import DatasetQualityService, QualityThresholds
from backend.dataset_registry import DatasetRegistry
from backend.ai_registry_service import ai_registry_service


class OrbitGuardCore:
    def __init__(
        self,
        dataset_root: Path,
        *,
        min_samples_per_class: int = 200,
        min_groups_per_class: int = 20,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.registry = DatasetRegistry(self.dataset_root)
        self.quality = DatasetQualityService(
            QualityThresholds(
                min_samples_per_class=min_samples_per_class,
                min_groups_per_class=min_groups_per_class,
            )
        )

    def _load_manifest(self, entry: dict[str, Any] | None) -> dict[str, Any] | None:
        if not entry:
            return None
        path = Path(entry.get("manifest_path", ""))
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def snapshot(self) -> dict[str, Any]:
        latest_entry = self.registry.latest()
        best_entry = self.registry.best()
        latest_manifest = self._load_manifest(latest_entry)
        best_manifest = self._load_manifest(best_entry)

        latest_quality = self.quality.evaluate(latest_manifest) if latest_manifest else None
        best_quality = self.quality.evaluate(best_manifest) if best_manifest else None
        dataset_ready = bool(best_quality and best_quality["training_ready"])
        try:
            cnn_active = ai_registry_service.active_model()
            pinn_active = ai_registry_service.active_model(model_types=("PINN_ORBITAL_CONSISTENCY",))
        except Exception:
            cnn_active = None
            pinn_active = None

        return {
            "schema_version": "orbitguard-core-v1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "mission_mode": "DEVELOPMENT",
            "dataset": {
                "latest": latest_quality,
                "best": best_quality,
                "ready": dataset_ready,
            },
            "ai": {
                "cnn_bilstm": "ACTIVE" if cnn_active else ("READY_FOR_OPTIMIZATION_OR_TRAINING" if dataset_ready else "WAITING_FOR_DATASET"),
                "pinn": "ACTIVE" if pinn_active else ("READY_TO_TRAIN" if dataset_ready else "WAITING_FOR_DATASET"),
                "hybrid_decision": "OPERATOR_ASSISTED" if cnn_active and pinn_active else "DISABLED",
                "ppo_drl": "PLANNED",
                "xai": "PLANNED",
                "autonomous_maneuver_execution": False,
                "operator_approval_required": True,
            },
            "decisions": {
                "train_cnn_bilstm": dataset_ready,
                "activate_model": False,
                "reason": (
                    "Dataset governance requirements passed."
                    if dataset_ready
                    else "Dataset governance requirements have not passed."
                ),
            },
        }
