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
from backend.gnn_graph_dataset import graph_dataset_registry
from backend.gnn_service import gnn_service
from backend.experiment_service import experiment_service
from backend.mission_replay_service import mission_replay_service
from backend.mission_control_aggregator import mission_control_aggregator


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

        latest_graph_dataset = graph_dataset_registry.latest()
        graph_ready = bool(latest_graph_dataset and latest_graph_dataset.get("training_eligible"))
        latest_gnn_model = gnn_service.latest()
        gnn_model_ready = bool(latest_gnn_model and latest_gnn_model.get("activation_gates", {}).get("passed"))
        experiment_status = experiment_service.status()
        mission_replay_status = mission_replay_service.status()
        mission_control_status = mission_control_aggregator.status()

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
                "ppo_drl": "TRAINING_READY",
                "mission_confidence": "SCENARIO_REGISTRY_READY",
                "gnn": "MODEL_READY" if gnn_model_ready else ("READY_TO_TRAIN" if graph_ready else "WAITING_FOR_GRAPH_DATASET"),
                "xai": "MISSION_INTELLIGENCE_TIMELINE_READY",
                "mission_replay": "REST_API_READY",
                "mission_control": "REST_API_READY",
                "autonomous_maneuver_execution": False,
                "operator_approval_required": True,
            },
            "graph_dataset": {
                "latest": latest_graph_dataset,
                "ready": graph_ready,
            },
            "experiment_registry": experiment_status,
            "mission_replay": mission_replay_status,
            "mission_control": mission_control_status,
            "gnn_model": {
                "latest": latest_gnn_model,
                "ready": gnn_model_ready,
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
