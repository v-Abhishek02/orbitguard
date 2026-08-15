"""Read-oriented facade for experiment history and model lifecycle."""
from __future__ import annotations

from typing import Any

from backend.experiment_import_service import experiment_import_service
from backend.experiment_registry import experiment_registry


class ExperimentService:
    def status(self) -> dict[str, Any]:
        experiments = experiment_registry.list()
        by_status: dict[str, int] = {}
        by_family: dict[str, int] = {}
        for item in experiments:
            status = str(item.get("status", "UNKNOWN"))
            family = str(item.get("model_family", "UNKNOWN"))
            by_status[status] = by_status.get(status, 0) + 1
            by_family[family] = by_family.get(family, 0) + 1
        return {
            "phase": "8D",
            "label": "EXPERIMENT_REGISTRY_READY",
            "experiments": len(experiments),
            "by_status": by_status,
            "by_family": by_family,
            "active": experiment_registry.active().get("active_by_family", {}),
            "operator_approval_required": True,
            "autonomous_maneuver_execution": False,
        }

    def bootstrap(self) -> dict[str, Any]:
        return experiment_import_service.import_all()


experiment_service = ExperimentService()
