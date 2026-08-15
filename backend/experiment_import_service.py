"""Import completed ORBITGUARD training summaries into the Phase 8D registry."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.config import settings
from backend.experiment_registry import experiment_registry


class ExperimentImportService:
    def discover(self) -> list[Path]:
        model_root = Path(settings.ai_model_dir)
        if not model_root.exists():
            return []
        return sorted(
            model_root.glob("*/experiment_summary.json"),
            key=lambda path: path.stat().st_mtime,
        )

    @staticmethod
    def _infer_model_type(summary: dict[str, Any], path: Path) -> str:
        explicit = str(summary.get("model_type") or "").strip().upper()
        if explicit:
            return explicit
        name = path.parent.name.lower()
        if name.startswith("cnn-"):
            return "CNN_BILSTM_OPTIMIZED" if "optimized" in name else "CNN_BILSTM"
        if name.startswith("pinn-"):
            return "PINN_ORBITAL_CONSISTENCY"
        if name.startswith("ppo-"):
            return "PPO_MISSION_INTENT_GOVERNED_V2"
        if name.startswith("gnn-"):
            return "TEMPORAL_EDGE_AWARE_GAT_MULTITASK"
        return "UNKNOWN"

    def import_summary(self, path: Path, *, replace: bool = False) -> dict[str, Any]:
        path = Path(path)
        summary = json.loads(path.read_text(encoding="utf-8"))
        experiment_id = str(summary.get("experiment_id") or path.parent.name)
        model_type = self._infer_model_type(summary, path)
        gates = summary.get("activation_gates") or {}

        status = "GOVERNANCE_PASSED" if gates.get("passed", False) else "RESEARCH_BASELINE"
        operational_approval = bool(
            model_type in {"CNN_LSTM", "CNN_BILSTM", "CNN_BILSTM_OPTIMIZED"}
            and gates.get("passed", False)
        )
        if model_type.startswith("PPO") or model_type.startswith("PINN") or "GAT" in model_type:
            operational_approval = False

        payload = {
            "experiment_id": experiment_id,
            "model_type": model_type,
            "dataset_id": summary.get("dataset_id"),
            "graph_dataset_id": summary.get("graph_dataset_id"),
            "candidate_seeds": summary.get("candidate_seeds"),
            "selected_seed": summary.get("selected_seed"),
            "hyperparameters": summary.get("hyperparameters") or {},
            "validation_metrics": summary.get("validation_metrics") or {},
            "untouched_test_metrics": summary.get("untouched_test_metrics") or {},
            "evaluation": summary.get("evaluation") or {},
            "activation_gates": gates,
            "artifact_dir": summary.get("artifact_dir") or str(path.parent / "selected_model"),
            "summary_path": str(path),
            "training_duration_seconds": summary.get("training_duration_seconds"),
            "selection_score": summary.get("selection_score"),
            "status": status,
            "operational_approval": operational_approval,
            "source_summary": summary,
        }
        return experiment_registry.register(payload, replace=replace)

    def import_all(self, *, replace: bool = False) -> dict[str, Any]:
        imported: list[str] = []
        failed: list[dict[str, str]] = []
        for path in self.discover():
            try:
                entry = self.import_summary(path, replace=replace)
                imported.append(str(entry["experiment_id"]))
            except Exception as exc:
                failed.append({"path": str(path), "error": str(exc)})
        return {
            "discovered": len(imported) + len(failed),
            "imported": imported,
            "failed": failed,
        }


experiment_import_service = ExperimentImportService()
