"""Database-backed model registry for Phase 7A.

Only metadata is registered here. Binary model artifacts remain in the local
model directory or a future object store and are activated explicitly.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy import desc, insert, select, update

from backend.config import settings
from backend.database import database_manager
from backend.database_models import ai_model_registry


class AIRegistryService:
    def __init__(self) -> None:
        self.model_dir = settings.ai_model_dir
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def list_models(self, model_types: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
        if not database_manager.enabled:
            return []
        query = select(ai_model_registry)
        if model_types:
            query = query.where(ai_model_registry.c.model_type.in_(model_types))
        query = query.order_by(desc(ai_model_registry.c.created_at))
        with database_manager.engine().connect() as connection:
            return [self._serialize(dict(row)) for row in connection.execute(query).mappings().all()]

    def active_model(self, model_types: tuple[str, ...] | None = None) -> dict[str, Any] | None:
        if not database_manager.enabled:
            return None
        query = select(ai_model_registry).where(ai_model_registry.c.is_active.is_(True))
        if model_types:
            query = query.where(ai_model_registry.c.model_type.in_(model_types))
        else:
            query = query.where(ai_model_registry.c.model_type.in_(("CNN_LSTM", "CNN_BILSTM", "CNN_BILSTM_OPTIMIZED")))
        query = query.order_by(desc(ai_model_registry.c.activated_at)).limit(1)
        with database_manager.engine().connect() as connection:
            row = connection.execute(query).mappings().first()
        return self._serialize(dict(row)) if row else None

    def register(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not database_manager.enabled:
            raise RuntimeError("Database persistence is required for the model registry.")
        model_name = str(payload.get("model_name") or "").strip()
        model_version = str(payload.get("model_version") or "").strip()
        artifact_path = str(payload.get("artifact_path") or "").strip()
        if not model_name or not model_version or not artifact_path:
            raise ValueError("model_name, model_version and artifact_path are required.")
        path = Path(artifact_path).expanduser()
        if not path.is_absolute():
            path = (settings.project_root / path).resolve()
        row = {
            "model_id": str(uuid4()), "model_name": model_name, "model_version": model_version,
            "model_type": str(payload.get("model_type") or "CNN_LSTM").upper(),
            "artifact_path": str(path), "feature_schema_version": str(payload.get("feature_schema_version") or "phase7a-20x18-v1"),
            "input_shape": payload.get("input_shape") or [20, 18], "metrics": payload.get("metrics") or {},
            "training_metadata": payload.get("training_metadata") or {}, "status": "REGISTERED", "is_active": False,
        }
        with database_manager.engine().begin() as connection:
            connection.execute(insert(ai_model_registry).values(row))
        return self.get(row["model_id"])


    @staticmethod
    def _activation_family(model_type: str) -> tuple[str, ...]:
        normalized = str(model_type).upper()
        if normalized in {"CNN_LSTM", "CNN_BILSTM", "CNN_BILSTM_OPTIMIZED"}:
            return ("CNN_LSTM", "CNN_BILSTM", "CNN_BILSTM_OPTIMIZED")
        if normalized == "PINN_ORBITAL_CONSISTENCY":
            return ("PINN_ORBITAL_CONSISTENCY",)
        return (normalized,)

    def activate(self, model_id: str) -> dict[str, Any]:
        model = self.get(model_id)
        gates = ((model.get("training_metadata") or {}).get("activation_gates") or {})
        if not gates.get("passed", False):
            raise RuntimeError("Model activation blocked because untouched-test gates have not passed.")
        artifact = Path(model["artifact_path"])
        if not artifact.exists():
            raise FileNotFoundError(f"Model artifact does not exist: {artifact}")
        with database_manager.engine().begin() as connection:
            connection.execute(
                update(ai_model_registry)
                .values(is_active=False, status="REGISTERED", activated_at=None)
                .where(ai_model_registry.c.is_active.is_(True))
                .where(ai_model_registry.c.model_type.in_(self._activation_family(model["model_type"])))
            )
            connection.execute(update(ai_model_registry).where(ai_model_registry.c.model_id == model_id).values(is_active=True, status="ACTIVE", activated_at=datetime.now(timezone.utc)))
        return self.get(model_id)


    def decision_policy(self, model_id: str) -> dict[str, Any]:
        """Return the frozen decision policy stored with a model artifact."""
        model = self.get(model_id)
        artifact = Path(model["artifact_path"])
        policy_path = artifact / "decision_policy.json" if artifact.is_dir() else artifact.parent / "decision_policy.json"
        if not policy_path.exists():
            return {
                "schema_version": "orbitguard-decision-policy-v1",
                "selection_source": "DEFAULT_ARGMAX",
                "weights": {"LOW": 1.0, "MED": 1.0, "HIGH": 1.0},
            }
        import json
        return json.loads(policy_path.read_text(encoding="utf-8"))

    def get_model(self, model_id: str) -> dict[str, Any]:
        """Compatibility alias used by API routes."""
        return self.get(model_id)

    def get(self, model_id: str) -> dict[str, Any]:
        query = select(ai_model_registry).where(ai_model_registry.c.model_id == model_id)
        with database_manager.engine().connect() as connection:
            row = connection.execute(query).mappings().first()
        if not row:
            raise KeyError(f"Unknown model_id {model_id}")
        return self._serialize(dict(row))

    @staticmethod
    def _serialize(row: dict[str, Any]) -> dict[str, Any]:
        for key in ("created_at", "activated_at"):
            if row.get(key) is not None:
                row[key] = row[key].isoformat()
        return row


ai_registry_service = AIRegistryService()
