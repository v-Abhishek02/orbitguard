"""Safe Phase 7A AI inference foundation.

This phase exposes readiness and registry state. It deliberately refuses to
produce probabilities until a compatible trained artifact is activated.

The service can also be used from a standalone Python command. In that case
FastAPI's lifespan has not run yet, so the database schema is initialized
lazily before the model registry is queried.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from backend.ai_dataset_service import ai_dataset_service
from backend.ai_registry_service import ai_registry_service
from backend.database import database_manager

LOGGER = logging.getLogger(__name__)


class AIService:
    """Expose governed AI readiness without fabricating predictions."""

    @staticmethod
    def _active_model_safely() -> tuple[dict[str, Any] | None, str | None]:
        """Return the active model after ensuring Phase 7A tables exist.

        ``python -c ... ai_service.status()`` does not execute the FastAPI
        lifespan, so ``database_manager.initialize()`` must be called here as
        well. ``create_all`` is idempotent and only creates missing tables.
        """
        if not database_manager.enabled:
            return None, None

        try:
            database_manager.initialize()
            return ai_registry_service.active_model(), None
        except (SQLAlchemyError, RuntimeError) as exc:
            LOGGER.warning("AI model registry is not ready: %s", exc)
            return None, str(exc)

    def status(self) -> dict[str, Any]:
        active, registry_error = self._active_model_safely()
        response: dict[str, Any] = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "phase": "7A",
            "foundation_ready": True,
            "inference_ready": active is not None,
            "label": "READY" if active else "STANDBY",
            "active_model": active,
            "feature_schema": ai_dataset_service.schema(),
            "safety": {
                "fake_predictions_allowed": False,
                "autonomous_maneuver_execution": False,
                "operator_approval_required": True,
            },
        }
        if registry_error:
            response["registry_ready"] = False
            response["registry_error"] = registry_error
        else:
            response["registry_ready"] = True
        return response

    def predict_event(self, event_id: str) -> dict[str, Any]:
        active, registry_error = self._active_model_safely()
        if not active:
            result: dict[str, Any] = {
                "event_id": event_id,
                "prediction": None,
                "model_version": None,
                "status": "MODEL_NOT_AVAILABLE",
                "message": "No trained and activated model exists. Phase 7A will not fabricate a probability.",
            }
            if registry_error:
                result["registry_error"] = registry_error
            return result

        return {
            "event_id": event_id,
            "prediction": None,
            "model_version": active["model_version"],
            "status": "RUNTIME_NOT_INSTALLED",
            "message": "The model is registered, but inference runtime is introduced in Phase 7B.",
        }


ai_service = AIService()
