"""Governed Phase 7B production inference service."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
from sqlalchemy import insert, select
from sqlalchemy.exc import SQLAlchemyError

from backend.ai_dataset_service import ai_dataset_service
from backend.ai_decision_policy import DecisionPolicy
from backend.ai_registry_service import ai_registry_service
from backend.database import database_manager
from backend.database_models import ai_predictions

LOGGER = logging.getLogger(__name__)
LABELS = ["LOW", "MED", "HIGH"]


class AIService:
    def __init__(self) -> None:
        self._lock = Lock()
        self._loaded_model_id: str | None = None
        self._model = None
        self._scaler = None
        self._decision_policy = DecisionPolicy()

    @staticmethod
    def _active_model_safely() -> tuple[dict[str, Any] | None, str | None]:
        if not database_manager.enabled:
            return None, None
        try:
            database_manager.initialize()
            return ai_registry_service.active_model(), None
        except (SQLAlchemyError, RuntimeError) as exc:
            LOGGER.warning("AI model registry is not ready: %s", exc)
            return None, str(exc)

    def _load_active(self, active: dict[str, Any]) -> None:
        if self._loaded_model_id == active["model_id"] and self._model is not None:
            return
        with self._lock:
            if self._loaded_model_id == active["model_id"] and self._model is not None:
                return
            try:
                import tensorflow as tf
            except ImportError as exc:
                raise RuntimeError("TensorFlow inference runtime is not installed.") from exc
            artifact = Path(active["artifact_path"])
            model_path = artifact / "model.keras" if artifact.is_dir() else artifact
            scaler_path = artifact / "scaler.joblib" if artifact.is_dir() else artifact.parent / "scaler.joblib"
            if not model_path.exists() or not scaler_path.exists():
                raise FileNotFoundError(f"Incomplete AI artifact at {artifact}")
            self._model = tf.keras.models.load_model(model_path, compile=False)
            self._scaler = joblib.load(scaler_path)
            self._decision_policy = DecisionPolicy.load(artifact / "decision_policy.json") if artifact.is_dir() else DecisionPolicy()
            self._loaded_model_id = active["model_id"]

    def status(self) -> dict[str, Any]:
        active, registry_error = self._active_model_safely()
        runtime_ready, runtime_error = False, None
        if active:
            try:
                self._load_active(active)
                runtime_ready = True
            except Exception as exc:
                runtime_error = str(exc)
        response = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(), "phase": "7E",
            "foundation_ready": True, "inference_ready": bool(active and runtime_ready),
            "label": "READY" if active and runtime_ready else "STANDBY", "active_model": active,
            "feature_schema": ai_dataset_service.schema(),
            "safety": {"fake_predictions_allowed": False, "autonomous_maneuver_execution": False, "operator_approval_required": True},
            "registry_ready": registry_error is None,
        }
        if registry_error: response["registry_error"] = registry_error
        if runtime_error: response["runtime_error"] = runtime_error
        return response

    def predict_event(self, event_id: str) -> dict[str, Any]:
        active, registry_error = self._active_model_safely()
        if not active:
            result = {"event_id": event_id, "prediction": None, "model_version": None, "status": "MODEL_NOT_AVAILABLE", "message": "No trained and activated model exists."}
            if registry_error: result["registry_error"] = registry_error
            return result
        sample = ai_dataset_service.event_sample(event_id, include_sequence=True)
        if sample is None:
            return {"event_id": event_id, "prediction": None, "model_version": active["model_version"], "status": "EVENT_OR_SEQUENCE_NOT_AVAILABLE"}
        try:
            self._load_active(active)
            sequence = np.asarray(sample["sequence"], dtype=np.float32)
            scaled = self._scaler.transform(sequence.reshape(-1, sequence.shape[-1])).reshape(1, *sequence.shape)
            raw_probabilities = self._model.predict(scaled, verbose=0)
            probabilities = self._decision_policy.apply(raw_probabilities)[0]
        except Exception as exc:
            return {"event_id": event_id, "prediction": None, "model_version": active["model_version"], "status": "INFERENCE_ERROR", "message": str(exc)}
        predicted_index = int(np.argmax(probabilities))
        confidence = float(np.max(probabilities))
        entropy = float(-np.sum(probabilities * np.log(np.clip(probabilities, 1e-8, 1.0))) / np.log(len(probabilities)))
        result = {
            "event_id": event_id, "prediction": LABELS[predicted_index], "predicted_class_index": predicted_index,
            "probabilities": {label: float(probabilities[i]) for i, label in enumerate(LABELS)},
            "confidence": confidence, "uncertainty": entropy, "model_id": active["model_id"],
            "decision_policy": self._decision_policy.to_dict(),
            "model_version": active["model_version"], "status": "PREDICTED", "input_quality": sample["quality"],
        }
        with database_manager.engine().begin() as connection:
            connection.execute(insert(ai_predictions).values(
                prediction_id=str(uuid4()), event_id=event_id, model_id=active["model_id"], predicted_class=LABELS[predicted_index],
                probabilities=result["probabilities"], confidence=confidence, uncertainty=entropy,
                explanation=None, input_quality=sample["quality"],
            ))
        return result

    def prediction_history(self, event_id: str) -> list[dict[str, Any]]:
        database_manager.initialize()
        query = select(ai_predictions).where(ai_predictions.c.event_id == event_id).order_by(ai_predictions.c.created_at.desc())
        with database_manager.engine().connect() as connection:
            rows = connection.execute(query).mappings().all()
        result = []
        for row in rows:
            item = dict(row)
            if item.get("created_at"): item["created_at"] = item["created_at"].isoformat()
            result.append(item)
        return result


ai_service = AIService()
