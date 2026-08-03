"""Production orbital-consistency inference for Phase 8A."""
from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from typing import Any

import joblib
import numpy as np

from backend.ai_dataset_service import ai_dataset_service
from backend.ai_registry_service import ai_registry_service
from backend.pinn_evaluation_service import classify_consistency
from backend.pinn_physics import propagate_pair_numpy, relative_state_from_pair


class PINNService:
    def __init__(self) -> None:
        self._lock = Lock()
        self._loaded_model_id: str | None = None
        self._model = None
        self._input_scaler = None
        self._target_scaler = None
        self._envelope: dict[str, float] | None = None

    def _active(self) -> dict[str, Any] | None:
        return ai_registry_service.active_model(model_types=("PINN_ORBITAL_CONSISTENCY",))

    def _load(self, active: dict[str, Any]) -> None:
        if self._loaded_model_id == active["model_id"] and self._model is not None:
            return
        with self._lock:
            if self._loaded_model_id == active["model_id"] and self._model is not None:
                return
            import tensorflow as tf

            artifact = Path(active["artifact_path"])
            self._model = tf.keras.models.load_model(artifact / "model.keras", compile=False, safe_mode=False)
            self._input_scaler = joblib.load(artifact / "input_scaler.joblib")
            self._target_scaler = joblib.load(artifact / "target_scaler.joblib")
            self._envelope = json.loads((artifact / "trust_envelope.json").read_text(encoding="utf-8"))
            self._loaded_model_id = active["model_id"]

    def status(self) -> dict[str, Any]:
        active = self._active()
        if not active:
            return {"phase": "8A", "label": "STANDBY", "inference_ready": False, "active_model": None}
        try:
            self._load(active)
            return {"phase": "8A", "label": "READY", "inference_ready": True, "active_model": active}
        except Exception as exc:
            return {"phase": "8A", "label": "ERROR", "inference_ready": False, "active_model": active, "error": str(exc)}

    def assess_event(self, event_id: str) -> dict[str, Any]:
        active = self._active()
        if not active:
            return {"event_id": event_id, "status": "PINN_MODEL_NOT_AVAILABLE", "assessment": None}
        sample = ai_dataset_service.event_sample(event_id, include_sequence=True)
        if sample is None:
            return {"event_id": event_id, "status": "EVENT_OR_SEQUENCE_NOT_AVAILABLE", "assessment": None}
        self._load(active)
        sequence = np.asarray(sample["sequence"], dtype=np.float32)
        history = sequence[:19]
        observed = sequence[19, :12]
        scaled = self._input_scaler.transform(history).reshape(1, 19, 18)
        output = self._model.predict(scaled, verbose=0)
        predicted_scaled = np.asarray(output[0] if isinstance(output, list) else output)
        predicted = self._target_scaler.inverse_transform(predicted_scaled)[0]
        metadata = active.get("training_metadata") or {}
        force = metadata.get("force_model") or {}
        dt_seconds = float(force.get("dt_seconds", 300.0))
        use_j2 = bool(force.get("j2", True))
        physics = propagate_pair_numpy(history[-1, :12][None, :], dt_seconds, use_j2=use_j2)[0]
        physics_residual = predicted - physics
        score = float(np.linalg.norm(physics_residual))
        consistency = classify_consistency(score, self._envelope or {})
        observed_error = predicted - observed
        relative_predicted = relative_state_from_pair(predicted)
        relative_observed = relative_state_from_pair(observed)
        return {
            "event_id": event_id,
            "status": "ASSESSED",
            "model_id": active["model_id"],
            "model_version": active["model_version"],
            "assessment": {
                **consistency,
                "observed_position_rmse_km": float(np.sqrt(np.mean(np.square(observed_error[[0,1,2,6,7,8]])))),
                "observed_velocity_rmse_km_s": float(np.sqrt(np.mean(np.square(observed_error[[3,4,5,9,10,11]])))),
                "relative_position_error_km": float(np.linalg.norm(relative_predicted[:3] - relative_observed[:3])),
                "relative_velocity_error_km_s": float(np.linalg.norm(relative_predicted[3:] - relative_observed[3:])),
                "force_model": force,
            },
            "input_quality": sample.get("quality"),
            "safety": {"operator_review_required": consistency["label"] != "CONSISTENT", "autonomous_action": False},
        }


pinn_service = PINNService()
