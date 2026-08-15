"""Scenario construction and stable-registry integration."""
from __future__ import annotations
from typing import Any
import numpy as np
from backend.conjunction_service import conjunction_service
from backend.mission_scenario_registry import mission_scenario_registry
from backend.ppo_environment import ManeuverScenario

def _state(obj):
    values=[obj.get("x_km"),obj.get("y_km"),obj.get("z_km"),obj.get("vx_km_s"),obj.get("vy_km_s"),obj.get("vz_km_s")]; state=np.asarray(values,dtype=np.float64)
    if state.shape!=(6,) or not np.isfinite(state).all(): raise ValueError("Scenario object does not contain a finite 6D state.")
    return state

def _scenario(record):
    return ManeuverScenario(record["scenario_id"],_state(record["object1"]),_state(record["object2"]),str(record.get("risk") or "UNKNOWN"),float((record.get("cnn_assessment") or {}).get("confidence") or 0.0),float((record.get("pinn_assessment") or {}).get("trust_score") or 0.0))

class PPOScenarioService:
    def capture_live_event(self,event_id:str):
        normalized_event_id = str(event_id or "").strip()
        if not normalized_event_id:
            raise KeyError("A non-empty conjunction event_id is required.")

        # ConjunctionService resolves both the current snapshot and its bounded
        # recent-event cache, making capture robust to scan refreshes.
        event = conjunction_service.get_event(normalized_event_id)
        if event is None:
            raise KeyError(f"Conjunction event not found: {normalized_event_id}")

        return mission_scenario_registry.capture(
            event,
            source_type="LIVE",
            source_event_id=normalized_event_id,
        )
    def capture_payload(self,payload): return mission_scenario_registry.capture(payload,source_type=str(payload.get("source_type") or "MANUAL"),source_event_id=payload.get("source_event_id"))
    def from_registry(self,scenario_id): return _scenario(mission_scenario_registry.replay(scenario_id))
    def from_live_event(self,event_id): return _scenario(self.capture_live_event(event_id))
    @staticmethod
    def from_payload(payload): return ManeuverScenario(str(payload.get("scenario_id") or "manual-scenario"),np.asarray(payload["object1_state"],dtype=np.float64),np.asarray(payload["object2_state"],dtype=np.float64),str(payload.get("risk") or "UNKNOWN"),float(payload.get("cnn_confidence") or 0.0),float(payload.get("pinn_trust_score") or 0.0))
ppo_scenario_service=PPOScenarioService()
