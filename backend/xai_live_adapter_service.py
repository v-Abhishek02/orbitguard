"""Live service adapters for ORBITGUARD Phase 9A Checkpoint 2.

This module connects the framework-independent XAI core to the existing
conjunction, CNN, PINN, PPO, GNN-discovery, mission-confidence, and experiment
registry services.  Every adapter is fail-closed: unavailable or failed model
outputs are reported as diagnostics and are never fabricated.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from backend.ai_service import ai_service
from backend.conjunction_service import conjunction_service
from backend.experiment_registry import experiment_registry
from backend.gnn_service import gnn_service
from backend.mission_confidence_service import mission_confidence_service
from backend.pinn_service import pinn_service
from backend.ppo_scenario_service import ppo_scenario_service
from backend.ppo_service import ppo_service
from backend.xai_service import xai_service


@dataclass(frozen=True)
class AdapterResult:
    payload: dict[str, Any] | None
    diagnostic: dict[str, Any]


class XAILiveAdapterService:
    """Build governed XAI packages from real ORBITGUARD event identifiers."""

    def __init__(
        self,
        *,
        conjunctions: Any = conjunction_service,
        cnn: Any = ai_service,
        pinn: Any = pinn_service,
        ppo: Any = ppo_service,
        ppo_scenarios: Any = ppo_scenario_service,
        gnn: Any = gnn_service,
        confidence: Any = mission_confidence_service,
        registry: Any = experiment_registry,
        xai: Any = xai_service,
    ) -> None:
        self.conjunctions = conjunctions
        self.cnn = cnn
        self.pinn = pinn
        self.ppo = ppo
        self.ppo_scenarios = ppo_scenarios
        self.gnn = gnn
        self.confidence = confidence
        self.registry = registry
        self.xai = xai

    def status(self) -> dict[str, Any]:
        active = self._active_experiments()
        return {
            "phase": "9A",
            "checkpoint": 2,
            "label": "XAI_LIVE_ADAPTERS_READY",
            "schema_version": "orbitguard-xai-live-adapters-v1",
            "connected_services": [
                "CONJUNCTION",
                "CNN",
                "GNN_DISCOVERY",
                "PINN",
                "PPO",
                "MISSION_CONFIDENCE",
                "EXPERIMENT_REGISTRY",
            ],
            "active_model_families": sorted(active),
            "operator_approval_required": True,
            "autonomous_maneuver_execution": False,
        }

    def explain_event(
        self,
        event_id: str,
        *,
        include_pinn: bool = True,
        include_ppo: bool = True,
    ) -> dict[str, Any]:
        normalized = str(event_id or "").strip()
        if not normalized:
            raise ValueError("A non-empty event_id is required.")

        event = self.conjunctions.get_event(normalized)
        if event is None:
            raise KeyError(f"Conjunction event not found: {normalized}")

        active = self._active_experiments()
        approvals = {
            "cnn": self._approved(active.get("CNN_COLLISION_RISK")),
            "gnn": self._approved(active.get("GNN_NEIGHBOURHOOD_RISK")),
            "pinn": self._approved(active.get("PINN_PHYSICS_CONSISTENCY")),
            "ppo": self._approved(active.get("PPO_MANEUVER_POLICY")),
        }

        cnn_result = self._collect_cnn(normalized)
        gnn_result = self._collect_gnn(event)
        pinn_result = self._collect_pinn(normalized) if include_pinn else self._skipped("PINN")
        ppo_result = self._collect_ppo(normalized) if include_ppo else self._skipped("PPO")

        mission_confidence = self._mission_confidence(
            cnn_result.payload,
            pinn_result.payload,
            ppo_result.payload,
        )

        explanation = self.xai.build_mission_explanation(
            event_id=normalized,
            cnn=cnn_result.payload,
            gnn=gnn_result.payload,
            pinn=pinn_result.payload,
            ppo=ppo_result.payload,
            mission_confidence=mission_confidence,
            approvals=approvals,
        )
        explanation["source_event"] = self._event_summary(event)
        explanation["governance"] = {
            "approvals": approvals,
            "active_experiments": {
                family: self._experiment_summary(item)
                for family, item in active.items()
            },
            "operator_approval_required": True,
            "autonomous_maneuver_execution": False,
        }
        explanation["adapter_diagnostics"] = {
            "cnn": cnn_result.diagnostic,
            "gnn": gnn_result.diagnostic,
            "pinn": pinn_result.diagnostic,
            "ppo": ppo_result.diagnostic,
            "mission_confidence_available": mission_confidence is not None,
        }
        return explanation

    def _collect_cnn(self, event_id: str) -> AdapterResult:
        try:
            payload = self.cnn.predict_event(event_id)
            return AdapterResult(
                payload=dict(payload),
                diagnostic={"status": str(payload.get("status", "UNKNOWN")), "error": None},
            )
        except Exception as exc:  # fail closed at service integration boundary
            return self._failed("CNN", exc)

    def _collect_pinn(self, event_id: str) -> AdapterResult:
        try:
            raw = self.pinn.assess_event(event_id)
            assessment = raw.get("assessment") if isinstance(raw, Mapping) else None
            if not assessment:
                return AdapterResult(
                    payload={"status": str(raw.get("status", "NOT_AVAILABLE"))},
                    diagnostic={"status": str(raw.get("status", "NOT_AVAILABLE")), "error": None},
                )
            assessment = dict(assessment)
            payload = {
                "status": "RESEARCH_BASELINE",
                "model_id": raw.get("model_id"),
                "model_version": raw.get("model_version"),
                "physics_consistency": assessment.get("trust_score"),
                "physics_label": assessment.get("label"),
                "position_residual_km": assessment.get("relative_position_error_km")
                or assessment.get("observed_position_rmse_km"),
                "velocity_residual_km_s": assessment.get("relative_velocity_error_km_s")
                or assessment.get("observed_velocity_rmse_km_s"),
                "assessment": assessment,
                "input_quality": raw.get("input_quality"),
            }
            return AdapterResult(payload=payload, diagnostic={"status": "ASSESSED", "error": None})
        except Exception as exc:
            return self._failed("PINN", exc)

    def _collect_ppo(self, event_id: str) -> AdapterResult:
        try:
            scenario = self.ppo_scenarios.from_live_event(event_id)
            raw = self.ppo.recommend(scenario)
            payload = dict(raw)
            payload["status"] = "RESEARCH_BASELINE"
            return AdapterResult(payload=payload, diagnostic={"status": "RECOMMENDED", "error": None})
        except Exception as exc:
            return self._failed("PPO", exc)

    def _collect_gnn(self, event: Mapping[str, Any]) -> AdapterResult:
        # Checkpoint 2 deliberately does not fabricate a graph inference.  It
        # consumes an event-attached result when one exists; otherwise it reports
        # that only model discovery is available in the current GNN service.
        candidates = [
            event.get("gnn_assessment"),
            (event.get("ai") or {}).get("gnn") if isinstance(event.get("ai"), Mapping) else None,
            (event.get("ai") or {}).get("neighbourhood") if isinstance(event.get("ai"), Mapping) else None,
        ]
        for candidate in candidates:
            if isinstance(candidate, Mapping) and candidate:
                payload = dict(candidate)
                payload.setdefault("status", "RESEARCH_BASELINE")
                return AdapterResult(payload=payload, diagnostic={"status": "EVENT_ATTACHED", "error": None})

        latest = self.gnn.latest()
        diagnostic: dict[str, Any] = {
            "status": "MODEL_DISCOVERED_EVENT_INFERENCE_UNAVAILABLE" if latest else "MODEL_NOT_AVAILABLE",
            "error": None,
        }
        if latest:
            diagnostic["experiment_id"] = latest.get("experiment_id")
            diagnostic["model_type"] = latest.get("model_type")
        return AdapterResult(payload=None, diagnostic=diagnostic)

    def _mission_confidence(
        self,
        cnn: Mapping[str, Any] | None,
        pinn: Mapping[str, Any] | None,
        ppo: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        # A mission-confidence score is withheld until the minimum governed
        # evidence contract is satisfied.  This avoids manufacturing a score
        # from arbitrary defaults when a service is unavailable.
        if not cnn or not ppo:
            return None
        if cnn.get("confidence") is None or cnn.get("uncertainty") is None:
            return None
        safety = ppo.get("safety")
        if not isinstance(safety, Mapping) or safety.get("accepted") is None:
            return None
        if ppo.get("reward") is None:
            return None

        pinn_trust = 0.0
        if pinn and pinn.get("physics_consistency") is not None:
            pinn_trust = float(pinn["physics_consistency"])
        try:
            return self.confidence.calculate(
                cnn_confidence=float(cnn["confidence"]),
                pinn_trust=pinn_trust,
                ppo_reward=float(ppo["reward"]),
                safety_accepted=bool(safety["accepted"]),
                uncertainty=float(cnn["uncertainty"]),
            )
        except Exception:
            return None

    def _active_experiments(self) -> dict[str, dict[str, Any]]:
        try:
            active = self.registry.active().get("active_by_family", {})
            return {
                str(family): dict(item)
                for family, item in active.items()
                if isinstance(item, Mapping)
            }
        except Exception:
            return {}

    @staticmethod
    def _approved(experiment: Mapping[str, Any] | None) -> bool:
        if not experiment:
            return False
        family = str(experiment.get("model_family") or "")
        if family == "CNN_COLLISION_RISK":
            return bool(experiment.get("governance_passed")) and str(experiment.get("status")) == "ACTIVE"
        return (
            bool(experiment.get("governance_passed"))
            and bool(experiment.get("operational_approval"))
            and str(experiment.get("status")) == "ACTIVE"
        )

    @staticmethod
    def _event_summary(event: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "event_id": event.get("event_id"),
            "assessment_epoch_utc": event.get("assessment_epoch_utc"),
            "screening_risk": event.get("risk"),
            "miss_distance_km": event.get("miss_distance_km"),
            "relative_velocity_km_s": event.get("relative_velocity_km_s"),
            "object1": dict(event.get("object1") or {}),
            "object2": dict(event.get("object2") or {}),
        }

    @staticmethod
    def _experiment_summary(item: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "experiment_id": item.get("experiment_id"),
            "model_type": item.get("model_type"),
            "status": item.get("status"),
            "governance_passed": bool(item.get("governance_passed")),
            "operational_approval": bool(item.get("operational_approval", False)),
        }

    @staticmethod
    def _failed(component: str, exc: Exception) -> AdapterResult:
        return AdapterResult(
            payload={"status": "INFERENCE_ERROR", "message": str(exc)},
            diagnostic={"status": "INFERENCE_ERROR", "error": str(exc), "component": component},
        )

    @staticmethod
    def _skipped(component: str) -> AdapterResult:
        return AdapterResult(
            payload=None,
            diagnostic={"status": "SKIPPED_BY_REQUEST", "error": None, "component": component},
        )


xai_live_adapter_service = XAILiveAdapterService()
