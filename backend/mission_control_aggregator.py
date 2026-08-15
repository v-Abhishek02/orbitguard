"""Phase 10A.2 Mission Control dashboard aggregation service.

This read-only layer composes existing governed services into stable payloads
for the Mission Control frontend. It never reruns models outside the existing
XAI adapter contract, mutates orbital states, or authorizes maneuvers.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping


MISSION_CONTROL_SCHEMA_VERSION = "orbitguard-mission-control-v1"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _governance() -> dict[str, bool]:
    return {
        "operator_approval_required": True,
        "autonomous_maneuver_execution": False,
        "maneuver_authorized": False,
    }


class MissionControlAggregator:
    """Compose Digital Twin, XAI, intelligence, replay and health contracts."""

    def __init__(
        self,
        *,
        twin_service: Any,
        conjunctions: Any,
        xai_adapter: Any,
        intelligence_service: Any,
        timeline_service: Any,
        replay_service: Any,
        analytics: Any,
    ) -> None:
        self.twin_service = twin_service
        self.conjunctions = conjunctions
        self.xai_adapter = xai_adapter
        self.intelligence_service = intelligence_service
        self.timeline_service = timeline_service
        self.replay_service = replay_service
        self.analytics = analytics

    def status(self) -> dict[str, Any]:
        twin = self._safe_status(self.twin_service)
        conjunction = self._safe_status(self.conjunctions)
        replay = self._safe_status(self.replay_service)
        xai = self._safe_status(self.xai_adapter)
        return {
            "phase": "10A",
            "checkpoint": 2,
            "label": "MISSION_CONTROL_AGGREGATOR_READY",
            "schema_version": MISSION_CONTROL_SCHEMA_VERSION,
            "digital_twin_ready": twin.get("label") == "DIGITAL_TWIN_STATE_SERVICE_READY",
            "conjunction_ready": bool(conjunction.get("ready")),
            "xai_ready": xai.get("label") == "XAI_LIVE_ADAPTERS_READY",
            "replay_ready": str(replay.get("label", "")).startswith("MISSION_REPLAY"),
            "capabilities": [
                "MISSION_CONTROL_OVERVIEW",
                "EVENT_DASHBOARD_PAYLOAD",
                "REPLAY_DASHBOARD_PAYLOAD",
                "SYSTEM_HEALTH_SUMMARY",
                "GOVERNED_OPERATOR_ACTION",
            ],
            **_governance(),
        }

    def overview(self, *, event_limit: int = 10, replay_limit: int = 10) -> dict[str, Any]:
        if event_limit <= 0 or event_limit > 100:
            raise ValueError("event_limit must be between 1 and 100")
        if replay_limit <= 0 or replay_limit > 100:
            raise ValueError("replay_limit must be between 1 and 100")

        events = self.conjunctions.get_events(limit=event_limit)
        replays = self.replay_service.list_records()[:replay_limit]
        conjunction_status = self._safe_status(self.conjunctions)
        twin_status = self._safe_status(self.twin_service)
        replay_status = self._safe_status(self.replay_service)
        system_health = self._safe_system_health()

        risk_counts = {"HIGH": 0, "MED": 0, "LOW": 0}
        for event in events:
            risk = str(event.get("risk") or "").upper()
            if risk == "MEDIUM":
                risk = "MED"
            if risk in risk_counts:
                risk_counts[risk] += 1

        return {
            "schema_version": MISSION_CONTROL_SCHEMA_VERSION,
            "payload_type": "MISSION_CONTROL_OVERVIEW",
            "generated_at_utc": _now(),
            "system_health": system_health,
            "digital_twin": twin_status,
            "conjunctions": {
                "status": conjunction_status,
                "risk_counts_in_payload": risk_counts,
                "events": [self._event_summary(item) for item in events],
            },
            "mission_replay": {
                "status": replay_status,
                "records": replays,
            },
            **_governance(),
        }

    def event_dashboard(
        self,
        event_id: str,
        *,
        include_pinn: bool = True,
        include_ppo: bool = True,
        capture_replay: bool = False,
    ) -> dict[str, Any]:
        normalized = str(event_id or "").strip()
        if not normalized:
            raise ValueError("A non-empty event_id is required.")

        event = self.conjunctions.get_event(normalized)
        if not event:
            raise KeyError(f"Conjunction event not found: {normalized}")

        twin = self.twin_service.get_event_twin(normalized)
        xai = self.xai_adapter.explain_event(
            normalized,
            include_pinn=include_pinn,
            include_ppo=include_ppo,
        )
        intelligence = self.intelligence_service.build(xai)
        timeline = self.timeline_service.build(intelligence)

        existing_replays = self.replay_service.list_records(event_id=normalized)
        captured = None
        if capture_replay:
            captured = self.replay_service.capture(
                event_id=normalized,
                conjunction=event,
                xai=xai,
                mission_intelligence=intelligence,
                timeline=timeline,
            )
            existing_replays = self.replay_service.list_records(event_id=normalized)

        return {
            "schema_version": MISSION_CONTROL_SCHEMA_VERSION,
            "payload_type": "MISSION_CONTROL_EVENT",
            "generated_at_utc": _now(),
            "event_id": normalized,
            "digital_twin": twin,
            "mission_intelligence": intelligence,
            "timeline": timeline,
            "replay": {
                "available": bool(existing_replays),
                "records": existing_replays,
                "captured_now": self._replay_summary(captured) if captured else None,
            },
            "operator_workflow": self._operator_workflow(intelligence),
            "system_health": self._safe_system_health(),
            **_governance(),
        }

    def replay_dashboard(self, replay_id: str) -> dict[str, Any]:
        normalized = str(replay_id or "").strip()
        if not normalized:
            raise ValueError("A non-empty replay_id is required.")
        record = self.replay_service.get(normalized)
        snapshot = dict(record.get("snapshot") or {})
        return {
            "schema_version": MISSION_CONTROL_SCHEMA_VERSION,
            "payload_type": "MISSION_CONTROL_REPLAY",
            "generated_at_utc": _now(),
            "replay_id": normalized,
            "event_id": record.get("event_id"),
            "integrity_valid": self.replay_service.verify(record),
            "immutable_hash": record.get("immutable_hash"),
            "captured_at_utc": record.get("captured_at_utc"),
            "replay_count": record.get("replay_count", 0),
            "conjunction": snapshot.get("conjunction"),
            "mission_intelligence": snapshot.get("mission_intelligence"),
            "timeline": snapshot.get("timeline"),
            "model_versions": snapshot.get("model_versions"),
            "operator_status": snapshot.get("operator_status"),
            "replay_contract": {
                "mode": "IMMUTABLE_EVIDENCE_REPLAY",
                "model_execution_replayed": False,
                "maneuver_executed": False,
            },
            **_governance(),
        }

    @staticmethod
    def _event_summary(event: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "event_id": event.get("event_id"),
            "assessment_epoch_utc": event.get("assessment_epoch_utc"),
            "risk": event.get("risk"),
            "miss_distance_km": event.get("miss_distance_km"),
            "relative_velocity_km_s": event.get("relative_velocity_km_s"),
            "object1": event.get("object1"),
            "object2": event.get("object2"),
        }

    @staticmethod
    def _operator_workflow(intelligence: Mapping[str, Any]) -> dict[str, Any]:
        action = dict(intelligence.get("recommended_operator_action") or {})
        return {
            "priority": action.get("priority"),
            "recommended_action": action.get("action"),
            "reasons": list(action.get("reasons") or []),
            "requires_operator_acknowledgement": True,
            "maneuver_authorized": False,
        }

    @staticmethod
    def _replay_summary(record: Mapping[str, Any] | None) -> dict[str, Any] | None:
        if not record:
            return None
        return {
            "replay_id": record.get("replay_id"),
            "event_id": record.get("event_id"),
            "captured_at_utc": record.get("captured_at_utc"),
            "immutable_hash": record.get("immutable_hash"),
            "integrity_valid": True,
        }

    @staticmethod
    def _safe_status(service: Any) -> dict[str, Any]:
        try:
            value = service.status()
            return dict(value) if isinstance(value, Mapping) else {}
        except Exception as exc:  # pragma: no cover - defensive dashboard boundary
            return {"ready": False, "error": str(exc)}

    def _safe_system_health(self) -> dict[str, Any]:
        try:
            value = self.analytics.system_status()
            return dict(value) if isinstance(value, Mapping) else {}
        except Exception as exc:
            return {
                "generated_at_utc": _now(),
                "ok": False,
                "error": str(exc),
            }


def create_mission_control_aggregator() -> MissionControlAggregator:
    from backend.analytics_service import analytics_service
    from backend.conjunction_service import conjunction_service
    from backend.digital_twin_service import digital_twin_service
    from backend.mission_intelligence_service import mission_intelligence_service
    from backend.mission_replay_service import mission_replay_service
    from backend.mission_timeline_service import mission_timeline_service
    from backend.xai_live_adapter_service import xai_live_adapter_service

    return MissionControlAggregator(
        twin_service=digital_twin_service,
        conjunctions=conjunction_service,
        xai_adapter=xai_live_adapter_service,
        intelligence_service=mission_intelligence_service,
        timeline_service=mission_timeline_service,
        replay_service=mission_replay_service,
        analytics=analytics_service,
    )


class _LazyMissionControlAggregator:
    def __init__(self) -> None:
        self._instance: MissionControlAggregator | None = None

    def _get(self) -> MissionControlAggregator:
        if self._instance is None:
            self._instance = create_mission_control_aggregator()
        return self._instance

    def __getattr__(self, name: str) -> Any:
        return getattr(self._get(), name)


mission_control_aggregator = _LazyMissionControlAggregator()
