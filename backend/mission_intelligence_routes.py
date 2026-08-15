"""REST API for ORBITGUARD Phase 9B Mission Intelligence and timelines."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from backend.mission_intelligence_service import mission_intelligence_service
from backend.mission_timeline_service import mission_timeline_service
from backend.xai_live_adapter_service import xai_live_adapter_service

router = APIRouter(
    prefix="/api/v1/mission-intelligence",
    tags=["Phase 9B: Mission intelligence and replay timeline"],
)


@router.get("/status")
def mission_intelligence_status() -> dict[str, Any]:
    return {
        "phase": "9B",
        "checkpoint": 2,
        "label": "MISSION_INTELLIGENCE_TIMELINE_READY",
        "intelligence": mission_intelligence_service.status(),
        "timeline": mission_timeline_service.status(),
        "routes": [
            "/api/v1/mission-intelligence/status",
            "/api/v1/mission-intelligence/events/{event_id}",
            "/api/v1/mission-intelligence/events/{event_id}/brief",
            "/api/v1/mission-intelligence/events/{event_id}/timeline",
        ],
        "operator_approval_required": True,
        "autonomous_maneuver_execution": False,
    }


@router.get("/events/{event_id}")
def mission_intelligence_event(event_id: str) -> dict[str, Any]:
    return _build_intelligence(event_id)


@router.get("/events/{event_id}/brief")
def mission_intelligence_brief(event_id: str) -> dict[str, Any]:
    intelligence = _build_intelligence(event_id)
    action = dict(intelligence.get("recommended_operator_action") or {})
    return {
        "event_id": intelligence.get("event_id"),
        "headline": intelligence.get("headline"),
        "brief": intelligence.get("brief"),
        "risk": intelligence.get("risk"),
        "mission_confidence": intelligence.get("mission_confidence"),
        "mission_decision": intelligence.get("mission_decision"),
        "priority": action.get("priority"),
        "recommended_action": action.get("action"),
        "requires_operator_acknowledgement": True,
        "maneuver_authorized": False,
    }


@router.get("/events/{event_id}/timeline")
def mission_intelligence_timeline(event_id: str) -> dict[str, Any]:
    intelligence = _build_intelligence(event_id)
    return mission_timeline_service.build(intelligence)


def _build_intelligence(event_id: str) -> dict[str, Any]:
    try:
        explanation = xai_live_adapter_service.explain_event(
            event_id,
            include_pinn=True,
            include_ppo=True,
        )
        return mission_intelligence_service.build(explanation)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'")) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Mission Intelligence service unavailable: {exc}",
        ) from exc
