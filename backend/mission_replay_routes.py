"""REST API for ORBITGUARD Phase 9C persistent mission replay."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from backend.conjunction_service import conjunction_service
from backend.mission_intelligence_service import mission_intelligence_service
from backend.mission_replay_service import mission_replay_service
from backend.mission_timeline_service import mission_timeline_service
from backend.xai_live_adapter_service import xai_live_adapter_service

router = APIRouter(
    prefix="/api/v1/mission-replay",
    tags=["Phase 9C: Persistent mission replay"],
)


@router.get("/status")
def mission_replay_status() -> dict[str, Any]:
    status = dict(mission_replay_service.status())
    status.update(
        {
            "phase": "9C",
            "checkpoint": 2,
            "label": "MISSION_REPLAY_REST_API_READY",
            "routes": [
                "/api/v1/mission-replay/status",
                "/api/v1/mission-replay/events/{event_id}/capture",
                "/api/v1/mission-replay",
                "/api/v1/mission-replay/{replay_id}",
                "/api/v1/mission-replay/{replay_id}/timeline",
                "/api/v1/mission-replay/{replay_id}/verify",
                "/api/v1/mission-replay/{replay_id}/replay",
            ],
        }
    )
    return status


@router.post("/events/{event_id}/capture")
def capture_mission_replay(event_id: str) -> dict[str, Any]:
    normalized = str(event_id or "").strip()
    if not normalized:
        raise HTTPException(status_code=422, detail="A non-empty event_id is required.")

    conjunction = conjunction_service.get_event(normalized)
    if conjunction is None:
        raise HTTPException(status_code=404, detail=f"Conjunction event not found: {normalized}")

    try:
        xai = xai_live_adapter_service.explain_event(
            normalized,
            include_pinn=True,
            include_ppo=True,
        )
        intelligence = mission_intelligence_service.build(xai)
        timeline = mission_timeline_service.build(intelligence)
        record = mission_replay_service.capture(
            event_id=normalized,
            conjunction=conjunction,
            xai=xai,
            mission_intelligence=intelligence,
            timeline=timeline,
        )
        return {
            **record,
            "integrity_valid": mission_replay_service.verify(record),
            "capture_mode": "IMMUTABLE_GOVERNED_SNAPSHOT",
            "operator_approval_required": True,
            "autonomous_maneuver_execution": False,
            "maneuver_authorized": False,
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Mission replay capture unavailable: {exc}",
        ) from exc


@router.get("")
def list_mission_replays(
    event_id: str | None = Query(default=None),
) -> dict[str, Any]:
    records = mission_replay_service.list_records(event_id=event_id)
    return {
        "records": records,
        "count": len(records),
        "event_id_filter": event_id,
        "operator_approval_required": True,
        "autonomous_maneuver_execution": False,
        "maneuver_authorized": False,
    }


@router.get("/{replay_id}/timeline")
def get_mission_replay_timeline(replay_id: str) -> dict[str, Any]:
    record = _get_record(replay_id)
    snapshot = record.get("snapshot") or {}
    timeline = snapshot.get("timeline")
    if not isinstance(timeline, dict):
        raise HTTPException(status_code=409, detail="Stored mission replay has no valid timeline.")
    return {
        **timeline,
        "replay_id": record.get("replay_id"),
        "immutable_hash": record.get("immutable_hash"),
        "integrity_valid": True,
    }


@router.get("/{replay_id}/verify")
def verify_mission_replay(replay_id: str) -> dict[str, Any]:
    try:
        record = mission_replay_service.get(replay_id, verify_integrity=False)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'")) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    valid = mission_replay_service.verify(record)
    return {
        "replay_id": record.get("replay_id"),
        "event_id": record.get("event_id"),
        "immutable_hash": record.get("immutable_hash"),
        "integrity_valid": valid,
        "tampered": not valid,
        "schema_version": record.get("schema_version"),
        "operator_approval_required": True,
        "autonomous_maneuver_execution": False,
        "maneuver_authorized": False,
    }


@router.post("/{replay_id}/replay")
def replay_mission_evidence(replay_id: str) -> dict[str, Any]:
    try:
        result = mission_replay_service.replay(replay_id)
        return {
            **result,
            "integrity_valid": mission_replay_service.verify(result),
            "operator_approval_required": True,
            "autonomous_maneuver_execution": False,
            "maneuver_authorized": False,
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'")) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/{replay_id}")
def get_mission_replay(replay_id: str) -> dict[str, Any]:
    record = _get_record(replay_id)
    return {
        **record,
        "integrity_valid": True,
        "operator_approval_required": True,
        "autonomous_maneuver_execution": False,
        "maneuver_authorized": False,
    }


def _get_record(replay_id: str) -> dict[str, Any]:
    try:
        return mission_replay_service.get(replay_id, verify_integrity=True)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'")) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
