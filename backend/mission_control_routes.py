"""Phase 10A.3 Mission Control REST API.

This module is intentionally thin. It translates HTTP requests into calls to
existing governed Digital Twin and Mission Control services. It does not rerun
models outside the aggregator contract and never authorizes maneuvers.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from backend.digital_twin_service import digital_twin_service
from backend.mission_control_aggregator import mission_control_aggregator


router = APIRouter(
    prefix="/api/v1/mission-control",
    tags=["Phase 10A: Mission Control"],
)


def _raise_http(exc: Exception) -> None:
    if isinstance(exc, KeyError):
        detail = str(exc).strip("'\"")
        raise HTTPException(status_code=404, detail=detail) from exc
    if isinstance(exc, ValueError):
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/status")
def status() -> dict[str, Any]:
    result = dict(mission_control_aggregator.status())
    result.update(
        {
            "phase": "10A",
            "checkpoint": 3,
            "label": "MISSION_CONTROL_REST_API_READY",
            "routes": [
                "/api/v1/mission-control/status",
                "/api/v1/mission-control/overview",
                "/api/v1/mission-control/dashboard",
                "/api/v1/mission-control/objects/{norad_id}",
                "/api/v1/mission-control/events/{event_id}",
                "/api/v1/mission-control/events/{event_id}/capture",
                "/api/v1/mission-control/replays/{replay_id}",
            ],
        }
    )
    return result


@router.get("/overview")
def overview(
    event_limit: int = Query(10, ge=1, le=100),
    replay_limit: int = Query(10, ge=1, le=100),
) -> dict[str, Any]:
    try:
        return mission_control_aggregator.overview(
            event_limit=event_limit,
            replay_limit=replay_limit,
        )
    except Exception as exc:  # pragma: no cover - mapped and tested by contract
        _raise_http(exc)
        raise AssertionError("unreachable")


@router.get("/dashboard")
def dashboard(
    event_limit: int = Query(10, ge=1, le=100),
    replay_limit: int = Query(10, ge=1, le=100),
) -> dict[str, Any]:
    """Return the Mission Control home-screen payload.

    Dashboard and overview intentionally share one stable contract so the
    frontend has a single source of truth.
    """
    try:
        payload = mission_control_aggregator.overview(
            event_limit=event_limit,
            replay_limit=replay_limit,
        )
        return {
            **payload,
            "payload_type": "MISSION_CONTROL_DASHBOARD",
            "dashboard_contract": {
                "event_detail_route": "/api/v1/mission-control/events/{event_id}",
                "replay_detail_route": "/api/v1/mission-control/replays/{replay_id}",
                "object_detail_route": "/api/v1/mission-control/objects/{norad_id}",
            },
        }
    except Exception as exc:  # pragma: no cover
        _raise_http(exc)
        raise AssertionError("unreachable")


@router.get("/objects/{norad_id}")
def object_twin(norad_id: int) -> dict[str, Any]:
    try:
        return digital_twin_service.get_object_twin(norad_id)
    except Exception as exc:
        _raise_http(exc)
        raise AssertionError("unreachable")


@router.get("/events/{event_id}")
def event_dashboard(
    event_id: str,
    include_pinn: bool = Query(True),
    include_ppo: bool = Query(True),
) -> dict[str, Any]:
    try:
        return mission_control_aggregator.event_dashboard(
            event_id,
            include_pinn=include_pinn,
            include_ppo=include_ppo,
            capture_replay=False,
        )
    except Exception as exc:
        _raise_http(exc)
        raise AssertionError("unreachable")


@router.post("/events/{event_id}/capture")
def capture_event_dashboard(
    event_id: str,
    include_pinn: bool = Query(True),
    include_ppo: bool = Query(True),
) -> dict[str, Any]:
    try:
        return mission_control_aggregator.event_dashboard(
            event_id,
            include_pinn=include_pinn,
            include_ppo=include_ppo,
            capture_replay=True,
        )
    except Exception as exc:
        _raise_http(exc)
        raise AssertionError("unreachable")


@router.get("/replays/{replay_id}")
def replay_dashboard(replay_id: str) -> dict[str, Any]:
    try:
        return mission_control_aggregator.replay_dashboard(replay_id)
    except Exception as exc:
        _raise_http(exc)
        raise AssertionError("unreachable")
