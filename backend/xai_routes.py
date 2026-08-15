"""REST API for ORBITGUARD Phase 9A explainable mission intelligence."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from backend.xai_live_adapter_service import xai_live_adapter_service
from backend.xai_report_service import xai_report_service

router = APIRouter(
    prefix="/api/v1/xai",
    tags=["Phase 9A: Explainable mission intelligence"],
)


@router.get("/status")
def xai_status() -> dict[str, Any]:
    status = dict(xai_live_adapter_service.status())
    status.update({
        "checkpoint": 3,
        "label": "XAI_REST_API_READY",
        "routes": [
            "/api/v1/xai/status",
            "/api/v1/xai/events/{event_id}",
            "/api/v1/xai/events/{event_id}/fast",
            "/api/v1/xai/reports/{event_id}",
        ],
    })
    return status


@router.get("/events/{event_id}")
def explain_event(event_id: str) -> dict[str, Any]:
    return _explain(event_id, include_pinn=True, include_ppo=True)


@router.get("/events/{event_id}/fast")
def explain_event_fast(event_id: str) -> dict[str, Any]:
    return _explain(event_id, include_pinn=False, include_ppo=False)


@router.get("/reports/{event_id}")
def explain_event_report(event_id: str) -> dict[str, Any]:
    explanation = _explain(event_id, include_pinn=True, include_ppo=True)
    return xai_report_service.build(explanation)


def _explain(
    event_id: str,
    *,
    include_pinn: bool,
    include_ppo: bool,
) -> dict[str, Any]:
    try:
        return xai_live_adapter_service.explain_event(
            event_id,
            include_pinn=include_pinn,
            include_ppo=include_ppo,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'")) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"XAI explanation service unavailable: {exc}",
        ) from exc
