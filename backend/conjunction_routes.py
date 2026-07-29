"""REST endpoints for ORBITGUARD Phase 3 conjunction screening."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from backend.conjunction_service import conjunction_service

router = APIRouter(
    prefix="/api/v1/conjunctions",
    tags=["Phase 3: Conjunction screening"],
)


@router.get("/status")
def conjunction_status() -> dict[str, Any]:
    return conjunction_service.status()


@router.get("")
def list_conjunctions(
    risk: str | None = Query(None, description="HIGH, MED/MEDIUM, or LOW"),
    limit: int = Query(500, ge=1, le=5000),
    offset: int = Query(0, ge=0),
    norad_id: int | None = Query(None, ge=1),
) -> dict[str, Any]:
    return {
        "meta": conjunction_service.status(),
        "events": conjunction_service.get_events(
            risk=risk,
            limit=limit,
            offset=offset,
            norad_id=norad_id,
        ),
    }


@router.get("/{event_id}")
def get_conjunction(event_id: str) -> dict[str, Any]:
    event = conjunction_service.get_event(event_id)
    if event is None:
        raise HTTPException(status_code=404, detail="Conjunction event not found")
    return event


@router.post("/scan")
def run_conjunction_scan() -> dict[str, Any]:
    return conjunction_service.scan_now()
