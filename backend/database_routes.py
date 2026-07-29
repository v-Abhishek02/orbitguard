"""Historical mission-data REST API for ORBITGUARD Phase 4."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from backend.database import database_manager
from backend.database_service import database_service

router = APIRouter(prefix="/api/v1/database", tags=["Phase 4: Mission database"])


class EventUpdate(BaseModel):
    status: str | None = Field(None, pattern="^(OPEN|MONITORING|RESOLVED|ARCHIVED)$")
    acknowledged: bool | None = None
    operator_notes: str | None = Field(None, max_length=4000)


def _require_database() -> None:
    if not database_manager.enabled:
        raise HTTPException(status_code=503, detail="Database persistence is disabled or not configured")


@router.get("/status")
def database_status() -> dict[str, Any]:
    return database_service.status()


@router.get("/events")
def historical_events(
    risk: str | None = Query(None, description="HIGH, MED, or LOW"),
    norad_id: int | None = Query(None, ge=1),
    status: str | None = Query(None),
    hours: int | None = Query(None, ge=1, le=8760),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    _require_database()
    since = None
    if hours is not None:
        from datetime import timedelta

        since = datetime.now(timezone.utc) - timedelta(hours=hours)
    events = database_service.list_events(
        risk=risk,
        norad_id=norad_id,
        status=status,
        limit=limit,
        offset=offset,
        since_utc=since,
    )
    return {"count": len(events), "events": events}


@router.get("/events/{event_id}")
def historical_event(event_id: str) -> dict[str, Any]:
    _require_database()
    event = database_service.get_event(event_id)
    if event is None:
        raise HTTPException(status_code=404, detail="Historical event not found")
    return event


@router.patch("/events/{event_id}")
def modify_historical_event(event_id: str, body: EventUpdate) -> dict[str, Any]:
    _require_database()
    event = database_service.update_event(
        event_id,
        status=body.status,
        acknowledged=body.acknowledged,
        operator_notes=body.operator_notes,
    )
    if event is None:
        raise HTTPException(status_code=404, detail="Historical event not found")
    return event


@router.get("/statistics")
def database_statistics(hours: int = Query(24, ge=1, le=8760)) -> dict[str, Any]:
    _require_database()
    return database_service.event_statistics(hours=hours)


@router.get("/orbits/{norad_id}")
def orbit_history(
    norad_id: int,
    limit: int = Query(500, ge=1, le=5000),
) -> dict[str, Any]:
    _require_database()
    snapshots = database_service.orbit_history(norad_id, limit=limit)
    return {"norad_id": norad_id, "count": len(snapshots), "snapshots": snapshots}
