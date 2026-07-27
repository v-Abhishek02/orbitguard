"""Phase 1 REST routes."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from backend.orbit_service import orbit_service

router = APIRouter(prefix="/api/v1/live", tags=["Phase 1: live orbits"])


@router.get("/status")
def status() -> dict:
    return orbit_service.status()


@router.get("/objects")
def objects(
    limit: int = Query(1000, ge=1, le=30000),
    offset: int = Query(0, ge=0),
) -> dict:
    items = orbit_service.get_objects(limit=limit, offset=offset)
    current = orbit_service.status()
    return {
        "objects": items,
        "count": len(items),
        "offset": offset,
        "total": current["object_count"],
        "epoch_utc": current["last_propagation_utc"],
        "coordinate_frame": "TEME",
    }


@router.get("/objects/{norad_id}")
def object_by_id(norad_id: int) -> dict:
    item = orbit_service.get_object(norad_id)
    if item is None:
        raise HTTPException(404, f"NORAD object {norad_id} was not found.")
    return item


@router.get("/search")
def search(q: str = Query(min_length=1), limit: int = Query(20, ge=1, le=100)) -> dict:
    items = orbit_service.search(q, limit)
    return {"query": q, "count": len(items), "results": items}


@router.post("/refresh-tles")
def refresh_tles_endpoint() -> dict:
    try:
        return orbit_service.refresh_tles()
    except Exception as exc:
        raise HTTPException(503, str(exc)) from exc


@router.post("/propagate")
def propagate_endpoint() -> dict:
    try:
        return orbit_service.propagate_now()
    except Exception as exc:
        raise HTTPException(503, str(exc)) from exc
