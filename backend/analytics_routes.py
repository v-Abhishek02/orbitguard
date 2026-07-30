"""Phase 6 analytics REST endpoints."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query

from backend.analytics_service import analytics_service

router = APIRouter(prefix="/api/v1/analytics", tags=["Phase 6: Mission analytics"])


@router.get("/summary")
def analytics_summary(
    hours: int = Query(24, ge=1, le=720, description="Analytics window in hours"),
) -> dict[str, Any]:
    return analytics_service.snapshot(hours=hours)


@router.get("/system-status")
def system_status() -> dict[str, Any]:
    return analytics_service.system_status()
