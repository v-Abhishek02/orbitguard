"""Authenticated notification-center routes."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from backend.auth_dependencies import current_operator
from backend.notification_service import notification_service

router = APIRouter(prefix="/api/v1/notifications", tags=["Phase 5: Notifications"])

@router.get("")
def list_notifications(unread_only: bool = False, limit: int = Query(100, ge=1, le=500), profile: dict = Depends(current_operator)) -> list[dict]:
    return notification_service.list_for(profile["user_id"], unread_only, limit)

@router.patch("/{notification_id}/read")
def mark_read(notification_id: str, profile: dict = Depends(current_operator)) -> dict:
    notification_service.mark_read(profile["user_id"], notification_id)
    return {"notification_id": notification_id, "is_read": True}

@router.post("/read-all")
def mark_all_read(profile: dict = Depends(current_operator)) -> dict:
    notification_service.mark_all_read(profile["user_id"])
    return {"ok": True}
