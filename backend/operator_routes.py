"""Role-protected mission-operations API."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from backend.auth_dependencies import current_operator, require_roles
from backend.notification_service import notification_service
from backend.operator_service import operator_service
from backend.websocket_manager import websocket_manager

router = APIRouter(prefix="/api/v1", tags=["Phase 5: Mission operations"])

class RoleBody(BaseModel):
    role: str

class StatusBody(BaseModel):
    status: str

class AssignmentBody(BaseModel):
    assigned_to: str
    priority: str = "NORMAL"

class NoteBody(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
    note_type: str = "OPERATIONAL"

@router.get("/operators")
def operators(_: dict = Depends(require_roles("ADMINISTRATOR", "MISSION_DIRECTOR"))) -> list[dict]:
    return operator_service.list_operators()

@router.patch("/operators/{user_id}/role")
def update_role(user_id: str, body: RoleBody, _: dict = Depends(require_roles("ADMINISTRATOR"))) -> dict:
    try:
        return operator_service.set_role(user_id, body.role)
    except (ValueError, LookupError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@router.post("/operations/events/{event_id}/acknowledge")
async def acknowledge(event_id: str, profile: dict = Depends(require_roles("ADMINISTRATOR", "MISSION_DIRECTOR", "FLIGHT_OPERATOR"))) -> dict:
    try:
        result = operator_service.acknowledge_event(event_id, profile["user_id"])
        await websocket_manager.broadcast({"type": "event_status_changed", "data": result})
        return result
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

@router.patch("/operations/events/{event_id}/status")
async def status_change(event_id: str, body: StatusBody, profile: dict = Depends(require_roles("ADMINISTRATOR", "MISSION_DIRECTOR", "FLIGHT_OPERATOR"))) -> dict:
    try:
        result = operator_service.change_status(event_id, profile["user_id"], body.status)
        await websocket_manager.broadcast({"type": "event_status_changed", "data": result})
        return result
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@router.post("/operations/events/{event_id}/assign")
async def assign(event_id: str, body: AssignmentBody, profile: dict = Depends(require_roles("ADMINISTRATOR", "MISSION_DIRECTOR"))) -> dict:
    try:
        result = operator_service.assign_event(event_id, body.assigned_to, profile["user_id"], body.priority)
        notification_service.create(body.assigned_to, "ASSIGNMENT", "HIGH", "New conjunction assignment", f"You were assigned event {event_id}.", event_id)
        await websocket_manager.broadcast({"type": "event_assignment_created", "data": result})
        return result
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

@router.post("/operations/events/{event_id}/notes")
async def add_note(event_id: str, body: NoteBody, profile: dict = Depends(require_roles("ADMINISTRATOR", "MISSION_DIRECTOR", "FLIGHT_OPERATOR", "RESEARCH_ANALYST"))) -> dict:
    try:
        result = operator_service.add_note(event_id, profile["user_id"], body.content, body.note_type)
        await websocket_manager.broadcast({"type": "operator_activity", "data": {"activity_type": "NOTE_ADDED", **result}})
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@router.get("/operations/events/{event_id}/timeline")
def event_timeline(event_id: str, limit: int = Query(100, ge=1, le=500), _: dict = Depends(current_operator)) -> dict:
    return {"event_id": event_id, "activities": operator_service.timeline(event_id, limit), "notes": operator_service.notes(event_id)}

@router.get("/activities")
def activities(limit: int = Query(100, ge=1, le=500), _: dict = Depends(current_operator)) -> list[dict]:
    return operator_service.timeline(limit=limit)
