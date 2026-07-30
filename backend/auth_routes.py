"""Authentication profile and mission-session routes."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from backend.auth_dependencies import current_operator
from backend.operator_service import operator_service

router = APIRouter(prefix="/api/v1/auth", tags=["Phase 5: Authentication"])

class SessionStart(BaseModel):
    client_information: dict[str, Any] | None = None

class SessionEnd(BaseModel):
    session_id: str

@router.get("/me")
def me(profile: dict = Depends(current_operator)) -> dict:
    return profile

@router.post("/session/start")
def start_session(body: SessionStart, profile: dict = Depends(current_operator)) -> dict:
    return operator_service.start_session(profile["user_id"], body.client_information)

@router.post("/session/end")
def end_session(body: SessionEnd, profile: dict = Depends(current_operator)) -> dict:
    return operator_service.end_session(profile["user_id"], body.session_id)
