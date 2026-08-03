"""Phase 8A PINN API routes."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from backend.ai_registry_service import ai_registry_service
from backend.auth_dependencies import require_roles
from backend.pinn_service import pinn_service

router = APIRouter(prefix="/api/v1/pinn", tags=["Phase 8A: Physics-informed orbital consistency"])
privileged = require_roles("ADMINISTRATOR", "MISSION_DIRECTOR", "RESEARCH_ANALYST")


@router.get("/status")
def status() -> dict[str, Any]:
    return pinn_service.status()


@router.get("/models")
def models() -> list[dict[str, Any]]:
    return ai_registry_service.list_models(model_types=("PINN_ORBITAL_CONSISTENCY",))


@router.post("/models/{model_id}/activate")
def activate(model_id: str, _: dict = Depends(privileged)) -> dict[str, Any]:
    try:
        model = ai_registry_service.get(model_id)
        if model.get("model_type") != "PINN_ORBITAL_CONSISTENCY":
            raise HTTPException(status_code=409, detail="The selected model is not a Phase 8A PINN.")
        return ai_registry_service.activate(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (RuntimeError, FileNotFoundError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/events/{event_id}/assessment")
def assess_event(event_id: str) -> dict[str, Any]:
    return pinn_service.assess_event(event_id)
