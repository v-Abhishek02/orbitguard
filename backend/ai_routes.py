"""Phase 7B AI training-governance and production inference endpoints."""
from __future__ import annotations
from typing import Any
from fastapi import APIRouter, Body, Depends, HTTPException, Query
from backend.ai_dataset_service import ai_dataset_service
from backend.ai_registry_service import ai_registry_service
from backend.ai_service import ai_service
from backend.auth_dependencies import require_roles

router = APIRouter(prefix="/api/v1/ai", tags=["Phase 7B: CNN-LSTM inference"])
privileged = require_roles("ADMINISTRATOR", "MISSION_DIRECTOR", "RESEARCH_ANALYST")

@router.get("/status")
def status() -> dict[str, Any]: return ai_service.status()

@router.get("/schema")
def schema() -> dict[str, Any]: return ai_dataset_service.schema()

@router.get("/dataset/preview")
def dataset_preview(hours: int = Query(168, ge=1, le=8760), limit: int = Query(100, ge=1, le=10000)) -> dict[str, Any]:
    return ai_dataset_service.preview(hours=hours, limit=limit)

@router.get("/dataset/split-plan")
def split_plan(hours: int = Query(2160, ge=1, le=8760), limit: int = Query(1000, ge=1, le=10000)) -> dict[str, Any]:
    return ai_dataset_service.split_plan(hours=hours, limit=limit)

@router.get("/models")
def models() -> list[dict[str, Any]]: return ai_registry_service.list_models()

@router.post("/models")
def register_model(payload: dict[str, Any] = Body(...), _: dict = Depends(privileged)) -> dict[str, Any]:
    try: return ai_registry_service.register(payload)
    except (ValueError, RuntimeError) as exc: raise HTTPException(status_code=400, detail=str(exc)) from exc

@router.post("/models/{model_id}/activate")
def activate_model(model_id: str, _: dict = Depends(privileged)) -> dict[str, Any]:
    try: return ai_registry_service.activate(model_id)
    except KeyError as exc: raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc: raise HTTPException(status_code=409, detail=str(exc)) from exc

@router.get("/events/{event_id}/prediction")
def event_prediction(event_id: str) -> dict[str, Any]: return ai_service.predict_event(event_id)

@router.get("/events/{event_id}/predictions")
def event_predictions(event_id: str) -> list[dict[str, Any]]: return ai_service.prediction_history(event_id)
