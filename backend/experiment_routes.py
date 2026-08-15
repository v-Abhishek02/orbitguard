"""Phase 8D experiment registry endpoints."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from backend.experiment_import_service import experiment_import_service
from backend.experiment_registry import experiment_registry
from backend.experiment_service import experiment_service

router = APIRouter(prefix="/api/v1/experiments", tags=["Phase 8D: AI experiment registry"])


@router.get("/status")
def status() -> dict[str, Any]:
    return experiment_service.status()


@router.get("")
def list_experiments(
    model_type: str | None = Query(default=None),
    status: str | None = Query(default=None),
) -> list[dict[str, Any]]:
    return experiment_registry.list(model_type=model_type, status=status)


@router.get("/active")
def active() -> dict[str, Any]:
    return experiment_registry.active()


@router.post("/import")
def import_existing(replace: bool = Query(default=False)) -> dict[str, Any]:
    return experiment_import_service.import_all(replace=replace)


@router.get("/{experiment_id}")
def get_experiment(experiment_id: str) -> dict[str, Any]:
    try:
        return experiment_registry.get(experiment_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/{experiment_id}/activate")
def activate(experiment_id: str) -> dict[str, Any]:
    try:
        return experiment_registry.activate(experiment_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (RuntimeError, FileNotFoundError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{experiment_id}/archive")
def archive(experiment_id: str) -> dict[str, Any]:
    try:
        return experiment_registry.archive(experiment_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
