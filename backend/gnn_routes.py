"""Phase 8C temporal graph dataset and model status endpoints."""
from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException

from backend.gnn_graph_dataset import graph_dataset_registry
from backend.gnn_service import gnn_service

router = APIRouter(prefix="/api/v1/gnn", tags=["Phase 8C: Temporal graph intelligence"])


@router.get("/status")
def status() -> dict[str, Any]:
    latest_dataset = graph_dataset_registry.latest()
    latest_model = gnn_service.latest()
    dataset_ready = bool(latest_dataset and latest_dataset.get("training_eligible"))
    model_ready = bool(latest_model and latest_model.get("activation_gates", {}).get("passed"))
    return {
        "phase": "8C.2",
        "label": "MODEL_READY" if model_ready else ("GRAPH_DATASET_READY" if dataset_ready else "WAITING_FOR_GRAPH_DATASET"),
        "dataset_ready": dataset_ready,
        "model_ready": model_ready,
        "latest_dataset": latest_dataset,
        "latest_model": latest_model,
        "autonomous_maneuver_execution": False,
        "operator_approval_required": True,
    }


@router.get("/datasets")
def datasets() -> list[dict[str, Any]]:
    return list(graph_dataset_registry.read().get("datasets", []))


@router.get("/datasets/{graph_dataset_id}")
def dataset(graph_dataset_id: str) -> dict[str, Any]:
    path = graph_dataset_registry.paths_for(graph_dataset_id).manifest
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Unknown graph dataset {graph_dataset_id}")
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/models")
def models() -> list[dict[str, Any]]:
    return gnn_service.experiments()


@router.get("/models/latest")
def latest_model() -> dict[str, Any]:
    model = gnn_service.latest()
    if not model:
        raise HTTPException(status_code=404, detail="No GNN experiment is available.")
    return model
