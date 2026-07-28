"""ORBITGUARD Phase 1 + Phase 2 FastAPI application."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import settings
from backend.live_routes import router as live_router
from backend.orbit_service import orbit_service
from backend.scheduler import start_scheduler, stop_scheduler
from backend.websocket_routes import router as websocket_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOGGER = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    LOGGER.info("Initializing Space-Track cache and SGP4 state")
    orbit_service.initialize()
    start_scheduler()
    LOGGER.info("ORBITGUARD Phase 2 ready")
    yield
    stop_scheduler()


app = FastAPI(
    title="ORBITGUARD API",
    version="2.0.0-phase2",
    description="Space-Track ingestion, SGP4 propagation, and WebSocket streaming.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(live_router)
app.include_router(websocket_router)


@app.get("/")
def root() -> dict:
    return {
        "service": "ORBITGUARD",
        "phase": 2,
        "docs": "/docs",
        "status": "/api/v1/live/status",
        "websocket": "/api/v1/ws/orbits",
    }


@app.get("/health")
def health() -> dict:
    status = orbit_service.status()
    return {"ok": bool(status.get("ready")), "status": status}
