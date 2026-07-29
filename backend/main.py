"""ORBITGUARD Phase 1 + Phase 2 + Phase 3 FastAPI application."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import settings
from backend.conjunction_routes import router as conjunction_router
from backend.conjunction_service import conjunction_service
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
    LOGGER.info("Running initial KD-Tree conjunction screen")
    conjunction_service.scan_now()
    start_scheduler()
    LOGGER.info("ORBITGUARD Phase 3 ready")
    yield
    stop_scheduler()


app = FastAPI(
    title="ORBITGUARD API",
    version="3.0.0-phase3",
    description=(
        "Space-Track ingestion, SGP4 propagation, WebSocket streaming, and "
        "instantaneous KD-Tree conjunction screening."
    ),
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
app.include_router(conjunction_router)
app.include_router(websocket_router)


@app.get("/")
def root() -> dict:
    return {
        "service": "ORBITGUARD",
        "phase": 3,
        "docs": "/docs",
        "status": "/api/v1/live/status",
        "conjunctions": "/api/v1/conjunctions",
        "websocket": "/api/v1/ws/orbits",
    }


@app.get("/health")
def health() -> dict:
    orbit_status = orbit_service.status()
    conjunction_status = conjunction_service.status()
    return {
        "ok": bool(orbit_status.get("ready") and conjunction_status.get("ready")),
        "orbit": orbit_status,
        "conjunctions": conjunction_status,
    }
