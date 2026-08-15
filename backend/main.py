"""ORBITGUARD Phase 1 through Phase 7B FastAPI application."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import settings
from backend.auth_routes import router as auth_router
from backend.analytics_routes import router as analytics_router
from backend.ai_routes import router as ai_router
from backend.operator_routes import router as operator_router
from backend.notification_routes import router as notification_router
from backend.pinn_routes import router as pinn_router
from backend.ppo_routes import router as ppo_router
from backend.gnn_routes import router as gnn_router
from backend.experiment_routes import router as experiment_router
from backend.xai_routes import router as xai_router
from backend.mission_intelligence_routes import router as mission_intelligence_router
from backend.mission_replay_routes import router as mission_replay_router
from backend.mission_control_routes import router as mission_control_router
from backend.conjunction_routes import router as conjunction_router
from backend.conjunction_service import conjunction_service
from backend.database import database_manager
from backend.database_routes import router as database_router
from backend.database_service import database_service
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
    LOGGER.info("Initializing Phase 4 mission database")
    database_manager.initialize()
    LOGGER.info("Running initial KD-Tree conjunction screen")
    conjunction_service.scan_now()
    database_service.persist_scan(conjunction_service.get_events(limit=settings.conjunction_max_events))
    start_scheduler()
    LOGGER.info("ORBITGUARD Phase 7B CNN-LSTM inference foundation ready")
    yield
    stop_scheduler()
    database_manager.dispose()


app = FastAPI(
    title="ORBITGUARD API",
    version="10.3.0-phase10a-checkpoint3",
    description=(
        "Space-Track ingestion, SGP4 propagation, WebSocket streaming, and "
        "instantaneous KD-Tree conjunction screening, persistent mission history, Supabase Auth, operator workflows, and real-time mission analytics, and a governed CNN-LSTM training and production inference foundation."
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
app.include_router(database_router)
app.include_router(websocket_router)
app.include_router(auth_router)
app.include_router(analytics_router)
app.include_router(ai_router)
app.include_router(pinn_router)
app.include_router(ppo_router)
app.include_router(gnn_router)
app.include_router(experiment_router)
app.include_router(xai_router)
app.include_router(mission_intelligence_router)
app.include_router(mission_replay_router)
app.include_router(mission_control_router)
app.include_router(operator_router)
app.include_router(notification_router)


@app.get("/")
def root() -> dict:
    return {
        "service": "ORBITGUARD",
        "phase": "8C.2",
        "docs": "/docs",
        "status": "/api/v1/live/status",
        "conjunctions": "/api/v1/conjunctions",
        "websocket": "/api/v1/ws/orbits",
        "database": "/api/v1/database/status",
        "auth": "/api/v1/auth/me",
        "operations": "/api/v1/operations/events/{event_id}/acknowledge",
        "analytics": "/api/v1/analytics/summary",
        "ai": "/api/v1/ai/status",
        "pinn": "/api/v1/pinn/status",
        "ppo": "/api/v1/ppo/status",
        "gnn": "/api/v1/gnn/status",
        "experiments": "/api/v1/experiments/status",
        "xai": "/api/v1/xai/status",
        "mission_intelligence": "/api/v1/mission-intelligence/status",
        "mission_replay": "/api/v1/mission-replay/status",
        "mission_control": "/api/v1/mission-control/dashboard",
    }


@app.get("/health")
def health() -> dict:
    orbit_status = orbit_service.status()
    conjunction_status = conjunction_service.status()
    database_status = database_service.status()
    database_ok = (not database_status.get("enabled")) or database_status.get("connected")
    return {
        "ok": bool(
            orbit_status.get("ready")
            and conjunction_status.get("ready")
            and database_ok
        ),
        "orbit": orbit_status,
        "conjunctions": conjunction_status,
        "database": database_status,
    }
