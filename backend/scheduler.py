"""Background refresh and propagation jobs."""
from __future__ import annotations

import logging

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger

from backend.config import settings
from backend.orbit_service import orbit_service

LOGGER = logging.getLogger(__name__)
scheduler = BackgroundScheduler(timezone="UTC", daemon=True)


def _safe_refresh() -> None:
    try:
        result = orbit_service.refresh_tles()
        LOGGER.info("Space-Track refresh complete: %s records", result["tle_count"])
    except Exception:
        LOGGER.exception("Scheduled Space-Track refresh failed")


def _safe_propagate() -> None:
    try:
        result = orbit_service.propagate_now()
        LOGGER.info(
            "Propagation complete: %s objects in %s ms",
            result["object_count"], result["propagation_latency_ms"],
        )
    except Exception:
        LOGGER.exception("Scheduled SGP4 propagation failed")


def start_scheduler() -> None:
    if scheduler.running:
        return
    scheduler.add_job(
        _safe_refresh,
        IntervalTrigger(hours=settings.tle_refresh_hours),
        id="refresh-spacetrack-gp",
        replace_existing=True,
        coalesce=True,
        max_instances=1,
    )
    scheduler.add_job(
        _safe_propagate,
        IntervalTrigger(seconds=settings.propagation_interval_seconds),
        id="propagate-live-orbits",
        replace_existing=True,
        coalesce=True,
        max_instances=1,
    )
    scheduler.start()
    LOGGER.info("Scheduler started")


def stop_scheduler() -> None:
    if scheduler.running:
        scheduler.shutdown(wait=False)
        LOGGER.info("Scheduler stopped")
