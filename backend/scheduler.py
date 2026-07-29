"""Background refresh, propagation, and conjunction-screening jobs."""
from __future__ import annotations

import logging

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger

from backend.config import settings
from backend.conjunction_service import conjunction_service
from backend.database_service import database_service
from backend.orbit_service import orbit_service

LOGGER = logging.getLogger(__name__)
scheduler = BackgroundScheduler(timezone="UTC", daemon=True)


def _safe_scan() -> None:
    try:
        result = conjunction_service.scan_now()
        database_service.persist_scan(
            conjunction_service.get_events(limit=settings.conjunction_max_events)
        )
        LOGGER.info(
            "Conjunction screening complete: %s events (%s high, %s medium, %s low)",
            result["event_count"],
            result["high_count"],
            result["medium_count"],
            result["low_count"],
        )
    except Exception:
        LOGGER.exception("Scheduled conjunction screening failed")


def _safe_refresh() -> None:
    try:
        result = orbit_service.refresh_tles()
        LOGGER.info("Space-Track refresh complete: %s records", result["tle_count"])
        _safe_scan()
    except Exception:
        LOGGER.exception("Scheduled Space-Track refresh failed")


def _safe_propagate() -> None:
    try:
        result = orbit_service.propagate_now()
        LOGGER.info(
            "Propagation complete: %s objects in %s ms",
            result["object_count"], result["propagation_latency_ms"],
        )
        _safe_scan()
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
        id="propagate-and-screen-live-orbits",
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
