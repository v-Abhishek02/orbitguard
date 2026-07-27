"""Thread-safe in-memory state for Phase 1 live orbital data."""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any

from backend.config import settings
from backend.live_propagator import propagate_records
from backend.tle_fetcher import TLERecord, load_saved_records, refresh_tles

LOGGER = logging.getLogger(__name__)


class OrbitService:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tle_records: list[TLERecord] = []
        self._states: list[dict[str, Any]] = []
        self._state_by_id: dict[int, dict[str, Any]] = {}
        self._meta: dict[str, Any] = {
            "ready": False,
            "source": "spacetrack",
            "tle_count": 0,
            "object_count": 0,
            "last_tle_refresh_utc": None,
            "last_propagation_utc": None,
            "propagation_latency_ms": None,
            "last_error": None,
        }

    def initialize(self) -> None:
        cached = load_saved_records()
        records = cached

        if settings.startup_refresh:
            try:
                records = refresh_tles()
                refresh_time = datetime.now(timezone.utc).isoformat()
            except Exception as exc:
                if not cached:
                    raise
                LOGGER.exception("Startup refresh failed; using last valid Space-Track cache")
                refresh_time = None
                with self._lock:
                    self._meta["last_error"] = str(exc)
        else:
            refresh_time = None

        if not records:
            raise RuntimeError(
                "No Space-Track cache exists. Run: python -m backend.tle_fetcher"
            )

        with self._lock:
            self._tle_records = records
            self._meta["tle_count"] = len(records)
            self._meta["last_tle_refresh_utc"] = refresh_time

        self.propagate_now()

    def refresh_tles(self) -> dict[str, Any]:
        try:
            records = refresh_tles()
            with self._lock:
                self._tle_records = records
                self._meta.update({
                    "tle_count": len(records),
                    "last_tle_refresh_utc": datetime.now(timezone.utc).isoformat(),
                    "last_error": None,
                })
            self.propagate_now()
            return self.status()
        except Exception as exc:
            LOGGER.exception("TLE refresh failed")
            with self._lock:
                self._meta["last_error"] = str(exc)
            raise

    def propagate_now(self) -> dict[str, Any]:
        started = time.perf_counter()
        with self._lock:
            records = list(self._tle_records)
        if not records:
            raise RuntimeError("No TLE records are loaded.")

        states, propagation_meta = propagate_records(records)
        elapsed_ms = (time.perf_counter() - started) * 1000
        state_by_id = {int(item["norad_id"]): item for item in states}

        with self._lock:
            self._states = states
            self._state_by_id = state_by_id
            self._meta.update({
                "ready": True,
                "object_count": len(states),
                "last_propagation_utc": propagation_meta["epoch_utc"],
                "propagation_latency_ms": round(elapsed_ms, 2),
                "propagation": propagation_meta,
            })
        return self.status()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._meta)

    def get_objects(self, limit: int = 1000, offset: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(x) for x in self._states[offset: offset + limit]]

    def get_object(self, norad_id: int) -> dict[str, Any] | None:
        with self._lock:
            item = self._state_by_id.get(norad_id)
            return dict(item) if item else None

    def search(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        needle = query.strip().upper()
        with self._lock:
            results = [
                dict(item) for item in self._states
                if needle in str(item["norad_id"]) or needle in item["name"].upper()
            ]
        return results[:limit]


orbit_service = OrbitService()
