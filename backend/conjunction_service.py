"""Live conjunction screening for ORBITGUARD Phase 3.

This service performs an instantaneous 3-D proximity screen over the latest
SGP4-propagated TEME states. Distance bands are operational screening labels,
not collision probabilities and not a full covariance-based conjunction
assessment.
"""
from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import Counter, OrderedDict
from datetime import datetime, timezone
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from backend.config import settings
from backend.orbit_service import orbit_service

LOGGER = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _risk_for_distance(distance_km: float) -> str:
    if distance_km < settings.conjunction_high_km:
        return "HIGH"
    if distance_km < settings.conjunction_medium_km:
        return "MED"
    return "LOW"


def _event_id(epoch_utc: str | None, first_id: int, second_id: int) -> str:
    raw = f"{epoch_utc}|{min(first_id, second_id)}|{max(first_id, second_id)}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


class ConjunctionService:
    """Thread-safe latest conjunction-screen result store."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._events: list[dict[str, Any]] = []
        self._event_by_id: dict[str, dict[str, Any]] = {}
        # Keep a bounded cache of recently emitted events so a live event can
        # still be captured after the next scan replaces the current snapshot.
        self._recent_event_by_id: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._recent_event_limit = 20000
        self._meta: dict[str, Any] = {
            "ready": False,
            "screening_method": "instantaneous_3d_kdtree",
            "coordinate_frame": "TEME",
            "assessment_epoch_utc": None,
            "last_scan_utc": None,
            "scan_latency_ms": None,
            "objects_screened": 0,
            "candidate_pairs": 0,
            "event_count": 0,
            "high_count": 0,
            "medium_count": 0,
            "low_count": 0,
            "thresholds_km": {
                "high": settings.conjunction_high_km,
                "medium": settings.conjunction_medium_km,
                "low": settings.conjunction_low_km,
            },
            "truncated": False,
            "last_error": None,
            "disclaimer": (
                "Distance-band screening only; not a covariance-based collision "
                "probability or maneuver authorization."
            ),
        }

    def scan_now(self) -> dict[str, Any]:
        started = time.perf_counter()
        status = orbit_service.status()
        assessment_epoch = status.get("last_propagation_utc")
        states = orbit_service.get_all_objects()

        try:
            valid_states: list[dict[str, Any]] = []
            positions: list[list[float]] = []
            velocities: list[list[float]] = []

            for item in states:
                position = [item.get("x_km"), item.get("y_km"), item.get("z_km")]
                velocity = [item.get("vx_km_s"), item.get("vy_km_s"), item.get("vz_km_s")]
                if not np.isfinite(np.asarray(position, dtype=float)).all():
                    continue
                if not np.isfinite(np.asarray(velocity, dtype=float)).all():
                    continue
                valid_states.append(item)
                positions.append([float(value) for value in position])
                velocities.append([float(value) for value in velocity])

            if len(valid_states) < 2:
                raise RuntimeError("At least two valid propagated objects are required.")

            position_array = np.asarray(positions, dtype=np.float64)
            velocity_array = np.asarray(velocities, dtype=np.float64)
            tree = cKDTree(position_array)
            pair_indexes = tree.query_pairs(
                r=settings.conjunction_low_km,
                output_type="ndarray",
            )

            events: list[dict[str, Any]] = []
            for first_index, second_index in pair_indexes:
                first = valid_states[int(first_index)]
                second = valid_states[int(second_index)]
                delta_position = position_array[int(first_index)] - position_array[int(second_index)]
                delta_velocity = velocity_array[int(first_index)] - velocity_array[int(second_index)]
                miss_distance = float(np.linalg.norm(delta_position))
                relative_speed = float(np.linalg.norm(delta_velocity))
                risk = _risk_for_distance(miss_distance)
                first_id = int(first["norad_id"])
                second_id = int(second["norad_id"])
                midpoint = (
                    position_array[int(first_index)] + position_array[int(second_index)]
                ) / 2.0

                event = {
                    "event_id": _event_id(assessment_epoch, first_id, second_id),
                    "assessment_epoch_utc": assessment_epoch,
                    "risk": risk,
                    "risk_score": None,
                    "collision_probability": None,
                    "screening_method": "instantaneous_3d_kdtree",
                    "miss_distance_km": round(miss_distance, 6),
                    "relative_velocity_km_s": round(relative_speed, 6),
                    "object1": {
                        "norad_id": first_id,
                        "name": first.get("name"),
                        "object_type": first.get("object_type") or "UNKNOWN",
                        "x_km": first.get("x_km"),
                        "y_km": first.get("y_km"),
                        "z_km": first.get("z_km"),
                        "vx_km_s": first.get("vx_km_s"),
                        "vy_km_s": first.get("vy_km_s"),
                        "vz_km_s": first.get("vz_km_s"),
                    },
                    "object2": {
                        "norad_id": second_id,
                        "name": second.get("name"),
                        "object_type": second.get("object_type") or "UNKNOWN",
                        "x_km": second.get("x_km"),
                        "y_km": second.get("y_km"),
                        "z_km": second.get("z_km"),
                        "vx_km_s": second.get("vx_km_s"),
                        "vy_km_s": second.get("vy_km_s"),
                        "vz_km_s": second.get("vz_km_s"),
                    },
                    "midpoint": {
                        "x_km": round(float(midpoint[0]), 6),
                        "y_km": round(float(midpoint[1]), 6),
                        "z_km": round(float(midpoint[2]), 6),
                    },
                    "ai": {
                        "model_version": None,
                        "prediction": None,
                        "explanation": None,
                        "maneuver": None,
                    },
                }
                events.append(event)

            risk_order = {"HIGH": 0, "MED": 1, "LOW": 2}
            events.sort(
                key=lambda event: (
                    risk_order[event["risk"]],
                    event["miss_distance_km"],
                    -event["relative_velocity_km_s"],
                )
            )
            candidate_count = len(events)
            truncated = candidate_count > settings.conjunction_max_events
            events = events[: settings.conjunction_max_events]
            counts = Counter(event["risk"] for event in events)
            latency_ms = (time.perf_counter() - started) * 1000

            meta = {
                "ready": True,
                "screening_method": "instantaneous_3d_kdtree",
                "coordinate_frame": "TEME",
                "assessment_epoch_utc": assessment_epoch,
                "last_scan_utc": _utc_now_iso(),
                "scan_latency_ms": round(latency_ms, 2),
                "objects_screened": len(valid_states),
                "candidate_pairs": candidate_count,
                "event_count": len(events),
                "high_count": counts.get("HIGH", 0),
                "medium_count": counts.get("MED", 0),
                "low_count": counts.get("LOW", 0),
                "thresholds_km": {
                    "high": settings.conjunction_high_km,
                    "medium": settings.conjunction_medium_km,
                    "low": settings.conjunction_low_km,
                },
                "truncated": truncated,
                "last_error": None,
                "disclaimer": self._meta["disclaimer"],
            }
            with self._lock:
                self._events = events
                self._event_by_id = {event["event_id"]: event for event in events}

                # Preserve recent immutable event snapshots across scans.
                # This closes the race between GET /conjunctions and a later
                # PPO capture request when a new propagation/scan has already
                # produced different event IDs.
                for event in events:
                    event_id = str(event["event_id"])
                    self._recent_event_by_id[event_id] = dict(event)
                    self._recent_event_by_id.move_to_end(event_id)
                while len(self._recent_event_by_id) > self._recent_event_limit:
                    self._recent_event_by_id.popitem(last=False)

                self._meta = meta

            LOGGER.info(
                "Conjunction scan complete: %s objects, %s events in %.2f ms",
                len(valid_states), len(events), latency_ms,
            )
            return self.status()
        except Exception as exc:
            LOGGER.exception("Conjunction scan failed")
            with self._lock:
                self._meta["last_error"] = str(exc)
                self._meta["last_scan_utc"] = _utc_now_iso()
            raise

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._meta)

    def get_events(
        self,
        risk: str | None = None,
        limit: int = 500,
        offset: int = 0,
        norad_id: int | None = None,
    ) -> list[dict[str, Any]]:
        normalized_risk = risk.strip().upper() if risk else None
        if normalized_risk == "MEDIUM":
            normalized_risk = "MED"
        with self._lock:
            events = self._events
            if normalized_risk:
                events = [event for event in events if event["risk"] == normalized_risk]
            if norad_id is not None:
                events = [
                    event for event in events
                    if event["object1"]["norad_id"] == norad_id
                    or event["object2"]["norad_id"] == norad_id
                ]
            return [dict(event) for event in events[offset: offset + limit]]

    def get_event(self, event_id: str) -> dict[str, Any] | None:
        with self._lock:
            event = self._event_by_id.get(event_id)
            if event is None:
                event = self._recent_event_by_id.get(event_id)
            return dict(event) if event else None

    def recent_event_count(self) -> int:
        """Return the number of cached recent event snapshots."""
        with self._lock:
            return len(self._recent_event_by_id)

    def get_stream_snapshot(self, limit: int = 500) -> dict[str, Any]:
        with self._lock:
            return {
                "meta": dict(self._meta),
                "events": [dict(event) for event in self._events[:limit]],
            }


conjunction_service = ConjunctionService()
