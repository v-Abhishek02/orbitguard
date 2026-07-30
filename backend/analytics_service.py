"""Phase 6 mission analytics for ORBITGUARD.

The service computes operational aggregates from persisted conjunction events
and Phase 5 mission records. It deliberately returns compact JSON payloads so
that the live globe remains responsive while analytics panels are open.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from math import sqrt
from typing import Any

from sqlalchemy import and_, desc, or_, select

from backend.conjunction_service import conjunction_service
from backend.database import database_manager
from backend.database_models import (
    conjunction_events,
    event_assignments,
    operator_activities,
    operator_profiles,
)
from backend.database_service import database_service
from backend.orbit_service import orbit_service
from backend.websocket_manager import websocket_manager
from backend.ai_service import ai_service

EARTH_RADIUS_KM = 6371.0


def _iso(value: Any) -> Any:
    return value.isoformat() if hasattr(value, "isoformat") else value


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _hour_bucket(dt: datetime, hours: int) -> str:
    if hours <= 48:
        return dt.replace(minute=0, second=0, microsecond=0).isoformat()
    return dt.replace(hour=0, minute=0, second=0, microsecond=0).date().isoformat()


def _altitude_band(payload: dict[str, Any] | None) -> str:
    """Estimate an altitude band from the persisted conjunction midpoint."""
    midpoint = (payload or {}).get("midpoint") or {}
    x = _safe_float(midpoint.get("x_km"), float("nan"))
    y = _safe_float(midpoint.get("y_km"), float("nan"))
    z = _safe_float(midpoint.get("z_km"), float("nan"))
    if any(v != v for v in (x, y, z)):
        return "UNKNOWN"
    altitude = max(0.0, sqrt(x * x + y * y + z * z) - EARTH_RADIUS_KM)
    if altitude < 300:
        return "150–300 km"
    if altitude < 500:
        return "300–500 km"
    if altitude < 800:
        return "500–800 km"
    if altitude < 1200:
        return "800–1,200 km"
    if altitude < 2100:
        return "1,200–2,100 km"
    return ">2,100 km"


class AnalyticsService:
    def snapshot(self, hours: int = 24) -> dict[str, Any]:
        hours = max(1, min(int(hours), 720))
        now = datetime.now(timezone.utc)
        since = now - timedelta(hours=hours)

        if not database_manager.enabled:
            return self._empty(hours, since, "Database persistence is disabled.")

        query = (
            select(conjunction_events)
            .where(conjunction_events.c.assessment_epoch_utc >= since)
            .order_by(desc(conjunction_events.c.assessment_epoch_utc))
            .limit(20000)
        )
        with database_manager.engine().connect() as connection:
            rows = connection.execute(query).mappings().all()

        risk_counts = Counter()
        status_counts = Counter()
        object_types = Counter()
        altitude_bands = Counter()
        trend: dict[str, Counter] = defaultdict(Counter)
        object_frequency = Counter()
        miss_values: list[float] = []
        velocity_values: list[float] = []
        open_high = 0

        for row in rows:
            risk = str(row.get("risk") or "UNKNOWN").upper()
            status = str(row.get("status") or "OPEN").upper()
            risk_counts[risk] += 1
            status_counts[status] += 1
            if risk == "HIGH" and status not in {"RESOLVED", "DISMISSED", "ARCHIVED"}:
                open_high += 1

            epoch = row["assessment_epoch_utc"]
            if epoch.tzinfo is None:
                epoch = epoch.replace(tzinfo=timezone.utc)
            bucket = _hour_bucket(epoch, hours)
            trend[bucket][risk] += 1

            for prefix in ("object1", "object2"):
                obj_type = str(row.get(f"{prefix}_type") or "UNKNOWN").upper()
                object_types[obj_type] += 1
                norad = row.get(f"{prefix}_norad_id")
                name = row.get(f"{prefix}_name") or f"NORAD {norad}"
                object_frequency[(str(norad), str(name), obj_type)] += 1

            altitude_bands[_altitude_band(row.get("payload"))] += 1
            miss_values.append(_safe_float(row.get("miss_distance_km")))
            velocity_values.append(_safe_float(row.get("relative_velocity_km_s")))

        trend_rows = [
            {
                "bucket": bucket,
                "high": counts.get("HIGH", 0),
                "medium": counts.get("MED", 0) + counts.get("MEDIUM", 0),
                "low": counts.get("LOW", 0),
                "total": sum(counts.values()),
            }
            for bucket, counts in sorted(trend.items())
        ]
        top_objects = [
            {"norad_id": key[0], "name": key[1], "object_type": key[2], "events": count}
            for key, count in object_frequency.most_common(10)
        ]

        workflow = self._workflow_metrics(since)
        return {
            "generated_at_utc": now.isoformat(),
            "window_hours": hours,
            "since_utc": since.isoformat(),
            "records_analyzed": len(rows),
            "summary": {
                "total_events": len(rows),
                "high": risk_counts.get("HIGH", 0),
                "medium": risk_counts.get("MED", 0) + risk_counts.get("MEDIUM", 0),
                "low": risk_counts.get("LOW", 0),
                "open_high": open_high,
                "average_miss_distance_km": round(sum(miss_values) / len(miss_values), 3) if miss_values else 0,
                "minimum_miss_distance_km": round(min(miss_values), 3) if miss_values else 0,
                "average_relative_velocity_km_s": round(sum(velocity_values) / len(velocity_values), 3) if velocity_values else 0,
            },
            "risk_distribution": [
                {"label": "HIGH", "value": risk_counts.get("HIGH", 0)},
                {"label": "MED", "value": risk_counts.get("MED", 0) + risk_counts.get("MEDIUM", 0)},
                {"label": "LOW", "value": risk_counts.get("LOW", 0)},
            ],
            "status_distribution": [
                {"label": key, "value": value}
                for key, value in status_counts.most_common()
            ],
            "object_type_distribution": [
                {"label": key, "value": value}
                for key, value in object_types.most_common()
            ],
            "altitude_band_distribution": [
                {"label": key, "value": altitude_bands.get(key, 0)}
                for key in ("150–300 km", "300–500 km", "500–800 km", "800–1,200 km", "1,200–2,100 km", ">2,100 km", "UNKNOWN")
                if altitude_bands.get(key, 0)
            ],
            "event_trend": trend_rows,
            "top_objects": top_objects,
            "workflow": workflow,
        }

    def _workflow_metrics(self, since: datetime) -> dict[str, Any]:
        with database_manager.engine().connect() as connection:
            activity_rows = connection.execute(
                select(operator_activities).where(operator_activities.c.created_at >= since)
            ).mappings().all()
            assignment_rows = connection.execute(
                select(event_assignments).where(event_assignments.c.assigned_at >= since)
            ).mappings().all()
            profile_rows = connection.execute(select(operator_profiles)).mappings().all()

        by_operator = Counter()
        activity_types = Counter()
        acknowledged = 0
        resolved = 0
        for row in activity_rows:
            operator_id = str(row.get("operator_id") or "UNKNOWN")
            by_operator[operator_id] += 1
            kind = str(row.get("activity_type") or "UNKNOWN")
            activity_types[kind] += 1
            if kind == "EVENT_ACKNOWLEDGED":
                acknowledged += 1
            if kind in {"EVENT_RESOLVED", "STATUS_CHANGED"} and "RESOLVED" in str(row.get("new_value") or ""):
                resolved += 1

        names = {
            str(row["user_id"]): row.get("callsign") or row.get("display_name") or row.get("email")
            for row in profile_rows
        }
        workload = [
            {"operator_id": operator_id, "operator": names.get(operator_id, operator_id[:8]), "activities": count}
            for operator_id, count in by_operator.most_common(10)
        ]
        return {
            "activities": len(activity_rows),
            "assignments": len(assignment_rows),
            "acknowledgements": acknowledged,
            "resolved_actions": resolved,
            "active_assignments": sum(1 for row in assignment_rows if str(row.get("status") or "ACTIVE").upper() == "ACTIVE"),
            "activity_types": [{"label": k, "value": v} for k, v in activity_types.most_common(10)],
            "operator_workload": workload,
        }

    def system_status(self) -> dict[str, Any]:
        orbit = orbit_service.status()
        conjunction = conjunction_service.status()
        database = database_service.status()
        ws = websocket_manager.stats_snapshot()
        return {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "spacetrack": {
                "ok": bool(orbit.get("ready")),
                "label": "ONLINE" if orbit.get("ready") else "OFFLINE",
                "last_update_utc": orbit.get("last_tle_refresh_utc") or orbit.get("last_propagation_utc"),
            },
            "propagator": {
                "ok": bool(orbit.get("ready")),
                "label": "ACTIVE" if orbit.get("ready") else "OFFLINE",
                "objects": orbit.get("object_count") or orbit.get("objects_propagated") or 0,
            },
            "kdtree": {
                "ok": bool(conjunction.get("ready")),
                "label": "ACTIVE" if conjunction.get("ready") else "OFFLINE",
                "events": conjunction.get("event_count", 0),
                "latency_ms": conjunction.get("scan_latency_ms"),
            },
            "database": {
                "ok": bool(database.get("connected")),
                "label": "CONNECTED" if database.get("connected") else "OFFLINE",
                "last_persist_utc": database.get("last_persist_utc"),
            },
            "websocket": {
                "ok": True,
                "label": "ONLINE",
                "connections": ws.get("connected_clients", 0),
            },
            "ai": {"ok": ai_service.status()["inference_ready"], "label": ai_service.status()["label"], "phase": "7A"},
        }

    @staticmethod
    def _empty(hours: int, since: datetime, error: str) -> dict[str, Any]:
        return {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "window_hours": hours,
            "since_utc": since.isoformat(),
            "records_analyzed": 0,
            "error": error,
            "summary": {"total_events": 0, "high": 0, "medium": 0, "low": 0, "open_high": 0, "average_miss_distance_km": 0, "minimum_miss_distance_km": 0, "average_relative_velocity_km_s": 0},
            "risk_distribution": [], "status_distribution": [], "object_type_distribution": [],
            "altitude_band_distribution": [], "event_trend": [], "top_objects": [],
            "workflow": {"activities": 0, "assignments": 0, "acknowledgements": 0, "resolved_actions": 0, "active_assignments": 0, "activity_types": [], "operator_workload": []},
        }


analytics_service = AnalyticsService()
