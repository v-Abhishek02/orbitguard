"""Persistence service for conjunction events and selected orbit snapshots."""
from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

from sqlalchemy import and_, desc, func, insert, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from backend.config import settings
from backend.database import database_manager
from backend.database_models import conjunction_events, orbit_snapshots
from backend.orbit_service import orbit_service

LOGGER = logging.getLogger(__name__)


def _parse_datetime(value: str | datetime | None) -> datetime:
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc)
    if not value:
        return datetime.now(timezone.utc)
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(timezone.utc)


def _pair_key(event: dict[str, Any]) -> str:
    a = int(event["object1"]["norad_id"])
    b = int(event["object2"]["norad_id"])
    return f"{min(a, b)}:{max(a, b)}"


class DatabaseService:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._last_snapshot_utc: datetime | None = None
        self._status: dict[str, Any] = {
            "last_persist_utc": None,
            "last_snapshot_utc": None,
            "last_events_written": 0,
            "last_snapshots_written": 0,
            "last_error": None,
        }

    def status(self) -> dict[str, Any]:
        return {**database_manager.status(), **self._status}

    def persist_scan(self, events: list[dict[str, Any]]) -> dict[str, Any]:
        if not database_manager.enabled:
            return self.status()
        try:
            events_written = self._persist_events(events)
            snapshot_written = 0
            now = datetime.now(timezone.utc)
            if (
                self._last_snapshot_utc is None
                or now - self._last_snapshot_utc
                >= timedelta(seconds=settings.database_snapshot_interval_seconds)
            ):
                snapshot_written = self._persist_participant_snapshots(events)
                self._last_snapshot_utc = now
                self._status["last_snapshot_utc"] = now.isoformat()
            self._status.update(
                {
                    "last_persist_utc": now.isoformat(),
                    "last_events_written": events_written,
                    "last_snapshots_written": snapshot_written,
                    "last_error": None,
                }
            )
        except Exception as exc:
            self._status["last_error"] = str(exc)
            LOGGER.exception("Phase 4 persistence failed; live pipeline remains active")
        return self.status()

    def _persist_events(self, events: list[dict[str, Any]]) -> int:
        allowed = {risk.strip().upper() for risk in settings.database_persist_risks}
        selected = [event for event in events if event.get("risk") in allowed]
        selected = selected[: settings.database_max_events_per_scan]
        if not selected:
            return 0

        # Avoid storing the same object pair on every 30-second scan. A new
        # record is allowed after the configurable cooldown window.
        cutoff = datetime.now(timezone.utc) - timedelta(
            seconds=settings.database_event_cooldown_seconds
        )
        pair_keys = {_pair_key(event) for event in selected}
        recent_query = select(conjunction_events.c.pair_key).where(
            and_(
                conjunction_events.c.pair_key.in_(pair_keys),
                conjunction_events.c.assessment_epoch_utc >= cutoff,
            )
        )
        with database_manager.engine().connect() as connection:
            recent_pairs = {row.pair_key for row in connection.execute(recent_query)}
        selected = [event for event in selected if _pair_key(event) not in recent_pairs]
        if not selected:
            return 0

        rows = []
        for event in selected:
            rows.append(
                {
                    "event_id": event["event_id"],
                    "pair_key": _pair_key(event),
                    "assessment_epoch_utc": _parse_datetime(event.get("assessment_epoch_utc")),
                    "risk": event["risk"],
                    "miss_distance_km": float(event["miss_distance_km"]),
                    "relative_velocity_km_s": float(event["relative_velocity_km_s"]),
                    "object1_norad_id": int(event["object1"]["norad_id"]),
                    "object1_name": event["object1"].get("name"),
                    "object1_type": event["object1"].get("object_type"),
                    "object2_norad_id": int(event["object2"]["norad_id"]),
                    "object2_name": event["object2"].get("name"),
                    "object2_type": event["object2"].get("object_type"),
                    "screening_method": event.get("screening_method", "instantaneous_3d_kdtree"),
                    "payload": event,
                }
            )

        statement = pg_insert(conjunction_events).values(rows)
        statement = statement.on_conflict_do_update(
            index_elements=[conjunction_events.c.event_id],
            set_={
                "risk": statement.excluded.risk,
                "miss_distance_km": statement.excluded.miss_distance_km,
                "relative_velocity_km_s": statement.excluded.relative_velocity_km_s,
                "payload": statement.excluded.payload,
                "updated_at": func.now(),
            },
        )
        with database_manager.engine().begin() as connection:
            result = connection.execute(statement)
        return int(result.rowcount or 0)

    def _persist_participant_snapshots(self, events: list[dict[str, Any]]) -> int:
        participant_ids: set[int] = set()
        allowed = {risk.strip().upper() for risk in settings.database_persist_risks}
        selected_events = [event for event in events if event.get("risk") in allowed]
        for event in selected_events[: settings.database_max_events_per_scan]:
            participant_ids.add(int(event["object1"]["norad_id"]))
            participant_ids.add(int(event["object2"]["norad_id"]))
        participant_ids.update(settings.database_watch_norad_ids)
        if not participant_ids:
            return 0

        states = {
            int(item["norad_id"]): item
            for item in orbit_service.get_all_objects()
            if int(item.get("norad_id", -1)) in participant_ids
        }
        epoch = _parse_datetime(orbit_service.status().get("last_propagation_utc"))
        rows = []
        for norad_id, item in states.items():
            values = [item.get(k) for k in ("x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s")]
            if any(value is None for value in values):
                continue
            rows.append(
                {
                    "norad_id": norad_id,
                    "object_name": item.get("name"),
                    "object_type": item.get("object_type"),
                    "epoch_utc": epoch,
                    "x_km": float(item["x_km"]),
                    "y_km": float(item["y_km"]),
                    "z_km": float(item["z_km"]),
                    "vx_km_s": float(item["vx_km_s"]),
                    "vy_km_s": float(item["vy_km_s"]),
                    "vz_km_s": float(item["vz_km_s"]),
                }
            )
        if not rows:
            return 0

        statement = pg_insert(orbit_snapshots).values(rows)
        statement = statement.on_conflict_do_nothing(
            index_elements=[orbit_snapshots.c.norad_id, orbit_snapshots.c.epoch_utc]
        )
        with database_manager.engine().begin() as connection:
            result = connection.execute(statement)
        return int(result.rowcount or 0)

    def list_events(
        self,
        *,
        risk: str | None = None,
        norad_id: int | None = None,
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
        since_utc: datetime | None = None,
    ) -> list[dict[str, Any]]:
        query = select(conjunction_events)
        conditions = []
        if risk:
            conditions.append(conjunction_events.c.risk == risk.upper())
        if status:
            conditions.append(conjunction_events.c.status == status.upper())
        if norad_id is not None:
            conditions.append(
                or_(
                    conjunction_events.c.object1_norad_id == norad_id,
                    conjunction_events.c.object2_norad_id == norad_id,
                )
            )
        if since_utc is not None:
            conditions.append(conjunction_events.c.assessment_epoch_utc >= since_utc)
        if conditions:
            query = query.where(and_(*conditions))
        query = query.order_by(desc(conjunction_events.c.assessment_epoch_utc)).limit(limit).offset(offset)
        with database_manager.engine().connect() as connection:
            rows = connection.execute(query).mappings().all()
        return [self._serialize_row(row) for row in rows]

    def get_event(self, event_id: str) -> dict[str, Any] | None:
        query = select(conjunction_events).where(conjunction_events.c.event_id == event_id)
        with database_manager.engine().connect() as connection:
            row = connection.execute(query).mappings().first()
        return self._serialize_row(row) if row else None

    def update_event(
        self,
        event_id: str,
        *,
        status: str | None = None,
        acknowledged: bool | None = None,
        operator_notes: str | None = None,
    ) -> dict[str, Any] | None:
        values: dict[str, Any] = {"updated_at": func.now()}
        if status is not None:
            values["status"] = status.upper()
        if acknowledged is not None:
            values["acknowledged"] = acknowledged
        if operator_notes is not None:
            values["operator_notes"] = operator_notes
        with database_manager.engine().begin() as connection:
            connection.execute(
                update(conjunction_events)
                .where(conjunction_events.c.event_id == event_id)
                .values(**values)
            )
        return self.get_event(event_id)

    def event_statistics(self, hours: int = 24) -> dict[str, Any]:
        since = datetime.now(timezone.utc) - timedelta(hours=hours)
        query = (
            select(conjunction_events.c.risk, func.count().label("count"))
            .where(conjunction_events.c.assessment_epoch_utc >= since)
            .group_by(conjunction_events.c.risk)
        )
        total_query = select(func.count()).select_from(conjunction_events).where(
            conjunction_events.c.assessment_epoch_utc >= since
        )
        with database_manager.engine().connect() as connection:
            counts = {row.risk: int(row.count) for row in connection.execute(query)}
            total = int(connection.execute(total_query).scalar_one())
        return {
            "window_hours": hours,
            "since_utc": since.isoformat(),
            "total": total,
            "high": counts.get("HIGH", 0),
            "medium": counts.get("MED", 0),
            "low": counts.get("LOW", 0),
        }

    def orbit_history(self, norad_id: int, limit: int = 500) -> list[dict[str, Any]]:
        query = (
            select(orbit_snapshots)
            .where(orbit_snapshots.c.norad_id == norad_id)
            .order_by(desc(orbit_snapshots.c.epoch_utc))
            .limit(limit)
        )
        with database_manager.engine().connect() as connection:
            rows = connection.execute(query).mappings().all()
        return [self._serialize_row(row) for row in rows]

    @staticmethod
    def _serialize_row(row: Any) -> dict[str, Any]:
        output = dict(row)
        for key, value in list(output.items()):
            if isinstance(value, datetime):
                output[key] = value.isoformat()
        return output


database_service = DatabaseService()
