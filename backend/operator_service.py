"""Mission operator profiles, sessions, event workflow, notes, and audit log."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from sqlalchemy import and_, desc, insert, select, update

from backend.auth_service import AuthenticatedUser
from backend.config import settings
from backend.database import database_manager
from backend.database_models import (
    conjunction_events,
    event_assignments,
    event_notes,
    mission_sessions,
    operator_activities,
    operator_profiles,
)

ROLES = {"ADMINISTRATOR", "MISSION_DIRECTOR", "FLIGHT_OPERATOR", "RESEARCH_ANALYST", "GUEST"}
EVENT_STATUSES = {
    "OPEN", "ACKNOWLEDGED", "INVESTIGATING", "MONITORING", "ACTION_REQUIRED",
    "ESCALATED", "MANEUVER_PENDING", "MANEUVER_COMPLETED", "RESOLVED", "DISMISSED", "ARCHIVED",
}


def _serialize(row: Any) -> dict[str, Any]:
    data = dict(row)
    for key, value in list(data.items()):
        if isinstance(value, datetime):
            data[key] = value.isoformat()
    return data


class OperatorService:
    def ensure_profile(self, user: AuthenticatedUser) -> dict[str, Any]:
        engine = database_manager.engine()
        with engine.begin() as connection:
            existing = connection.execute(
                select(operator_profiles).where(operator_profiles.c.user_id == user.user_id)
            ).mappings().first()
            if existing:
                connection.execute(
                    update(operator_profiles)
                    .where(operator_profiles.c.user_id == user.user_id)
                    .values(last_seen_at=datetime.now(timezone.utc), email=user.email)
                )
            else:
                metadata = user.claims.get("user_metadata") or {}
                display_name = str(metadata.get("display_name") or metadata.get("full_name") or user.email.split("@")[0])
                role = "ADMINISTRATOR" if user.email in settings.auth_admin_emails else settings.auth_default_role
                if role not in ROLES:
                    role = "GUEST"
                connection.execute(insert(operator_profiles).values(
                    user_id=user.user_id, email=user.email, display_name=display_name,
                    callsign=str(metadata.get("callsign") or "").strip() or None,
                    role=role, last_seen_at=datetime.now(timezone.utc),
                ))
        return self.get_profile(user.user_id)

    def get_profile(self, user_id: str) -> dict[str, Any]:
        with database_manager.engine().connect() as connection:
            row = connection.execute(select(operator_profiles).where(operator_profiles.c.user_id == user_id)).mappings().first()
        if not row:
            raise LookupError("Operator profile not found.")
        return _serialize(row)

    def list_operators(self) -> list[dict[str, Any]]:
        query = select(operator_profiles).order_by(operator_profiles.c.display_name)
        with database_manager.engine().connect() as connection:
            return [_serialize(row) for row in connection.execute(query).mappings().all()]

    def set_role(self, user_id: str, role: str) -> dict[str, Any]:
        role = role.upper()
        if role not in ROLES:
            raise ValueError(f"Unsupported role: {role}")
        with database_manager.engine().begin() as connection:
            connection.execute(update(operator_profiles).where(operator_profiles.c.user_id == user_id).values(role=role))
        return self.get_profile(user_id)

    def start_session(self, operator_id: str, client_information: dict[str, Any] | None) -> dict[str, Any]:
        session_id = uuid4().hex
        with database_manager.engine().begin() as connection:
            connection.execute(insert(mission_sessions).values(
                session_id=session_id, user_id=operator_id, client_information=client_information or {},
            ))
        self.log_activity(operator_id, "SESSION_STARTED", "Mission session started.")
        return {"session_id": session_id, "status": "ACTIVE"}

    def end_session(self, operator_id: str, session_id: str) -> dict[str, Any]:
        with database_manager.engine().begin() as connection:
            connection.execute(
                update(mission_sessions)
                .where(and_(mission_sessions.c.session_id == session_id, mission_sessions.c.user_id == operator_id))
                .values(status="ENDED", ended_at=datetime.now(timezone.utc))
            )
        self.log_activity(operator_id, "SESSION_ENDED", "Mission session ended.")
        return {"session_id": session_id, "status": "ENDED"}

    def acknowledge_event(self, event_id: str, operator_id: str) -> dict[str, Any]:
        with database_manager.engine().begin() as connection:
            current = connection.execute(select(conjunction_events).where(conjunction_events.c.event_id == event_id)).mappings().first()
            if not current:
                raise LookupError("Conjunction event not found.")
            connection.execute(update(conjunction_events).where(conjunction_events.c.event_id == event_id).values(
                acknowledged=True, status="ACKNOWLEDGED",
            ))
        self.log_activity(operator_id, "EVENT_ACKNOWLEDGED", f"Event {event_id} acknowledged.", event_id, {"status": current["status"]}, {"status": "ACKNOWLEDGED"})
        return {"event_id": event_id, "status": "ACKNOWLEDGED", "acknowledged": True}

    def change_status(self, event_id: str, operator_id: str, status: str) -> dict[str, Any]:
        status = status.upper()
        if status not in EVENT_STATUSES:
            raise ValueError(f"Unsupported event status: {status}")
        with database_manager.engine().begin() as connection:
            current = connection.execute(select(conjunction_events).where(conjunction_events.c.event_id == event_id)).mappings().first()
            if not current:
                raise LookupError("Conjunction event not found.")
            connection.execute(update(conjunction_events).where(conjunction_events.c.event_id == event_id).values(status=status))
        self.log_activity(operator_id, "STATUS_CHANGED", f"Event {event_id} changed to {status}.", event_id, {"status": current["status"]}, {"status": status})
        return {"event_id": event_id, "status": status}

    def assign_event(self, event_id: str, assigned_to: str, assigned_by: str, priority: str) -> dict[str, Any]:
        self.get_profile(assigned_to)
        assignment_id = uuid4().hex
        with database_manager.engine().begin() as connection:
            connection.execute(update(event_assignments).where(and_(event_assignments.c.event_id == event_id, event_assignments.c.status == "ACTIVE")).values(status="REPLACED", completed_at=datetime.now(timezone.utc)))
            connection.execute(insert(event_assignments).values(
                assignment_id=assignment_id, event_id=event_id, assigned_to=assigned_to,
                assigned_by=assigned_by, priority=priority.upper(),
            ))
        self.log_activity(assigned_by, "EVENT_ASSIGNED", f"Event {event_id} assigned to operator {assigned_to}.", event_id, None, {"assigned_to": assigned_to, "priority": priority.upper()})
        return {"assignment_id": assignment_id, "event_id": event_id, "assigned_to": assigned_to, "priority": priority.upper()}

    def add_note(self, event_id: str, author_id: str, content: str, note_type: str = "OPERATIONAL") -> dict[str, Any]:
        content = content.strip()
        if not content:
            raise ValueError("Note content cannot be empty.")
        note_id = uuid4().hex
        with database_manager.engine().begin() as connection:
            connection.execute(insert(event_notes).values(
                note_id=note_id, event_id=event_id, author_id=author_id,
                content=content, note_type=note_type.upper(),
            ))
        self.log_activity(author_id, "NOTE_ADDED", f"Note added to event {event_id}.", event_id, None, {"note_id": note_id})
        return {"note_id": note_id, "event_id": event_id, "content": content, "note_type": note_type.upper()}

    def log_activity(self, operator_id: str, activity_type: str, description: str, event_id: str | None = None, old_value: dict | None = None, new_value: dict | None = None) -> None:
        with database_manager.engine().begin() as connection:
            connection.execute(insert(operator_activities).values(
                activity_id=uuid4().hex, event_id=event_id, operator_id=operator_id,
                activity_type=activity_type, description=description,
                old_value=old_value, new_value=new_value,
            ))

    def timeline(self, event_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        query = select(operator_activities)
        if event_id:
            query = query.where(operator_activities.c.event_id == event_id)
        query = query.order_by(desc(operator_activities.c.created_at)).limit(limit)
        with database_manager.engine().connect() as connection:
            return [_serialize(row) for row in connection.execute(query).mappings().all()]

    def notes(self, event_id: str) -> list[dict[str, Any]]:
        query = select(event_notes).where(event_notes.c.event_id == event_id).order_by(desc(event_notes.c.created_at))
        with database_manager.engine().connect() as connection:
            return [_serialize(row) for row in connection.execute(query).mappings().all()]


operator_service = OperatorService()
