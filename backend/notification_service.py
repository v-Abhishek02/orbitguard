"""Persistent operator notifications for ORBITGUARD mission control."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from sqlalchemy import and_, desc, insert, select, update

from backend.database import database_manager
from backend.database_models import notifications


def _serialize(row: Any) -> dict[str, Any]:
    data = dict(row)
    for key, value in list(data.items()):
        if isinstance(value, datetime):
            data[key] = value.isoformat()
    return data


class NotificationService:
    def create(self, recipient_id: str, category: str, severity: str, title: str, message: str, event_id: str | None = None) -> dict[str, Any]:
        notification_id = uuid4().hex
        with database_manager.engine().begin() as connection:
            connection.execute(insert(notifications).values(
                notification_id=notification_id, recipient_id=recipient_id,
                category=category.upper(), severity=severity.upper(), title=title,
                message=message, event_id=event_id,
            ))
        return {"notification_id": notification_id, "recipient_id": recipient_id, "category": category.upper(), "severity": severity.upper(), "title": title, "message": message, "event_id": event_id, "is_read": False}

    def list_for(self, recipient_id: str, unread_only: bool = False, limit: int = 100) -> list[dict[str, Any]]:
        conditions = [notifications.c.recipient_id == recipient_id]
        if unread_only:
            conditions.append(notifications.c.is_read.is_(False))
        query = select(notifications).where(and_(*conditions)).order_by(desc(notifications.c.created_at)).limit(limit)
        with database_manager.engine().connect() as connection:
            return [_serialize(row) for row in connection.execute(query).mappings().all()]

    def mark_read(self, recipient_id: str, notification_id: str) -> None:
        with database_manager.engine().begin() as connection:
            connection.execute(update(notifications).where(and_(notifications.c.notification_id == notification_id, notifications.c.recipient_id == recipient_id)).values(is_read=True, read_at=datetime.now(timezone.utc)))

    def mark_all_read(self, recipient_id: str) -> None:
        with database_manager.engine().begin() as connection:
            connection.execute(update(notifications).where(and_(notifications.c.recipient_id == recipient_id, notifications.c.is_read.is_(False))).values(is_read=True, read_at=datetime.now(timezone.utc)))


notification_service = NotificationService()
