"""Database connection management for ORBITGUARD Phase 4."""
from __future__ import annotations

import logging
import threading
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from backend.config import settings

LOGGER = logging.getLogger(__name__)


class DatabaseManager:
    """Lazily creates and verifies the PostgreSQL connection pool."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._engine: Engine | None = None
        self._last_error: str | None = None

    @property
    def enabled(self) -> bool:
        return settings.database_enabled and bool(settings.database_url)

    def engine(self) -> Engine:
        if not self.enabled:
            raise RuntimeError("Database persistence is disabled or DATABASE_URL is missing.")
        with self._lock:
            if self._engine is None:
                database_url = settings.database_url
                if database_url.startswith("postgresql://"):
                    database_url = database_url.replace(
                        "postgresql://", "postgresql+psycopg://", 1
                    )
                self._engine = create_engine(
                    database_url,
                    pool_pre_ping=True,
                    pool_size=settings.database_pool_size,
                    max_overflow=settings.database_max_overflow,
                    pool_recycle=1800,
                    connect_args={"prepare_threshold": None},
                    future=True,
                )
            return self._engine

    def initialize(self) -> dict[str, Any]:
        if not self.enabled:
            return self.status()
        try:
            from backend.database_models import metadata

            engine = self.engine()
            metadata.create_all(engine)
            with engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            self._last_error = None
            LOGGER.info("Database schema initialized")
        except Exception as exc:  # keep live services available if DB fails
            self._last_error = str(exc)
            LOGGER.exception("Database initialization failed")
        return self.status()

    def ping(self) -> bool:
        if not self.enabled:
            return False
        try:
            with self.engine().connect() as connection:
                connection.execute(text("SELECT 1"))
            self._last_error = None
            return True
        except SQLAlchemyError as exc:
            self._last_error = str(exc)
            return False

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "configured": bool(settings.database_url),
            "connected": self.ping() if self.enabled else False,
            "provider": "Supabase PostgreSQL",
            "last_error": self._last_error,
        }

    def dispose(self) -> None:
        with self._lock:
            if self._engine is not None:
                self._engine.dispose()
                self._engine = None


database_manager = DatabaseManager()
