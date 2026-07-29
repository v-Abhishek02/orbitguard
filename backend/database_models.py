"""SQLAlchemy table definitions for ORBITGUARD Phase 4."""
from __future__ import annotations

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    JSON,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
)
from sqlalchemy.sql import func

metadata = MetaData()

conjunction_events = Table(
    "conjunction_events",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("event_id", String(64), nullable=False, unique=True),
    Column("pair_key", String(64), nullable=False),
    Column("assessment_epoch_utc", DateTime(timezone=True), nullable=False),
    Column("detected_at_utc", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("risk", String(16), nullable=False),
    Column("miss_distance_km", Float, nullable=False),
    Column("relative_velocity_km_s", Float, nullable=False),
    Column("object1_norad_id", Integer, nullable=False),
    Column("object1_name", String(255)),
    Column("object1_type", String(64)),
    Column("object2_norad_id", Integer, nullable=False),
    Column("object2_name", String(255)),
    Column("object2_type", String(64)),
    Column("screening_method", String(64), nullable=False),
    Column("status", String(24), nullable=False, server_default="OPEN"),
    Column("acknowledged", Boolean, nullable=False, server_default="false"),
    Column("operator_notes", Text),
    Column("payload", JSON, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()),
    UniqueConstraint("event_id", name="uq_conjunction_event_id"),
)

Index("ix_conjunction_events_epoch", conjunction_events.c.assessment_epoch_utc.desc())
Index("ix_conjunction_events_risk_epoch", conjunction_events.c.risk, conjunction_events.c.assessment_epoch_utc.desc())
Index("ix_conjunction_events_pair_epoch", conjunction_events.c.pair_key, conjunction_events.c.assessment_epoch_utc.desc())
Index("ix_conjunction_events_object1", conjunction_events.c.object1_norad_id)
Index("ix_conjunction_events_object2", conjunction_events.c.object2_norad_id)

orbit_snapshots = Table(
    "orbit_snapshots",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("norad_id", Integer, nullable=False),
    Column("object_name", String(255)),
    Column("object_type", String(64)),
    Column("epoch_utc", DateTime(timezone=True), nullable=False),
    Column("x_km", Float, nullable=False),
    Column("y_km", Float, nullable=False),
    Column("z_km", Float, nullable=False),
    Column("vx_km_s", Float, nullable=False),
    Column("vy_km_s", Float, nullable=False),
    Column("vz_km_s", Float, nullable=False),
    Column("source", String(32), nullable=False, server_default="SGP4"),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    UniqueConstraint("norad_id", "epoch_utc", name="uq_orbit_snapshot_object_epoch"),
)

Index("ix_orbit_snapshots_object_epoch", orbit_snapshots.c.norad_id, orbit_snapshots.c.epoch_utc.desc())
Index("ix_orbit_snapshots_epoch", orbit_snapshots.c.epoch_utc.desc())

persistence_runs = Table(
    "persistence_runs",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("run_type", String(40), nullable=False),
    Column("started_at", DateTime(timezone=True), nullable=False),
    Column("completed_at", DateTime(timezone=True)),
    Column("records_attempted", Integer, nullable=False, server_default="0"),
    Column("records_written", Integer, nullable=False, server_default="0"),
    Column("success", Boolean, nullable=False, server_default="false"),
    Column("error", Text),
)
