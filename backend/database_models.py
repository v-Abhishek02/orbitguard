"""SQLAlchemy table definitions for ORBITGUARD Phases 4 and 5."""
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
from sqlalchemy import Text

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


# ---------------------------------------------------------------------------
# Phase 5 mission-control identity, workflow, audit, and notification tables.
# Supabase Auth remains the identity provider; these tables store application
# profiles and operational records linked by the Auth user UUID string.
# ---------------------------------------------------------------------------
operator_profiles = Table(
    "operator_profiles", metadata,
    Column("user_id", String(64), primary_key=True),
    Column("email", String(320), nullable=False, unique=True),
    Column("display_name", String(120), nullable=False),
    Column("callsign", String(40)),
    Column("role", String(32), nullable=False, server_default="GUEST"),
    Column("is_active", Boolean, nullable=False, server_default="true"),
    Column("last_seen_at", DateTime(timezone=True)),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()),
)
Index("ix_operator_profiles_role", operator_profiles.c.role)

mission_sessions = Table(
    "mission_sessions", metadata,
    Column("session_id", String(64), primary_key=True),
    Column("user_id", String(64), nullable=False),
    Column("started_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("ended_at", DateTime(timezone=True)),
    Column("status", String(24), nullable=False, server_default="ACTIVE"),
    Column("client_information", JSON),
)
Index("ix_mission_sessions_user_started", mission_sessions.c.user_id, mission_sessions.c.started_at.desc())

event_assignments = Table(
    "event_assignments", metadata,
    Column("assignment_id", String(64), primary_key=True),
    Column("event_id", String(64), nullable=False),
    Column("assigned_to", String(64), nullable=False),
    Column("assigned_by", String(64), nullable=False),
    Column("priority", String(16), nullable=False, server_default="NORMAL"),
    Column("status", String(24), nullable=False, server_default="ACTIVE"),
    Column("assigned_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("completed_at", DateTime(timezone=True)),
)
Index("ix_event_assignments_event", event_assignments.c.event_id, event_assignments.c.assigned_at.desc())
Index("ix_event_assignments_operator", event_assignments.c.assigned_to, event_assignments.c.status)

operator_activities = Table(
    "operator_activities", metadata,
    Column("activity_id", String(64), primary_key=True),
    Column("event_id", String(64)),
    Column("operator_id", String(64), nullable=False),
    Column("activity_type", String(48), nullable=False),
    Column("old_value", JSON),
    Column("new_value", JSON),
    Column("description", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)
Index("ix_operator_activities_event_created", operator_activities.c.event_id, operator_activities.c.created_at.desc())
Index("ix_operator_activities_operator_created", operator_activities.c.operator_id, operator_activities.c.created_at.desc())

event_notes = Table(
    "event_notes", metadata,
    Column("note_id", String(64), primary_key=True),
    Column("event_id", String(64), nullable=False),
    Column("author_id", String(64), nullable=False),
    Column("content", Text, nullable=False),
    Column("note_type", String(24), nullable=False, server_default="OPERATIONAL"),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()),
)
Index("ix_event_notes_event_created", event_notes.c.event_id, event_notes.c.created_at.desc())

notifications = Table(
    "notifications", metadata,
    Column("notification_id", String(64), primary_key=True),
    Column("recipient_id", String(64), nullable=False),
    Column("category", String(32), nullable=False),
    Column("severity", String(16), nullable=False, server_default="INFO"),
    Column("title", String(160), nullable=False),
    Column("message", Text, nullable=False),
    Column("event_id", String(64)),
    Column("is_read", Boolean, nullable=False, server_default="false"),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("read_at", DateTime(timezone=True)),
)
Index("ix_notifications_recipient_read_created", notifications.c.recipient_id, notifications.c.is_read, notifications.c.created_at.desc())

# ---------------------------------------------------------------------------
# Phase 7A AI model governance and prediction audit tables.
# ---------------------------------------------------------------------------
ai_model_registry = Table(
    "ai_model_registry", metadata,
    Column("model_id", String(64), primary_key=True),
    # Column("model_name", String(120), nullable=False),
    # Column("model_version", String(64), nullable=False),
    # Column("model_type", String(48), nullable=False),
    # Column("artifact_path", Text, nullable=False),
    Column("model_name", String(160), nullable=False),
    Column("model_version", String(200), nullable=False),
    Column("model_type", String(80), nullable=False),
    Column("artifact_path", Text, nullable=False),
    Column("feature_schema_version", String(160), nullable=False),
    Column("status", String(40), nullable=False),

    # Column("feature_schema_version", String(64), nullable=False),
    Column("input_shape", JSON, nullable=False),
    Column("metrics", JSON, nullable=False),
    Column("training_metadata", JSON, nullable=False),
    # Column("status", String(24), nullable=False, server_default="REGISTERED"),
    Column("is_active", Boolean, nullable=False, server_default="false"),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("activated_at", DateTime(timezone=True)),
    UniqueConstraint("model_name", "model_version", name="uq_ai_model_name_version"),
)
Index("ix_ai_model_registry_active", ai_model_registry.c.is_active, ai_model_registry.c.activated_at.desc())

ai_predictions = Table(
    "ai_predictions", metadata,
    Column("prediction_id", String(64), primary_key=True),
    Column("event_id", String(64), nullable=False),
    Column("model_id", String(64), nullable=False),
    Column("predicted_class", String(16), nullable=False),
    Column("probabilities", JSON, nullable=False),
    Column("confidence", Float, nullable=False),
    Column("uncertainty", Float),
    Column("explanation", JSON),
    Column("input_quality", JSON),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)
Index("ix_ai_predictions_event_created", ai_predictions.c.event_id, ai_predictions.c.created_at.desc())
