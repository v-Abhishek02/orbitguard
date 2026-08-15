"""Immutable snapshot models for ORBITGUARD Phase 9C mission replay."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


REPLAY_SCHEMA_VERSION = "orbitguard-mission-replay-v1"


@dataclass(frozen=True)
class ReplaySnapshot:
    """Evidence captured at one governed mission-decision instant."""

    event_id: str
    conjunction: dict[str, Any]
    xai: dict[str, Any]
    mission_intelligence: dict[str, Any]
    timeline: dict[str, Any]
    model_versions: dict[str, Any] = field(default_factory=dict)
    operator_status: dict[str, Any] = field(default_factory=dict)
    governance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReplayRecord:
    """Persistent replay record with immutable evidence and mutable usage metadata."""

    replay_id: str
    event_id: str
    captured_at_utc: str
    immutable_hash: str
    snapshot: dict[str, Any]
    replay_count: int = 0
    last_replayed_at_utc: str | None = None
    schema_version: str = REPLAY_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
