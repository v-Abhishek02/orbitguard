"""Schemas and constants for ORBITGUARD Phase 9B mission timelines."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


TIMELINE_STAGES = (
    "DETECTION",
    "SCREENING",
    "CNN_ASSESSMENT",
    "GNN_ASSESSMENT",
    "PINN_ASSESSMENT",
    "PPO_RECOMMENDATION",
    "SAFETY_SHIELD",
    "MISSION_CONFIDENCE",
    "OPERATOR_RECOMMENDATION",
)


@dataclass(frozen=True)
class TimelineEntry:
    ordinal: int
    stage: str
    status: str
    timestamp_utc: str | None
    timestamp_source: str
    title: str
    summary: str
    evidence: dict[str, Any] = field(default_factory=dict)
    operationally_approved: bool = False
    requires_operator_action: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
