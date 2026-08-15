"""Core explanation contracts for ORBITGUARD Phase 9A.

The models in this module are deliberately framework-independent.  They can be
serialized to dictionaries for FastAPI later, while remaining usable from
training scripts and tests without importing the web stack.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class ExplanationStatus(str, Enum):
    """Availability and governance state for an explanation component."""

    AVAILABLE = "AVAILABLE"
    NOT_AVAILABLE = "NOT_AVAILABLE"
    RESEARCH_BASELINE = "RESEARCH_BASELINE"
    GOVERNANCE_BLOCKED = "GOVERNANCE_BLOCKED"
    INSUFFICIENT_INPUT = "INSUFFICIENT_INPUT"
    INFERENCE_ERROR = "INFERENCE_ERROR"


class Severity(str, Enum):
    INFO = "INFO"
    CAUTION = "CAUTION"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True)
class EvidenceItem:
    """One human-readable piece of evidence supporting an explanation."""

    code: str
    label: str
    value: Any = None
    unit: str | None = None
    contribution: float | None = None
    direction: str | None = None
    severity: Severity = Severity.INFO
    source: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["severity"] = self.severity.value
        return payload


@dataclass(frozen=True)
class ModelExplanation:
    """Governed explanation emitted by one model adapter."""

    model_family: str
    status: ExplanationStatus
    summary: str
    operationally_approved: bool = False
    prediction: str | None = None
    confidence: float | None = None
    uncertainty: float | None = None
    model_id: str | None = None
    model_version: str | None = None
    evidence: tuple[EvidenceItem, ...] = ()
    warnings: tuple[str, ...] = ()
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_family": self.model_family,
            "status": self.status.value,
            "summary": self.summary,
            "operationally_approved": self.operationally_approved,
            "prediction": self.prediction,
            "confidence": self.confidence,
            "uncertainty": self.uncertainty,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "evidence": [item.to_dict() for item in self.evidence],
            "warnings": list(self.warnings),
            "raw": dict(self.raw),
        }


@dataclass(frozen=True)
class MissionExplanation:
    """Complete governed explanation package for one mission event."""

    event_id: str
    generated_at_utc: str
    risk: str | None
    mission_confidence: float | None
    mission_decision: str
    components: dict[str, ModelExplanation]
    main_drivers: tuple[EvidenceItem, ...] = ()
    model_agreement: str = "INSUFFICIENT_EVIDENCE"
    limitations: tuple[str, ...] = ()
    operator_message: str = "Operator review required."
    operator_approval_required: bool = True
    autonomous_maneuver_execution: bool = False
    schema_version: str = "orbitguard-xai-v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "event_id": self.event_id,
            "generated_at_utc": self.generated_at_utc,
            "risk": self.risk,
            "mission_confidence": self.mission_confidence,
            "mission_decision": self.mission_decision,
            "components": {
                name: explanation.to_dict()
                for name, explanation in self.components.items()
            },
            "main_drivers": [item.to_dict() for item in self.main_drivers],
            "model_agreement": self.model_agreement,
            "limitations": list(self.limitations),
            "operator_message": self.operator_message,
            "operator_approval_required": self.operator_approval_required,
            "autonomous_maneuver_execution": self.autonomous_maneuver_execution,
        }
