"""Decision timeline and replay foundation for ORBITGUARD Phase 9B."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping

from backend.mission_timeline_models import TIMELINE_STAGES, TimelineEntry


class MissionTimelineService:
    """Build a deterministic timeline from Mission Intelligence output.

    This layer never invokes an AI model. It only translates already-governed
    Mission Intelligence evidence into an ordered replay contract.
    """

    def status(self) -> dict[str, Any]:
        return {
            "phase": "9B",
            "checkpoint": 2,
            "label": "MISSION_TIMELINE_READY",
            "schema_version": "orbitguard-mission-timeline-v1",
            "stages": list(TIMELINE_STAGES),
            "operator_approval_required": True,
            "autonomous_maneuver_execution": False,
        }

    def build(self, intelligence: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(intelligence, Mapping):
            raise TypeError("intelligence must be a mapping")
        event_id = str(intelligence.get("event_id") or "").strip()
        if not event_id:
            raise ValueError("Mission Intelligence with a non-empty event_id is required.")

        encounter = self._mapping(intelligence.get("encounter"))
        findings = self._mapping(intelligence.get("ai_findings"))
        maneuver = self._mapping(intelligence.get("maneuver_assessment"))
        operator_action = self._mapping(intelligence.get("recommended_operator_action"))
        assessment_epoch = self._text(encounter.get("assessment_epoch_utc"))
        generated_at = self._text(intelligence.get("generated_at_utc")) or datetime.now(timezone.utc).isoformat()
        risk = str(intelligence.get("risk") or encounter.get("screening_risk") or "UNDETERMINED").upper()

        entries = [
            self._entry(
                1, "DETECTION", "DETECTED", assessment_epoch, "ASSESSMENT_EPOCH",
                "Conjunction candidate detected",
                self._detection_summary(encounter, risk),
                evidence={"risk": risk, "object1": encounter.get("object1"), "object2": encounter.get("object2")},
            ),
            self._entry(
                2, "SCREENING", "COMPLETE", assessment_epoch, "ASSESSMENT_EPOCH",
                "Distance-band screening completed",
                self._screening_summary(encounter),
                evidence={
                    "screening_risk": encounter.get("screening_risk"),
                    "miss_distance_km": encounter.get("miss_distance_km"),
                    "relative_velocity_km_s": encounter.get("relative_velocity_km_s"),
                },
            ),
            self._model_entry(3, "CNN_ASSESSMENT", "CNN", findings.get("CNN"), generated_at),
            self._model_entry(4, "GNN_ASSESSMENT", "GNN", findings.get("GNN"), generated_at),
            self._model_entry(5, "PINN_ASSESSMENT", "PINN", findings.get("PINN"), generated_at),
            self._ppo_entry(6, findings.get("PPO"), maneuver, generated_at),
            self._safety_entry(7, maneuver, generated_at),
            self._confidence_entry(8, intelligence, generated_at),
            self._operator_entry(9, operator_action, generated_at),
        ]

        return {
            "schema_version": "orbitguard-mission-timeline-v1",
            "event_id": event_id,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "assessment_epoch_utc": assessment_epoch,
            "risk": risk,
            "entries": [entry.to_dict() for entry in entries],
            "stage_count": len(entries),
            "completed_stage_count": sum(1 for item in entries if item.status not in {"NOT_AVAILABLE", "INSUFFICIENT_INPUT", "WITHHELD"}),
            "replay": {
                "available": True,
                "mode": "EVIDENCE_REPLAY",
                "model_execution_replayed": False,
                "description": "Replays governed evidence and decisions; it does not rerun models or authorize maneuvers.",
            },
            "governance": {
                "operator_approval_required": True,
                "autonomous_maneuver_execution": False,
                "maneuver_authorized": False,
            },
            "source_mission_intelligence_schema_version": intelligence.get("schema_version"),
        }

    def brief(self, timeline: Mapping[str, Any]) -> dict[str, Any]:
        entries = list(timeline.get("entries") or [])
        return {
            "event_id": timeline.get("event_id"),
            "risk": timeline.get("risk"),
            "stage_count": timeline.get("stage_count", len(entries)),
            "stages": [
                {
                    "ordinal": item.get("ordinal"),
                    "stage": item.get("stage"),
                    "status": item.get("status"),
                    "title": item.get("title"),
                }
                for item in entries
            ],
            "operator_approval_required": True,
            "autonomous_maneuver_execution": False,
        }

    @staticmethod
    def _entry(
        ordinal: int,
        stage: str,
        status: str,
        timestamp: str | None,
        timestamp_source: str,
        title: str,
        summary: str,
        *,
        evidence: dict[str, Any] | None = None,
        operationally_approved: bool = False,
        requires_operator_action: bool = False,
    ) -> TimelineEntry:
        return TimelineEntry(
            ordinal=ordinal,
            stage=stage,
            status=str(status or "NOT_AVAILABLE").upper(),
            timestamp_utc=timestamp,
            timestamp_source=timestamp_source,
            title=title,
            summary=summary,
            evidence=evidence or {},
            operationally_approved=bool(operationally_approved),
            requires_operator_action=bool(requires_operator_action),
        )

    def _model_entry(self, ordinal: int, stage: str, model: str, raw: Any, timestamp: str) -> TimelineEntry:
        finding = self._mapping(raw)
        status = str(finding.get("status") or "NOT_AVAILABLE").upper()
        summary = str(finding.get("summary") or f"{model} evidence is unavailable.")
        return self._entry(
            ordinal, stage, status, timestamp, "MISSION_INTELLIGENCE_GENERATED_AT",
            f"{model} assessment",
            summary,
            evidence={
                "model_family": finding.get("model_family"),
                "prediction": finding.get("prediction"),
                "confidence": finding.get("confidence"),
                "warnings": list(finding.get("warnings") or []),
            },
            operationally_approved=bool(finding.get("operationally_approved")),
        )

    def _ppo_entry(self, ordinal: int, raw: Any, maneuver: Mapping[str, Any], timestamp: str) -> TimelineEntry:
        finding = self._mapping(raw)
        status = str(finding.get("status") or "NOT_AVAILABLE").upper()
        return self._entry(
            ordinal, "PPO_RECOMMENDATION", status, timestamp, "MISSION_INTELLIGENCE_GENERATED_AT",
            "Maneuver candidate assessment",
            str(finding.get("summary") or "PPO maneuver evidence is unavailable."),
            evidence={
                "action": maneuver.get("action") or finding.get("prediction"),
                "delta_v_m_s": maneuver.get("delta_v_m_s"),
                "policy_probability": maneuver.get("policy_probability"),
                "reward": maneuver.get("reward"),
            },
            operationally_approved=bool(maneuver.get("operationally_approved")),
        )

    def _safety_entry(self, ordinal: int, maneuver: Mapping[str, Any], timestamp: str) -> TimelineEntry:
        available = bool(maneuver.get("available"))
        accepted = maneuver.get("safety_accepted")
        if not available or accepted is None:
            status = "NOT_AVAILABLE"
            summary = "No safety-shield result is available for this event."
        elif bool(accepted):
            status = "ACCEPTED"
            summary = "The safety shield accepted the research maneuver candidate; this is not maneuver authorization."
        else:
            status = "REJECTED"
            summary = "The safety shield rejected the research maneuver candidate."
        return self._entry(
            ordinal, "SAFETY_SHIELD", status, timestamp, "MISSION_INTELLIGENCE_GENERATED_AT",
            "Safety-shield evaluation",
            summary,
            evidence={"accepted": accepted, "checks": self._mapping(maneuver.get("safety_checks"))},
            operationally_approved=False,
            requires_operator_action=bool(accepted),
        )

    def _confidence_entry(self, ordinal: int, intelligence: Mapping[str, Any], timestamp: str) -> TimelineEntry:
        confidence = intelligence.get("mission_confidence")
        if confidence is None:
            status = "WITHHELD"
            summary = "Mission confidence was withheld because the governed evidence contract was incomplete."
        else:
            status = "AVAILABLE"
            summary = f"Mission confidence is {float(confidence):.2f}."
        return self._entry(
            ordinal, "MISSION_CONFIDENCE", status, timestamp, "MISSION_INTELLIGENCE_GENERATED_AT",
            "Mission-confidence evaluation",
            summary,
            evidence={"score": confidence, "decision": intelligence.get("mission_decision")},
            operationally_approved=confidence is not None,
        )

    def _operator_entry(self, ordinal: int, action: Mapping[str, Any], timestamp: str) -> TimelineEntry:
        name = str(action.get("action") or "ESCALATE_AND_MONITOR")
        priority = str(action.get("priority") or "HIGH")
        return self._entry(
            ordinal, "OPERATOR_RECOMMENDATION", "ACTION_REQUIRED", timestamp, "MISSION_INTELLIGENCE_GENERATED_AT",
            "Operator decision required",
            f"Recommended action: {name} with {priority} priority. Human acknowledgement is required.",
            evidence={
                "action": name,
                "priority": priority,
                "reasons": list(action.get("reasons") or []),
                "maneuver_authorized": False,
            },
            operationally_approved=True,
            requires_operator_action=True,
        )

    @staticmethod
    def _detection_summary(encounter: Mapping[str, Any], risk: str) -> str:
        first = MissionTimelineService._mapping(encounter.get("object1"))
        second = MissionTimelineService._mapping(encounter.get("object2"))
        name1 = first.get("name") or first.get("norad_id") or "object 1"
        name2 = second.get("name") or second.get("norad_id") or "object 2"
        return f"A {risk} screening event was detected between {name1} and {name2}."

    @staticmethod
    def _screening_summary(encounter: Mapping[str, Any]) -> str:
        distance = encounter.get("miss_distance_km")
        velocity = encounter.get("relative_velocity_km_s")
        distance_text = "unavailable" if distance is None else f"{float(distance):.3f} km"
        velocity_text = "unavailable" if velocity is None else f"{float(velocity):.3f} km/s"
        return f"Distance-band screening reported miss distance {distance_text} and relative velocity {velocity_text}."

    @staticmethod
    def _mapping(value: Any) -> dict[str, Any]:
        return dict(value) if isinstance(value, Mapping) else {}

    @staticmethod
    def _text(value: Any) -> str | None:
        text = str(value or "").strip()
        return text or None


mission_timeline_service = MissionTimelineService()
