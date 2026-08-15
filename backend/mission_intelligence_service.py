"""Mission Intelligence aggregation for ORBITGUARD Phase 9B Checkpoint 1."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from backend.mission_report_templates import mission_report_templates


SEVERITY_ORDER = {"CRITICAL": 0, "WARNING": 1, "CAUTION": 2, "INFO": 3}


class MissionIntelligenceService:
    """Convert a governed XAI package into dashboard-ready mission intelligence."""

    def status(self) -> dict[str, Any]:
        return {
            "phase": "9B",
            "checkpoint": 1,
            "label": "MISSION_INTELLIGENCE_CORE_READY",
            "schema_version": "orbitguard-mission-intelligence-v1",
            "capabilities": [
                "EXECUTIVE_SUMMARY",
                "AI_FINDINGS",
                "RISK_DRIVERS",
                "MANEUVER_ASSESSMENT",
                "GOVERNANCE_SUMMARY",
                "OPERATOR_ACTION",
            ],
            "operator_approval_required": True,
            "autonomous_maneuver_execution": False,
        }

    def build(self, explanation: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(explanation, Mapping):
            raise TypeError("explanation must be a mapping")
        event_id = str(explanation.get("event_id") or "").strip()
        if not event_id:
            raise ValueError("A governed explanation with a non-empty event_id is required.")

        source_event = self._mapping(explanation.get("source_event"))
        components = self._mapping(explanation.get("components"))
        limitations = [str(item) for item in self._sequence(explanation.get("limitations"))]
        risk = str(explanation.get("risk") or source_event.get("screening_risk") or "UNDETERMINED").upper()
        decision = str(explanation.get("mission_decision") or "ESCALATE_TO_OPERATOR")

        findings = {
            name.upper(): self._finding(name, self._mapping(components.get(name)))
            for name in ("cnn", "gnn", "pinn", "ppo")
        }
        drivers = self._rank_drivers(explanation.get("main_drivers"))
        maneuver = mission_report_templates.maneuver_assessment(explanation)
        recommended_action = self._operator_action(
            risk=risk,
            decision=decision,
            confidence=explanation.get("mission_confidence"),
            findings=findings,
            maneuver=maneuver,
        )

        return {
            "schema_version": "orbitguard-mission-intelligence-v1",
            "event_id": event_id,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "headline": mission_report_templates.headline(risk),
            "brief": mission_report_templates.brief(explanation),
            "executive_summary": mission_report_templates.executive_summary(explanation),
            "risk": risk,
            "mission_confidence": explanation.get("mission_confidence"),
            "mission_decision": decision,
            "encounter": {
                "assessment_epoch_utc": source_event.get("assessment_epoch_utc"),
                "screening_risk": source_event.get("screening_risk"),
                "miss_distance_km": source_event.get("miss_distance_km"),
                "relative_velocity_km_s": source_event.get("relative_velocity_km_s"),
                "object1": self._mapping(source_event.get("object1")),
                "object2": self._mapping(source_event.get("object2")),
            },
            "ai_findings": findings,
            "risk_drivers": drivers,
            "maneuver_assessment": maneuver,
            "model_agreement": explanation.get("model_agreement") or "INSUFFICIENT_EVIDENCE",
            "limitations": limitations,
            "recommended_operator_action": recommended_action,
            "governance": {
                "operator_approval_required": True,
                "autonomous_maneuver_execution": False,
                "disclaimer": mission_report_templates.governance_disclaimer(explanation),
                "source_governance": self._mapping(explanation.get("governance")),
            },
            "source_xai_schema_version": explanation.get("schema_version"),
        }

    @staticmethod
    def _finding(name: str, component: Mapping[str, Any]) -> dict[str, Any]:
        status = str(component.get("status") or "NOT_AVAILABLE")
        return {
            "model": name.upper(),
            "model_family": component.get("model_family"),
            "status": status,
            "available": status in {"AVAILABLE", "RESEARCH_BASELINE"},
            "summary": component.get("summary") or f"{name.upper()} evidence is unavailable.",
            "prediction": component.get("prediction"),
            "confidence": component.get("confidence"),
            "operationally_approved": bool(component.get("operationally_approved")),
            "warnings": list(component.get("warnings") or []),
        }

    @staticmethod
    def _rank_drivers(raw: Any, *, limit: int = 8) -> list[dict[str, Any]]:
        items = [dict(item) for item in MissionIntelligenceService._sequence(raw) if isinstance(item, Mapping)]
        items.sort(
            key=lambda item: (
                SEVERITY_ORDER.get(str(item.get("severity") or "INFO").upper(), 9),
                -abs(float(item.get("contribution") or 0.0)),
            )
        )
        return items[:limit]

    @staticmethod
    def _operator_action(
        *,
        risk: str,
        decision: str,
        confidence: Any,
        findings: Mapping[str, Mapping[str, Any]],
        maneuver: Mapping[str, Any],
    ) -> dict[str, Any]:
        missing_operational_evidence = [
            name
            for name, finding in findings.items()
            if name in {"CNN", "GNN", "PINN"} and not finding.get("available")
        ]
        reasons: list[str] = []
        if risk == "HIGH":
            priority = "IMMEDIATE"
            action = "ESCALATE_AND_MONITOR"
            reasons.append("The event is classified or screened as HIGH risk.")
        elif risk in {"MED", "MEDIUM"}:
            priority = "HIGH"
            action = "MONITOR_AND_REVIEW"
            reasons.append("The event requires continued monitoring and operator review.")
        else:
            priority = "NORMAL"
            action = "CONTINUE_MONITORING"
            reasons.append("No governed evidence currently supports immediate maneuver authority.")

        if missing_operational_evidence:
            reasons.append("Missing or incomplete evidence: " + ", ".join(missing_operational_evidence) + ".")
        if confidence is None:
            reasons.append("Mission confidence is unavailable.")
        if maneuver.get("available") and not maneuver.get("operationally_approved"):
            reasons.append("The maneuver candidate is research-only and cannot be executed autonomously.")

        return {
            "priority": priority,
            "action": action,
            "source_decision": decision,
            "reasons": reasons,
            "requires_operator_acknowledgement": True,
            "maneuver_authorized": False,
        }

    @staticmethod
    def _mapping(value: Any) -> dict[str, Any]:
        return dict(value) if isinstance(value, Mapping) else {}

    @staticmethod
    def _sequence(value: Any) -> Sequence[Any]:
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            return value
        return ()


mission_intelligence_service = MissionIntelligenceService()
