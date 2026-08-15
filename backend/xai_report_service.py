"""Operator-readable mission reports for ORBITGUARD Phase 9A Checkpoint 3."""
from __future__ import annotations

from typing import Any, Mapping, Sequence


class XAIReportService:
    """Convert a governed XAI package into a concise operator report."""

    def build(self, explanation: Mapping[str, Any]) -> dict[str, Any]:
        event_id = str(explanation.get("event_id") or "")
        risk = str(explanation.get("risk") or "UNKNOWN")
        decision = str(explanation.get("mission_decision") or "OPERATOR_REVIEW_REQUIRED")
        confidence = explanation.get("mission_confidence")
        source_event = self._mapping(explanation.get("source_event"))
        components = self._mapping(explanation.get("components"))
        limitations = [str(item) for item in self._sequence(explanation.get("limitations"))]

        object1 = self._mapping(source_event.get("object1"))
        object2 = self._mapping(source_event.get("object2"))
        drivers = self._top_drivers(explanation.get("main_drivers"), limit=5)

        summary = self._summary(
            risk=risk,
            decision=decision,
            confidence=confidence,
            object1=object1,
            object2=object2,
        )

        return {
            "schema_version": "orbitguard-xai-report-v1",
            "event_id": event_id,
            "generated_at_utc": explanation.get("generated_at_utc"),
            "title": f"ORBITGUARD Mission Intelligence Report — {event_id}",
            "summary": summary,
            "risk": risk,
            "mission_confidence": confidence,
            "mission_decision": decision,
            "encounter": {
                "assessment_epoch_utc": source_event.get("assessment_epoch_utc"),
                "miss_distance_km": source_event.get("miss_distance_km"),
                "relative_velocity_km_s": source_event.get("relative_velocity_km_s"),
                "object1": object1,
                "object2": object2,
            },
            "model_findings": {
                name: self._component_finding(value)
                for name, value in components.items()
                if isinstance(value, Mapping)
            },
            "main_drivers": drivers,
            "model_agreement": explanation.get("model_agreement"),
            "limitations": limitations,
            "operator_message": explanation.get("operator_message") or "Operator review required.",
            "operator_approval_required": True,
            "autonomous_maneuver_execution": False,
        }

    @staticmethod
    def _summary(
        *,
        risk: str,
        decision: str,
        confidence: Any,
        object1: Mapping[str, Any],
        object2: Mapping[str, Any],
    ) -> str:
        name1 = object1.get("name") or object1.get("norad_id") or "Object 1"
        name2 = object2.get("name") or object2.get("norad_id") or "Object 2"
        confidence_text = (
            f" Mission confidence is {float(confidence):.1f}%."
            if isinstance(confidence, (int, float))
            else " Mission confidence is unavailable because the governed evidence contract is incomplete."
        )
        return (
            f"{risk} conjunction assessment for {name1} and {name2}. "
            f"Mission decision: {decision}.{confidence_text} "
            "Human operator approval is required before any mission action."
        )

    @staticmethod
    def _component_finding(component: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "model_family": component.get("model_family"),
            "status": component.get("status"),
            "summary": component.get("summary"),
            "prediction": component.get("prediction"),
            "confidence": component.get("confidence"),
            "operationally_approved": bool(component.get("operationally_approved")),
            "warnings": list(component.get("warnings") or []),
        }

    @staticmethod
    def _top_drivers(raw: Any, *, limit: int) -> list[dict[str, Any]]:
        items = [dict(item) for item in XAIReportService._sequence(raw) if isinstance(item, Mapping)]
        return items[:limit]

    @staticmethod
    def _mapping(value: Any) -> dict[str, Any]:
        return dict(value) if isinstance(value, Mapping) else {}

    @staticmethod
    def _sequence(value: Any) -> Sequence[Any]:
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            return value
        return ()


xai_report_service = XAIReportService()
