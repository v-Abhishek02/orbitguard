"""Governed operator-facing wording for ORBITGUARD Phase 9B.

Templates in this module are deterministic and evidence-bound. They never add
facts that are not present in the supplied XAI explanation package.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence


RISK_HEADLINES = {
    "HIGH": "High-risk conjunction detected",
    "MED": "Medium-risk conjunction requires monitoring",
    "MEDIUM": "Medium-risk conjunction requires monitoring",
    "LOW": "Low-risk conjunction detected",
    "UNKNOWN": "Conjunction risk is undetermined",
}

DECISION_LABELS = {
    "ESCALATE_TO_OPERATOR": "Escalate to the mission operator",
    "MONITOR_AND_REVIEW": "Monitor and review",
    "CONTINUE_MONITORING": "Continue monitoring",
    "NO_ACTION": "No immediate action",
    "OPERATOR_REVIEW_REQUIRED": "Operator review required",
}


class MissionReportTemplates:
    """Render concise, evidence-bound mission intelligence text."""

    @staticmethod
    def headline(risk: Any) -> str:
        normalized = str(risk or "UNKNOWN").upper()
        return RISK_HEADLINES.get(normalized, RISK_HEADLINES["UNKNOWN"])

    @staticmethod
    def decision_label(decision: Any) -> str:
        normalized = str(decision or "OPERATOR_REVIEW_REQUIRED").upper()
        return DECISION_LABELS.get(normalized, normalized.replace("_", " ").title())

    def executive_summary(self, explanation: Mapping[str, Any]) -> str:
        source_event = self._mapping(explanation.get("source_event"))
        object1 = self._mapping(source_event.get("object1"))
        object2 = self._mapping(source_event.get("object2"))
        name1 = object1.get("name") or object1.get("norad_id") or "Object 1"
        name2 = object2.get("name") or object2.get("norad_id") or "Object 2"
        risk = str(explanation.get("risk") or source_event.get("screening_risk") or "UNDETERMINED").upper()
        decision = self.decision_label(explanation.get("mission_decision"))
        confidence = explanation.get("mission_confidence")

        parts = [
            f"{self.headline(risk)} between {name1} and {name2}.",
            self._encounter_sentence(source_event),
            self._evidence_sentence(explanation),
            f"Decision: {decision}.",
        ]
        if isinstance(confidence, (int, float)):
            parts.append(f"Governed mission confidence is {float(confidence):.1f}%.")
        else:
            parts.append("Mission confidence is withheld because the governed evidence contract is incomplete.")
        parts.append("Human operator approval is required; autonomous maneuver execution remains disabled.")
        return " ".join(part for part in parts if part)

    def brief(self, explanation: Mapping[str, Any]) -> str:
        source_event = self._mapping(explanation.get("source_event"))
        object1 = self._mapping(source_event.get("object1"))
        object2 = self._mapping(source_event.get("object2"))
        name1 = object1.get("name") or object1.get("norad_id") or "Object 1"
        name2 = object2.get("name") or object2.get("norad_id") or "Object 2"
        risk = str(explanation.get("risk") or source_event.get("screening_risk") or "UNDETERMINED").upper()
        decision = self.decision_label(explanation.get("mission_decision"))
        return (
            f"{risk} assessment for {name1} and {name2}. "
            f"{decision}. Operator approval required."
        )

    def maneuver_assessment(self, explanation: Mapping[str, Any]) -> dict[str, Any]:
        components = self._mapping(explanation.get("components"))
        ppo = self._mapping(components.get("ppo"))
        raw = self._mapping(ppo.get("raw"))
        intent = self._mapping(raw.get("intent"))
        safety = self._mapping(raw.get("safety"))
        action = ppo.get("prediction") or intent.get("name")
        delta_v = intent.get("delta_v_m_s")
        safety_accepted = safety.get("accepted")
        status = str(ppo.get("status") or "NOT_AVAILABLE")

        if not action:
            summary = "No maneuver recommendation is available for this event."
        else:
            summary = f"PPO proposed {action}"
            if isinstance(delta_v, (int, float)):
                summary += f" with delta-v {float(delta_v):.3f} m/s"
            if safety_accepted is True:
                summary += "; the safety shield accepted the candidate"
            elif safety_accepted is False:
                summary += "; the safety shield rejected the candidate"
            summary += "."

        if status != "AVAILABLE" or not bool(ppo.get("operationally_approved")):
            summary += " The recommendation remains research-only and is not operationally approved."

        return {
            "available": bool(action),
            "status": status,
            "action": action,
            "delta_v_m_s": delta_v,
            "policy_probability": ppo.get("confidence"),
            "reward": raw.get("reward"),
            "safety_accepted": safety_accepted,
            "safety_checks": dict(safety.get("checks") or {}) if isinstance(safety.get("checks"), Mapping) else {},
            "operationally_approved": bool(ppo.get("operationally_approved")),
            "summary": summary,
        }

    def governance_disclaimer(self, explanation: Mapping[str, Any]) -> str:
        limitations = [str(item) for item in self._sequence(explanation.get("limitations"))]
        if limitations:
            limitation_text = " ".join(limitations[:3])
            return (
                f"{limitation_text} Safety-shield acceptance is not maneuver authorization. "
                "A human operator remains the final decision authority."
            )
        return (
            "Safety-shield acceptance is not maneuver authorization. "
            "A human operator remains the final decision authority."
        )

    @staticmethod
    def _encounter_sentence(source_event: Mapping[str, Any]) -> str:
        miss = source_event.get("miss_distance_km")
        velocity = source_event.get("relative_velocity_km_s")
        details: list[str] = []
        if isinstance(miss, (int, float)):
            details.append(f"screening miss distance {float(miss):.3f} km")
        if isinstance(velocity, (int, float)):
            details.append(f"relative velocity {float(velocity):.3f} km/s")
        if not details:
            return "Encounter geometry details are unavailable."
        return "The screening layer reports " + " and ".join(details) + "."

    @staticmethod
    def _evidence_sentence(explanation: Mapping[str, Any]) -> str:
        components = MissionReportTemplates._mapping(explanation.get("components"))
        available: list[str] = []
        unavailable: list[str] = []
        for name in ("cnn", "gnn", "pinn", "ppo"):
            component = MissionReportTemplates._mapping(components.get(name))
            status = str(component.get("status") or "NOT_AVAILABLE")
            if status in {"AVAILABLE", "RESEARCH_BASELINE"} and component.get("summary"):
                available.append(str(component["summary"]))
            else:
                unavailable.append(name.upper())
        sentence = " ".join(available[:3])
        if unavailable:
            suffix = f" Evidence unavailable or incomplete for: {', '.join(unavailable)}."
            sentence = (sentence + suffix).strip()
        return sentence or "Model evidence is insufficient for an automated assessment."

    @staticmethod
    def _mapping(value: Any) -> dict[str, Any]:
        return dict(value) if isinstance(value, Mapping) else {}

    @staticmethod
    def _sequence(value: Any) -> Sequence[Any]:
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            return value
        return ()


mission_report_templates = MissionReportTemplates()
