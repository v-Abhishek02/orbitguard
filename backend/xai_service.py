"""Governed model-agnostic explanation engine for ORBITGUARD Phase 9A."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping

from backend.xai_dictionary import xai_feature_dictionary
from backend.xai_models import (
    EvidenceItem,
    ExplanationStatus,
    MissionExplanation,
    ModelExplanation,
    Severity,
)

RISK_ORDER = {"LOW": 0, "MED": 1, "MEDIUM": 1, "HIGH": 2}


def _bounded(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return min(max(number, 0.0), 1.0)


def _status_from_payload(payload: Mapping[str, Any] | None) -> ExplanationStatus:
    if not payload:
        return ExplanationStatus.NOT_AVAILABLE
    raw = str(payload.get("status", "AVAILABLE")).upper()
    aliases = {
        "PREDICTED": ExplanationStatus.AVAILABLE,
        "READY": ExplanationStatus.AVAILABLE,
        "ACTIVE": ExplanationStatus.AVAILABLE,
        "MODEL_READY": ExplanationStatus.AVAILABLE,
        "RESEARCH_BASELINE": ExplanationStatus.RESEARCH_BASELINE,
        "GOVERNANCE_BLOCKED": ExplanationStatus.GOVERNANCE_BLOCKED,
        "MODEL_NOT_AVAILABLE": ExplanationStatus.NOT_AVAILABLE,
        "EVENT_OR_SEQUENCE_NOT_AVAILABLE": ExplanationStatus.INSUFFICIENT_INPUT,
        "INSUFFICIENT_INPUT": ExplanationStatus.INSUFFICIENT_INPUT,
        "INFERENCE_ERROR": ExplanationStatus.INFERENCE_ERROR,
    }
    return aliases.get(raw, ExplanationStatus.AVAILABLE)


def _feature_evidence(
    key: str,
    value: Any,
    *,
    contribution: float | None = None,
    direction: str | None = None,
    severity: Severity = Severity.INFO,
    source: str | None = None,
) -> EvidenceItem:
    definition = xai_feature_dictionary.describe(key)
    return EvidenceItem(
        code=key.upper(),
        label=str(definition["label"]),
        value=value,
        unit=definition["unit"],
        contribution=contribution,
        direction=direction,
        severity=severity,
        source=source,
        details={
            "description": definition["description"],
            "higher_means": definition["higher_means"],
            "category": definition["category"],
        },
    )


class XAIService:
    """Convert model outputs into consistent governed explanations.

    Checkpoint 1 is intentionally adapter-based: callers provide already computed
    model outputs.  Later checkpoints will connect these adapters directly to the
    CNN, PINN, PPO and GNN services.
    """

    def status(self) -> dict[str, Any]:
        return {
            "phase": "9A",
            "label": "XAI_CORE_READY",
            "schema_version": "orbitguard-xai-v1",
            "adapters": ["CNN", "GNN", "PINN", "PPO", "SAFETY"],
            "feature_dictionary_entries": len(xai_feature_dictionary.all()),
            "operator_approval_required": True,
            "autonomous_maneuver_execution": False,
        }

    def explain_cnn(
        self,
        payload: Mapping[str, Any] | None,
        *,
        operationally_approved: bool = False,
    ) -> ModelExplanation:
        status = _status_from_payload(payload)
        if not payload:
            return self._unavailable("CNN_COLLISION_RISK", status)

        prediction = payload.get("prediction")
        confidence = _bounded(payload.get("confidence"))
        uncertainty = _bounded(payload.get("uncertainty"))
        evidence: list[EvidenceItem] = []

        quality = payload.get("input_quality") or {}
        for key in ("minimum_distance_km", "final_distance_km"):
            if key in quality:
                evidence.append(_feature_evidence(
                    "miss_distance_km", quality[key], source="CNN_INPUT_QUALITY",
                    severity=Severity.WARNING if float(quality[key]) < 5.0 else Severity.INFO,
                ))
                break
        if confidence is not None:
            evidence.append(_feature_evidence("confidence", confidence, source="CNN"))
        if uncertainty is not None:
            evidence.append(_feature_evidence(
                "uncertainty", uncertainty, source="CNN",
                severity=Severity.CAUTION if uncertainty > 0.50 else Severity.INFO,
            ))

        summary = (
            f"CNN-BiLSTM classified the primary pair as {prediction}."
            if prediction else "CNN-BiLSTM returned an explanation without a class label."
        )
        warnings: list[str] = []
        if not operationally_approved:
            warnings.append("The supplied CNN output is not marked operationally approved by this explanation call.")
        if uncertainty is not None and uncertainty > 0.50:
            warnings.append("Predictive uncertainty is elevated and requires operator review.")

        return ModelExplanation(
            model_family="CNN_COLLISION_RISK",
            status=status,
            summary=summary,
            operationally_approved=operationally_approved,
            prediction=str(prediction) if prediction is not None else None,
            confidence=confidence,
            uncertainty=uncertainty,
            model_id=_optional_str(payload.get("model_id")),
            model_version=_optional_str(payload.get("model_version")),
            evidence=tuple(evidence),
            warnings=tuple(warnings),
            raw=_safe_raw(payload),
        )

    def explain_gnn(
        self,
        payload: Mapping[str, Any] | None,
        *,
        operationally_approved: bool = False,
    ) -> ModelExplanation:
        status = _status_from_payload(payload)
        if not payload:
            return self._unavailable("GNN_NEIGHBOURHOOD_RISK", status)

        primary = payload.get("primary_risk") or payload.get("prediction")
        confidence = _bounded(payload.get("confidence") or payload.get("primary_confidence"))
        secondary = _bounded(
            payload.get("secondary_risk_probability")
            or payload.get("secondary_probability")
        )
        congestion = payload.get("graph_congestion")
        evidence: list[EvidenceItem] = []
        if secondary is not None:
            evidence.append(_feature_evidence(
                "secondary_risk_probability", secondary, source="GNN",
                severity=Severity.WARNING if secondary >= 0.70 else Severity.INFO,
            ))
        if congestion is not None:
            evidence.append(_feature_evidence(
                "graph_congestion", congestion, source="GNN",
                severity=Severity.CAUTION if float(congestion) >= 0.70 else Severity.INFO,
            ))

        important_nodes = payload.get("important_nodes") or []
        for index, node in enumerate(important_nodes[:5]):
            if not isinstance(node, Mapping):
                continue
            evidence.append(EvidenceItem(
                code=f"IMPORTANT_NODE_{index + 1}",
                label="Influential neighbouring object",
                value=node.get("norad_id") or node.get("name"),
                contribution=_bounded(node.get("importance")),
                source="GNN_ATTENTION",
                details={key: value for key, value in node.items()},
            ))

        warnings = [] if operationally_approved else [
            "GNN evidence is presented as research intelligence unless strict operational governance approves it."
        ]
        return ModelExplanation(
            model_family="GNN_NEIGHBOURHOOD_RISK",
            status=status if operationally_approved else ExplanationStatus.RESEARCH_BASELINE,
            summary=(
                f"GNN assessed the orbital neighbourhood as {primary}."
                if primary else "GNN neighbourhood evidence is available."
            ),
            operationally_approved=operationally_approved,
            prediction=_optional_str(primary),
            confidence=confidence,
            model_id=_optional_str(payload.get("model_id")),
            model_version=_optional_str(payload.get("model_version")),
            evidence=tuple(evidence),
            warnings=tuple(warnings),
            raw=_safe_raw(payload),
        )

    def explain_pinn(
        self,
        payload: Mapping[str, Any] | None,
        *,
        operationally_approved: bool = False,
    ) -> ModelExplanation:
        status = _status_from_payload(payload)
        if not payload:
            return self._unavailable("PINN_PHYSICS_CONSISTENCY", status)

        trust = _bounded(payload.get("physics_consistency") or payload.get("pinn_trust"))
        position_residual = payload.get("position_residual_km")
        velocity_residual = payload.get("velocity_residual_km_s")
        evidence: list[EvidenceItem] = []
        if position_residual is not None:
            evidence.append(_feature_evidence(
                "position_residual_km", position_residual, source="PINN",
                severity=Severity.WARNING if float(position_residual) > 25.0 else Severity.INFO,
            ))
        if velocity_residual is not None:
            evidence.append(_feature_evidence(
                "velocity_residual_km_s", velocity_residual, source="PINN"
            ))

        return ModelExplanation(
            model_family="PINN_PHYSICS_CONSISTENCY",
            status=status if operationally_approved else ExplanationStatus.RESEARCH_BASELINE,
            summary="PINN provides a physics-consistency assessment and does not replace governed orbit propagation.",
            operationally_approved=operationally_approved,
            prediction=_optional_str(payload.get("physics_label")),
            confidence=trust,
            model_id=_optional_str(payload.get("model_id")),
            model_version=_optional_str(payload.get("model_version")),
            evidence=tuple(evidence),
            warnings=(
                "PINN output is advisory physics evidence, not an authoritative ephemeris.",
            ),
            raw=_safe_raw(payload),
        )

    def explain_ppo(
        self,
        payload: Mapping[str, Any] | None,
        *,
        operationally_approved: bool = False,
    ) -> ModelExplanation:
        status = _status_from_payload(payload)
        if not payload:
            return self._unavailable("PPO_MANEUVER_POLICY", status)

        intent = payload.get("intent") or {}
        action_name = intent.get("name") if isinstance(intent, Mapping) else payload.get("action")
        reward = payload.get("reward")
        delta_v = intent.get("delta_v_m_s") if isinstance(intent, Mapping) else payload.get("delta_v_m_s")
        safety = payload.get("safety") or {}
        accepted = bool(safety.get("accepted")) if isinstance(safety, Mapping) else False
        evidence: list[EvidenceItem] = []
        if reward is not None:
            evidence.append(_feature_evidence(
                "ppo_reward", reward, source="PPO",
                severity=Severity.CAUTION if float(reward) < 0 else Severity.INFO,
            ))
        if delta_v is not None:
            evidence.append(_feature_evidence("delta_v_m_s", delta_v, source="PPO"))
        evidence.append(EvidenceItem(
            code="SAFETY_SHIELD_ACCEPTED",
            label="Safety-shield acceptance",
            value=accepted,
            severity=Severity.INFO if accepted else Severity.CRITICAL,
            source="PPO_SAFETY_SHIELD",
            details=dict(safety) if isinstance(safety, Mapping) else {},
        ))

        return ModelExplanation(
            model_family="PPO_MANEUVER_POLICY",
            status=status if operationally_approved else ExplanationStatus.RESEARCH_BASELINE,
            summary=(
                f"PPO proposed {action_name}; the safety shield {'accepted' if accepted else 'rejected'} the candidate."
            ),
            operationally_approved=operationally_approved,
            prediction=_optional_str(action_name),
            confidence=_bounded(payload.get("policy_probability")),
            model_id=_optional_str(payload.get("model_id")),
            model_version=_optional_str(payload.get("model_version")),
            evidence=tuple(evidence),
            warnings=(
                "PPO recommendations are simulation-only research candidates until maneuver-effectiveness governance passes.",
            ),
            raw=_safe_raw(payload),
        )

    def build_mission_explanation(
        self,
        *,
        event_id: str,
        cnn: Mapping[str, Any] | None = None,
        gnn: Mapping[str, Any] | None = None,
        pinn: Mapping[str, Any] | None = None,
        ppo: Mapping[str, Any] | None = None,
        mission_confidence: Mapping[str, Any] | None = None,
        approvals: Mapping[str, bool] | None = None,
    ) -> dict[str, Any]:
        approvals = approvals or {}
        components = {
            "cnn": self.explain_cnn(cnn, operationally_approved=bool(approvals.get("cnn"))),
            "gnn": self.explain_gnn(gnn, operationally_approved=bool(approvals.get("gnn"))),
            "pinn": self.explain_pinn(pinn, operationally_approved=bool(approvals.get("pinn"))),
            "ppo": self.explain_ppo(ppo, operationally_approved=bool(approvals.get("ppo"))),
        }
        available = [
            item for item in components.values()
            if item.status not in {
                ExplanationStatus.NOT_AVAILABLE,
                ExplanationStatus.INSUFFICIENT_INPUT,
                ExplanationStatus.INFERENCE_ERROR,
            }
        ]
        risk = components["cnn"].prediction or components["gnn"].prediction
        score = None
        decision = "ESCALATE_TO_OPERATOR"
        if mission_confidence:
            try:
                raw_score = mission_confidence.get("score")
                if raw_score is not None:
                    score = float(raw_score)
            except (TypeError, ValueError):
                score = None
            decision = str(mission_confidence.get("decision") or decision)

        drivers = self._select_drivers(available)
        limitations = self._limitations(components)
        agreement = self._agreement(components)
        operator_message = self._operator_message(risk, decision, limitations)
        mission = MissionExplanation(
            event_id=event_id,
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            risk=risk,
            mission_confidence=score,
            mission_decision=decision,
            components=components,
            main_drivers=tuple(drivers),
            model_agreement=agreement,
            limitations=tuple(limitations),
            operator_message=operator_message,
        )
        return mission.to_dict()

    @staticmethod
    def _unavailable(model_family: str, status: ExplanationStatus) -> ModelExplanation:
        return ModelExplanation(
            model_family=model_family,
            status=status,
            summary="No governed model output was supplied for this component.",
            operationally_approved=False,
        )

    @staticmethod
    def _select_drivers(explanations: list[ModelExplanation]) -> list[EvidenceItem]:
        candidates = [evidence for item in explanations for evidence in item.evidence]
        rank = {
            Severity.CRITICAL: 4,
            Severity.WARNING: 3,
            Severity.CAUTION: 2,
            Severity.INFO: 1,
        }
        candidates.sort(
            key=lambda item: (
                rank.get(item.severity, 0),
                abs(item.contribution or 0.0),
            ),
            reverse=True,
        )
        return candidates[:8]

    @staticmethod
    def _limitations(components: Mapping[str, ModelExplanation]) -> list[str]:
        limitations: list[str] = []
        for name, item in components.items():
            if item.status == ExplanationStatus.RESEARCH_BASELINE:
                limitations.append(f"{name.upper()} is a research baseline and is not operationally approved.")
            elif item.status in {ExplanationStatus.NOT_AVAILABLE, ExplanationStatus.INSUFFICIENT_INPUT}:
                limitations.append(f"{name.upper()} evidence is unavailable for this event.")
            elif item.status == ExplanationStatus.INFERENCE_ERROR:
                limitations.append(f"{name.upper()} inference failed and must not influence the decision.")
        return limitations

    @staticmethod
    def _agreement(components: Mapping[str, ModelExplanation]) -> str:
        labels = [
            item.prediction.upper()
            for key, item in components.items()
            if key in {"cnn", "gnn"} and item.prediction
            and item.prediction.upper() in RISK_ORDER
        ]
        if len(labels) < 2:
            return "INSUFFICIENT_EVIDENCE"
        return "AGREEMENT" if len(set(labels)) == 1 else "DISAGREEMENT_REQUIRES_REVIEW"

    @staticmethod
    def _operator_message(risk: str | None, decision: str, limitations: list[str]) -> str:
        risk_text = risk or "UNDETERMINED"
        if limitations:
            return (
                f"Risk is {risk_text}. {decision}. Review model limitations before any mission action."
            )
        return f"Risk is {risk_text}. {decision}. Operator approval remains mandatory."


def _safe_raw(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow JSON-friendly copy without failing on custom mappings."""
    result: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, Mapping):
            result[str(key)] = dict(value)
        elif isinstance(value, (str, int, float, bool, list, tuple)) or value is None:
            result[str(key)] = value
        else:
            result[str(key)] = str(value)
    return result


def _optional_str(value: Any) -> str | None:
    return None if value is None else str(value)


xai_service = XAIService()
