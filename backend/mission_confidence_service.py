"""Governed mission-confidence aggregation for ORBITGUARD Phase 8B.1."""
from __future__ import annotations

from typing import Any


class MissionConfidenceService:
    def calculate(
        self,
        *,
        cnn_confidence: float,
        pinn_trust: float,
        ppo_reward: float,
        safety_accepted: bool,
        uncertainty: float,
    ) -> dict[str, Any]:
        cnn = min(max(float(cnn_confidence), 0.0), 1.0)
        pinn = min(max(float(pinn_trust), 0.0), 1.0)
        reward_score = min(max((float(ppo_reward) + 5.0) / 10.0, 0.0), 1.0)
        uncertainty_score = 1.0 - min(max(float(uncertainty), 0.0), 1.0)
        safety = 1.0 if safety_accepted else 0.0
        score = 100.0 * (
            0.25 * cnn
            + 0.20 * pinn
            + 0.20 * reward_score
            + 0.25 * safety
            + 0.10 * uncertainty_score
        )
        if not safety_accepted:
            decision = "HOLD"
        elif score >= 80.0:
            decision = "RECOMMEND_FOR_OPERATOR_APPROVAL"
        elif score >= 60.0:
            decision = "MONITOR_AND_REVIEW"
        else:
            decision = "ESCALATE_TO_OPERATOR"
        return {
            "score": round(score, 3),
            "decision": decision,
            "components": {
                "cnn_confidence": cnn,
                "pinn_trust": pinn,
                "ppo_reward_score": reward_score,
                "safety_score": safety,
                "uncertainty_score": uncertainty_score,
            },
            "operator_approval_required": True,
            "autonomous_maneuver_execution": False,
        }


mission_confidence_service = MissionConfidenceService()
