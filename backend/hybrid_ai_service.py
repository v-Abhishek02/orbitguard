"""Operator-assisted CNN + PINN fusion introduced in Phase 8A.

This is deliberately a governance layer, not a new trained model. It preserves
both source assessments and raises review flags on disagreement or physics
anomalies.
"""
from __future__ import annotations

from typing import Any

from backend.ai_service import ai_service
from backend.pinn_service import pinn_service


class HybridAIService:
    def assess_event(self, event_id: str) -> dict[str, Any]:
        cnn = ai_service.predict_event(event_id)
        pinn = pinn_service.assess_event(event_id)
        cnn_ready = cnn.get("status") == "PREDICTED"
        pinn_ready = pinn.get("status") == "ASSESSED"
        physics_label = ((pinn.get("assessment") or {}).get("label") if pinn_ready else None)
        uncertainty = float(cnn.get("uncertainty") or 1.0) if cnn_ready else 1.0
        review_reasons: list[str] = []
        if not cnn_ready:
            review_reasons.append("CNN prediction unavailable")
        if not pinn_ready:
            review_reasons.append("PINN consistency assessment unavailable")
        if physics_label in {"CAUTION", "ANOMALOUS"}:
            review_reasons.append(f"Physics consistency is {physics_label}")
        if uncertainty >= 0.55:
            review_reasons.append("CNN predictive uncertainty is elevated")
        return {
            "event_id": event_id,
            "cnn_bilstm": cnn,
            "pinn": pinn,
            "hybrid_decision": {
                "mode": "OPERATOR_ASSISTED",
                "operator_review_required": bool(review_reasons),
                "review_reasons": review_reasons,
                "autonomous_maneuver_execution": False,
            },
        }


hybrid_ai_service = HybridAIService()
