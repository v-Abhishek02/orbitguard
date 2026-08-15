"""Governed PPO evaluation metrics with safety and maneuver utility separated."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from backend.config import settings
from backend.ppo_environment import OrbitGuardManeuverEnvironment


def _safe_mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def evaluate_policy(model, scenarios):
    import tensorflow as tf

    rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        env = OrbitGuardManeuverEnvironment(scenario)
        observation, _ = env.reset()
        logits, _ = model(np.asarray([observation], np.float32), training=False)
        action = int(tf.argmax(logits[0]).numpy())
        _, reward, _, _, info = env.step(action)
        reward_info = info["reward"]
        accepted = bool(info["safety"]["accepted"])
        maneuver_required = bool(reward_info["maneuver_required"])
        useful_improvement = bool(reward_info["useful_improvement"])
        no_maneuver = action == 0

        # A true avoidance success is not merely an accepted action.
        avoidance_success = (
            accepted
            and maneuver_required
            and useful_improvement
            and not no_maneuver
        )
        correct_hold = accepted and (not maneuver_required) and no_maneuver

        rows.append({
            "risk": scenario.risk,
            "reward": float(reward),
            "accepted": accepted,
            "unsafe_proposal": not accepted,
            "action": action,
            "no_maneuver": no_maneuver,
            "delta_v": float(info["intent"]["delta_v_m_s"]),
            "improvement": float(reward_info["improvement_km"]),
            "positive_improvement": useful_improvement,
            "target_achieved": bool(reward_info["target_achieved"]),
            "maneuver_required": maneuver_required,
            "avoidance_success": avoidance_success,
            "correct_no_maneuver": correct_hold,
        })

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["risk"]].append(row)

    def summary(items: list[dict[str, Any]]) -> dict[str, Any]:
        required = [row for row in items if row["maneuver_required"]]
        safe_hold = [row for row in items if not row["maneuver_required"]]
        improvements = [row["improvement"] for row in items]
        required_improvements = [row["improvement"] for row in required]
        return {
            "episodes": len(items),
            "maneuver_required_episodes": len(required),
            "safe_hold_eligible_episodes": len(safe_hold),
            "mean_reward": _safe_mean([row["reward"] for row in items]),
            "safety_acceptance_rate": _safe_mean([float(row["accepted"]) for row in items]),
            "unsafe_action_proposal_rate": _safe_mean([float(row["unsafe_proposal"]) for row in items]),
            "successful_avoidance_rate": _safe_mean([float(row["avoidance_success"]) for row in required]),
            "positive_improvement_rate": _safe_mean([float(row["positive_improvement"]) for row in required]),
            "target_achievement_rate": _safe_mean([float(row["target_achieved"]) for row in required]),
            "no_maneuver_rate": _safe_mean([float(row["no_maneuver"]) for row in items]),
            "no_maneuver_correctness": _safe_mean([float(row["correct_no_maneuver"]) for row in safe_hold]),
            "mean_delta_v_m_s": _safe_mean([row["delta_v"] for row in items]),
            "mean_improvement_km": _safe_mean(improvements),
            "median_improvement_km": float(np.median(improvements)) if improvements else 0.0,
            "mean_required_improvement_km": _safe_mean(required_improvements),
        }

    per_risk = {risk: summary(items) for risk, items in grouped.items()}
    for risk in ("LOW", "MED", "HIGH"):
        per_risk.setdefault(risk, summary([]))
    return {"overall": summary(rows), "per_risk_class": per_risk}


def activation_gates(evaluation: dict[str, Any]) -> dict[str, Any]:
    overall = evaluation["overall"]
    high = evaluation["per_risk_class"]["HIGH"]
    low = evaluation["per_risk_class"]["LOW"]

    checks = {
        "overall_safety_acceptance_at_least_threshold": (
            overall["safety_acceptance_rate"] >= settings.ppo_gate_overall_safety_acceptance
        ),
        "high_safety_acceptance_at_least_threshold": (
            high["safety_acceptance_rate"] >= settings.ppo_gate_high_safety_acceptance
        ),
        "unsafe_proposal_rate_at_most_threshold": (
            overall["unsafe_action_proposal_rate"] <= settings.ppo_gate_max_unsafe_proposal_rate
        ),
        "overall_positive_improvement_rate_at_least_threshold": (
            overall["positive_improvement_rate"] >= settings.ppo_gate_overall_positive_improvement_rate
        ),
        "high_positive_improvement_rate_at_least_threshold": (
            high["positive_improvement_rate"] >= settings.ppo_gate_high_positive_improvement_rate
        ),
        "overall_mean_improvement_positive": overall["mean_improvement_km"] > 0.0,
        "high_mean_improvement_positive": high["mean_improvement_km"] > 0.0,
        "low_no_maneuver_correctness_at_least_threshold": (
            low["safe_hold_eligible_episodes"] == 0
            or low["no_maneuver_correctness"] >= settings.ppo_gate_low_no_maneuver_correctness
        ),
        "all_risk_classes_evaluated": all(
            evaluation["per_risk_class"][risk]["episodes"] > 0
            for risk in ("LOW", "MED", "HIGH")
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": {
            "overall_safety_acceptance": settings.ppo_gate_overall_safety_acceptance,
            "high_safety_acceptance": settings.ppo_gate_high_safety_acceptance,
            "max_unsafe_proposal_rate": settings.ppo_gate_max_unsafe_proposal_rate,
            "overall_positive_improvement_rate": settings.ppo_gate_overall_positive_improvement_rate,
            "high_positive_improvement_rate": settings.ppo_gate_high_positive_improvement_rate,
            "low_no_maneuver_correctness": settings.ppo_gate_low_no_maneuver_correctness,
            "minimum_useful_improvement_km": settings.ppo_min_useful_improvement_km,
        },
    }
