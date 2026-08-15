"""Transparent, governance-aware reward decomposition for ORBITGUARD PPO."""
from __future__ import annotations

from typing import Any

from backend.config import settings
from backend.ppo_orbit_simulator import ManeuverIntent


def maneuver_reward(
    *,
    baseline: dict[str, Any],
    maneuvered: dict[str, Any],
    intent: ManeuverIntent,
    safety_accepted: bool,
) -> dict[str, Any]:
    baseline_miss = max(float(baseline["closest_approach_km"]), 1e-6)
    post_miss = float(maneuvered["closest_approach_km"])
    improvement_km = post_miss - baseline_miss
    improvement_ratio = improvement_km / baseline_miss
    target = float(settings.ppo_target_miss_distance_km)
    useful_threshold = float(settings.ppo_min_useful_improvement_km)

    maneuver_required = baseline_miss < target
    is_no_maneuver = intent.name == "NO_MANEUVER"
    useful_improvement = improvement_km >= useful_threshold

    bounded_improvement = max(-2.0, min(4.0, improvement_ratio))
    miss_distance_reward = 3.0 * bounded_improvement
    target_bonus = 2.0 if post_miss >= target else 0.0
    fuel_penalty = 1.25 * intent.delta_v_m_s / max(settings.ppo_max_delta_v_m_s, 1e-6)
    lead_time_penalty = 0.10 * intent.lead_time_seconds / max(
        settings.ppo_max_lead_time_seconds, 1.0
    )
    unsafe_penalty = 10.0 if not safety_accepted else 0.0

    safe_no_maneuver_bonus = 1.0 if is_no_maneuver and not maneuver_required else 0.0
    missed_required_maneuver_penalty = 1.5 if is_no_maneuver and maneuver_required else 0.0
    unnecessary_maneuver_penalty = 0.75 if (not is_no_maneuver and not maneuver_required) else 0.0
    negligible_benefit_penalty = 0.50 if (
        not is_no_maneuver and safety_accepted and not useful_improvement
    ) else 0.0
    high_value_improvement_bonus = 0.50 if (
        maneuver_required and useful_improvement and safety_accepted
    ) else 0.0

    total = (
        miss_distance_reward
        + target_bonus
        + safe_no_maneuver_bonus
        + high_value_improvement_bonus
        - fuel_penalty
        - lead_time_penalty
        - unsafe_penalty
        - missed_required_maneuver_penalty
        - unnecessary_maneuver_penalty
        - negligible_benefit_penalty
    )

    return {
        "total": float(total),
        "components": {
            "miss_distance_improvement": float(miss_distance_reward),
            "target_miss_distance_bonus": float(target_bonus),
            "safe_no_maneuver_bonus": float(safe_no_maneuver_bonus),
            "high_value_improvement_bonus": float(high_value_improvement_bonus),
            "fuel_penalty": float(-fuel_penalty),
            "lead_time_penalty": float(-lead_time_penalty),
            "unsafe_action_penalty": float(-unsafe_penalty),
            "missed_required_maneuver_penalty": float(-missed_required_maneuver_penalty),
            "unnecessary_maneuver_penalty": float(-unnecessary_maneuver_penalty),
            "negligible_benefit_penalty": float(-negligible_benefit_penalty),
        },
        "baseline_miss_distance_km": baseline_miss,
        "post_maneuver_miss_distance_km": post_miss,
        "improvement_km": float(improvement_km),
        "maneuver_required": bool(maneuver_required),
        "useful_improvement": bool(useful_improvement),
        "target_achieved": bool(post_miss >= target),
        "correct_no_maneuver": bool(is_no_maneuver and not maneuver_required),
    }
