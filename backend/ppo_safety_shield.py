"""Hard safety constraints for ORBITGUARD Phase 8B.1 maneuver simulation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from backend.config import settings
from backend.ppo_orbit_simulator import ManeuverIntent


@dataclass(frozen=True)
class SafetyDecision:
    accepted: bool
    reasons: tuple[str, ...]
    checks: dict[str, bool]

    def as_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "reasons": list(self.reasons),
            "checks": self.checks,
        }


class PPOSafetyShield:
    def evaluate(
        self,
        *,
        intent: ManeuverIntent,
        baseline: dict[str, Any],
        maneuvered: dict[str, Any],
    ) -> SafetyDecision:
        checks = {
            "delta_v_within_limit": intent.delta_v_m_s <= settings.ppo_max_delta_v_m_s + 1e-9,
            "lead_time_within_limit": 0.0 <= intent.lead_time_seconds <= settings.ppo_max_lead_time_seconds,
            "minimum_altitude_safe": maneuvered["minimum_object1_altitude_km"] >= settings.ppo_min_altitude_km,
            "miss_distance_not_reduced": maneuvered["closest_approach_km"] + 1e-9 >= baseline["closest_approach_km"],
            "finite_result": all(
                value == value and abs(value) != float("inf")
                for value in (
                    maneuvered["closest_approach_km"],
                    maneuvered["minimum_object1_altitude_km"],
                    maneuvered["final_distance_km"],
                )
            ),
        }
        reasons: list[str] = []
        labels = {
            "delta_v_within_limit": "Delta-v exceeds the configured hard limit.",
            "lead_time_within_limit": "Maneuver lead time is outside the configured range.",
            "minimum_altitude_safe": "Maneuver violates the minimum-altitude constraint.",
            "miss_distance_not_reduced": "Maneuver reduces the simulated closest-approach distance.",
            "finite_result": "Simulation produced a non-finite result.",
        }
        for key, passed in checks.items():
            if not passed:
                reasons.append(labels[key])
        return SafetyDecision(accepted=all(checks.values()), reasons=tuple(reasons), checks=checks)


ppo_safety_shield = PPOSafetyShield()
