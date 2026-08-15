"""Intent-based simulation environment for ORBITGUARD Phase 8B.1.

This is a small Gym-like environment without a mandatory Gymnasium dependency.
It is deterministic, single-step and intended to become the governed substrate
for PPO training in Phase 8B.2.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from backend.config import settings
from backend.ppo_orbit_simulator import ManeuverIntent, propagate_pair_trajectory
from backend.ppo_reward import maneuver_reward
from backend.ppo_safety_shield import ppo_safety_shield


INTENTS: tuple[ManeuverIntent, ...] = (
    ManeuverIntent("NO_MANEUVER", 0.0, 0.0, 0.0, 0.0),
    ManeuverIntent("SMALL_RADIAL_OUT", 0.10, 0.0, 0.0, 900.0),
    ManeuverIntent("SMALL_RADIAL_IN", -0.10, 0.0, 0.0, 900.0),
    ManeuverIntent("SMALL_ALONG_TRACK_PLUS", 0.0, 0.10, 0.0, 900.0),
    ManeuverIntent("SMALL_ALONG_TRACK_MINUS", 0.0, -0.10, 0.0, 900.0),
    ManeuverIntent("NORMAL_ALONG_TRACK_PLUS", 0.0, 0.30, 0.0, 1800.0),
    ManeuverIntent("NORMAL_ALONG_TRACK_MINUS", 0.0, -0.30, 0.0, 1800.0),
    ManeuverIntent("SMALL_CROSS_TRACK_PLUS", 0.0, 0.0, 0.10, 1200.0),
    ManeuverIntent("SMALL_CROSS_TRACK_MINUS", 0.0, 0.0, -0.10, 1200.0),
    ManeuverIntent("EMERGENCY_ALONG_TRACK_PLUS", 0.0, 0.75, 0.0, 300.0),
    ManeuverIntent("EMERGENCY_ALONG_TRACK_MINUS", 0.0, -0.75, 0.0, 300.0),
)


@dataclass(frozen=True)
class ManeuverScenario:
    scenario_id: str
    object1_state: np.ndarray
    object2_state: np.ndarray
    risk: str = "UNKNOWN"
    cnn_confidence: float = 0.0
    pinn_trust_score: float = 0.0


class OrbitGuardManeuverEnvironment:
    def __init__(self, scenario: ManeuverScenario) -> None:
        self.scenario = scenario
        self._done = False
        self._baseline = propagate_pair_trajectory(
            scenario.object1_state,
            scenario.object2_state,
            horizon_seconds=settings.ppo_horizon_seconds,
            step_seconds=settings.ppo_simulation_step_seconds,
            use_j2=settings.pinn_use_j2,
        )

    @property
    def action_count(self) -> int:
        return len(INTENTS)

    def observation(self) -> np.ndarray:
        relative_position = self.scenario.object2_state[:3] - self.scenario.object1_state[:3]
        relative_velocity = self.scenario.object2_state[3:6] - self.scenario.object1_state[3:6]
        return np.concatenate(
            [
                self.scenario.object1_state,
                self.scenario.object2_state,
                relative_position,
                relative_velocity,
                np.asarray(
                    [
                        self._baseline["closest_approach_km"],
                        self.scenario.cnn_confidence,
                        self.scenario.pinn_trust_score,
                    ],
                    dtype=np.float64,
                ),
            ]
        ).astype(np.float32)

    def reset(self) -> tuple[np.ndarray, dict[str, Any]]:
        self._done = False
        return self.observation(), {
            "scenario_id": self.scenario.scenario_id,
            "baseline": self._baseline,
            "action_count": self.action_count,
            "simulation_only": True,
        }

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._done:
            raise RuntimeError("Episode has already terminated; call reset().")
        if action < 0 or action >= len(INTENTS):
            raise ValueError(f"Action must be in [0, {len(INTENTS) - 1}].")
        intent = INTENTS[action]
        maneuvered = propagate_pair_trajectory(
            self.scenario.object1_state,
            self.scenario.object2_state,
            horizon_seconds=settings.ppo_horizon_seconds,
            step_seconds=settings.ppo_simulation_step_seconds,
            use_j2=settings.pinn_use_j2,
            maneuver=intent,
        )
        safety = ppo_safety_shield.evaluate(
            intent=intent,
            baseline=self._baseline,
            maneuvered=maneuvered,
        )
        reward = maneuver_reward(
            baseline=self._baseline,
            maneuvered=maneuvered,
            intent=intent,
            safety_accepted=safety.accepted,
        )
        self._done = True
        info = {
            "scenario_id": self.scenario.scenario_id,
            "intent": intent.as_dict(),
            "baseline": self._baseline,
            "maneuvered": maneuvered,
            "safety": safety.as_dict(),
            "reward": reward,
            "operator_approval_required": True,
            "autonomous_maneuver_execution": False,
            "real_spacecraft_command_transmission": False,
        }
        return self.observation(), float(reward["total"]), True, False, info

    def evaluate_all_intents(self) -> list[dict[str, Any]]:
        evaluations: list[dict[str, Any]] = []
        for action, intent in enumerate(INTENTS):
            self._done = False
            _, reward, _, _, info = self.step(action)
            evaluations.append(
                {
                    "action": action,
                    "intent": intent.as_dict(),
                    "reward": reward,
                    "safety": info["safety"],
                    "baseline_miss_distance_km": info["baseline"]["closest_approach_km"],
                    "post_maneuver_miss_distance_km": info["maneuvered"]["closest_approach_km"],
                    "improvement_km": info["reward"]["improvement_km"],
                }
            )
        return sorted(
            evaluations,
            key=lambda item: (item["safety"]["accepted"], item["reward"]),
            reverse=True,
        )
