"""Research-grade future-conjunction curriculum for ORBITGUARD PPO V2."""

from __future__ import annotations

import numpy as np

from backend.config import settings
from backend.pinn_physics import propagate_state_numpy
from backend.ppo_environment import ManeuverScenario
from backend.ppo_orbit_simulator import propagate_pair_trajectory


MU = 398600.4418
STEP_SECONDS = 60.0

RISK_BANDS = {
    "LOW": (20.0, 50.0),
    "MED": (5.0, 20.0),
    "HIGH": (0.3, 5.0),
}

CONFIDENCE = {
    "LOW": 0.35,
    "MED": 0.65,
    "HIGH": 0.92,
}

TCA_GENERATION_MIN = 2400.0
TCA_GENERATION_MAX = 6000.0

TCA_ACCEPT_MIN = 1800.0
TCA_ACCEPT_MAX = 6000.0


def _propagate_steps(
    state: np.ndarray,
    total_seconds: float,
) -> np.ndarray:

    state = np.asarray(
        state,
        dtype=np.float64
    ).copy()

    sign = (
        1.0
        if total_seconds >= 0.0
        else -1.0
    )

    remaining = abs(
        float(total_seconds)
    )

    while remaining > 1e-9:

        dt = (
            min(
                STEP_SECONDS,
                remaining
            )
            * sign
        )

        state = propagate_state_numpy(
            state,
            dt,
            use_j2=settings.pinn_use_j2,
        )

        remaining -= abs(dt)

    return state


class PPOCurriculumServiceV2:

    def stage_for_epoch(
        self,
        epoch: int,
        total_epochs: int,
    ) -> str:

        ratio = (
            epoch
            /
            max(total_epochs, 1)
        )

        if ratio < 0.25:
            return "LOW"

        if ratio < 0.50:
            return "MED"

        if ratio < 0.75:
            return "HIGH"

        return "MIXED"

    def _candidate(
        self,
        risk: str,
        rng: np.random.Generator,
        index: int,
    ) -> ManeuverScenario:

        tca = float(
            rng.choice(
                np.arange(
                    TCA_GENERATION_MIN,
                    TCA_GENERATION_MAX + STEP_SECONDS,
                    STEP_SECONDS,
                )
            )
        )

        radius = rng.uniform(
            6800.0,
            7300.0
        )

        angle = rng.uniform(
            0.0,
            2.0 * np.pi
        )

        speed = np.sqrt(
            MU / radius
        )

        object1_position_tca = np.array(
            [
                radius * np.cos(angle),
                radius * np.sin(angle),
                rng.uniform(-20.0, 20.0),
            ],
            dtype=np.float64,
        )

        object1_velocity_tca = np.array(
            [
                -speed * np.sin(angle),
                speed * np.cos(angle),
                rng.normal(0.0, 0.003),
            ],
            dtype=np.float64,
        )

        relative_velocity = rng.normal(
            0.0,
            0.005,
            size=3,
        )

        while (
            np.linalg.norm(relative_velocity)
            < 0.002
        ):

            relative_velocity = rng.normal(
                0.0,
                0.005,
                size=3,
            )

        helper = rng.normal(
            size=3
        )

        miss_direction = np.cross(
            relative_velocity,
            helper,
        )

        if (
            np.linalg.norm(
                miss_direction
            )
            < 1e-9
        ):

            miss_direction = np.cross(
                relative_velocity,
                np.array(
                    [1.0, 0.0, 0.0]
                ),
            )

        miss_direction /= np.linalg.norm(
            miss_direction
        )

        low, high = RISK_BANDS[
            risk
        ]

        desired_miss = rng.uniform(
            low,
            high,
        )

        object2_position_tca = (
            object1_position_tca
            +
            miss_direction
            * desired_miss
        )

        object2_velocity_tca = (
            object1_velocity_tca
            +
            relative_velocity
        )

        object1_tca = np.concatenate(
            [
                object1_position_tca,
                object1_velocity_tca,
            ]
        )

        object2_tca = np.concatenate(
            [
                object2_position_tca,
                object2_velocity_tca,
            ]
        )

        object1_initial = (
            _propagate_steps(
                object1_tca,
                -tca,
            )
        )

        object2_initial = (
            _propagate_steps(
                object2_tca,
                -tca,
            )
        )

        return ManeuverScenario(
            (
                f"ppo-v2-"
                f"{risk.lower()}-"
                f"{index}"
            ),
            object1_initial,
            object2_initial,
            risk,
            CONFIDENCE[risk],
            0.70,
        )

    def _accepted(
        self,
        scenario: ManeuverScenario,
        risk: str,
    ) -> bool:

        baseline = (
            propagate_pair_trajectory(
                scenario.object1_state,
                scenario.object2_state,
                horizon_seconds=
                    settings.ppo_horizon_seconds,
                step_seconds=
                    settings.ppo_simulation_step_seconds,
                use_j2=
                    settings.pinn_use_j2,
            )
        )

        miss = float(
            baseline[
                "closest_approach_km"
            ]
        )

        tca = float(
            baseline[
                "closest_approach_time_seconds"
            ]
        )

        low, high = RISK_BANDS[
            risk
        ]

        return bool(
            low <= miss < high
            and
            TCA_ACCEPT_MIN
            <= tca
            <= TCA_ACCEPT_MAX
        )

    def generate(
        self,
        risk: str,
        count: int,
        seed: int,
    ) -> list[ManeuverScenario]:

        rng = np.random.default_rng(
            seed
        )

        if risk == "MIXED":

            risks = [
                "LOW",
                "MED",
                "HIGH",
            ]

        elif risk in RISK_BANDS:

            risks = [risk]

        else:

            raise ValueError(
                f"Unsupported PPO V2 risk: {risk}"
            )

        result = []

        attempts = 0

        max_attempts = max(
            count * 40,
            200,
        )

        while (
            len(result) < count
            and
            attempts < max_attempts
        ):

            current_risk = risks[
                len(result)
                % len(risks)
            ]

            attempts += 1

            scenario = self._candidate(
                current_risk,
                rng,
                attempts,
            )

            if self._accepted(
                scenario,
                current_risk,
            ):

                result.append(
                    scenario
                )

        if len(result) != count:

            raise RuntimeError(
                "PPO V2 scenario generation "
                f"accepted {len(result)}/{count} "
                f"after {attempts} attempts."
            )

        return result


ppo_curriculum_service_v2 = (
    PPOCurriculumServiceV2()
)
