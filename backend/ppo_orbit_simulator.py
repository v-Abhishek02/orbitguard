"""Deterministic maneuver simulation for ORBITGUARD Phase 8B.1.

The simulator is deliberately conservative and transparent. It applies a
single bounded impulsive maneuver to object 1 in the local RTN frame and then
propagates both objects with the same two-body + optional J2 model used by the
PINN foundation. It is a simulation-only decision-support component.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from backend.pinn_physics import EARTH_RADIUS_KM, propagate_state_numpy


@dataclass(frozen=True)
class ManeuverIntent:
    name: str
    radial_dv_m_s: float
    along_track_dv_m_s: float
    cross_track_dv_m_s: float
    lead_time_seconds: float

    @property
    def dv_vector_rtn_m_s(self) -> np.ndarray:
        return np.asarray(
            [self.radial_dv_m_s, self.along_track_dv_m_s, self.cross_track_dv_m_s],
            dtype=np.float64,
        )

    @property
    def delta_v_m_s(self) -> float:
        return float(np.linalg.norm(self.dv_vector_rtn_m_s))

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "radial_dv_m_s": self.radial_dv_m_s,
            "along_track_dv_m_s": self.along_track_dv_m_s,
            "cross_track_dv_m_s": self.cross_track_dv_m_s,
            "lead_time_seconds": self.lead_time_seconds,
            "delta_v_m_s": self.delta_v_m_s,
        }


def rtn_basis(state: np.ndarray) -> np.ndarray:
    """Return a 3x3 matrix whose columns are radial, along-track and normal."""
    state = np.asarray(state, dtype=np.float64)
    position = state[:3]
    velocity = state[3:6]
    r_norm = np.linalg.norm(position)
    if not np.isfinite(r_norm) or r_norm <= 1e-9:
        raise ValueError("Cannot construct RTN basis from a zero position vector.")
    radial = position / r_norm
    normal = np.cross(position, velocity)
    n_norm = np.linalg.norm(normal)
    if not np.isfinite(n_norm) or n_norm <= 1e-12:
        raise ValueError("Cannot construct RTN basis from collinear position/velocity.")
    normal = normal / n_norm
    along = np.cross(normal, radial)
    along = along / np.linalg.norm(along)
    return np.column_stack([radial, along, normal])


def apply_impulsive_maneuver(state: np.ndarray, intent: ManeuverIntent) -> np.ndarray:
    state = np.asarray(state, dtype=np.float64).copy()
    delta_v_eci_km_s = rtn_basis(state) @ (intent.dv_vector_rtn_m_s / 1000.0)
    state[3:6] += delta_v_eci_km_s
    return state


def altitude_km(state: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(state, dtype=np.float64)[:3]) - EARTH_RADIUS_KM)


def propagate_pair_trajectory(
    object1_state: np.ndarray,
    object2_state: np.ndarray,
    *,
    horizon_seconds: float,
    step_seconds: float,
    use_j2: bool,
    maneuver: ManeuverIntent | None = None,
) -> dict[str, Any]:
    """Propagate a pair and return closest-approach and trajectory diagnostics."""
    if step_seconds <= 0 or horizon_seconds <= 0:
        raise ValueError("horizon_seconds and step_seconds must be positive.")

    first = np.asarray(object1_state, dtype=np.float64).copy()
    second = np.asarray(object2_state, dtype=np.float64).copy()
    lead_time = 0.0 if maneuver is None else float(max(0.0, maneuver.lead_time_seconds))
    maneuver_applied = False

    times: list[float] = [0.0]
    miss_distances: list[float] = [float(np.linalg.norm(first[:3] - second[:3]))]
    first_altitudes: list[float] = [altitude_km(first)]
    second_altitudes: list[float] = [altitude_km(second)]

    elapsed = 0.0
    while elapsed < horizon_seconds - 1e-9:
        dt = min(step_seconds, horizon_seconds - elapsed)
        if maneuver is not None and not maneuver_applied and elapsed >= lead_time - 1e-9:
            first = apply_impulsive_maneuver(first, maneuver)
            maneuver_applied = True
        first = propagate_state_numpy(first, dt, use_j2=use_j2)
        second = propagate_state_numpy(second, dt, use_j2=use_j2)
        elapsed += dt
        times.append(float(elapsed))
        miss_distances.append(float(np.linalg.norm(first[:3] - second[:3])))
        first_altitudes.append(altitude_km(first))
        second_altitudes.append(altitude_km(second))

    distances = np.asarray(miss_distances, dtype=np.float64)
    closest_index = int(np.argmin(distances))
    return {
        "closest_approach_km": float(distances[closest_index]),
        "closest_approach_time_seconds": float(times[closest_index]),
        "final_distance_km": float(distances[-1]),
        "initial_distance_km": float(distances[0]),
        "minimum_object1_altitude_km": float(np.min(first_altitudes)),
        "minimum_object2_altitude_km": float(np.min(second_altitudes)),
        "maneuver_applied": maneuver_applied,
        "maneuver": maneuver.as_dict() if maneuver else None,
        "trajectory_samples": len(times),
        "times_seconds": times,
        "miss_distance_series_km": miss_distances,
    }
