"""Canonical Phase 7A AI feature schema and deterministic feature extraction."""
from __future__ import annotations

from math import sqrt
from typing import Any, Iterable

import numpy as np

SEQUENCE_LENGTH = 20
FEATURE_NAMES = (
    "object1_x_km", "object1_y_km", "object1_z_km",
    "object1_vx_km_s", "object1_vy_km_s", "object1_vz_km_s",
    "object2_x_km", "object2_y_km", "object2_z_km",
    "object2_vx_km_s", "object2_vy_km_s", "object2_vz_km_s",
    "relative_x_km", "relative_y_km", "relative_z_km",
    "relative_vx_km_s", "relative_vy_km_s", "relative_vz_km_s",
)
FEATURE_COUNT = len(FEATURE_NAMES)
RISK_TO_LABEL = {"LOW": 0, "MED": 1, "MEDIUM": 1, "HIGH": 2}
LABEL_TO_RISK = {0: "LOW", 1: "MED", 2: "HIGH"}


def _f(value: Any) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected numeric orbital state value, received {value!r}.") from exc
    if not np.isfinite(value):
        raise ValueError("Orbital state contains NaN or infinity.")
    return value


def state_to_vector(object1: dict[str, Any], object2: dict[str, Any]) -> list[float]:
    """Convert two Cartesian TEME states into the canonical 18 features."""
    keys = ("x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s")
    a = [_f(object1.get(key)) for key in keys]
    b = [_f(object2.get(key)) for key in keys]
    relative = [b[index] - a[index] for index in range(6)]
    return a + b + relative


def validate_sequence(sequence: Iterable[Iterable[float]]) -> np.ndarray:
    array = np.asarray(list(sequence), dtype=np.float32)
    expected = (SEQUENCE_LENGTH, FEATURE_COUNT)
    if array.shape != expected:
        raise ValueError(f"Expected sequence shape {expected}, received {array.shape}.")
    if not np.isfinite(array).all():
        raise ValueError("Sequence contains NaN or infinity.")
    return array


def sequence_quality(sequence: np.ndarray) -> dict[str, float | bool]:
    relative_position = sequence[:, 12:15]
    relative_velocity = sequence[:, 15:18]
    distances = np.linalg.norm(relative_position, axis=1)
    speeds = np.linalg.norm(relative_velocity, axis=1)
    return {
        "valid": bool(np.isfinite(sequence).all()),
        "initial_distance_km": round(float(distances[0]), 6),
        "final_distance_km": round(float(distances[-1]), 6),
        "minimum_distance_km": round(float(distances.min()), 6),
        "closing_distance_km": round(float(distances[0] - distances[-1]), 6),
        "average_relative_speed_km_s": round(float(speeds.mean()), 6),
        "zero_variance_features": int(np.sum(np.std(sequence, axis=0) == 0.0)),
    }


def event_label(risk: str) -> int:
    normalized = str(risk or "").strip().upper()
    if normalized not in RISK_TO_LABEL:
        raise ValueError(f"Unsupported risk label {risk!r}.")
    return RISK_TO_LABEL[normalized]
