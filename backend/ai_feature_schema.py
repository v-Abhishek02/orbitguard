"""Canonical ORBITGUARD AI feature schema and dataset-integrity utilities.

Phase 7C.1 keeps the operational 20x18 input contract while adding strict
physical and duplication checks. SAFE is reported as a data-quality / future
hierarchical-model category, but the current three-class CNN-BiLSTM consumes
only genuine LOW, MED and HIGH samples.
"""
from __future__ import annotations

import hashlib
from typing import Any, Iterable, Sequence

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


def risk_band_for_distance(
    distance_km: float,
    *,
    high_km: float = 5.0,
    medium_km: float = 20.0,
    low_km: float = 50.0,
) -> str:
    """Return the documented distance-band class for a miss distance."""
    distance = _f(distance_km)
    if distance < 0:
        raise ValueError("Miss distance cannot be negative.")
    if distance < high_km:
        return "HIGH"
    if distance < medium_km:
        return "MED"
    if distance < low_km:
        return "LOW"
    return "SAFE"


def sequence_hash(sequence: np.ndarray, *, decimals: int = 5) -> str:
    """Stable content hash used to remove duplicate trajectory sequences."""
    array = validate_sequence(sequence)
    rounded = np.round(array.astype(np.float64), decimals=decimals)
    return hashlib.sha256(rounded.tobytes(order="C")).hexdigest()


def sequence_integrity(
    sequence: np.ndarray,
    *,
    object1_norad_id: int,
    object2_norad_id: int,
    epoch_tokens: Sequence[str] | None = None,
    zero_tolerance: float = 1e-6,
    max_duplicate_fraction: float = 0.20,
    hash_decimals: int = 5,
) -> dict[str, Any]:
    """Evaluate physical and duplication safeguards for a 20x18 sequence."""
    array = validate_sequence(sequence)
    reasons: list[str] = []

    if int(object1_norad_id) == int(object2_norad_id):
        reasons.append("identical_norad_pair")

    relative_position = array[:, 12:15]
    relative_velocity = array[:, 15:18]
    distances = np.linalg.norm(relative_position, axis=1)
    relative_speeds = np.linalg.norm(relative_velocity, axis=1)

    if bool(np.all(distances <= zero_tolerance)):
        reasons.append("zero_relative_position_all_timesteps")
    if bool(np.all(relative_speeds <= zero_tolerance)):
        reasons.append("zero_relative_velocity_all_timesteps")

    rounded_rows = np.round(array.astype(np.float64), decimals=hash_decimals)
    unique_rows = np.unique(rounded_rows, axis=0).shape[0]
    duplicate_rows = int(array.shape[0] - unique_rows)
    duplicate_fraction = float(duplicate_rows / array.shape[0])
    if duplicate_fraction > max_duplicate_fraction:
        reasons.append("excessive_duplicate_state_timesteps")

    duplicate_epochs = 0
    if epoch_tokens is not None:
        duplicate_epochs = len(epoch_tokens) - len(set(epoch_tokens))
        if duplicate_epochs > 0:
            reasons.append("duplicate_snapshot_epochs")

    object1_variance = float(np.max(np.std(array[:, 0:6], axis=0)))
    object2_variance = float(np.max(np.std(array[:, 6:12], axis=0)))
    if object1_variance <= zero_tolerance:
        reasons.append("object1_state_near_constant")
    if object2_variance <= zero_tolerance:
        reasons.append("object2_state_near_constant")

    return {
        "valid": not reasons,
        "reasons": reasons,
        "sequence_hash": sequence_hash(array, decimals=hash_decimals),
        "minimum_distance_km": float(np.min(distances)),
        "maximum_distance_km": float(np.max(distances)),
        "initial_distance_km": float(distances[0]),
        "final_distance_km": float(distances[-1]),
        "average_relative_speed_km_s": float(np.mean(relative_speeds)),
        "maximum_relative_speed_km_s": float(np.max(relative_speeds)),
        "duplicate_state_timesteps": duplicate_rows,
        "duplicate_state_fraction": duplicate_fraction,
        "duplicate_snapshot_epochs": int(duplicate_epochs),
        "zero_variance_features": int(np.sum(np.std(array, axis=0) <= zero_tolerance)),
    }


def sequence_quality(sequence: np.ndarray) -> dict[str, float | bool | int]:
    """Backward-compatible summary retained for model metadata and UI."""
    array = validate_sequence(sequence)
    relative_position = array[:, 12:15]
    relative_velocity = array[:, 15:18]
    distances = np.linalg.norm(relative_position, axis=1)
    speeds = np.linalg.norm(relative_velocity, axis=1)
    return {
        "valid": bool(np.isfinite(array).all()),
        "initial_distance_km": round(float(distances[0]), 6),
        "final_distance_km": round(float(distances[-1]), 6),
        "minimum_distance_km": round(float(distances.min()), 6),
        "closing_distance_km": round(float(distances[0] - distances[-1]), 6),
        "average_relative_speed_km_s": round(float(speeds.mean()), 6),
        "zero_variance_features": int(np.sum(np.std(array, axis=0) == 0.0)),
    }


def event_label(risk: str) -> int:
    normalized = str(risk or "").strip().upper()
    if normalized not in RISK_TO_LABEL:
        raise ValueError(f"Unsupported risk label {risk!r}.")
    return RISK_TO_LABEL[normalized]
