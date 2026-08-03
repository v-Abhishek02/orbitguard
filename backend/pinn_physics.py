"""Differentiable orbital-physics utilities for ORBITGUARD Phase 8A.

The initial force model is intentionally transparent: central two-body gravity
with an optional J2 correction. Positions are kilometres, velocities are
kilometres per second, and time is seconds.
"""
from __future__ import annotations

from typing import Any

import numpy as np

MU_EARTH_KM3_S2 = 398600.4418
EARTH_RADIUS_KM = 6378.1363
J2_EARTH = 1.08262668e-3


def acceleration_numpy(position_km: np.ndarray, *, use_j2: bool = True) -> np.ndarray:
    r = np.asarray(position_km, dtype=np.float64)
    radius = np.linalg.norm(r, axis=-1, keepdims=True)
    safe_radius = np.clip(radius, 1.0, None)
    acceleration = -MU_EARTH_KM3_S2 * r / np.power(safe_radius, 3)
    if not use_j2:
        return acceleration

    x, y, z = np.moveaxis(r, -1, 0)
    r2 = np.sum(r * r, axis=-1)
    safe_r2 = np.clip(r2, 1.0, None)
    factor = 1.5 * J2_EARTH * MU_EARTH_KM3_S2 * (EARTH_RADIUS_KM**2) / np.power(safe_r2, 2.5)
    z2_over_r2 = (z * z) / safe_r2
    j2 = np.stack(
        [
            factor * x * (5.0 * z2_over_r2 - 1.0),
            factor * y * (5.0 * z2_over_r2 - 1.0),
            factor * z * (5.0 * z2_over_r2 - 3.0),
        ],
        axis=-1,
    )
    return acceleration + j2


def propagate_state_numpy(state: np.ndarray, dt_seconds: float, *, use_j2: bool = True) -> np.ndarray:
    """Velocity-Verlet propagation for state [..., 6]."""
    state = np.asarray(state, dtype=np.float64)
    position = state[..., :3]
    velocity = state[..., 3:6]
    dt = float(dt_seconds)
    a0 = acceleration_numpy(position, use_j2=use_j2)
    next_position = position + velocity * dt + 0.5 * a0 * dt * dt
    a1 = acceleration_numpy(next_position, use_j2=use_j2)
    next_velocity = velocity + 0.5 * (a0 + a1) * dt
    return np.concatenate([next_position, next_velocity], axis=-1)


def propagate_pair_numpy(pair_state: np.ndarray, dt_seconds: float, *, use_j2: bool = True) -> np.ndarray:
    pair_state = np.asarray(pair_state, dtype=np.float64)
    first = propagate_state_numpy(pair_state[..., :6], dt_seconds, use_j2=use_j2)
    second = propagate_state_numpy(pair_state[..., 6:12], dt_seconds, use_j2=use_j2)
    return np.concatenate([first, second], axis=-1)


def relative_state_from_pair(pair_state: np.ndarray) -> np.ndarray:
    pair_state = np.asarray(pair_state)
    return np.concatenate(
        [pair_state[..., 6:9] - pair_state[..., 0:3], pair_state[..., 9:12] - pair_state[..., 3:6]],
        axis=-1,
    )


def tensorflow_pair_propagator(
    pair_state,
    dt_seconds: float,
    *,
    use_j2: bool = True,
) -> Any:
    """TensorFlow equivalent used inside the PINN computation graph."""
    import tensorflow as tf

    dtype = pair_state.dtype
    mu = tf.cast(MU_EARTH_KM3_S2, dtype)
    radius_earth = tf.cast(EARTH_RADIUS_KM, dtype)
    j2_constant = tf.cast(J2_EARTH, dtype)
    dt = tf.cast(dt_seconds, dtype)

    def acceleration(position):
        radius2 = tf.reduce_sum(tf.square(position), axis=-1, keepdims=True)
        safe_radius2 = tf.maximum(radius2, tf.cast(1.0, dtype))
        radius = tf.sqrt(safe_radius2)
        base = -mu * position / tf.pow(radius, 3)
        if not use_j2:
            return base
        x, y, z = tf.unstack(position, axis=-1)
        r2 = tf.squeeze(safe_radius2, axis=-1)
        factor = (
            tf.cast(1.5, dtype)
            * j2_constant
            * mu
            * tf.square(radius_earth)
            / tf.pow(r2, tf.cast(2.5, dtype))
        )
        z_ratio = tf.square(z) / r2
        correction = tf.stack(
            [
                factor * x * (tf.cast(5.0, dtype) * z_ratio - tf.cast(1.0, dtype)),
                factor * y * (tf.cast(5.0, dtype) * z_ratio - tf.cast(1.0, dtype)),
                factor * z * (tf.cast(5.0, dtype) * z_ratio - tf.cast(3.0, dtype)),
            ],
            axis=-1,
        )
        return base + correction

    def propagate(single_state):
        position = single_state[..., :3]
        velocity = single_state[..., 3:6]
        a0 = acceleration(position)
        next_position = position + velocity * dt + tf.cast(0.5, dtype) * a0 * dt * dt
        a1 = acceleration(next_position)
        next_velocity = velocity + tf.cast(0.5, dtype) * (a0 + a1) * dt
        return tf.concat([next_position, next_velocity], axis=-1)

    return tf.concat([propagate(pair_state[..., :6]), propagate(pair_state[..., 6:12])], axis=-1)
