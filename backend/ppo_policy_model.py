"""Small discrete actor-critic policy for mission-intent PPO."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def build_actor_critic(observation_dim: int, action_count: int, learning_rate: float):
    import tensorflow as tf
    inputs = tf.keras.Input(shape=(observation_dim,), name="observation")
    x = tf.keras.layers.LayerNormalization()(inputs)
    x = tf.keras.layers.Dense(128, activation="tanh")(x)
    x = tf.keras.layers.Dense(128, activation="tanh")(x)
    logits = tf.keras.layers.Dense(action_count, name="policy_logits")(x)
    value = tf.keras.layers.Dense(1, name="state_value")(x)
    model = tf.keras.Model(inputs, [logits, value], name="orbitguard_ppo_actor_critic")
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)
    return model, optimizer


def save_policy(model, path: Path, metadata: dict[str, Any]) -> None:
    import json
    path.mkdir(parents=True, exist_ok=True)
    model.save(path / "policy.keras")
    (path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
