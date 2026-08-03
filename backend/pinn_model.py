"""PINN model factory for ORBITGUARD Phase 8A.

All graph transformations are implemented with serializable Keras layers so
models can be saved and reloaded safely under Keras 3. No Lambda layer captures
external tensors or Python closures.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _as_float_list(values: Sequence[float], *, name: str) -> list[float]:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values.")
    return array.tolist()


def _tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - runtime dependency guard
        raise RuntimeError("TensorFlow is required to build the PINN model.") from exc
    return tf


tf = _tensorflow()


@tf.keras.utils.register_keras_serializable(package="OrbitGuard")
class LastTimeStep(tf.keras.layers.Layer):
    """Return selected features from the final timestep of a sequence."""

    def __init__(self, feature_count: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if int(feature_count) <= 0:
            raise ValueError("feature_count must be positive.")
        self.feature_count = int(feature_count)

    def call(self, inputs):
        return inputs[:, -1, : self.feature_count]

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.feature_count)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update({"feature_count": self.feature_count})
        return config


@tf.keras.utils.register_keras_serializable(package="OrbitGuard")
class InverseStandardization(tf.keras.layers.Layer):
    """Convert standardized values back to physical units."""

    def __init__(
        self,
        mean: Sequence[float],
        scale: Sequence[float],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.mean_values = _as_float_list(mean, name="mean")
        self.scale_values = _as_float_list(scale, name="scale")
        if len(self.mean_values) != len(self.scale_values):
            raise ValueError("mean and scale must have equal lengths.")
        if any(value == 0.0 for value in self.scale_values):
            raise ValueError("scale cannot contain zero values.")

    def build(self, input_shape) -> None:
        feature_count = int(input_shape[-1])
        if feature_count != len(self.mean_values):
            raise ValueError(
                "InverseStandardization feature mismatch: "
                f"input has {feature_count}, configuration has "
                f"{len(self.mean_values)}."
            )
        self.mean_tensor = self.add_weight(
            name="mean",
            shape=(feature_count,),
            initializer=tf.keras.initializers.Constant(self.mean_values),
            trainable=False,
        )
        self.scale_tensor = self.add_weight(
            name="scale",
            shape=(feature_count,),
            initializer=tf.keras.initializers.Constant(self.scale_values),
            trainable=False,
        )
        super().build(input_shape)

    def call(self, inputs):
        values = tf.cast(inputs, self.compute_dtype)
        return values * self.scale_tensor + self.mean_tensor

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update({"mean": self.mean_values, "scale": self.scale_values})
        return config


@tf.keras.utils.register_keras_serializable(package="OrbitGuard")
class Standardization(tf.keras.layers.Layer):
    """Convert physical values to standardized model units."""

    def __init__(
        self,
        mean: Sequence[float],
        scale: Sequence[float],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.mean_values = _as_float_list(mean, name="mean")
        self.scale_values = _as_float_list(scale, name="scale")
        if len(self.mean_values) != len(self.scale_values):
            raise ValueError("mean and scale must have equal lengths.")
        if any(value == 0.0 for value in self.scale_values):
            raise ValueError("scale cannot contain zero values.")

    def build(self, input_shape) -> None:
        feature_count = int(input_shape[-1])
        if feature_count != len(self.mean_values):
            raise ValueError(
                "Standardization feature mismatch: "
                f"input has {feature_count}, configuration has "
                f"{len(self.mean_values)}."
            )
        self.mean_tensor = self.add_weight(
            name="mean",
            shape=(feature_count,),
            initializer=tf.keras.initializers.Constant(self.mean_values),
            trainable=False,
        )
        self.scale_tensor = self.add_weight(
            name="scale",
            shape=(feature_count,),
            initializer=tf.keras.initializers.Constant(self.scale_values),
            trainable=False,
        )
        super().build(input_shape)

    def call(self, inputs):
        values = tf.cast(inputs, self.compute_dtype)
        return (values - self.mean_tensor) / self.scale_tensor

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update({"mean": self.mean_values, "scale": self.scale_values})
        return config


@tf.keras.utils.register_keras_serializable(package="OrbitGuard")
class PairPhysicsPropagation(tf.keras.layers.Layer):
    """Apply the differentiable two-body/J2 propagator to a pair state."""

    def __init__(
        self,
        dt_seconds: float,
        use_j2: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if float(dt_seconds) <= 0:
            raise ValueError("dt_seconds must be positive.")
        self.dt_seconds = float(dt_seconds)
        self.use_j2 = bool(use_j2)

    def call(self, inputs):
        from backend.pinn_physics import tensorflow_pair_propagator

        return tensorflow_pair_propagator(
            inputs,
            self.dt_seconds,
            use_j2=self.use_j2,
        )

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "dt_seconds": self.dt_seconds,
                "use_j2": self.use_j2,
            }
        )
        return config


@tf.keras.utils.register_keras_serializable(package="OrbitGuard")
class FeatureGather(tf.keras.layers.Layer):
    """Gather a fixed, serializable set of features from the final axis."""

    def __init__(self, indices: Sequence[int], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.indices = [int(index) for index in indices]
        if not self.indices:
            raise ValueError("indices cannot be empty.")
        if min(self.indices) < 0:
            raise ValueError("indices must be non-negative.")

    def call(self, inputs):
        return tf.gather(inputs, self.indices, axis=-1)

    def compute_output_shape(self, input_shape):
        return tuple(input_shape[:-1]) + (len(self.indices),)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update({"indices": self.indices})
        return config


def build_pinn_model(
    *,
    input_mean: Sequence[float],
    input_scale: Sequence[float],
    target_mean: Sequence[float],
    target_scale: Sequence[float],
    dt_seconds: float,
    dropout: float = 0.20,
    l2_strength: float = 1e-5,
    use_j2: bool = True,
):
    """Create a multi-output network with a differentiable physics residual."""
    input_mean_values = _as_float_list(input_mean, name="input_mean")
    input_scale_values = _as_float_list(input_scale, name="input_scale")
    target_mean_values = _as_float_list(target_mean, name="target_mean")
    target_scale_values = _as_float_list(target_scale, name="target_scale")

    if len(input_mean_values) < 12 or len(input_scale_values) < 12:
        raise ValueError("Input scaler must contain at least 12 state features.")
    if len(target_mean_values) != 12 or len(target_scale_values) != 12:
        raise ValueError("Target scaler must contain exactly 12 state features.")

    regularizer = tf.keras.regularizers.l2(l2_strength)
    inputs = tf.keras.Input(shape=(19, 18), name="history_scaled")
    x = tf.keras.layers.Conv1D(
        64,
        3,
        padding="causal",
        activation="swish",
        kernel_regularizer=regularizer,
    )(inputs)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.GRU(64, return_sequences=True, dropout=dropout),
        name="bidirectional_temporal_encoder",
    )(x)
    attention = tf.keras.layers.MultiHeadAttention(
        num_heads=4,
        key_dim=32,
        dropout=dropout,
    )(x, x)
    x = tf.keras.layers.Add()([x, attention])
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dense(
        128,
        activation="swish",
        kernel_regularizer=regularizer,
    )(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    predicted_scaled = tf.keras.layers.Dense(
        12,
        name="next_pair_state_scaled",
    )(x)

    last_scaled = LastTimeStep(
        feature_count=12,
        name="last_pair_state_scaled",
    )(inputs)
    last_physical = InverseStandardization(
        mean=input_mean_values[:12],
        scale=input_scale_values[:12],
        name="last_pair_state_physical",
    )(last_scaled)
    physics_physical = PairPhysicsPropagation(
        dt_seconds=dt_seconds,
        use_j2=use_j2,
        name="physics_propagation",
    )(last_physical)
    physics_scaled = Standardization(
        mean=target_mean_values,
        scale=target_scale_values,
        name="physics_baseline_scaled",
    )(physics_physical)

    residual = tf.keras.layers.Subtract(name="physics_residual_scaled")(
        [predicted_scaled, physics_scaled]
    )
    position_residual = FeatureGather(
        indices=[0, 1, 2, 6, 7, 8],
        name="position_physics_residual",
    )(residual)
    velocity_residual = FeatureGather(
        indices=[3, 4, 5, 9, 10, 11],
        name="velocity_physics_residual",
    )(residual)

    return tf.keras.Model(
        inputs=inputs,
        outputs=[predicted_scaled, position_residual, velocity_residual],
        name="orbitguard_pinn_v1",
    )
