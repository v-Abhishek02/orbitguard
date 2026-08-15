"""Temporal edge-aware graph-attention model for ORBITGUARD Phase 8C.2."""
from __future__ import annotations

from typing import Any

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="OrbitGuard")
class MaskedTemporalEncoder(tf.keras.layers.Layer):
    """Encode each node's temporal sequence with a shared BiLSTM."""

    def __init__(self, hidden_units: int = 48, dropout: float = 0.20, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.hidden_units = int(hidden_units)
        self.dropout_rate = float(dropout)
        self.encoder = tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(self.hidden_units, dropout=self.dropout_rate),
            merge_mode="concat",
        )

    def call(self, inputs: list[tf.Tensor], training: bool | None = None) -> tf.Tensor:
        node_features, node_mask = inputs
        shape = tf.shape(node_features)
        batch, steps, nodes, features = shape[0], shape[1], shape[2], shape[3]
        x = tf.transpose(node_features, [0, 2, 1, 3])
        x = tf.reshape(x, [batch * nodes, steps, features])
        encoded = self.encoder(x, training=training)
        encoded = tf.reshape(encoded, [batch, nodes, self.hidden_units * 2])
        return encoded * tf.cast(node_mask[..., None], encoded.dtype)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update({"hidden_units": self.hidden_units, "dropout": self.dropout_rate})
        return config


@tf.keras.utils.register_keras_serializable(package="OrbitGuard")
class EdgeAwareGraphAttention(tf.keras.layers.Layer):
    """Single-head edge-aware attention with segment-based aggregation."""

    def __init__(self, units: int = 96, dropout: float = 0.20, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.units = int(units)
        self.dropout_rate = float(dropout)
        self.node_proj = tf.keras.layers.Dense(self.units, use_bias=False)
        self.edge_proj = tf.keras.layers.Dense(self.units, activation="relu")
        self.attn = tf.keras.layers.Dense(1, use_bias=False)
        self.out_proj = tf.keras.layers.Dense(self.units)
        self.dropout = tf.keras.layers.Dropout(self.dropout_rate)
        self.norm = tf.keras.layers.LayerNormalization()

    def call(self, inputs: list[tf.Tensor], training: bool | None = None) -> tuple[tf.Tensor, tf.Tensor]:
        nodes, edge_index, edge_features, edge_mask, node_mask = inputs
        h = self.node_proj(nodes)
        src = edge_index[:, 0, :]
        dst = edge_index[:, 1, :]
        h_src = tf.gather(h, src, batch_dims=1)
        h_dst = tf.gather(h, dst, batch_dims=1)
        e = self.edge_proj(edge_features)
        logits = tf.squeeze(self.attn(tf.concat([h_src, h_dst, e], axis=-1)), axis=-1)
        valid = tf.cast(edge_mask > 0.5, logits.dtype)
        logits = tf.where(valid > 0, logits, tf.fill(tf.shape(logits), tf.constant(-1e9, logits.dtype)))

        batch = tf.shape(nodes)[0]
        node_count = tf.shape(nodes)[1]
        edge_count = tf.shape(src)[1]
        batch_offsets = tf.range(batch, dtype=dst.dtype)[:, None] * tf.cast(node_count, dst.dtype)
        flat_dst = tf.reshape(dst + batch_offsets, [-1])
        flat_logits = tf.reshape(logits, [-1])
        flat_valid = tf.reshape(valid, [-1])
        segment_count = batch * node_count
        max_per_segment = tf.math.unsorted_segment_max(flat_logits, flat_dst, segment_count)
        gathered_max = tf.gather(max_per_segment, flat_dst)
        exp = tf.exp(flat_logits - gathered_max) * flat_valid
        denom = tf.math.unsorted_segment_sum(exp, flat_dst, segment_count)
        alpha = exp / (tf.gather(denom, flat_dst) + 1e-8)
        alpha = tf.reshape(alpha, [batch, edge_count])

        message = (h_src + e) * alpha[..., None] * valid[..., None]
        flat_message = tf.reshape(message, [-1, self.units])
        aggregated = tf.math.unsorted_segment_sum(flat_message, flat_dst, segment_count)
        aggregated = tf.reshape(aggregated, [batch, node_count, self.units])
        output = self.out_proj(aggregated)
        output = self.dropout(output, training=training)
        output = self.norm(h + output)
        output *= tf.cast(node_mask[..., None], output.dtype)
        return output, alpha

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update({"units": self.units, "dropout": self.dropout_rate})
        return config


@tf.keras.utils.register_keras_serializable(package="OrbitGuard")
class MaskedAttentionPool(tf.keras.layers.Layer):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.score = tf.keras.layers.Dense(1)

    def call(self, inputs: list[tf.Tensor]) -> tuple[tf.Tensor, tf.Tensor]:
        nodes, node_mask = inputs
        logits = tf.squeeze(self.score(nodes), axis=-1)
        valid = tf.cast(node_mask > 0.5, logits.dtype)
        logits = tf.where(valid > 0, logits, tf.fill(tf.shape(logits), tf.constant(-1e9, logits.dtype)))
        weights = tf.nn.softmax(logits, axis=1) * valid
        weights /= tf.reduce_sum(weights, axis=1, keepdims=True) + 1e-8
        pooled = tf.reduce_sum(nodes * weights[..., None], axis=1)
        return pooled, weights


def build_temporal_edge_gat(
    *,
    sequence_length: int,
    max_nodes: int,
    max_edges: int,
    node_feature_count: int,
    edge_feature_count: int,
    temporal_units: int = 48,
    graph_units: int = 96,
    dropout: float = 0.20,
    l2_strength: float = 1e-5,
) -> tf.keras.Model:
    reg = tf.keras.regularizers.l2(l2_strength)
    node_features = tf.keras.Input((sequence_length, max_nodes, node_feature_count), name="node_features")
    node_mask = tf.keras.Input((max_nodes,), name="node_mask")
    edge_index = tf.keras.Input((2, max_edges), dtype="int32", name="edge_index")
    edge_features = tf.keras.Input((max_edges, edge_feature_count), name="edge_features")
    edge_mask = tf.keras.Input((max_edges,), name="edge_mask")

    x = MaskedTemporalEncoder(temporal_units, dropout, name="temporal_encoder")([node_features, node_mask])
    x = tf.keras.layers.Dense(graph_units, activation="relu", kernel_regularizer=reg, name="temporal_projection")(x)
    x1, attention1 = EdgeAwareGraphAttention(graph_units, dropout, name="edge_gat_1")(
        [x, edge_index, edge_features, edge_mask, node_mask]
    )
    x2, attention2 = EdgeAwareGraphAttention(graph_units, dropout, name="edge_gat_2")(
        [x1, edge_index, edge_features, edge_mask, node_mask]
    )
    pooled, node_importance = MaskedAttentionPool(name="graph_attention_pool")([x2, node_mask])
    shared = tf.keras.layers.Dense(graph_units, activation="relu", kernel_regularizer=reg, name="shared_latent")(pooled)
    shared = tf.keras.layers.Dropout(dropout)(shared)

    primary_risk = tf.keras.layers.Dense(3, activation="softmax", name="primary_risk")(shared)
    secondary_risk = tf.keras.layers.Dense(1, activation="sigmoid", name="secondary_risk")(shared)
    congestion = tf.keras.layers.Dense(1, activation="sigmoid", name="graph_congestion")(shared)

    model = tf.keras.Model(
        inputs={
            "node_features": node_features,
            "node_mask": node_mask,
            "edge_index": edge_index,
            "edge_features": edge_features,
            "edge_mask": edge_mask,
        },
        outputs={
            "primary_risk": primary_risk,
            "secondary_risk": secondary_risk,
            "graph_congestion": congestion,
            "node_importance": node_importance,
            "edge_attention_1": attention1,
            "edge_attention_2": attention2,
        },
        name="orbitguard_temporal_edge_gat",
    )
    return model
