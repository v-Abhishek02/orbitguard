"""Decision-policy utilities for ORBITGUARD Phase 7E.1.

The trained neural network remains unchanged. A frozen, validation-selected
multiplicative policy adjusts class probabilities before the final argmax.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

LABELS = ("LOW", "MED", "HIGH")


@dataclass(frozen=True)
class DecisionPolicy:
    low_weight: float = 1.0
    med_weight: float = 1.0
    high_weight: float = 1.0
    schema_version: str = "orbitguard-decision-policy-v1"
    selection_source: str = "VALIDATION_ONLY"

    @property
    def weights(self) -> np.ndarray:
        values = np.asarray(
            [self.low_weight, self.med_weight, self.high_weight], dtype=np.float32
        )
        if np.any(values <= 0) or not np.isfinite(values).all():
            raise ValueError("Decision-policy weights must be finite and greater than zero.")
        return values

    def apply(self, probabilities: np.ndarray) -> np.ndarray:
        values = np.asarray(probabilities, dtype=np.float32)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.ndim != 2 or values.shape[1] != 3:
            raise ValueError(f"Expected probability shape (N, 3), received {values.shape}.")
        adjusted = np.clip(values, 1e-12, 1.0) * self.weights.reshape(1, 3)
        denominator = adjusted.sum(axis=1, keepdims=True)
        if np.any(denominator <= 0):
            raise ValueError("Decision policy produced a zero probability sum.")
        return adjusted / denominator

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["weights"] = {
            label: float(weight)
            for label, weight in zip(LABELS, self.weights.tolist())
        }
        return payload

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "DecisionPolicy":
        if not payload:
            return cls()
        weights = payload.get("weights") or {}
        return cls(
            low_weight=float(payload.get("low_weight", weights.get("LOW", 1.0))),
            med_weight=float(payload.get("med_weight", weights.get("MED", 1.0))),
            high_weight=float(payload.get("high_weight", weights.get("HIGH", 1.0))),
            schema_version=str(
                payload.get("schema_version", "orbitguard-decision-policy-v1")
            ),
            selection_source=str(payload.get("selection_source", "VALIDATION_ONLY")),
        )

    @classmethod
    def load(cls, path: Path) -> "DecisionPolicy":
        path = Path(path)
        if not path.exists():
            return cls()
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def policy_from_weights(weights: Iterable[float]) -> DecisionPolicy:
    values = [float(value) for value in weights]
    if len(values) != 3:
        raise ValueError("Exactly three decision weights are required.")
    return DecisionPolicy(*values)
