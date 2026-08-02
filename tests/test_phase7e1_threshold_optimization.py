from __future__ import annotations

import numpy as np

from backend.ai_decision_policy import DecisionPolicy
from backend.ai_threshold_optimizer import search_policies


def test_decision_policy_reweights_and_normalizes_probabilities():
    probabilities = np.asarray([[0.48, 0.46, 0.06]], dtype=np.float32)
    policy = DecisionPolicy(low_weight=0.9, med_weight=1.2, high_weight=1.0)
    adjusted = policy.apply(probabilities)
    assert adjusted.shape == (1, 3)
    assert np.allclose(adjusted.sum(axis=1), 1.0)
    assert adjusted.argmax(axis=1).tolist() == [1]


def test_policy_search_can_improve_low_med_boundary_without_harming_high():
    y = np.asarray([0, 0, 1, 1, 2, 2], dtype=np.int64)
    probabilities = np.asarray(
        [
            [0.60, 0.38, 0.02],
            [0.52, 0.46, 0.02],
            [0.54, 0.44, 0.02],
            [0.48, 0.50, 0.02],
            [0.01, 0.01, 0.98],
            [0.02, 0.01, 0.97],
        ],
        dtype=np.float32,
    )
    candidates = search_policies(
        y,
        probabilities,
        low_weights=[0.90, 1.0],
        med_weights=[1.0, 1.20],
        high_weights=[1.0],
    )
    best = candidates[0]
    recall = best["validation_metrics"]["per_class_recall"]
    assert recall["HIGH"] == 1.0
    assert recall["MED"] >= 0.5
    assert best["policy"].med_weight >= 1.0


def test_default_policy_is_identity():
    probabilities = np.asarray([[0.2, 0.3, 0.5]], dtype=np.float32)
    adjusted = DecisionPolicy().apply(probabilities)
    assert np.allclose(adjusted, probabilities)
