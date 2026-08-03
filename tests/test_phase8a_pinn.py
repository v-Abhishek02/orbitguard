from __future__ import annotations

import numpy as np

from backend.pinn_evaluation_service import activation_gates, classify_consistency, make_trust_envelope
from backend.pinn_physics import propagate_pair_numpy, relative_state_from_pair


def test_pair_propagation_shape_and_finiteness():
    state = np.array([[7000.0, 0.0, 0.0, 0.0, 7.5, 0.0, 7050.0, 0.0, 0.0, 0.0, 7.45, 0.0]])
    propagated = propagate_pair_numpy(state, 60.0, use_j2=True)
    assert propagated.shape == (1, 12)
    assert np.isfinite(propagated).all()


def test_relative_state_contract():
    pair = np.array([1, 2, 3, 4, 5, 6, 11, 22, 33, 44, 55, 66], dtype=float)
    relative = relative_state_from_pair(pair)
    assert relative.tolist() == [10, 20, 30, 40, 50, 60]


def test_trust_envelope_classification():
    envelope = make_trust_envelope(np.array([1.0, 1.1, 0.9, 1.05, 0.95]))
    assert classify_consistency(envelope["median"], envelope)["label"] == "CONSISTENT"
    assert classify_consistency(envelope["anomalous_threshold"] + 1.0, envelope)["label"] == "ANOMALOUS"


def test_activation_gates_are_relative_to_physics_baseline():
    metrics = {
        "position_rmse_km": 1.0,
        "velocity_rmse_km_s": 0.01,
        "two_body_baseline_position_rmse_km": 2.0,
        "two_body_baseline_velocity_rmse_km_s": 0.02,
        "physics_residual_norm": {"p95": 4.0},
        "per_risk_class": {"LOW": {}, "MED": {}, "HIGH": {}},
    }
    result = activation_gates(metrics, leakage_free=True)
    assert result["passed"] is True
