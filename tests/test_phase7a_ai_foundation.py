import numpy as np
import pytest

from backend.ai_feature_schema import FEATURE_COUNT, FEATURE_NAMES, SEQUENCE_LENGTH, event_label, state_to_vector, validate_sequence


def state(offset=0.0):
    return {"x_km": 7000+offset, "y_km": 2+offset, "z_km": 3+offset, "vx_km_s": 0.1, "vy_km_s": 7.5, "vz_km_s": 0.2}


def test_canonical_shape_and_relative_features():
    vector = state_to_vector(state(), state(10))
    assert len(vector) == FEATURE_COUNT == len(FEATURE_NAMES) == 18
    assert vector[12:15] == [10.0, 10.0, 10.0]
    array = validate_sequence([vector] * SEQUENCE_LENGTH)
    assert array.shape == (20, 18)
    assert array.dtype == np.float32


def test_invalid_sequence_rejected():
    with pytest.raises(ValueError):
        validate_sequence([[0.0] * 18] * 19)


def test_risk_labels_are_stable():
    assert event_label("LOW") == 0
    assert event_label("MEDIUM") == 1
    assert event_label("HIGH") == 2
