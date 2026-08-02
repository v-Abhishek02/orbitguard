import numpy as np

from backend.ai_feature_schema import (
    risk_band_for_distance,
    sequence_hash,
    sequence_integrity,
)


def _valid_sequence() -> np.ndarray:
    sequence = np.zeros((20, 18), dtype=np.float32)
    for index in range(20):
        sequence[index, 0:3] = [7000 + index, index * 2, index * 3]
        sequence[index, 3:6] = [0.0, 7.5, 0.01 * index]
        sequence[index, 6:9] = [7030 + index, index * 2 + 1, index * 3 + 2]
        sequence[index, 9:12] = [0.02, 7.49, 0.01 * index + 0.001]
        sequence[index, 12:18] = sequence[index, 6:12] - sequence[index, 0:6]
    return sequence


def test_distance_band_semantics_are_stable():
    assert risk_band_for_distance(4.999) == "HIGH"
    assert risk_band_for_distance(5.0) == "MED"
    assert risk_band_for_distance(19.999) == "MED"
    assert risk_band_for_distance(20.0) == "LOW"
    assert risk_band_for_distance(49.999) == "LOW"
    assert risk_band_for_distance(50.0) == "SAFE"
    assert risk_band_for_distance(100.0) == "SAFE"


def test_zero_relative_state_is_rejected():
    sequence = _valid_sequence()
    sequence[:, 6:12] = sequence[:, 0:6]
    sequence[:, 12:18] = 0.0
    report = sequence_integrity(
        sequence,
        object1_norad_id=1,
        object2_norad_id=2,
    )
    assert report["valid"] is False
    assert "zero_relative_position_all_timesteps" in report["reasons"]
    assert "zero_relative_velocity_all_timesteps" in report["reasons"]


def test_identical_norad_pair_is_rejected():
    report = sequence_integrity(
        _valid_sequence(),
        object1_norad_id=25544,
        object2_norad_id=25544,
    )
    assert report["valid"] is False
    assert "identical_norad_pair" in report["reasons"]


def test_sequence_hash_is_deterministic_and_sensitive():
    first = _valid_sequence()
    second = first.copy()
    assert sequence_hash(first) == sequence_hash(second)
    second[10, 0] += 0.1
    assert sequence_hash(first) != sequence_hash(second)


def test_excessive_duplicate_timesteps_are_rejected():
    sequence = _valid_sequence()
    sequence[5:] = sequence[4]
    report = sequence_integrity(
        sequence,
        object1_norad_id=1,
        object2_norad_id=2,
        max_duplicate_fraction=0.20,
    )
    assert report["valid"] is False
    assert "excessive_duplicate_state_timesteps" in report["reasons"]
