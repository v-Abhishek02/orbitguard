from collections import Counter

import numpy as np
import pytest

from backend.ai_dataset_service import AIDatasetService
from backend.ai_training_service import _class_weights, grouped_chronological_split


def _sample(group: str, label: int, epoch: str):
    return {
        "group_id": group,
        "label": label,
        "risk": ["LOW", "MED", "HIGH"][label],
        "assessment_epoch_utc": epoch,
        "sequence": np.zeros((20, 18), dtype=np.float32),
    }


def test_balanced_selection_caps_majority_class():
    buckets = {
        "LOW": [_sample(f"l{i}", 0, f"2026-01-{i+1:02d}T00:00:00+00:00") for i in range(6)],
        "MED": [_sample(f"m{i}", 1, f"2026-02-{i+1:02d}T00:00:00+00:00") for i in range(3)],
        "HIGH": [_sample(f"h{i}", 2, f"2026-03-{i+1:02d}T00:00:00+00:00") for i in range(30)],
    }
    selected = AIDatasetService._select_samples(buckets, limit=9, balanced=True)
    counts = Counter(row["risk"] for row in selected)
    assert counts["LOW"] == 3
    assert counts["MED"] == 3
    assert counts["HIGH"] == 3


def test_class_weights_require_all_three_classes():
    with pytest.raises(RuntimeError):
        _class_weights(np.asarray([1, 2, 2, 2], dtype=np.int64))


def test_class_aware_grouped_split_repairs_minority_coverage_without_leakage():
    # Chronological blocks make the naive 70/15/15 split miss classes in holdouts.
    samples = []
    day = 1
    for label, prefix in ((0, "low"), (1, "med"), (2, "high")):
        for index in range(10):
            samples.append(
                _sample(
                    f"{prefix}-{index}",
                    label,
                    f"2026-01-{day:02d}T00:00:00+00:00",
                )
            )
            day += 1

    splits = grouped_chronological_split(samples)
    group_sets = {
        name: {row["group_id"] for row in rows} for name, rows in splits.items()
    }

    assert not (group_sets["train"] & group_sets["validation"])
    assert not (group_sets["train"] & group_sets["test"])
    assert not (group_sets["validation"] & group_sets["test"])
    for rows in splits.values():
        assert {row["label"] for row in rows} == {0, 1, 2}


def test_grouped_split_rejects_fewer_than_three_minority_groups():
    samples = []
    for index in range(8):
        samples.append(_sample(f"low-{index}", 0, f"2026-01-{index+1:02d}T00:00:00+00:00"))
        samples.append(_sample(f"high-{index}", 2, f"2026-02-{index+1:02d}T00:00:00+00:00"))
    samples.append(_sample("med-1", 1, "2026-03-01T00:00:00+00:00"))
    samples.append(_sample("med-2", 1, "2026-03-02T00:00:00+00:00"))

    with pytest.raises(RuntimeError, match="at least three distinct NORAD-pair groups"):
        grouped_chronological_split(samples)
