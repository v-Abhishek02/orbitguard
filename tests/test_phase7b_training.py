import numpy as np
from backend.ai_training_service import grouped_chronological_split, _fit_scaler, _scale


def _sample(group, epoch, label=0):
    return {"group_id": group, "assessment_epoch_utc": epoch, "label": label, "sequence": np.ones((20, 18), dtype=np.float32)}


def test_grouped_split_has_no_leakage():
    rows = []
    for g in range(20):
        for i in range(5):
            rows.append(_sample(f"{g}:{g+1}", f"2026-01-{g+1:02d}T00:0{i}:00+00:00", g % 3))
    splits = grouped_chronological_split(rows)
    groups = {name: {x["group_id"] for x in values} for name, values in splits.items()}
    assert not groups["train"] & groups["validation"]
    assert not groups["train"] & groups["test"]
    assert not groups["validation"] & groups["test"]


def test_scaler_keeps_shape_and_centers_training_data():
    x = np.arange(10 * 20 * 18, dtype=np.float32).reshape(10, 20, 18)
    scaler = _fit_scaler(x)
    transformed = _scale(scaler, x)
    assert transformed.shape == (10, 20, 18)
    assert np.allclose(transformed.reshape(-1, 18).mean(axis=0), 0.0, atol=1e-5)
