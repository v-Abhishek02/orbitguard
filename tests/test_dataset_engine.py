from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from sgp4.api import Satrec

from backend.dataset_registry import stable_dataset_id
from backend.historical_propagator import HistoricalElement, time_grid


def test_dataset_id_is_reproducible_and_sensitive():
    first = stable_dataset_id({"a": 1, "b": [2, 3]})
    second = stable_dataset_id({"b": [2, 3], "a": 1})
    changed = stable_dataset_id({"a": 2, "b": [2, 3]})
    assert first == second
    assert first != changed


def test_time_grid_is_inclusive_and_regular():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    values = list(time_grid(start, start + timedelta(minutes=10), 300))
    assert len(values) == 3
    assert (values[1] - values[0]).total_seconds() == 300


def test_historical_element_contract():
    element = HistoricalElement(
        norad_id=25544,
        name="ISS",
        object_type="PAYLOAD",
        epoch=datetime(2026, 1, 1, tzinfo=timezone.utc),
        line1="1 25544U 98067A   26001.00000000  .00000000  00000-0  00000-0 0  9999",
        line2="2 25544  51.6400 100.0000 0005000   0.0000   0.0000 15.50000000123456",
    )
    assert element.norad_id == 25544
    assert element.object_type == "PAYLOAD"
