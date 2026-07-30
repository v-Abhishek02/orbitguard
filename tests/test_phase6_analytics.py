from backend.analytics_service import _altitude_band, _hour_bucket
from datetime import datetime, timezone


def test_altitude_band_from_midpoint():
    payload = {"midpoint": {"x_km": 6871, "y_km": 0, "z_km": 0}}
    assert _altitude_band(payload) == "500–800 km"


def test_hour_bucket():
    value = datetime(2026, 7, 30, 12, 34, tzinfo=timezone.utc)
    assert _hour_bucket(value, 24).endswith("12:00:00+00:00")
    assert _hour_bucket(value, 168) == "2026-07-30"
