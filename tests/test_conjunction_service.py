"""Small deterministic smoke test for the Phase 3 KD-Tree screen."""
from unittest.mock import patch

from backend.conjunction_service import ConjunctionService


def state(norad_id, x, y, z, vx=0.0, vy=0.0, vz=0.0):
    return {
        "norad_id": norad_id,
        "name": f"TEST-{norad_id}",
        "object_type": "PAYLOAD" if norad_id == 1 else "DEBRIS",
        "x_km": x,
        "y_km": y,
        "z_km": z,
        "vx_km_s": vx,
        "vy_km_s": vy,
        "vz_km_s": vz,
    }


def test_conjunction_service():
    synthetic = [
        state(1, 7000.0, 0.0, 0.0, 0.0, 7.5, 0.0),
        state(2, 7004.0, 0.0, 0.0, 0.0, -7.5, 0.0),
        state(3, 7100.0, 0.0, 0.0),
    ]
    service = ConjunctionService()
    with patch("backend.conjunction_service.orbit_service.get_all_objects", return_value=synthetic), patch(
        "backend.conjunction_service.orbit_service.status",
        return_value={"last_propagation_utc": "2026-01-01T00:00:00+00:00"},
    ):
        result = service.scan_now()

    events = service.get_events()
    assert result["event_count"] == 1, result
    assert events[0]["risk"] == "HIGH", events[0]
    assert events[0]["object1"]["norad_id"] == 1
    assert events[0]["object2"]["norad_id"] == 2
    print("Phase 3 conjunction smoke test OK")


if __name__ == "__main__":
    test_conjunction_service()
