from backend.operator_service import EVENT_STATUSES, ROLES

def test_phase5_role_and_workflow_constants():
    assert "ADMINISTRATOR" in ROLES
    assert "MISSION_DIRECTOR" in ROLES
    assert "FLIGHT_OPERATOR" in ROLES
    assert "ACKNOWLEDGED" in EVENT_STATUSES
    assert "RESOLVED" in EVENT_STATUSES
