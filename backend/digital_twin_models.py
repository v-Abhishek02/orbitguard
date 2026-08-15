"""Schema helpers for Phase 10A.1 live orbital digital twins."""
from __future__ import annotations

from copy import deepcopy
from typing import Any

DIGITAL_TWIN_SCHEMA_VERSION = "orbitguard-digital-twin-v1"


def governance_contract() -> dict[str, bool]:
    """Return the non-negotiable mission-safety contract."""
    return {
        "operator_approval_required": True,
        "autonomous_maneuver_execution": False,
        "maneuver_authorized": False,
    }


def copy_mapping(value: dict[str, Any] | None) -> dict[str, Any]:
    return deepcopy(value) if isinstance(value, dict) else {}
