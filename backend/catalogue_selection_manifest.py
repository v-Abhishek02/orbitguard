"""Helpers for inspecting ORBITGUARD catalogue-selection manifests."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_selection_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"selection_id", "selected_norad_ids", "objects", "seed"}
    missing = sorted(required.difference(payload))
    if missing:
        raise ValueError(f"Invalid selection manifest; missing: {', '.join(missing)}")
    return payload


def selection_summary(path: Path) -> dict[str, Any]:
    payload = read_selection_manifest(path)
    return {
        "selection_id": payload["selection_id"],
        "selected_objects": payload.get("selected_objects", len(payload["selected_norad_ids"])),
        "priority_selected": payload.get("priority_selected", 0),
        "object_type_distribution": payload.get("object_type_distribution", {}),
        "altitude_band_distribution": payload.get("altitude_band_distribution", {}),
        "inclination_band_distribution": payload.get("inclination_band_distribution", {}),
        "seed": payload["seed"],
    }
