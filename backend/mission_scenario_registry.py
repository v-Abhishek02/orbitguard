"""Stable immutable mission-scenario registry for Phase 8B.2."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

from backend.config import settings


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class MissionScenarioRegistry:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root or settings.ppo_scenario_registry_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self._lock = RLock()
        if not self.index_path.exists():
            self.index_path.write_text(json.dumps({"schema_version": "mission-scenario-registry-v1", "scenarios": []}, indent=2), encoding="utf-8")

    def _index(self) -> dict[str, Any]:
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def _write_index(self, data: dict[str, Any]) -> None:
        temp = self.index_path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temp.replace(self.index_path)

    def capture(self, payload: dict[str, Any], *, source_type: str, source_event_id: str | None = None) -> dict[str, Any]:
        object1 = payload.get("object1") or {}
        object2 = payload.get("object2") or {}
        immutable = {
            "source_type": source_type.upper(),
            "source_event_id": source_event_id,
            "assessment_epoch_utc": payload.get("assessment_epoch_utc"),
            "risk": str(payload.get("risk") or "UNKNOWN").upper(),
            "object1": object1,
            "object2": object2,
            "miss_distance_km": payload.get("miss_distance_km"),
            "relative_velocity_km_s": payload.get("relative_velocity_km_s"),
            "cnn_assessment": payload.get("cnn_assessment") or payload.get("ai") or {},
            "pinn_assessment": payload.get("pinn_assessment") or {},
            "schema_version": "mission-scenario-v1",
        }
        digest = hashlib.sha256(_canonical(immutable).encode("utf-8")).hexdigest()
        scenario_id = f"scenario-{digest[:16]}"
        record = {
            **immutable,
            "scenario_id": scenario_id,
            "immutable_hash": digest,
            "captured_at_utc": _utc_now(),
            "replay_count": 0,
            "operator_approval_required": True,
            "autonomous_maneuver_execution": False,
        }
        with self._lock:
            path = self.root / f"{scenario_id}.json"
            if not path.exists():
                path.write_text(json.dumps(record, indent=2), encoding="utf-8")
                index = self._index()
                index["scenarios"] = [item for item in index.get("scenarios", []) if item.get("scenario_id") != scenario_id]
                index["scenarios"].append({
                    "scenario_id": scenario_id,
                    "source_type": record["source_type"],
                    "source_event_id": source_event_id,
                    "risk": record["risk"],
                    "captured_at_utc": record["captured_at_utc"],
                    "immutable_hash": digest,
                })
                index["updated_at_utc"] = _utc_now()
                self._write_index(index)
        return self.get(scenario_id)

    def get(self, scenario_id: str) -> dict[str, Any]:
        path = self.root / f"{scenario_id}.json"
        if not path.exists():
            raise KeyError(f"Unknown scenario_id {scenario_id}")
        return json.loads(path.read_text(encoding="utf-8"))

    def list(self, *, risk: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        items = list(reversed(self._index().get("scenarios", [])))
        if risk:
            items = [item for item in items if item.get("risk") == risk.upper()]
        return items[:limit]

    def replay(self, scenario_id: str) -> dict[str, Any]:
        with self._lock:
            record = self.get(scenario_id)
            record["replay_count"] = int(record.get("replay_count", 0)) + 1
            record["last_replayed_at_utc"] = _utc_now()
            (self.root / f"{scenario_id}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            return record


mission_scenario_registry = MissionScenarioRegistry()
