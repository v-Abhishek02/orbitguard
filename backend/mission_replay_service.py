"""Persistent immutable mission replay registry for ORBITGUARD Phase 9C."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from backend.config import settings
from backend.mission_replay_models import (
    REPLAY_SCHEMA_VERSION,
    ReplayRecord,
    ReplaySnapshot,
)


class MissionReplayService:
    """Store and verify immutable evidence snapshots.

    Captured AI outputs are never recomputed during replay. Only replay usage
    metadata (count and last replay time) may change after capture.
    """

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root or settings.mission_replay_root).expanduser()
        self.records_dir = self.root / "records"
        self.registry_path = self.root / "registry.json"
        self._lock = threading.RLock()
        self._ensure_storage()

    def status(self) -> dict[str, Any]:
        entries = self.list_records()
        valid = sum(1 for item in entries if item.get("integrity_valid") is True)
        return {
            "phase": "9C",
            "checkpoint": 1,
            "label": "MISSION_REPLAY_REGISTRY_READY",
            "schema_version": REPLAY_SCHEMA_VERSION,
            "storage_root": str(self.root),
            "records": len(entries),
            "integrity_valid_records": valid,
            "replay_mode": "IMMUTABLE_EVIDENCE_REPLAY",
            "model_execution_replayed": False,
            "operator_approval_required": True,
            "autonomous_maneuver_execution": False,
            "maneuver_authorized": False,
        }

    def capture(
        self,
        *,
        event_id: str,
        conjunction: Mapping[str, Any],
        xai: Mapping[str, Any],
        mission_intelligence: Mapping[str, Any],
        timeline: Mapping[str, Any],
        model_versions: Mapping[str, Any] | None = None,
        operator_status: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        normalized = str(event_id or "").strip()
        if not normalized:
            raise ValueError("A non-empty event_id is required.")

        for name, value in (
            ("conjunction", conjunction),
            ("xai", xai),
            ("mission_intelligence", mission_intelligence),
            ("timeline", timeline),
        ):
            if not isinstance(value, Mapping):
                raise TypeError(f"{name} must be a mapping.")

        self._validate_event_identity(
            normalized,
            xai=xai,
            mission_intelligence=mission_intelligence,
            timeline=timeline,
        )

        snapshot = ReplaySnapshot(
            event_id=normalized,
            conjunction=self._json_copy(conjunction),
            xai=self._json_copy(xai),
            mission_intelligence=self._json_copy(mission_intelligence),
            timeline=self._json_copy(timeline),
            model_versions=self._json_copy(model_versions or self._discover_model_versions(xai)),
            operator_status=self._json_copy(operator_status or {}),
            governance={
                "operator_approval_required": True,
                "autonomous_maneuver_execution": False,
                "maneuver_authorized": False,
            },
        ).to_dict()
        immutable_hash = self._snapshot_hash(snapshot)

        with self._lock:
            existing = self._find_by_hash(immutable_hash)
            if existing is not None:
                return existing

            replay_id = f"replay-{uuid.uuid4().hex[:16]}"
            record = ReplayRecord(
                replay_id=replay_id,
                event_id=normalized,
                captured_at_utc=self._now(),
                immutable_hash=immutable_hash,
                snapshot=snapshot,
            ).to_dict()
            self._atomic_write_json(self._record_path(replay_id), record)
            registry = self._load_registry()
            registry["records"].append(self._summary(record, integrity_valid=True))
            registry["updated_at_utc"] = self._now()
            self._atomic_write_json(self.registry_path, registry)
            return deepcopy(record)

    def get(self, replay_id: str, *, verify_integrity: bool = True) -> dict[str, Any]:
        normalized = self._normalize_replay_id(replay_id)
        path = self._record_path(normalized)
        if not path.exists():
            raise KeyError(f"Mission replay not found: {normalized}")
        record = self._read_json(path)
        if verify_integrity and not self.verify(record):
            raise RuntimeError(f"Mission replay integrity verification failed: {normalized}")
        return deepcopy(record)

    def list_records(self, *, event_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            registry = self._load_registry()
            results: list[dict[str, Any]] = []
            for summary in registry.get("records", []):
                if event_id and summary.get("event_id") != event_id:
                    continue
                item = deepcopy(summary)
                path = self._record_path(str(item.get("replay_id") or ""))
                try:
                    record = self._read_json(path)
                    item["integrity_valid"] = self.verify(record)
                    item["replay_count"] = int(record.get("replay_count", 0))
                    item["last_replayed_at_utc"] = record.get("last_replayed_at_utc")
                except Exception:
                    item["integrity_valid"] = False
                results.append(item)
            return sorted(results, key=lambda item: str(item.get("captured_at_utc") or ""), reverse=True)

    def replay(self, replay_id: str) -> dict[str, Any]:
        """Return stored evidence and increment usage metadata without rerunning models."""
        normalized = self._normalize_replay_id(replay_id)
        with self._lock:
            record = self.get(normalized, verify_integrity=True)
            record["replay_count"] = int(record.get("replay_count", 0)) + 1
            record["last_replayed_at_utc"] = self._now()
            self._atomic_write_json(self._record_path(normalized), record)
            return {
                **deepcopy(record),
                "replay": {
                    "mode": "IMMUTABLE_EVIDENCE_REPLAY",
                    "model_execution_replayed": False,
                    "maneuver_executed": False,
                },
            }

    def verify(self, record_or_id: Mapping[str, Any] | str) -> bool:
        if isinstance(record_or_id, str):
            record = self.get(record_or_id, verify_integrity=False)
        elif isinstance(record_or_id, Mapping):
            record = dict(record_or_id)
        else:
            return False
        if record.get("schema_version") != REPLAY_SCHEMA_VERSION:
            return False
        snapshot = record.get("snapshot")
        expected = str(record.get("immutable_hash") or "")
        return isinstance(snapshot, Mapping) and bool(expected) and self._snapshot_hash(snapshot) == expected

    def _find_by_hash(self, immutable_hash: str) -> dict[str, Any] | None:
        for summary in self._load_registry().get("records", []):
            if summary.get("immutable_hash") == immutable_hash:
                replay_id = str(summary.get("replay_id") or "")
                try:
                    return self.get(replay_id, verify_integrity=True)
                except (KeyError, RuntimeError):
                    return None
        return None

    @staticmethod
    def _validate_event_identity(event_id: str, **documents: Mapping[str, Any]) -> None:
        for name, document in documents.items():
            candidate = str(document.get("event_id") or "").strip()
            if candidate and candidate != event_id:
                raise ValueError(
                    f"{name}.event_id {candidate!r} does not match requested event_id {event_id!r}."
                )

    @staticmethod
    def _discover_model_versions(xai: Mapping[str, Any]) -> dict[str, Any]:
        versions: dict[str, Any] = {}
        components = xai.get("components")
        if isinstance(components, Mapping):
            for name, raw in components.items():
                if not isinstance(raw, Mapping):
                    continue
                versions[str(name).upper()] = {
                    "model_id": raw.get("model_id"),
                    "model_version": raw.get("model_version"),
                    "status": raw.get("status"),
                    "operationally_approved": bool(raw.get("operationally_approved")),
                }
        governance = xai.get("governance")
        if isinstance(governance, Mapping):
            versions["active_experiments"] = deepcopy(governance.get("active_experiments") or {})
        return versions

    def _ensure_storage(self) -> None:
        self.records_dir.mkdir(parents=True, exist_ok=True)
        if not self.registry_path.exists():
            self._atomic_write_json(
                self.registry_path,
                {
                    "schema_version": "orbitguard-mission-replay-registry-v1",
                    "records": [],
                    "updated_at_utc": self._now(),
                },
            )

    def _load_registry(self) -> dict[str, Any]:
        self._ensure_storage()
        registry = self._read_json(self.registry_path)
        if not isinstance(registry.get("records"), list):
            raise RuntimeError("Mission replay registry is malformed.")
        return registry

    def _record_path(self, replay_id: str) -> Path:
        return self.records_dir / f"{replay_id}.json"

    @staticmethod
    def _normalize_replay_id(replay_id: str) -> str:
        normalized = str(replay_id or "").strip()
        if not normalized or any(token in normalized for token in ("/", "\\", "..")):
            raise ValueError("Invalid replay_id.")
        return normalized

    @staticmethod
    def _summary(record: Mapping[str, Any], *, integrity_valid: bool) -> dict[str, Any]:
        snapshot = record.get("snapshot") if isinstance(record.get("snapshot"), Mapping) else {}
        intelligence = snapshot.get("mission_intelligence") if isinstance(snapshot, Mapping) else {}
        timeline = snapshot.get("timeline") if isinstance(snapshot, Mapping) else {}
        return {
            "replay_id": record.get("replay_id"),
            "event_id": record.get("event_id"),
            "captured_at_utc": record.get("captured_at_utc"),
            "immutable_hash": record.get("immutable_hash"),
            "risk": intelligence.get("risk") if isinstance(intelligence, Mapping) else None,
            "mission_decision": intelligence.get("mission_decision") if isinstance(intelligence, Mapping) else None,
            "stage_count": timeline.get("stage_count") if isinstance(timeline, Mapping) else None,
            "integrity_valid": integrity_valid,
        }

    @classmethod
    def _snapshot_hash(cls, snapshot: Mapping[str, Any]) -> str:
        payload = json.dumps(
            cls._json_copy(snapshot),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _json_copy(value: Mapping[str, Any]) -> dict[str, Any]:
        return json.loads(json.dumps(dict(value), ensure_ascii=False, allow_nan=False))

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise RuntimeError(f"Expected JSON object in {path}.")
        return data

    @staticmethod
    def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()


mission_replay_service = MissionReplayService()
