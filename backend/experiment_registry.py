"""Atomic file-backed AI experiment registry for ORBITGUARD Phase 8D."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import threading
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.config import settings

_ALLOWED_STATUSES = {
    "CANDIDATE",
    "GOVERNANCE_PASSED",
    "ACTIVE",
    "REJECTED",
    "ARCHIVED",
    "RESEARCH_BASELINE",
}
_OPERATIONAL_MODEL_TYPES = {
    "CNN_LSTM",
    "CNN_BILSTM",
    "CNN_BILSTM_OPTIMIZED",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _git_value(*args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=settings.project_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = completed.stdout.strip()
    return value or None


def runtime_metadata() -> dict[str, Any]:
    try:
        import tensorflow as tf  # type: ignore
        tensorflow_version: str | None = tf.__version__
    except Exception:
        tensorflow_version = None
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "tensorflow_version": tensorflow_version,
        "git_commit": _git_value("rev-parse", "HEAD"),
        "git_branch": _git_value("branch", "--show-current"),
        "git_dirty": bool(_git_value("status", "--porcelain")),
    }


class ExperimentRegistry:
    """Small, deterministic registry with atomic JSON persistence."""

    schema_version = "orbitguard-experiment-registry-v1"

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root or settings.experiment_registry_root)
        self.registry_path = self.root / "registry.json"
        self.active_path = self.root / "active_models.json"
        self.archive_dir = self.root / "archived"
        self._lock = threading.RLock()
        self.root.mkdir(parents=True, exist_ok=True)
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_files()

    def _ensure_files(self) -> None:
        if not self.registry_path.exists():
            self._atomic_write(self.registry_path, {
                "schema_version": self.schema_version,
                "experiments": [],
                "updated_at_utc": _utc_now(),
            })
        if not self.active_path.exists():
            self._atomic_write(self.active_path, {
                "schema_version": self.schema_version,
                "active_by_family": {},
                "updated_at_utc": _utc_now(),
            })

    @staticmethod
    def _atomic_write(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )
        os.replace(temporary, path)

    @staticmethod
    def _read(path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def model_family(model_type: str) -> str:
        normalized = str(model_type).strip().upper()
        if normalized in _OPERATIONAL_MODEL_TYPES:
            return "CNN_COLLISION_RISK"
        if normalized.startswith("PINN"):
            return "PINN_PHYSICS_CONSISTENCY"
        if normalized.startswith("PPO"):
            return "PPO_MANEUVER_POLICY"
        if "GAT" in normalized or normalized.startswith("GNN") or "GRAPH" in normalized:
            return "GNN_NEIGHBOURHOOD_RISK"
        return normalized or "UNKNOWN"

    def read(self) -> dict[str, Any]:
        with self._lock:
            return deepcopy(self._read(self.registry_path))

    def list(
        self,
        *,
        model_type: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        experiments = self.read().get("experiments", [])
        if model_type:
            normalized = model_type.upper()
            experiments = [x for x in experiments if x.get("model_type") == normalized]
        if status:
            normalized_status = status.upper()
            experiments = [x for x in experiments if x.get("status") == normalized_status]
        return sorted(
            experiments,
            key=lambda item: item.get("created_at_utc", ""),
            reverse=True,
        )

    def get(self, experiment_id: str) -> dict[str, Any]:
        for experiment in self.list():
            if experiment.get("experiment_id") == experiment_id:
                return experiment
        raise KeyError(f"Unknown experiment_id {experiment_id}")

    def register(self, payload: dict[str, Any], *, replace: bool = False) -> dict[str, Any]:
        experiment_id = str(payload.get("experiment_id") or "").strip()
        model_type = str(payload.get("model_type") or "").strip().upper()
        if not experiment_id or not model_type:
            raise ValueError("experiment_id and model_type are required.")

        gates = payload.get("activation_gates") or {}
        passed = bool(gates.get("passed", False))
        requested_status = str(payload.get("status") or "").strip().upper()
        if requested_status:
            if requested_status not in _ALLOWED_STATUSES:
                raise ValueError(f"Unsupported experiment status {requested_status!r}.")
            status = requested_status
        else:
            status = "GOVERNANCE_PASSED" if passed else "RESEARCH_BASELINE"

        entry = deepcopy(payload)
        entry.update({
            "experiment_id": experiment_id,
            "model_type": model_type,
            "model_family": self.model_family(model_type),
            "status": status,
            "governance_passed": passed,
            "created_at_utc": str(payload.get("created_at_utc") or _utc_now()),
            "registered_at_utc": _utc_now(),
            "runtime": payload.get("runtime") or runtime_metadata(),
            "operator_approval_required": True,
            "autonomous_maneuver_execution": False,
        })

        with self._lock:
            registry = self._read(self.registry_path)
            experiments = registry.setdefault("experiments", [])
            existing_index = next(
                (i for i, item in enumerate(experiments) if item.get("experiment_id") == experiment_id),
                None,
            )
            if existing_index is not None and not replace:
                return deepcopy(experiments[existing_index])
            if existing_index is None:
                experiments.append(entry)
            else:
                experiments[existing_index] = entry
            registry["updated_at_utc"] = _utc_now()
            self._atomic_write(self.registry_path, registry)
        return deepcopy(entry)

    def active(self) -> dict[str, Any]:
        with self._lock:
            active = self._read(self.active_path)
            resolved: dict[str, Any] = {}
            for family, experiment_id in active.get("active_by_family", {}).items():
                try:
                    resolved[family] = self.get(str(experiment_id))
                except KeyError:
                    continue
            return {
                "schema_version": self.schema_version,
                "active_by_family": resolved,
                "updated_at_utc": active.get("updated_at_utc"),
            }

    def activate(self, experiment_id: str) -> dict[str, Any]:
        experiment = self.get(experiment_id)
        if not experiment.get("governance_passed"):
            raise RuntimeError("Experiment activation blocked because governance gates did not pass.")
        if experiment.get("model_family") in {
            "PPO_MANEUVER_POLICY",
            "GNN_NEIGHBOURHOOD_RISK",
            "PINN_PHYSICS_CONSISTENCY",
        } and not bool(experiment.get("operational_approval", False)):
            raise RuntimeError(
                "Experiment is a governed research candidate and lacks explicit operational approval."
            )

        family = str(experiment["model_family"])
        with self._lock:
            registry = self._read(self.registry_path)
            for item in registry.get("experiments", []):
                if item.get("model_family") == family and item.get("status") == "ACTIVE":
                    item["status"] = "GOVERNANCE_PASSED"
                    item["deactivated_at_utc"] = _utc_now()
                if item.get("experiment_id") == experiment_id:
                    item["status"] = "ACTIVE"
                    item["activated_at_utc"] = _utc_now()
            registry["updated_at_utc"] = _utc_now()
            self._atomic_write(self.registry_path, registry)

            active = self._read(self.active_path)
            active.setdefault("active_by_family", {})[family] = experiment_id
            active["updated_at_utc"] = _utc_now()
            self._atomic_write(self.active_path, active)
        return self.get(experiment_id)

    def archive(self, experiment_id: str) -> dict[str, Any]:
        with self._lock:
            registry = self._read(self.registry_path)
            target: dict[str, Any] | None = None
            for item in registry.get("experiments", []):
                if item.get("experiment_id") == experiment_id:
                    item["status"] = "ARCHIVED"
                    item["archived_at_utc"] = _utc_now()
                    target = deepcopy(item)
                    break
            if target is None:
                raise KeyError(f"Unknown experiment_id {experiment_id}")
            registry["updated_at_utc"] = _utc_now()
            self._atomic_write(self.registry_path, registry)

            active = self._read(self.active_path)
            family = str(target.get("model_family"))
            if active.get("active_by_family", {}).get(family) == experiment_id:
                active["active_by_family"].pop(family, None)
                active["updated_at_utc"] = _utc_now()
                self._atomic_write(self.active_path, active)

            self._atomic_write(self.archive_dir / f"{experiment_id}.json", target)
        return target


experiment_registry = ExperimentRegistry()
