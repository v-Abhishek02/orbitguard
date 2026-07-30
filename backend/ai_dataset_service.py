"""Phase 7A sequence-dataset builder for ORBITGUARD.

Builds leakage-resistant 20x18 samples from persisted orbit snapshots around
persisted conjunction events. It never invents missing timesteps.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from sqlalchemy import and_, desc, select

from backend.ai_feature_schema import FEATURE_NAMES, SEQUENCE_LENGTH, event_label, sequence_quality, state_to_vector
from backend.database import database_manager
from backend.database_models import conjunction_events, orbit_snapshots


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


class AIDatasetService:
    def schema(self) -> dict[str, Any]:
        return {
            "sequence_length": SEQUENCE_LENGTH,
            "feature_count": len(FEATURE_NAMES),
            "input_shape": [SEQUENCE_LENGTH, len(FEATURE_NAMES)],
            "coordinate_frame": "TEME Cartesian",
            "features": list(FEATURE_NAMES),
            "labels": {"0": "LOW", "1": "MED", "2": "HIGH"},
            "policy": "No interpolation or synthetic filling in Phase 7A.",
        }

    def preview(self, hours: int = 168, limit: int = 100) -> dict[str, Any]:
        hours = max(1, min(int(hours), 24 * 365))
        limit = max(1, min(int(limit), 1000))
        if not database_manager.enabled:
            return self._empty("Database persistence is disabled.")

        since = datetime.now(timezone.utc) - timedelta(hours=hours)
        query = (
            select(conjunction_events)
            .where(conjunction_events.c.assessment_epoch_utc >= since)
            .order_by(desc(conjunction_events.c.assessment_epoch_utc))
            .limit(limit)
        )
        with database_manager.engine().connect() as connection:
            events = connection.execute(query).mappings().all()

        samples: list[dict[str, Any]] = []
        skipped = Counter()
        for event in events:
            result = self._build_event_sample(dict(event))
            if result.get("sample"):
                samples.append(result["sample"])
            else:
                skipped[result.get("reason", "unknown")] += 1

        labels = Counter(sample["risk"] for sample in samples)
        group_ids = {sample["group_id"] for sample in samples}
        epochs = [sample["assessment_epoch_utc"] for sample in samples]
        return {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "requested_events": len(events),
            "valid_samples": len(samples),
            "skipped_samples": sum(skipped.values()),
            "skip_reasons": dict(skipped),
            "class_distribution": dict(labels),
            "unique_object_pair_groups": len(group_ids),
            "earliest_sample_utc": min(epochs) if epochs else None,
            "latest_sample_utc": max(epochs) if epochs else None,
            "schema": self.schema(),
            "samples": samples[:10],
            "ready_for_training": len(samples) >= 100 and len(labels) >= 2,
            "training_blocker": None if len(samples) >= 100 and len(labels) >= 2 else "Collect at least 100 valid samples across at least two risk classes.",
        }

    def split_plan(self, hours: int = 24 * 90, limit: int = 1000) -> dict[str, Any]:
        preview = self.preview(hours=hours, limit=limit)
        samples = preview.get("samples", [])
        # The preview intentionally includes only a safe small sample subset.
        # This endpoint documents the production split contract rather than
        # claiming a split was executed over hidden rows.
        return {
            "strategy": "chronological grouped holdout",
            "group_key": "sorted NORAD pair",
            "ordering_key": "assessment_epoch_utc",
            "train_fraction": 0.70,
            "validation_fraction": 0.15,
            "test_fraction": 0.15,
            "requirements": [
                "No NORAD pair may appear in more than one split.",
                "The test split remains untouched until final evaluation.",
                "Validation and test epochs must not precede training epochs where feasible.",
                "Scaler parameters are fitted on training data only.",
            ],
            "preview_valid_samples": preview.get("valid_samples", 0),
            "preview_examples": len(samples),
            "ready_for_training": preview.get("ready_for_training", False),
        }

    def _build_event_sample(self, event: dict[str, Any]) -> dict[str, Any]:
        event_epoch = _utc(event["assessment_epoch_utc"])
        object1 = int(event["object1_norad_id"])
        object2 = int(event["object2_norad_id"])
        query = (
            select(orbit_snapshots)
            .where(and_(
                orbit_snapshots.c.norad_id.in_([object1, object2]),
                orbit_snapshots.c.epoch_utc <= event_epoch,
            ))
            .order_by(desc(orbit_snapshots.c.epoch_utc))
            .limit(SEQUENCE_LENGTH * 2 * 3)
        )
        with database_manager.engine().connect() as connection:
            rows = connection.execute(query).mappings().all()

        by_epoch: dict[datetime, dict[int, dict[str, Any]]] = {}
        for row in rows:
            epoch = _utc(row["epoch_utc"])
            by_epoch.setdefault(epoch, {})[int(row["norad_id"])] = dict(row)
        paired = [(epoch, states) for epoch, states in sorted(by_epoch.items()) if object1 in states and object2 in states]
        if len(paired) < SEQUENCE_LENGTH:
            return {"sample": None, "reason": "insufficient_paired_snapshots"}
        paired = paired[-SEQUENCE_LENGTH:]
        try:
            sequence = np.asarray([state_to_vector(states[object1], states[object2]) for _, states in paired], dtype=np.float32)
            quality = sequence_quality(sequence)
            label = event_label(event["risk"])
        except ValueError:
            return {"sample": None, "reason": "invalid_numeric_state"}

        a, b = sorted((object1, object2))
        return {"sample": {
            "event_id": event["event_id"],
            "group_id": f"{a}:{b}",
            "object1_norad_id": object1,
            "object2_norad_id": object2,
            "assessment_epoch_utc": event_epoch.isoformat(),
            "sequence_start_utc": paired[0][0].isoformat(),
            "sequence_end_utc": paired[-1][0].isoformat(),
            "shape": list(sequence.shape),
            "risk": str(event["risk"]).upper(),
            "label": label,
            "quality": quality,
        }}

    def _empty(self, error: str) -> dict[str, Any]:
        return {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "requested_events": 0, "valid_samples": 0, "skipped_samples": 0, "skip_reasons": {}, "class_distribution": {}, "unique_object_pair_groups": 0, "schema": self.schema(), "samples": [], "ready_for_training": False, "training_blocker": error, "error": error}


ai_dataset_service = AIDatasetService()
