"""Leakage-safe Phase 7A/7B dataset builder for ORBITGUARD.

The builder creates canonical 20x18 samples from persisted orbit snapshots and
persisted conjunction events. A sequence uses only observations at or before
its event assessment epoch. Snapshot values are never interpolated, copied, or
synthetically filled.

Important implementation details:
* Candidate events are examined newest-first. Older persisted events may predate
  the snapshot archive and therefore cannot form leakage-safe sequences.
* More candidates than the requested output limit are examined so invalid old
  or sparse events do not hide valid recent samples.
* Snapshot histories are loaded in one batched query and indexed in memory,
  avoiding two database queries for every event.
* Each object pair is matched by nearest timestamps within a fixed tolerance.
"""
from __future__ import annotations

import bisect
import os
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from sqlalchemy import desc, select

from backend.ai_feature_schema import (
    FEATURE_NAMES,
    SEQUENCE_LENGTH,
    event_label,
    sequence_quality,
    state_to_vector,
)
from backend.database import database_manager
from backend.database_models import conjunction_events, orbit_snapshots


def _utc(value: datetime) -> datetime:
    return (
        value.replace(tzinfo=timezone.utc)
        if value.tzinfo is None
        else value.astimezone(timezone.utc)
    )


def _positive_int_env(name: str, default: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, received {raw!r}.") from exc
    if value <= 0:
        raise RuntimeError(f"{name} must be greater than zero.")
    return value


class AIDatasetService:
    """Build supervised conjunction sequences from persisted mission history."""

    def __init__(self) -> None:
        self.match_tolerance_seconds = _positive_int_env(
            "AI_SNAPSHOT_MATCH_TOLERANCE_SECONDS", 180
        )
        self.snapshot_query_multiplier = _positive_int_env(
            "AI_SNAPSHOT_QUERY_MULTIPLIER", 12
        )
        # A preview asking for 1,000 samples may need to inspect more than 1,000
        # events because some events predate the snapshot archive or involve
        # sparsely observed objects.
        self.event_candidate_multiplier = _positive_int_env(
            "AI_EVENT_CANDIDATE_MULTIPLIER", 10
        )

    def schema(self) -> dict[str, Any]:
        return {
            "sequence_length": SEQUENCE_LENGTH,
            "feature_count": len(FEATURE_NAMES),
            "input_shape": [SEQUENCE_LENGTH, len(FEATURE_NAMES)],
            "coordinate_frame": "TEME Cartesian",
            "features": list(FEATURE_NAMES),
            "labels": {"0": "LOW", "1": "MED", "2": "HIGH"},
            "policy": (
                "Newest eligible events first; only snapshots at or before the "
                "assessment epoch; nearest-timestamp pairing within a fixed "
                "tolerance; no interpolation or synthetic filling."
            ),
            "snapshot_match_tolerance_seconds": self.match_tolerance_seconds,
            "event_candidate_multiplier": self.event_candidate_multiplier,
        }

    def build_samples(
        self,
        hours: int = 2160,
        limit: int = 1000,
        include_sequence: bool = True,
    ) -> dict[str, Any]:
        hours = max(1, min(int(hours), 24 * 365))
        limit = max(1, min(int(limit), 10000))
        if not database_manager.enabled:
            return self._empty("Database persistence is disabled.")

        database_manager.initialize()
        since = datetime.now(timezone.utc) - timedelta(hours=hours)
        candidate_limit = min(limit * self.event_candidate_multiplier, 50000)

        # Newest-first is essential: events older than the beginning of the
        # snapshot archive cannot produce a causal sequence ending at the event.
        event_query = (
            select(conjunction_events)
            .where(conjunction_events.c.assessment_epoch_utc >= since)
            .order_by(desc(conjunction_events.c.assessment_epoch_utc))
            .limit(candidate_limit)
        )
        with database_manager.engine().connect() as connection:
            events = [dict(row) for row in connection.execute(event_query).mappings()]

        if not events:
            return self._empty("No conjunction events were found in the requested window.")

        object_ids = {
            int(event[key])
            for event in events
            for key in ("object1_norad_id", "object2_norad_id")
        }
        latest_event_epoch = max(_utc(event["assessment_epoch_utc"]) for event in events)

        snapshot_query = (
            select(orbit_snapshots)
            .where(
                orbit_snapshots.c.norad_id.in_(object_ids),
                orbit_snapshots.c.epoch_utc <= latest_event_epoch,
            )
            .order_by(orbit_snapshots.c.norad_id.asc(), orbit_snapshots.c.epoch_utc.asc())
        )
        histories: dict[int, list[dict[str, Any]]] = defaultdict(list)
        with database_manager.engine().connect() as connection:
            for row in connection.execute(snapshot_query).mappings():
                histories[int(row["norad_id"])].append(dict(row))

        epoch_indexes: dict[int, list[datetime]] = {
            norad_id: [_utc(row["epoch_utc"]) for row in rows]
            for norad_id, rows in histories.items()
        }

        samples: list[dict[str, Any]] = []
        skipped = Counter()
        examined = 0
        for event in events:
            if len(samples) >= limit:
                break
            examined += 1
            result = self._build_event_sample_from_histories(
                event,
                histories,
                epoch_indexes,
                include_sequence=include_sequence,
            )
            if result.get("sample"):
                samples.append(result["sample"])
            else:
                skipped[result.get("reason", "unknown")] += 1

        # Return samples chronologically even though candidates were examined
        # newest-first. Training split code can therefore operate deterministically.
        samples.sort(key=lambda sample: sample["assessment_epoch_utc"])

        labels = Counter(sample["risk"] for sample in samples)
        groups = {sample["group_id"] for sample in samples}
        epochs = [sample["assessment_epoch_utc"] for sample in samples]
        ready = len(samples) >= 100 and len(labels) >= 2
        return {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "requested_events": limit,
            "candidate_events_loaded": len(events),
            "candidate_events_examined": examined,
            "valid_samples": len(samples),
            "skipped_samples": sum(skipped.values()),
            "skip_reasons": dict(skipped),
            "class_distribution": dict(labels),
            "unique_object_pair_groups": len(groups),
            "objects_with_snapshot_history": len(histories),
            "earliest_sample_utc": min(epochs) if epochs else None,
            "latest_sample_utc": max(epochs) if epochs else None,
            "schema": self.schema(),
            "samples": samples,
            "ready_for_training": ready,
            "training_blocker": (
                None
                if ready
                else "Collect at least 100 valid samples across at least two risk classes."
            ),
        }

    def preview(self, hours: int = 168, limit: int = 100) -> dict[str, Any]:
        result = self.build_samples(hours=hours, limit=limit, include_sequence=False)
        result["samples"] = result.get("samples", [])[:10]
        return result

    def split_plan(self, hours: int = 24 * 90, limit: int = 1000) -> dict[str, Any]:
        preview = self.preview(hours=hours, limit=limit)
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
                "Every sequence uses only snapshots at or before its event epoch.",
            ],
            "preview_valid_samples": preview.get("valid_samples", 0),
            "preview_examples": len(preview.get("samples", [])),
            "ready_for_training": preview.get("ready_for_training", False),
        }

    def event_sample(
        self, event_id: str, include_sequence: bool = True
    ) -> dict[str, Any] | None:
        database_manager.initialize()
        event_query = (
            select(conjunction_events)
            .where(conjunction_events.c.event_id == event_id)
            .limit(1)
        )
        with database_manager.engine().connect() as connection:
            row = connection.execute(event_query).mappings().first()
            if not row:
                return None
            event = dict(row)
            event_epoch = _utc(event["assessment_epoch_utc"])
            ids = [int(event["object1_norad_id"]), int(event["object2_norad_id"])]
            snapshot_query = (
                select(orbit_snapshots)
                .where(
                    orbit_snapshots.c.norad_id.in_(ids),
                    orbit_snapshots.c.epoch_utc <= event_epoch,
                )
                .order_by(orbit_snapshots.c.norad_id.asc(), orbit_snapshots.c.epoch_utc.asc())
            )
            histories: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for snapshot in connection.execute(snapshot_query).mappings():
                histories[int(snapshot["norad_id"])].append(dict(snapshot))

        indexes = {
            norad_id: [_utc(item["epoch_utc"]) for item in rows]
            for norad_id, rows in histories.items()
        }
        result = self._build_event_sample_from_histories(
            event, histories, indexes, include_sequence=include_sequence
        )
        return result.get("sample")

    def _history_before_event(
        self,
        rows: list[dict[str, Any]],
        epochs: list[datetime],
        event_epoch: datetime,
    ) -> list[dict[str, Any]]:
        if not rows:
            return []
        end = bisect.bisect_right(epochs, event_epoch)
        row_limit = SEQUENCE_LENGTH * self.snapshot_query_multiplier
        start = max(0, end - row_limit)
        return rows[start:end]

    def _pair_nearest_snapshots(
        self,
        rows1: list[dict[str, Any]],
        rows2: list[dict[str, Any]],
    ) -> list[tuple[datetime, dict[str, Any], dict[str, Any], float]]:
        paired: list[tuple[datetime, dict[str, Any], dict[str, Any], float]] = []
        i = 0
        j = 0
        tolerance = float(self.match_tolerance_seconds)

        while i < len(rows1) and j < len(rows2):
            epoch1 = _utc(rows1[i]["epoch_utc"])
            epoch2 = _utc(rows2[j]["epoch_utc"])
            delta = (epoch1 - epoch2).total_seconds()
            if abs(delta) <= tolerance:
                paired.append((max(epoch1, epoch2), rows1[i], rows2[j], abs(delta)))
                i += 1
                j += 1
            elif delta < 0:
                i += 1
            else:
                j += 1
        return paired

    def _build_event_sample_from_histories(
        self,
        event: dict[str, Any],
        histories: dict[int, list[dict[str, Any]]],
        epoch_indexes: dict[int, list[datetime]],
        include_sequence: bool = True,
    ) -> dict[str, Any]:
        event_epoch = _utc(event["assessment_epoch_utc"])
        object1 = int(event["object1_norad_id"])
        object2 = int(event["object2_norad_id"])

        rows1 = self._history_before_event(
            histories.get(object1, []), epoch_indexes.get(object1, []), event_epoch
        )
        rows2 = self._history_before_event(
            histories.get(object2, []), epoch_indexes.get(object2, []), event_epoch
        )

        if len(rows1) < SEQUENCE_LENGTH or len(rows2) < SEQUENCE_LENGTH:
            # Distinguish objects with no archive at all from events that occur
            # before enough history was accumulated.
            if not histories.get(object1) or not histories.get(object2):
                reason = "missing_object_snapshot_history"
            else:
                reason = "insufficient_pre_event_snapshots"
            return {"sample": None, "reason": reason}

        paired = self._pair_nearest_snapshots(rows1, rows2)
        if len(paired) < SEQUENCE_LENGTH:
            return {"sample": None, "reason": "insufficient_paired_snapshots"}

        paired = paired[-SEQUENCE_LENGTH:]
        try:
            sequence = np.asarray(
                [state_to_vector(state1, state2) for _, state1, state2, _ in paired],
                dtype=np.float32,
            )
            quality = sequence_quality(sequence)
            label = event_label(event["risk"])
        except (ValueError, TypeError, OverflowError):
            return {"sample": None, "reason": "invalid_numeric_state"}

        a, b = sorted((object1, object2))
        gaps = [gap for _, _, _, gap in paired]
        sample = {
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
            "pairing_quality": {
                "tolerance_seconds": self.match_tolerance_seconds,
                "mean_epoch_gap_seconds": float(np.mean(gaps)),
                "max_epoch_gap_seconds": float(np.max(gaps)),
                "paired_timesteps": len(paired),
                "causal_sequence": True,
            },
        }
        if include_sequence:
            sample["sequence"] = sequence
        return {"sample": sample}

    def _empty(self, error: str) -> dict[str, Any]:
        return {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "requested_events": 0,
            "candidate_events_loaded": 0,
            "candidate_events_examined": 0,
            "valid_samples": 0,
            "skipped_samples": 0,
            "skip_reasons": {},
            "class_distribution": {},
            "unique_object_pair_groups": 0,
            "objects_with_snapshot_history": 0,
            "schema": self.schema(),
            "samples": [],
            "ready_for_training": False,
            "training_blocker": error,
            "error": error,
        }


ai_dataset_service = AIDatasetService()
