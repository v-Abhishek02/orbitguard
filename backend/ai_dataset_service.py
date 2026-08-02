"""Integrity-governed AI dataset builder for ORBITGUARD Phase 7C.1.

Scientific safeguards:
- real persisted TEME states only;
- causal snapshots at or before assessment time;
- strict NORAD-pair grouping;
- genuine LOW = 20-50 km, MED = 5-20 km, HIGH < 5 km;
- SAFE (>50 km) is reported separately and is not silently relabelled LOW;
- zero-relative-state, constant-state, duplicate-epoch and duplicate-sequence
  samples are rejected before training;
- exact dataset-size and quality manifest fields are returned reproducibly.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import desc, func, select

from backend.ai_feature_schema import (
    FEATURE_NAMES,
    SEQUENCE_LENGTH,
    event_label,
    risk_band_for_distance,
    sequence_integrity,
    sequence_quality,
    state_to_vector,
)
from backend.database import database_manager
from backend.database_models import conjunction_events, orbit_snapshots

LABEL_NAMES = ("LOW", "MED", "HIGH")


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _positive_int_env(name: str, default: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, received {raw!r}.") from exc
    if value <= 0:
        raise RuntimeError(f"{name} must be greater than zero.")
    return value


def _positive_float_env(name: str, default: float) -> float:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be numeric, received {raw!r}.") from exc
    if value <= 0:
        raise RuntimeError(f"{name} must be greater than zero.")
    return value


def _stable_pair_rank(a: int, b: int) -> str:
    lo, hi = sorted((int(a), int(b)))
    return hashlib.sha256(f"{lo}:{hi}".encode("utf-8")).hexdigest()


class AIDatasetService:
    """Build leakage-safe, integrity-filtered orbital sequence datasets."""

    def __init__(self) -> None:
        self.match_tolerance_seconds = _positive_int_env(
            "AI_SNAPSHOT_MATCH_TOLERANCE_SECONDS", 180
        )
        self.snapshot_query_multiplier = _positive_int_env(
            "AI_SNAPSHOT_QUERY_MULTIPLIER", 12
        )
        self.event_candidate_multiplier = _positive_int_env(
            "AI_EVENT_CANDIDATE_MULTIPLIER", 20
        )
        self.minimum_samples_per_class = _positive_int_env(
            "AI_MIN_SAMPLES_PER_CLASS", 30
        )
        self.low_min_distance_km = _positive_float_env("AI_LOW_MIN_DISTANCE_KM", 20.0)
        self.low_max_distance_km = _positive_float_env("AI_LOW_MAX_DISTANCE_KM", 50.0)
        if self.low_max_distance_km <= self.low_min_distance_km:
            raise RuntimeError("AI_LOW_MAX_DISTANCE_KM must exceed AI_LOW_MIN_DISTANCE_KM.")
        self.low_pair_candidate_multiplier = _positive_int_env(
            "AI_LOW_PAIR_CANDIDATE_MULTIPLIER", 50
        )
        self.zero_tolerance = _positive_float_env("AI_INTEGRITY_ZERO_TOLERANCE", 1e-6)
        self.max_duplicate_fraction = _positive_float_env(
            "AI_MAX_DUPLICATE_TIMESTEP_FRACTION", 0.20
        )
        self.hash_decimals = _positive_int_env("AI_SEQUENCE_HASH_DECIMALS", 5)
        self.manifest_dir = Path(
            os.getenv("AI_DATASET_MANIFEST_DIR", "backend/data/ai_datasets/manifests")
        )

    def schema(self) -> dict[str, Any]:
        return {
            "sequence_length": SEQUENCE_LENGTH,
            "feature_count": len(FEATURE_NAMES),
            "values_per_sequence": SEQUENCE_LENGTH * len(FEATURE_NAMES),
            "input_shape": [SEQUENCE_LENGTH, len(FEATURE_NAMES)],
            "coordinate_frame": "TEME Cartesian",
            "features": list(FEATURE_NAMES),
            "labels": {"0": "LOW", "1": "MED", "2": "HIGH"},
            "distance_band_policy_km": {
                "HIGH": "[0, 5)",
                "MED": "[5, 20)",
                "LOW": "[20, 50)",
                "SAFE": "[50, infinity) — reported, not relabelled LOW",
            },
            "policy": (
                "Real persisted states only; causal pairing; sorted NORAD-pair groups; "
                "strict integrity rejection; content-hash deduplication; genuine LOW 20-50 km; "
                "SAFE is not silently used as LOW; no interpolation or synthetic filling."
            ),
            "integrity": {
                "zero_tolerance": self.zero_tolerance,
                "max_duplicate_timestep_fraction": self.max_duplicate_fraction,
                "sequence_hash_decimals": self.hash_decimals,
            },
            "snapshot_match_tolerance_seconds": self.match_tolerance_seconds,
            "event_candidate_multiplier": self.event_candidate_multiplier,
            "minimum_samples_per_class": self.minimum_samples_per_class,
        }

    def build_samples(
        self,
        hours: int = 2160,
        limit: int = 1000,
        include_sequence: bool = True,
        balanced: bool = True,
    ) -> dict[str, Any]:
        hours = max(1, min(int(hours), 24 * 365))
        limit = max(3, min(int(limit), 10000))
        if not database_manager.enabled:
            return self._empty("Database persistence is disabled.")

        database_manager.initialize()
        since = datetime.now(timezone.utc) - timedelta(hours=hours)
        candidate_limit = min(limit * self.event_candidate_multiplier, 50000)

        event_query = (
            select(conjunction_events)
            .where(conjunction_events.c.assessment_epoch_utc >= since)
            .order_by(desc(conjunction_events.c.assessment_epoch_utc))
            .limit(candidate_limit)
        )
        with database_manager.engine().connect() as connection:
            events = [dict(row) for row in connection.execute(event_query).mappings()]
            raw_snapshot_rows = int(
                connection.execute(select(func.count()).select_from(orbit_snapshots)).scalar_one()
            )
            raw_event_rows = int(
                connection.execute(select(func.count()).select_from(conjunction_events)).scalar_one()
            )

        object_ids = {
            int(event[key])
            for event in events
            for key in ("object1_norad_id", "object2_norad_id")
        }
        histories, epoch_indexes = self._load_histories(object_ids)

        event_buckets: dict[str, list[dict[str, Any]]] = {name: [] for name in LABEL_NAMES}
        skipped = Counter()
        seen_hashes: set[str] = set()
        accepted_source_counts = Counter()
        safe_event_candidates = 0

        for event in events:
            result = self._build_event_sample_from_histories(
                event, histories, epoch_indexes, include_sequence=include_sequence
            )
            sample = result.get("sample")
            if not sample:
                reason = result.get("reason", "unknown")
                skipped[reason] += 1
                if reason == "safe_event_not_used_for_three_class_training":
                    safe_event_candidates += 1
                continue
            digest = sample["integrity"]["sequence_hash"]
            if digest in seen_hashes:
                skipped["duplicate_sequence_hash"] += 1
                continue
            seen_hashes.add(digest)
            event_buckets[sample["risk"]].append(sample)
            accepted_source_counts[sample["source"]] += 1

        conflicting_event_groups = {
            sample["group_id"]
            for risk in ("MED", "HIGH")
            for sample in event_buckets[risk]
        }
        per_class_target = max(1, limit // 3)
        low_samples, low_stats = self._mine_low_samples(
            histories=histories,
            conflicting_event_groups=conflicting_event_groups,
            seen_hashes=seen_hashes,
            target=per_class_target if balanced else limit,
            include_sequence=include_sequence,
        )
        event_buckets["LOW"].extend(low_samples)
        accepted_source_counts["REAL_LOW_MINING"] += len(low_samples)

        samples = self._select_samples(event_buckets, limit=limit, balanced=balanced)
        samples.sort(key=lambda sample: sample["assessment_epoch_utc"])

        labels = Counter(sample["risk"] for sample in samples)
        groups = {sample["group_id"] for sample in samples}
        objects = {
            int(sample[key])
            for sample in samples
            for key in ("object1_norad_id", "object2_norad_id")
        }
        epochs = [sample["assessment_epoch_utc"] for sample in samples]
        underfilled_classes = [
            name for name in LABEL_NAMES if labels.get(name, 0) < self.minimum_samples_per_class
        ]
        ready = len(samples) >= self.minimum_samples_per_class * 3 and not underfilled_classes
        blocker = None
        if underfilled_classes:
            blocker = (
                f"Need at least {self.minimum_samples_per_class} integrity-valid real samples "
                f"for each class. Underfilled: {', '.join(underfilled_classes)}. "
                "Historical real-data backfill is required when genuine LOW/MED coverage is scarce."
            )

        dataset_id = self._dataset_id(samples, hours=hours, limit=limit)
        manifest = {
            "dataset_id": dataset_id,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "window_hours": hours,
            "requested_samples": limit,
            "raw_orbit_snapshot_rows_in_database": raw_snapshot_rows,
            "raw_conjunction_event_rows_in_database": raw_event_rows,
            "candidate_events_loaded": len(events),
            "accepted_sequence_samples": len(samples),
            "sequence_shape": [SEQUENCE_LENGTH, len(FEATURE_NAMES)],
            "feature_values_per_sequence": SEQUENCE_LENGTH * len(FEATURE_NAMES),
            "total_feature_values": len(samples) * SEQUENCE_LENGTH * len(FEATURE_NAMES),
            "unique_objects": len(objects),
            "unique_norad_pair_groups": len(groups),
            "class_distribution": dict(labels),
            "source_distribution": dict(accepted_source_counts),
            "rejected_samples": int(sum(skipped.values()) + sum(low_stats["rejected"].values())),
            "rejection_reasons": dict(skipped + Counter(low_stats["rejected"])),
            "safe_candidates_not_used_as_low": safe_event_candidates + low_stats["safe_candidate_pairs"],
            "earliest_sample_utc": min(epochs) if epochs else None,
            "latest_sample_utc": max(epochs) if epochs else None,
            "schema_version": "phase7c1-integrity-20x18-v1",
        }

        return {
            "generated_at_utc": manifest["generated_at_utc"],
            "dataset_id": dataset_id,
            "requested_samples": limit,
            "balanced_selection": balanced,
            "candidate_events_loaded": len(events),
            "valid_event_samples_by_class": {
                name: len(event_buckets[name]) - (len(low_samples) if name == "LOW" else 0)
                for name in LABEL_NAMES
            },
            "low_mining": low_stats,
            "valid_samples": len(samples),
            "skipped_event_samples": sum(skipped.values()),
            "skip_reasons": dict(skipped),
            "class_distribution": dict(labels),
            "class_imbalance_ratio": self._imbalance_ratio(labels),
            "unique_object_pair_groups": len(groups),
            "objects_with_snapshot_history": len(histories),
            "earliest_sample_utc": min(epochs) if epochs else None,
            "latest_sample_utc": max(epochs) if epochs else None,
            "schema": self.schema(),
            "dataset_manifest": manifest,
            "samples": samples,
            "ready_for_training": ready,
            "training_blocker": blocker,
        }

    def preview(self, hours: int = 168, limit: int = 300, balanced: bool = True) -> dict[str, Any]:
        result = self.build_samples(hours=hours, limit=limit, include_sequence=False, balanced=balanced)
        result["samples"] = result.get("samples", [])[:10]
        return result

    def split_plan(self, hours: int = 2160, limit: int = 1000) -> dict[str, Any]:
        preview = self.preview(hours=hours, limit=limit, balanced=True)
        return {
            "strategy": "grouped chronological holdout after integrity filtering",
            "group_key": "sorted NORAD pair",
            "ordering_key": "assessment_epoch_utc",
            "train_fraction": 0.70,
            "validation_fraction": 0.15,
            "test_fraction": 0.15,
            "requirements": [
                "No NORAD pair may appear in more than one split.",
                "Every sequence is causal and uses no future snapshot.",
                "The scaler is fitted on training data only.",
                "The untouched test split is evaluated once after model selection.",
                "Identical objects, zero-relative-state and duplicate sequences are rejected.",
                "LOW means 20-50 km; SAFE is never silently relabelled LOW.",
            ],
            "preview_valid_samples": preview.get("valid_samples", 0),
            "preview_class_distribution": preview.get("class_distribution", {}),
            "dataset_id": preview.get("dataset_id"),
            "ready_for_training": preview.get("ready_for_training", False),
            "training_blocker": preview.get("training_blocker"),
        }

    def export_manifest(
        self,
        *,
        hours: int = 2160,
        limit: int = 3000,
        balanced: bool = True,
    ) -> Path:
        result = self.build_samples(
            hours=hours, limit=limit, include_sequence=False, balanced=balanced
        )
        manifest = result["dataset_manifest"]
        self.manifest_dir.mkdir(parents=True, exist_ok=True)
        path = self.manifest_dir / f"{manifest['dataset_id']}.json"
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        return path

    def event_sample(self, event_id: str, include_sequence: bool = True) -> dict[str, Any] | None:
        database_manager.initialize()
        query = select(conjunction_events).where(conjunction_events.c.event_id == event_id).limit(1)
        with database_manager.engine().connect() as connection:
            row = connection.execute(query).mappings().first()
        if not row:
            return None
        event = dict(row)
        ids = {int(event["object1_norad_id"]), int(event["object2_norad_id"])}
        histories, indexes = self._load_histories(ids)
        return self._build_event_sample_from_histories(
            event, histories, indexes, include_sequence=include_sequence
        ).get("sample")

    def _load_histories(self, object_ids: set[int]):
        if not object_ids:
            return {}, {}
        query = (
            select(orbit_snapshots)
            .where(orbit_snapshots.c.norad_id.in_(object_ids))
            .order_by(orbit_snapshots.c.norad_id.asc(), orbit_snapshots.c.epoch_utc.asc())
        )
        histories: dict[int, list[dict[str, Any]]] = defaultdict(list)
        with database_manager.engine().connect() as connection:
            for row in connection.execute(query).mappings():
                histories[int(row["norad_id"])].append(dict(row))
        indexes = {
            norad_id: [_utc(item["epoch_utc"]) for item in rows]
            for norad_id, rows in histories.items()
        }
        return histories, indexes

    def _history_before_event(self, rows, epochs, event_epoch):
        end = bisect.bisect_right(epochs, event_epoch)
        row_limit = SEQUENCE_LENGTH * self.snapshot_query_multiplier
        return rows[max(0, end - row_limit):end]

    def _pair_nearest_snapshots(self, rows1, rows2):
        paired = []
        i = j = 0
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

    def _build_event_sample_from_histories(self, event, histories, epoch_indexes, include_sequence):
        event_epoch = _utc(event["assessment_epoch_utc"])
        object1 = int(event["object1_norad_id"])
        object2 = int(event["object2_norad_id"])
        if object1 == object2:
            return {"sample": None, "reason": "identical_norad_pair"}

        distance = float(event["miss_distance_km"])
        derived_risk = risk_band_for_distance(distance)
        if derived_risk == "SAFE":
            return {"sample": None, "reason": "safe_event_not_used_for_three_class_training"}
        stored_risk = str(event.get("risk") or "").upper().replace("MEDIUM", "MED")
        if stored_risk and stored_risk != derived_risk:
            return {"sample": None, "reason": "event_label_distance_mismatch"}

        rows1 = self._history_before_event(
            histories.get(object1, []), epoch_indexes.get(object1, []), event_epoch
        )
        rows2 = self._history_before_event(
            histories.get(object2, []), epoch_indexes.get(object2, []), event_epoch
        )
        if len(rows1) < SEQUENCE_LENGTH or len(rows2) < SEQUENCE_LENGTH:
            return {"sample": None, "reason": "insufficient_pre_event_snapshots"}
        paired = self._pair_nearest_snapshots(rows1, rows2)
        if len(paired) < SEQUENCE_LENGTH:
            return {"sample": None, "reason": "insufficient_paired_snapshots"}
        return self._sample_from_paired(
            paired[-SEQUENCE_LENGTH:],
            object1=object1,
            object2=object2,
            risk=derived_risk,
            event_id=str(event["event_id"]),
            source="CONJUNCTION_EVENT",
            assessment_epoch=event_epoch,
            include_sequence=include_sequence,
        )

    def _mine_low_samples(
        self,
        *,
        histories,
        conflicting_event_groups,
        seen_hashes,
        target,
        include_sequence,
    ):
        eligible_ids = sorted(
            norad_id for norad_id, rows in histories.items() if len(rows) >= SEQUENCE_LENGTH
        )
        ranked_pairs = sorted(combinations(eligible_ids, 2), key=lambda p: _stable_pair_rank(*p))
        max_examined = min(
            len(ranked_pairs), max(target * self.low_pair_candidate_multiplier, target)
        )
        samples = []
        rejected = Counter()
        safe_candidate_pairs = 0

        for object1, object2 in ranked_pairs[:max_examined]:
            if len(samples) >= target:
                break
            group_id = f"{object1}:{object2}"
            if group_id in conflicting_event_groups:
                rejected["known_med_or_high_pair"] += 1
                continue
            rows1 = histories[object1][-SEQUENCE_LENGTH * self.snapshot_query_multiplier:]
            rows2 = histories[object2][-SEQUENCE_LENGTH * self.snapshot_query_multiplier:]
            paired = self._pair_nearest_snapshots(rows1, rows2)
            if len(paired) < SEQUENCE_LENGTH:
                rejected["insufficient_paired_snapshots"] += 1
                continue
            paired = paired[-SEQUENCE_LENGTH:]
            sequence = np.asarray(
                [state_to_vector(a, b) for _, a, b, _ in paired], dtype=np.float32
            )
            minimum_distance = float(np.min(np.linalg.norm(sequence[:, 12:15], axis=1)))
            band = risk_band_for_distance(minimum_distance)
            if band == "SAFE":
                safe_candidate_pairs += 1
                rejected["safe_pair_not_relabelled_low"] += 1
                continue
            if band != "LOW":
                rejected["pair_not_in_low_20_50_km_band"] += 1
                continue
            result = self._sample_from_paired(
                paired,
                object1=object1,
                object2=object2,
                risk="LOW",
                event_id=f"low-real:{object1}:{object2}:{paired[-1][0].isoformat()}",
                source="REAL_LOW_MINING",
                assessment_epoch=paired[-1][0],
                include_sequence=include_sequence,
            )
            sample = result.get("sample")
            if not sample:
                rejected[result.get("reason", "unknown")] += 1
                continue
            digest = sample["integrity"]["sequence_hash"]
            if digest in seen_hashes:
                rejected["duplicate_sequence_hash"] += 1
                continue
            seen_hashes.add(digest)
            samples.append(sample)

        return samples, {
            "eligible_objects": len(eligible_ids),
            "candidate_pairs_examined": min(max_examined, len(ranked_pairs)),
            "valid_low_samples": len(samples),
            "rejected": dict(rejected),
            "required_distance_band_km": [self.low_min_distance_km, self.low_max_distance_km],
            "safe_candidate_pairs": safe_candidate_pairs,
            "safe_states_relabelled_as_low": False,
            "synthetic_states_used": False,
        }

    def _sample_from_paired(
        self,
        paired,
        *,
        object1,
        object2,
        risk,
        event_id,
        source,
        assessment_epoch,
        include_sequence,
    ):
        try:
            sequence = np.asarray(
                [state_to_vector(a, b) for _, a, b, _ in paired], dtype=np.float32
            )
            epoch_tokens = [epoch.isoformat() for epoch, _, _, _ in paired]
            integrity = sequence_integrity(
                sequence,
                object1_norad_id=object1,
                object2_norad_id=object2,
                epoch_tokens=epoch_tokens,
                zero_tolerance=self.zero_tolerance,
                max_duplicate_fraction=self.max_duplicate_fraction,
                hash_decimals=self.hash_decimals,
            )
            if not integrity["valid"]:
                return {"sample": None, "reason": integrity["reasons"][0], "integrity": integrity}
            quality = sequence_quality(sequence)
            label = event_label(risk)
        except (ValueError, TypeError, OverflowError):
            return {"sample": None, "reason": "invalid_numeric_state"}

        lo, hi = sorted((int(object1), int(object2)))
        gaps = [gap for _, _, _, gap in paired]
        sample = {
            "event_id": event_id,
            "group_id": f"{lo}:{hi}",
            "source": source,
            "object1_norad_id": int(object1),
            "object2_norad_id": int(object2),
            "assessment_epoch_utc": _utc(assessment_epoch).isoformat(),
            "sequence_start_utc": paired[0][0].isoformat(),
            "sequence_end_utc": paired[-1][0].isoformat(),
            "shape": list(sequence.shape),
            "risk": risk,
            "label": label,
            "quality": quality,
            "integrity": integrity,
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

    @staticmethod
    def _select_samples(buckets, *, limit, balanced):
        for rows in buckets.values():
            rows.sort(key=lambda sample: sample["assessment_epoch_utc"])
        if not balanced:
            merged = [sample for name in LABEL_NAMES for sample in buckets[name]]
            return sorted(merged, key=lambda sample: sample["assessment_epoch_utc"])[-limit:]
        target = max(1, limit // 3)
        chosen = {name: list(buckets[name][:target]) for name in LABEL_NAMES}
        remaining = limit - sum(len(rows) for rows in chosen.values())
        if remaining > 0:
            leftovers = [
                sample for name in LABEL_NAMES for sample in buckets[name][len(chosen[name]):]
            ]
            leftovers.sort(key=lambda sample: sample["assessment_epoch_utc"], reverse=True)
            for sample in leftovers[:remaining]:
                chosen[sample["risk"]].append(sample)
        return [sample for name in LABEL_NAMES for sample in chosen[name]]

    @staticmethod
    def _imbalance_ratio(labels):
        counts = [labels.get(name, 0) for name in LABEL_NAMES if labels.get(name, 0) > 0]
        return None if len(counts) < 2 else float(max(counts) / min(counts))

    def _dataset_id(self, samples, *, hours, limit):
        payload = {
            "schema": "phase7c1-integrity-20x18-v1",
            "hours": hours,
            "limit": limit,
            "sample_hashes": sorted(
                sample["integrity"]["sequence_hash"] for sample in samples
            ),
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        return f"orbitguard-{digest}"

    def _empty(self, reason):
        return {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "valid_samples": 0,
            "class_distribution": {},
            "samples": [],
            "ready_for_training": False,
            "training_blocker": reason,
            "schema": self.schema(),
        }


ai_dataset_service = AIDatasetService()
