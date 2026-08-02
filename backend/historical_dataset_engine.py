"""ORBITGUARD historical Dataset Engine.

Builds integrity-governed 20x18 sequences from real GP_History element sets.
The engine is offline and does not alter the live mission database.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from backend.ai_feature_schema import (
    FEATURE_COUNT,
    FEATURE_NAMES,
    SEQUENCE_LENGTH,
    risk_band_for_distance,
    sequence_hash,
    sequence_integrity,
    state_to_vector,
)
from backend.dataset_registry import DatasetRegistry, render_dataset_card, stable_dataset_id, utc_now_iso
from backend.historical_gp_fetcher import load_gp_history_jsonl
from backend.historical_propagator import EpochAwarePropagator, parse_historical_elements, time_grid, utc


class HistoricalDatasetEngine:
    def __init__(self, *, output_root: Path) -> None:
        self.output_root = Path(output_root)
        self.registry = DatasetRegistry(self.output_root)

    @staticmethod
    def _quality_score(
        *, accepted: int, rejected: int, classes: Counter[str], groups_by_class: dict[str, set[str]]
    ) -> float:
        total = accepted + rejected
        acceptance = accepted / total if total else 0.0
        represented = sum(1 for name in ("LOW", "MED", "HIGH") if classes.get(name, 0) > 0) / 3.0
        counts = [classes.get(name, 0) for name in ("LOW", "MED", "HIGH") if classes.get(name, 0) > 0]
        balance = min(counts) / max(counts) if counts else 0.0
        group_counts = [len(groups_by_class.get(name, set())) for name in ("LOW", "MED", "HIGH")]
        group_coverage = min(1.0, min(group_counts) / 20.0) if all(group_counts) else 0.0
        return round(0.20 * acceptance + 0.25 * represented + 0.25 * balance + 0.30 * group_coverage, 6)

    def build(
        self,
        *,
        gp_history_path: Path,
        start: datetime,
        end: datetime,
        step_seconds: int = 300,
        screening_radius_km: float = 50.0,
        max_tle_age_hours: float = 36.0,
        max_sequences_per_class: int = 5000,
        min_samples_per_class: int = 200,
        min_groups_per_class: int = 20,
    ) -> dict[str, Any]:
        records = load_gp_history_jsonl(gp_history_path)
        elements = parse_historical_elements(records)
        propagator = EpochAwarePropagator(elements, max_tle_age_hours=max_tle_age_hours)
        object_history: dict[int, deque[dict[str, Any]]] = defaultdict(lambda: deque(maxlen=SEQUENCE_LENGTH))
        seen_hashes: set[str] = set()
        samples: list[dict[str, Any]] = []
        arrays: list[np.ndarray] = []
        labels: list[int] = []
        groups: list[str] = []
        epochs: list[str] = []
        rejection = Counter()
        class_counts = Counter()
        source_state_rows = 0
        screened_epochs = 0
        candidate_pairs = 0
        propagation_totals = Counter()
        group_sets: dict[str, set[str]] = defaultdict(set)
        label_map = {"LOW": 0, "MED": 1, "HIGH": 2}

        for epoch in time_grid(start, end, step_seconds):
            states, stats = propagator.propagate_epoch(epoch)
            propagation_totals.update(stats)
            if len(states) < 2:
                continue
            screened_epochs += 1
            source_state_rows += len(states)
            state_by_id = {int(item["norad_id"]): item for item in states}
            for item in states:
                object_history[int(item["norad_id"])].append(item)

            positions = np.asarray([[item["x_km"], item["y_km"], item["z_km"]] for item in states], dtype=np.float64)
            pairs = cKDTree(positions).query_pairs(r=float(screening_radius_km), output_type="ndarray")
            candidate_pairs += int(len(pairs))

            for left_index, right_index in pairs:
                left = states[int(left_index)]
                right = states[int(right_index)]
                id1, id2 = sorted((int(left["norad_id"]), int(right["norad_id"])))
                group_id = f"{id1}:{id2}"
                delta = positions[int(left_index)] - positions[int(right_index)]
                distance = float(np.linalg.norm(delta))
                risk = risk_band_for_distance(distance)
                if risk == "SAFE":
                    continue
                if class_counts[risk] >= max_sequences_per_class:
                    continue
                history1 = object_history[id1]
                history2 = object_history[id2]
                if len(history1) < SEQUENCE_LENGTH or len(history2) < SEQUENCE_LENGTH:
                    rejection["insufficient_history"] += 1
                    continue
                # The global propagation grid gives identical epochs by construction.
                vectors = [state_to_vector(a, b) for a, b in zip(history1, history2)]
                sequence = np.asarray(vectors, dtype=np.float32)
                integrity = sequence_integrity(
                    sequence,
                    object1_norad_id=id1,
                    object2_norad_id=id2,
                    epoch_tokens=[item["epoch_utc"] for item in history1],
                )
                if not integrity["valid"]:
                    rejection.update(integrity["reasons"])
                    continue
                digest = sequence_hash(sequence)
                if digest in seen_hashes:
                    rejection["duplicate_sequence_hash"] += 1
                    continue
                seen_hashes.add(digest)

                sample = {
                    "sample_id": digest[:20],
                    "sequence_hash": digest,
                    "source": "SPACETRACK_GP_HISTORY_SGP4",
                    "group_id": group_id,
                    "object1_norad_id": id1,
                    "object2_norad_id": id2,
                    "assessment_epoch_utc": epoch.isoformat(),
                    "sequence_start_utc": history1[0]["epoch_utc"],
                    "sequence_end_utc": history1[-1]["epoch_utc"],
                    "risk": risk,
                    "label": label_map[risk],
                    "miss_distance_km": round(distance, 6),
                    "relative_velocity_km_s": round(float(np.linalg.norm(sequence[-1, 15:18])), 6),
                    "shape": [SEQUENCE_LENGTH, FEATURE_COUNT],
                    "integrity": integrity,
                    "max_tle_age_hours": max(
                        float(item["tle_age_hours"]) for item in list(history1) + list(history2)
                    ),
                }
                samples.append(sample)
                arrays.append(sequence)
                labels.append(label_map[risk])
                groups.append(group_id)
                epochs.append(epoch.isoformat())
                class_counts[risk] += 1
                group_sets[risk].add(group_id)

        identity = {
            "schema": "dataset-engine-20x18-v1",
            "start": utc(start).isoformat(),
            "end": utc(end).isoformat(),
            "step_seconds": step_seconds,
            "screening_radius_km": screening_radius_km,
            "max_tle_age_hours": max_tle_age_hours,
            "gp_history_sha256": self._file_sha256(Path(gp_history_path)),
            "accepted_hashes": sorted(seen_hashes),
        }
        dataset_id = stable_dataset_id(identity)
        paths = self.registry.paths_for(dataset_id)
        paths.version_dir.mkdir(parents=True, exist_ok=True)

        if arrays:
            np.savez_compressed(
                paths.arrays,
                X=np.stack(arrays).astype(np.float32),
                y=np.asarray(labels, dtype=np.int64),
                groups=np.asarray(groups),
                assessment_epoch_utc=np.asarray(epochs),
                feature_names=np.asarray(FEATURE_NAMES),
            )
        else:
            np.savez_compressed(
                paths.arrays,
                X=np.empty((0, SEQUENCE_LENGTH, FEATURE_COUNT), dtype=np.float32),
                y=np.empty((0,), dtype=np.int64),
                groups=np.asarray([], dtype=str),
                assessment_epoch_utc=np.asarray([], dtype=str),
                feature_names=np.asarray(FEATURE_NAMES),
            )
        with paths.samples.open("w", encoding="utf-8") as handle:
            for sample in samples:
                handle.write(json.dumps(sample, separators=(",", ":")) + "\n")

        blockers: list[str] = []
        for risk in ("LOW", "MED", "HIGH"):
            if class_counts[risk] < min_samples_per_class:
                blockers.append(f"{risk} has {class_counts[risk]} samples; need {min_samples_per_class}.")
            if len(group_sets[risk]) < min_groups_per_class:
                blockers.append(f"{risk} has {len(group_sets[risk])} unique groups; need {min_groups_per_class}.")
        accepted = len(samples)
        rejected = int(sum(rejection.values()))
        quality_score = self._quality_score(
            accepted=accepted, rejected=rejected, classes=class_counts, groups_by_class=group_sets
        )
        manifest = {
            "dataset_id": dataset_id,
            "created_at_utc": utc_now_iso(),
            "schema_version": "dataset-engine-20x18-v1",
            "source_mode": "HISTORICAL_SPACETRACK_GP_HISTORY",
            "historical_start_utc": utc(start).isoformat(),
            "historical_end_utc": utc(end).isoformat(),
            "sequence_shape": [SEQUENCE_LENGTH, FEATURE_COUNT],
            "feature_values_per_sequence": SEQUENCE_LENGTH * FEATURE_COUNT,
            "source_summary": {
                "requested_objects": len(elements),
                "historical_gp_records": len(records),
                "screened_epochs": screened_epochs,
                "candidate_pairs": candidate_pairs,
                "step_seconds": step_seconds,
                "screening_radius_km": screening_radius_km,
                "max_tle_age_hours": max_tle_age_hours,
            },
            "propagated_state_rows": source_state_rows,
            "accepted_sequences": accepted,
            "unique_objects": len({item for sample in samples for item in (sample["object1_norad_id"], sample["object2_norad_id"])}),
            "unique_pair_groups": len(set(groups)),
            "class_distribution": dict(class_counts),
            "unique_groups_by_class": {name: len(values) for name, values in group_sets.items()},
            "rejected_sequences": rejected,
            "rejection_reasons": dict(rejection),
            "propagation_rejections": dict(propagation_totals),
            "artifacts": {
                "arrays_npz": str(paths.arrays),
                "samples_jsonl": str(paths.samples),
                "dataset_card": str(paths.card),
            },
            "quality": {"score": quality_score},
            "training_eligibility": {
                "eligible": not blockers,
                "minimum_samples_per_class": min_samples_per_class,
                "minimum_groups_per_class": min_groups_per_class,
                "blockers": blockers,
            },
            "identity": identity,
        }
        paths.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        paths.card.write_text(render_dataset_card(manifest), encoding="utf-8")
        self.registry.register(manifest)
        return manifest

    @staticmethod
    def _file_sha256(path: Path) -> str:
        import hashlib
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
