"""Risk-aware catalogue selection for expanding underrepresented HIGH groups."""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

from backend.catalogue_stratified_selector import CatalogueCandidate, CatalogueStratifiedSelector


class RiskAwareSelector:
    def __init__(self) -> None:
        self.base = CatalogueStratifiedSelector()

    @staticmethod
    def _load_high_samples(dataset_dir: Path) -> list[dict[str, Any]]:
        samples_path = Path(dataset_dir) / "samples.jsonl"
        if not samples_path.exists():
            raise FileNotFoundError(f"Dataset samples file not found: {samples_path}")
        result: list[dict[str, Any]] = []
        with samples_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                sample = json.loads(line)
                if str(sample.get("risk", "")).upper() == "HIGH":
                    result.append(sample)
        return result

    @staticmethod
    def _distance_to_anchor(candidate: CatalogueCandidate, anchor: CatalogueCandidate) -> float:
        altitude_delta = abs(candidate.mean_altitude_km - anchor.mean_altitude_km)
        inclination_delta = abs(candidate.inclination_deg - anchor.inclination_deg)
        inclination_delta = min(inclination_delta, 180.0 - inclination_delta)
        type_bonus = -15.0 if candidate.object_type == anchor.object_type else 0.0
        shell_bonus = -25.0 if candidate.altitude_band == anchor.altitude_band else 0.0
        return altitude_delta + 12.0 * inclination_delta + type_bonus + shell_bonus

    def select(
        self,
        *,
        catalogue_path: Path,
        base_dataset_dir: Path,
        max_objects: int,
        seed: int,
        target_high_groups: int,
        neighbour_fraction: float = 0.75,
    ) -> dict[str, Any]:
        if max_objects <= 0:
            raise ValueError("max_objects must be positive")
        if not (0.0 < neighbour_fraction <= 1.0):
            raise ValueError("neighbour_fraction must be in (0, 1]")

        high_samples = self._load_high_samples(base_dataset_dir)
        high_pairs = {
            str(sample.get("group_id"))
            for sample in high_samples
            if sample.get("group_id")
        }
        high_ids = {
            int(value)
            for sample in high_samples
            for value in (sample.get("object1_norad_id"), sample.get("object2_norad_id"))
            if value is not None
        }

        raw = self.base.load_catalogue(catalogue_path)
        candidates: list[CatalogueCandidate] = []
        seen: set[int] = set()
        for record in raw:
            candidate = self.base._candidate(record, high_ids)  # Same validated contract as v2.
            if candidate and candidate.norad_id not in seen:
                seen.add(candidate.norad_id)
                candidates.append(candidate)

        by_id = {item.norad_id: item for item in candidates}
        anchors = [by_id[value] for value in sorted(high_ids) if value in by_id]
        if not anchors:
            raise RuntimeError("No HIGH-risk anchor objects from the base dataset exist in the catalogue.")

        rng = random.Random(seed)
        selected: list[CatalogueCandidate] = list(anchors)
        selected_ids = {item.norad_id for item in selected}
        neighbour_limit = max(len(selected), int(max_objects * neighbour_fraction))

        scored: list[tuple[float, float, CatalogueCandidate]] = []
        for candidate in candidates:
            if candidate.norad_id in selected_ids:
                continue
            score = min(self._distance_to_anchor(candidate, anchor) for anchor in anchors)
            scored.append((score, rng.random(), candidate))
        scored.sort(key=lambda item: (item[0], item[1], item[2].norad_id))
        for _, _, candidate in scored:
            if len(selected) >= min(max_objects, neighbour_limit):
                break
            selected.append(candidate)
            selected_ids.add(candidate.norad_id)

        # Fill the remaining slots using the existing broad stratified selector.
        if len(selected) < max_objects:
            broad = self.base.select(
                catalogue_path=catalogue_path,
                max_objects=max_objects,
                seed=seed,
                priority_ids=selected_ids,
            )
            for item in broad["objects"]:
                norad_id = int(item["norad_id"])
                if norad_id in selected_ids:
                    continue
                candidate = by_id.get(norad_id)
                if candidate:
                    selected.append(candidate)
                    selected_ids.add(norad_id)
                if len(selected) >= max_objects:
                    break

        selected = selected[:max_objects]
        selected.sort(key=lambda item: item.norad_id)
        type_counts = Counter(item.object_type for item in selected)
        altitude_counts = Counter(item.altitude_band for item in selected)
        inclination_counts = Counter(item.inclination_band for item in selected)

        core = {
            "schema_version": "risk-aware-selection-v1",
            "catalogue_path": str(catalogue_path),
            "base_dataset_id": Path(base_dataset_dir).name,
            "seed": int(seed),
            "requested_objects": int(max_objects),
            "target_high_groups": int(target_high_groups),
            "existing_high_groups": len(high_pairs),
            "selected_norad_ids": [item.norad_id for item in selected],
        }
        digest = hashlib.sha256(
            json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        return {
            **core,
            "selection_id": f"orbitguard-risk-selection-{digest}",
            "selected_objects": len(selected),
            "high_anchor_objects": len(anchors),
            "high_anchor_norad_ids": sorted(high_ids),
            "additional_high_groups_required": max(0, target_high_groups - len(high_pairs)),
            "neighbour_fraction": neighbour_fraction,
            "object_type_distribution": dict(sorted(type_counts.items())),
            "altitude_band_distribution": dict(sorted(altitude_counts.items())),
            "inclination_band_distribution": dict(sorted(inclination_counts.items())),
            "objects": [item.as_dict() for item in selected],
        }

    @staticmethod
    def write_manifest(payload: dict[str, Any], output_path: Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        output_path.with_suffix(".norad.txt").write_text(
            "\n".join(str(value) for value in payload["selected_norad_ids"]) + "\n",
            encoding="utf-8",
        )
        return output_path
