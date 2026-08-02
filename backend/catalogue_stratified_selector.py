"""Reproducible stratified catalogue selection for the ORBITGUARD Dataset Engine.

The selector keeps the historical backfill scientifically diverse by sampling
across object type, LEO altitude shell and inclination band.  Priority objects
from the operational conjunction database are included first when available.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from sgp4.api import Satrec

EARTH_RADIUS_KM = 6378.137
EARTH_MU_KM3_S2 = 398600.4418

ALTITUDE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("150-300", 150.0, 300.0),
    ("300-500", 300.0, 500.0),
    ("500-800", 500.0, 800.0),
    ("800-1200", 800.0, 1200.0),
    ("1200-2100", 1200.0, 2100.0),
    ("2100-2500", 2100.0, 2500.0),
)
INCLINATION_BANDS: tuple[tuple[str, float, float], ...] = (
    ("0-30", 0.0, 30.0),
    ("30-60", 30.0, 60.0),
    ("60-90", 60.0, 90.0),
    ("90-120", 90.0, 120.0),
    ("120-150", 120.0, 150.0),
    ("150-180", 150.0, 180.000001),
)
CANONICAL_TYPES = ("PAYLOAD", "DEBRIS", "ROCKET BODY", "UNKNOWN", "TBA", "OTHER")


def _band(value: float, bands: tuple[tuple[str, float, float], ...]) -> str | None:
    for name, lower, upper in bands:
        if lower <= value < upper:
            return name
    return None


def _canonical_type(value: Any) -> str:
    text = str(value or "UNKNOWN").strip().upper()
    if text in {"PAYLOAD", "DEBRIS", "ROCKET BODY", "UNKNOWN", "TBA"}:
        return text
    return "OTHER"


def _orbital_summary(line1: str, line2: str) -> tuple[float, float]:
    satellite = Satrec.twoline2rv(line1, line2)
    mean_motion_rad_s = float(satellite.no_kozai) / 60.0
    if not math.isfinite(mean_motion_rad_s) or mean_motion_rad_s <= 0:
        raise ValueError("invalid mean motion")
    semimajor_axis_km = (EARTH_MU_KM3_S2 / mean_motion_rad_s**2) ** (1.0 / 3.0)
    mean_altitude_km = semimajor_axis_km - EARTH_RADIUS_KM
    inclination_deg = math.degrees(float(satellite.inclo))
    if not (math.isfinite(mean_altitude_km) and math.isfinite(inclination_deg)):
        raise ValueError("non-finite orbital summary")
    return mean_altitude_km, inclination_deg


@dataclass(frozen=True)
class CatalogueCandidate:
    norad_id: int
    name: str
    object_type: str
    country_code: str | None
    epoch: str | None
    mean_altitude_km: float
    inclination_deg: float
    altitude_band: str
    inclination_band: str
    priority: bool = False

    @property
    def stratum(self) -> tuple[str, str, str]:
        return self.object_type, self.altitude_band, self.inclination_band

    def as_dict(self) -> dict[str, Any]:
        return {
            "norad_id": self.norad_id,
            "name": self.name,
            "object_type": self.object_type,
            "country_code": self.country_code,
            "epoch": self.epoch,
            "mean_altitude_km": round(self.mean_altitude_km, 3),
            "inclination_deg": round(self.inclination_deg, 4),
            "altitude_band": self.altitude_band,
            "inclination_band": self.inclination_band,
            "priority": self.priority,
        }


class CatalogueStratifiedSelector:
    def load_catalogue(self, path: Path) -> list[dict[str, Any]]:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        records = payload.get("records") if isinstance(payload, dict) else payload
        if not isinstance(records, list):
            raise ValueError("Catalogue must be a JSON list or contain a records list.")
        return [record for record in records if isinstance(record, dict)]

    def _candidate(self, record: dict[str, Any], priority_ids: set[int]) -> CatalogueCandidate | None:
        try:
            norad_id = int(record.get("norad_id") or record.get("NORAD_CAT_ID"))
            line1 = str(record.get("line1") or record.get("TLE_LINE1") or "").strip()
            line2 = str(record.get("line2") or record.get("TLE_LINE2") or "").strip()
            if not line1 or not line2:
                return None
            altitude, inclination = _orbital_summary(line1, line2)
            altitude_band = _band(altitude, ALTITUDE_BANDS)
            inclination_band = _band(inclination, INCLINATION_BANDS)
            if altitude_band is None or inclination_band is None:
                return None
            return CatalogueCandidate(
                norad_id=norad_id,
                name=str(record.get("name") or record.get("OBJECT_NAME") or f"NORAD {norad_id}"),
                object_type=_canonical_type(record.get("object_type") or record.get("OBJECT_TYPE")),
                country_code=(record.get("country_code") or record.get("COUNTRY_CODE")),
                epoch=(record.get("epoch") or record.get("EPOCH")),
                mean_altitude_km=altitude,
                inclination_deg=inclination,
                altitude_band=altitude_band,
                inclination_band=inclination_band,
                priority=norad_id in priority_ids,
            )
        except (TypeError, ValueError, OverflowError):
            return None

    @staticmethod
    def _round_robin(groups: dict[tuple[str, str, str], list[CatalogueCandidate]], limit: int) -> list[CatalogueCandidate]:
        selected: list[CatalogueCandidate] = []
        keys = sorted(groups)
        while len(selected) < limit and keys:
            remaining: list[tuple[str, str, str]] = []
            for key in keys:
                bucket = groups[key]
                if bucket and len(selected) < limit:
                    selected.append(bucket.pop())
                if bucket:
                    remaining.append(key)
            keys = remaining
        return selected

    def select(
        self,
        *,
        catalogue_path: Path,
        max_objects: int,
        seed: int,
        priority_ids: Iterable[int] = (),
    ) -> dict[str, Any]:
        if max_objects <= 0:
            raise ValueError("max_objects must be positive")
        priority_set = {int(value) for value in priority_ids}
        raw_records = self.load_catalogue(catalogue_path)
        candidates: list[CatalogueCandidate] = []
        rejected = Counter()
        seen: set[int] = set()
        for record in raw_records:
            candidate = self._candidate(record, priority_set)
            if candidate is None:
                rejected["invalid_or_non_leo_record"] += 1
                continue
            if candidate.norad_id in seen:
                rejected["duplicate_norad_id"] += 1
                continue
            seen.add(candidate.norad_id)
            candidates.append(candidate)

        rng = random.Random(seed)
        priority = [item for item in candidates if item.priority]
        non_priority = [item for item in candidates if not item.priority]
        rng.shuffle(priority)
        priority.sort(key=lambda item: (item.object_type, item.altitude_band, item.inclination_band, item.norad_id))

        selected = priority[:max_objects]
        selected_ids = {item.norad_id for item in selected}
        remaining_limit = max_objects - len(selected)

        groups: dict[tuple[str, str, str], list[CatalogueCandidate]] = defaultdict(list)
        for item in non_priority:
            if item.norad_id not in selected_ids:
                groups[item.stratum].append(item)
        for bucket in groups.values():
            rng.shuffle(bucket)
        if remaining_limit > 0:
            selected.extend(self._round_robin(groups, remaining_limit))

        selected.sort(key=lambda item: item.norad_id)
        selection_core = {
            "schema_version": "catalogue-selection-v2",
            "catalogue_path": str(catalogue_path),
            "seed": int(seed),
            "requested_objects": int(max_objects),
            "selected_norad_ids": [item.norad_id for item in selected],
        }
        selection_hash = hashlib.sha256(
            json.dumps(selection_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        type_counts = Counter(item.object_type for item in selected)
        altitude_counts = Counter(item.altitude_band for item in selected)
        inclination_counts = Counter(item.inclination_band for item in selected)
        strata_counts = Counter("|".join(item.stratum) for item in selected)
        return {
            **selection_core,
            "selection_id": f"orbitguard-selection-{selection_hash[:16]}",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "catalogue_records": len(raw_records),
            "eligible_leo_records": len(candidates),
            "selected_objects": len(selected),
            "priority_requested": len(priority_set),
            "priority_available": sum(1 for item in candidates if item.priority),
            "priority_selected": sum(1 for item in selected if item.priority),
            "object_type_distribution": dict(sorted(type_counts.items())),
            "altitude_band_distribution": dict(sorted(altitude_counts.items())),
            "inclination_band_distribution": dict(sorted(inclination_counts.items())),
            "strata_distribution": dict(sorted(strata_counts.items())),
            "rejected_records": sum(rejected.values()),
            "rejection_reasons": dict(rejected),
            "objects": [item.as_dict() for item in selected],
        }

    @staticmethod
    def write_manifest(payload: dict[str, Any], output_path: Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        norad_path = output_path.with_suffix(".norad.txt")
        norad_path.write_text(
            "\n".join(str(value) for value in payload["selected_norad_ids"]) + "\n",
            encoding="utf-8",
        )
        return output_path


def load_selection_ids(path: Path) -> list[int]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    values = payload.get("selected_norad_ids")
    if not isinstance(values, list):
        raise ValueError("Selection manifest lacks selected_norad_ids.")
    return sorted({int(value) for value in values})
