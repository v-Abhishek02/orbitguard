"""Epoch-aware historical SGP4 propagation for GP_History records."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Iterator

import numpy as np
from sgp4.api import Satrec, SatrecArray, jday

EARTH_RADIUS_KM = 6378.137


def utc(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        result = value
    else:
        result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if result.tzinfo is None:
        result = result.replace(tzinfo=timezone.utc)
    return result.astimezone(timezone.utc)


@dataclass(frozen=True)
class HistoricalElement:
    norad_id: int
    name: str
    object_type: str
    epoch: datetime
    line1: str
    line2: str


def parse_historical_elements(records: Iterable[dict[str, Any]]) -> dict[int, list[HistoricalElement]]:
    grouped: dict[int, list[HistoricalElement]] = defaultdict(list)
    for record in records:
        try:
            norad_id = int(record["NORAD_CAT_ID"])
            epoch = utc(record["EPOCH"])
            line1 = str(record["TLE_LINE1"]).strip()
            line2 = str(record["TLE_LINE2"]).strip()
        except (KeyError, TypeError, ValueError):
            continue
        if not line1.startswith("1 ") or not line2.startswith("2 "):
            continue
        grouped[norad_id].append(HistoricalElement(
            norad_id=norad_id,
            name=str(record.get("OBJECT_NAME") or f"NORAD {norad_id}").strip(),
            object_type=str(record.get("OBJECT_TYPE") or "UNKNOWN").strip().upper(),
            epoch=epoch,
            line1=line1,
            line2=line2,
        ))
    for values in grouped.values():
        values.sort(key=lambda item: item.epoch)
    return dict(grouped)


def time_grid(start: datetime, end: datetime, step_seconds: int) -> Iterator[datetime]:
    current = utc(start)
    end = utc(end)
    step = timedelta(seconds=int(step_seconds))
    while current <= end:
        yield current
        current += step


class EpochAwarePropagator:
    def __init__(self, elements: dict[int, list[HistoricalElement]], *, max_tle_age_hours: float = 36.0) -> None:
        self.elements = elements
        self.max_tle_age = timedelta(hours=float(max_tle_age_hours))
        self._cursor = {norad_id: 0 for norad_id in elements}

    def _select(self, norad_id: int, target: datetime) -> HistoricalElement | None:
        values = self.elements[norad_id]
        cursor = self._cursor[norad_id]
        while cursor + 1 < len(values) and values[cursor + 1].epoch <= target:
            cursor += 1
        self._cursor[norad_id] = cursor
        selected = values[cursor]
        if selected.epoch > target:
            return None
        if target - selected.epoch > self.max_tle_age:
            return None
        return selected

    def propagate_epoch(self, target: datetime) -> tuple[list[dict[str, Any]], dict[str, int]]:
        target = utc(target)
        selected: list[HistoricalElement] = []
        satellites: list[Satrec] = []
        invalid_tles = 0
        stale_or_missing = 0

        for norad_id in sorted(self.elements):
            element = self._select(norad_id, target)
            if element is None:
                stale_or_missing += 1
                continue
            try:
                satellites.append(Satrec.twoline2rv(element.line1, element.line2))
                selected.append(element)
            except Exception:
                invalid_tles += 1

        if not satellites:
            return [], {"invalid_tles": invalid_tles, "stale_or_missing": stale_or_missing, "propagation_errors": 0}

        seconds = target.second + target.microsecond / 1_000_000
        jd, fr = jday(target.year, target.month, target.day, target.hour, target.minute, seconds)
        errors, positions, velocities = SatrecArray(satellites).sgp4(
            np.array([jd], dtype=np.float64), np.array([fr], dtype=np.float64)
        )
        errors = errors[:, 0]
        positions = positions[:, 0, :]
        velocities = velocities[:, 0, :]

        states: list[dict[str, Any]] = []
        propagation_errors = 0
        for index, code in enumerate(errors):
            position = positions[index]
            velocity = velocities[index]
            if int(code) != 0 or not np.isfinite(position).all() or not np.isfinite(velocity).all():
                propagation_errors += 1
                continue
            element = selected[index]
            radius = float(np.linalg.norm(position))
            states.append({
                "norad_id": element.norad_id,
                "name": element.name,
                "object_type": element.object_type,
                "epoch_utc": target.isoformat(),
                "tle_epoch_utc": element.epoch.isoformat(),
                "tle_age_hours": round((target - element.epoch).total_seconds() / 3600.0, 6),
                "x_km": float(position[0]), "y_km": float(position[1]), "z_km": float(position[2]),
                "vx_km_s": float(velocity[0]), "vy_km_s": float(velocity[1]), "vz_km_s": float(velocity[2]),
                "altitude_km": radius - EARTH_RADIUS_KM,
                "speed_km_s": float(np.linalg.norm(velocity)),
            })
        return states, {
            "invalid_tles": invalid_tles,
            "stale_or_missing": stale_or_missing,
            "propagation_errors": propagation_errors,
        }
