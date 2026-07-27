"""Vectorized SGP4 propagation for one requested UTC epoch."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Iterable

import numpy as np
from sgp4.api import Satrec, SatrecArray, jday

from backend.tle_fetcher import TLERecord

EARTH_RADIUS_KM = 6378.137


@dataclass(frozen=True)
class LiveOrbitState:
    norad_id: int
    name: str
    object_type: str | None
    country_code: str | None
    x_km: float
    y_km: float
    z_km: float
    vx_km_s: float
    vy_km_s: float
    vz_km_s: float
    altitude_km: float
    speed_km_s: float
    epoch_utc: str
    coordinate_frame: str
    tle_source: str


def ensure_utc(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def propagate_records(
    records: Iterable[TLERecord], when: datetime | None = None
) -> tuple[list[dict], dict]:
    target = ensure_utc(when)
    source_records = list(records)
    satellites: list[Satrec] = []
    valid_records: list[TLERecord] = []
    invalid_tles = 0

    for record in source_records:
        try:
            satellites.append(Satrec.twoline2rv(record.line1, record.line2))
            valid_records.append(record)
        except Exception:
            invalid_tles += 1

    if not satellites:
        raise RuntimeError("No valid TLE records were available for SGP4 propagation.")

    seconds = target.second + target.microsecond / 1_000_000
    jd, fr = jday(
        target.year, target.month, target.day,
        target.hour, target.minute, seconds,
    )

    # IMPORTANT: one epoch for all satellites. Passing N epochs for N satellites
    # creates an N×N result and can exhaust memory or crash native code.
    jd_array = np.array([jd], dtype=np.float64)
    fr_array = np.array([fr], dtype=np.float64)
    errors, positions, velocities = SatrecArray(satellites).sgp4(jd_array, fr_array)

    errors = errors[:, 0]
    positions = positions[:, 0, :]
    velocities = velocities[:, 0, :]

    states: list[dict] = []
    propagation_errors = 0
    epoch_iso = target.isoformat()

    for index, error_code in enumerate(errors):
        position = positions[index]
        velocity = velocities[index]
        if int(error_code) != 0 or not (
            np.isfinite(position).all() and np.isfinite(velocity).all()
        ):
            propagation_errors += 1
            continue

        radius_km = float(np.linalg.norm(position))
        speed_km_s = float(np.linalg.norm(velocity))
        record = valid_records[index]
        state = LiveOrbitState(
            norad_id=record.norad_id,
            name=record.name,
            object_type=record.object_type,
            country_code=record.country_code,
            x_km=round(float(position[0]), 6),
            y_km=round(float(position[1]), 6),
            z_km=round(float(position[2]), 6),
            vx_km_s=round(float(velocity[0]), 9),
            vy_km_s=round(float(velocity[1]), 9),
            vz_km_s=round(float(velocity[2]), 9),
            altitude_km=round(radius_km - EARTH_RADIUS_KM, 3),
            speed_km_s=round(speed_km_s, 6),
            epoch_utc=epoch_iso,
            coordinate_frame="TEME",
            tle_source=record.source,
        )
        states.append(asdict(state))

    meta = {
        "requested_records": len(source_records),
        "valid_tles": len(valid_records),
        "propagated_objects": len(states),
        "invalid_tles": invalid_tles,
        "propagation_errors": propagation_errors,
        "epoch_utc": epoch_iso,
        "coordinate_frame": "TEME",
        "position_unit": "km",
        "velocity_unit": "km/s",
    }
    return states, meta
