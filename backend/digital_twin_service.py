"""Phase 10A.1 normalized live orbital Digital Twin service.

The service is read-only. It converts the current propagated TEME state and
conjunction snapshots into stable dashboard contracts. It does not propagate
orbits, rerun AI models, or authorize maneuvers.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Protocol

from backend.config import settings
from backend.digital_twin_models import (
    DIGITAL_TWIN_SCHEMA_VERSION,
    copy_mapping,
    governance_contract,
)
from backend.orbit_service import orbit_service
from backend.conjunction_service import conjunction_service


class OrbitProvider(Protocol):
    def status(self) -> dict[str, Any]: ...
    def get_object(self, norad_id: int) -> dict[str, Any] | None: ...
    def get_objects(self, limit: int = 1000, offset: int = 0) -> list[dict[str, Any]]: ...


class ConjunctionProvider(Protocol):
    def status(self) -> dict[str, Any]: ...
    def get_event(self, event_id: str) -> dict[str, Any] | None: ...


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_utc(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        text = str(value).strip().replace("Z", "+00:00")
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class DigitalTwinService:
    def __init__(
        self,
        orbit_provider: OrbitProvider = orbit_service,
        conjunction_provider: ConjunctionProvider = conjunction_service,
        *,
        stale_seconds: int | None = None,
        degraded_altitude_km: float | None = None,
    ) -> None:
        self.orbit_provider = orbit_provider
        self.conjunction_provider = conjunction_provider
        self.stale_seconds = int(
            stale_seconds if stale_seconds is not None else settings.digital_twin_stale_seconds
        )
        self.degraded_altitude_km = float(
            degraded_altitude_km
            if degraded_altitude_km is not None
            else settings.digital_twin_degraded_altitude_km
        )

    def status(self) -> dict[str, Any]:
        orbit_status = self.orbit_provider.status()
        conjunction_status = self.conjunction_provider.status()
        return {
            "phase": "10A",
            "checkpoint": 1,
            "label": "DIGITAL_TWIN_STATE_SERVICE_READY",
            "schema_version": DIGITAL_TWIN_SCHEMA_VERSION,
            "orbit_ready": bool(orbit_status.get("ready")),
            "conjunction_ready": bool(conjunction_status.get("ready")),
            "object_count": int(orbit_status.get("object_count") or 0),
            "last_state_epoch_utc": orbit_status.get("last_propagation_utc"),
            "coordinate_frame": (
                orbit_status.get("propagation", {}).get("coordinate_frame")
                or conjunction_status.get("coordinate_frame")
                or "TEME"
            ),
            "stale_after_seconds": self.stale_seconds,
            "capabilities": [
                "LIVE_OBJECT_TWIN",
                "OBJECT_PAIR_TWIN",
                "CONJUNCTION_EVENT_TWIN",
                "STATE_FRESHNESS",
                "STATE_QUALITY_WARNINGS",
            ],
            **governance_contract(),
        }

    def _quality(self, state: dict[str, Any]) -> dict[str, Any]:
        required = (
            "x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s"
        )
        missing = [name for name in required if _finite_float(state.get(name)) is None]
        epoch = _parse_utc(state.get("epoch_utc"))
        age_seconds = max(0.0, (_utc_now() - epoch).total_seconds()) if epoch else None
        altitude = _finite_float(state.get("altitude_km"))
        warnings: list[str] = []

        if missing:
            warnings.append("NON_FINITE_OR_MISSING_STATE_COMPONENTS")
        if epoch is None:
            warnings.append("MISSING_OR_INVALID_STATE_EPOCH")
        elif age_seconds is not None and age_seconds > self.stale_seconds:
            warnings.append("STALE_PROPAGATED_STATE")
        if altitude is not None and altitude < self.degraded_altitude_km:
            warnings.append("ALTITUDE_BELOW_DIGITAL_TWIN_GOVERNANCE_FLOOR")

        if missing or epoch is None:
            quality = "INVALID"
            health = "DEGRADED"
        elif age_seconds is not None and age_seconds > self.stale_seconds:
            quality = "STALE_PROPAGATED"
            health = "STALE"
        elif altitude is not None and altitude < self.degraded_altitude_km:
            quality = "LIVE_PROPAGATED_WITH_WARNING"
            health = "CAUTION"
        else:
            quality = "LIVE_PROPAGATED"
            health = "NOMINAL"

        return {
            "valid": not missing and epoch is not None,
            "quality": quality,
            "health": health,
            "age_seconds": round(age_seconds, 3) if age_seconds is not None else None,
            "stale": bool(age_seconds is not None and age_seconds > self.stale_seconds),
            "warnings": warnings,
        }

    def normalize_object(self, state: dict[str, Any]) -> dict[str, Any]:
        norad_id = int(state["norad_id"])
        quality = self._quality(state)
        return {
            "schema_version": DIGITAL_TWIN_SCHEMA_VERSION,
            "twin_type": "LIVE_ORBITAL_OBJECT",
            "twin_id": f"object-{norad_id}",
            "norad_id": norad_id,
            "name": state.get("name") or f"NORAD {norad_id}",
            "object_type": state.get("object_type") or "UNKNOWN",
            "country_code": state.get("country_code"),
            "epoch_utc": state.get("epoch_utc"),
            "coordinate_frame": state.get("coordinate_frame") or "TEME",
            "position_km": {
                "x": _finite_float(state.get("x_km")),
                "y": _finite_float(state.get("y_km")),
                "z": _finite_float(state.get("z_km")),
            },
            "velocity_km_s": {
                "x": _finite_float(state.get("vx_km_s")),
                "y": _finite_float(state.get("vy_km_s")),
                "z": _finite_float(state.get("vz_km_s")),
            },
            "altitude_km": _finite_float(state.get("altitude_km")),
            "speed_km_s": _finite_float(state.get("speed_km_s")),
            "health": quality["health"],
            "state_quality": quality["quality"],
            "freshness": {
                "age_seconds": quality["age_seconds"],
                "stale": quality["stale"],
                "stale_after_seconds": self.stale_seconds,
            },
            "quality": quality,
            "provenance": {
                "state_source": "SGP4_LIVE_PROPAGATION",
                "tle_source": state.get("tle_source") or "spacetrack",
                "authoritative_ephemeris": False,
            },
            **governance_contract(),
        }

    def get_object_twin(self, norad_id: int) -> dict[str, Any]:
        state = self.orbit_provider.get_object(int(norad_id))
        if not state:
            raise KeyError(f"Live orbital object not found: {norad_id}")
        return self.normalize_object(state)

    def list_object_twins(self, *, limit: int = 100, offset: int = 0) -> dict[str, Any]:
        if limit <= 0 or limit > 5000:
            raise ValueError("limit must be between 1 and 5000")
        if offset < 0:
            raise ValueError("offset must be zero or greater")
        states = self.orbit_provider.get_objects(limit=limit, offset=offset)
        twins = [self.normalize_object(state) for state in states]
        return {
            "schema_version": DIGITAL_TWIN_SCHEMA_VERSION,
            "generated_at_utc": _utc_now().isoformat(),
            "offset": offset,
            "limit": limit,
            "count": len(twins),
            "objects": twins,
            **governance_contract(),
        }

    def build_pair_twin(
        self,
        object1: dict[str, Any],
        object2: dict[str, Any],
        *,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        first = self.normalize_object(object1)
        second = self.normalize_object(object2)
        p1 = first["position_km"]
        p2 = second["position_km"]
        v1 = first["velocity_km_s"]
        v2 = second["velocity_km_s"]

        def delta(a: dict[str, float | None], b: dict[str, float | None]) -> dict[str, float | None]:
            return {
                axis: (a[axis] - b[axis]) if a[axis] is not None and b[axis] is not None else None
                for axis in ("x", "y", "z")
            }

        relative_position = delta(p1, p2)
        relative_velocity = delta(v1, v2)

        def norm(vector: dict[str, float | None]) -> float | None:
            values = [vector[axis] for axis in ("x", "y", "z")]
            if any(value is None for value in values):
                return None
            return math.sqrt(sum(float(value) ** 2 for value in values))

        return {
            "schema_version": DIGITAL_TWIN_SCHEMA_VERSION,
            "twin_type": "ORBITAL_OBJECT_PAIR",
            "twin_id": event_id or f"pair-{min(first['norad_id'], second['norad_id'])}-{max(first['norad_id'], second['norad_id'])}",
            "event_id": event_id,
            "object1": first,
            "object2": second,
            "relative_state": {
                "position_km": relative_position,
                "velocity_km_s": relative_velocity,
                "instantaneous_separation_km": norm(relative_position),
                "relative_speed_km_s": norm(relative_velocity),
            },
            "quality": {
                "valid": first["quality"]["valid"] and second["quality"]["valid"],
                "stale": first["freshness"]["stale"] or second["freshness"]["stale"],
                "warnings": sorted(set(first["quality"]["warnings"] + second["quality"]["warnings"])),
            },
            **governance_contract(),
        }

    def get_event_twin(self, event_id: str) -> dict[str, Any]:
        normalized = str(event_id).strip()
        event = self.conjunction_provider.get_event(normalized)
        if not event:
            raise KeyError(f"Conjunction event not found: {normalized}")

        object1_id = int(event["object1"]["norad_id"])
        object2_id = int(event["object2"]["norad_id"])
        live1 = self.orbit_provider.get_object(object1_id)
        live2 = self.orbit_provider.get_object(object2_id)

        # Prefer current live states, but preserve the immutable event snapshot
        # when the objects are no longer available in the live catalogue.
        source1 = live1 or copy_mapping(event.get("object1"))
        source2 = live2 or copy_mapping(event.get("object2"))
        source1.setdefault("norad_id", object1_id)
        source2.setdefault("norad_id", object2_id)
        source1.setdefault("epoch_utc", event.get("assessment_epoch_utc"))
        source2.setdefault("epoch_utc", event.get("assessment_epoch_utc"))
        source1.setdefault("coordinate_frame", "TEME")
        source2.setdefault("coordinate_frame", "TEME")

        pair = self.build_pair_twin(source1, source2, event_id=normalized)
        return {
            "schema_version": DIGITAL_TWIN_SCHEMA_VERSION,
            "twin_type": "CONJUNCTION_EVENT",
            "twin_id": f"event-{normalized}",
            "event_id": normalized,
            "assessment_epoch_utc": event.get("assessment_epoch_utc"),
            "screening": {
                "risk": event.get("risk"),
                "risk_score": event.get("risk_score"),
                "collision_probability": event.get("collision_probability"),
                "method": event.get("screening_method"),
                "miss_distance_km": event.get("miss_distance_km"),
                "relative_velocity_km_s": event.get("relative_velocity_km_s"),
                "disclaimer": (
                    "Distance-band screening is not covariance-based collision probability "
                    "and is not maneuver authorization."
                ),
            },
            "pair": pair,
            "event_snapshot": copy_mapping(event),
            "live_state_available": {
                "object1": live1 is not None,
                "object2": live2 is not None,
            },
            "generated_at_utc": _utc_now().isoformat(),
            **governance_contract(),
        }


digital_twin_service = DigitalTwinService()
