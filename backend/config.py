"""Configuration for ORBITGUARD Phases 1 through 3."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(ENV_FILE, override=True)


def _positive_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, received {raw!r}.") from exc
    if value <= 0:
        raise RuntimeError(f"{name} must be greater than zero.")
    return value


@dataclass(frozen=True)
class Settings:
    project_root: Path = PROJECT_ROOT
    tle_dir: Path = PROJECT_ROOT / "backend" / "data" / "tle"
    runtime_dir: Path = PROJECT_ROOT / "backend" / "data" / "runtime"

    space_track_username: str = os.getenv("SPACE_TRACK_USERNAME", "").strip()
    space_track_password: str = os.getenv("SPACE_TRACK_PASSWORD", "").strip()
    tle_refresh_hours: int = _positive_int("TLE_REFRESH_HOURS", 6)
    propagation_interval_seconds: int = _positive_int(
        "PROPAGATION_INTERVAL_SECONDS", 30
    )
    startup_refresh: bool = os.getenv("STARTUP_REFRESH", "true").strip().lower() in {
        "1", "true", "yes", "on"
    }
    websocket_max_objects: int = _positive_int("WEBSOCKET_MAX_OBJECTS", 5000)
    conjunction_high_km: float = float(os.getenv("CONJUNCTION_HIGH_KM", "5"))
    conjunction_medium_km: float = float(os.getenv("CONJUNCTION_MEDIUM_KM", "20"))
    conjunction_low_km: float = float(os.getenv("CONJUNCTION_LOW_KM", "50"))
    conjunction_max_events: int = _positive_int("CONJUNCTION_MAX_EVENTS", 5000)
    conjunction_stream_limit: int = _positive_int("CONJUNCTION_STREAM_LIMIT", 500)
    cors_origins_raw: str = os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    )

    @property
    def cors_origins(self) -> list[str]:
        return [x.strip() for x in self.cors_origins_raw.split(",") if x.strip()]

    def validate_space_track(self) -> None:
        missing = []
        if not self.space_track_username:
            missing.append("SPACE_TRACK_USERNAME")
        if not self.space_track_password:
            missing.append("SPACE_TRACK_PASSWORD")
        if missing:
            names = ", ".join(missing)
            raise RuntimeError(f"Missing {names} in {ENV_FILE}.")


settings = Settings()
settings.tle_dir.mkdir(parents=True, exist_ok=True)
settings.runtime_dir.mkdir(parents=True, exist_ok=True)
