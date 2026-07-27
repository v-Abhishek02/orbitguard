"""Secure Space-Track GP ingestion. No CelesTrak fallback is used."""
from __future__ import annotations

import json
import logging
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import requests

from backend.config import settings

LOGGER = logging.getLogger(__name__)
LOGIN_URL = "https://www.space-track.org/ajaxauth/login"
GP_QUERY_URL = (
    "https://www.space-track.org/basicspacedata/query/"
    "class/gp/DECAY_DATE/null-val/orderby/NORAD_CAT_ID/format/json"
)
CACHE_FILE = settings.tle_dir / "latest_tles.json"


class TLEFetchError(RuntimeError):
    """Raised when Space-Track cannot provide usable GP records."""


@dataclass(frozen=True)
class TLERecord:
    norad_id: int
    name: str
    line1: str
    line2: str
    source: str
    fetched_at: str
    object_id: str | None = None
    object_type: str | None = None
    country_code: str | None = None
    epoch: str | None = None


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _response_preview(response: requests.Response, limit: int = 500) -> str:
    return response.text[:limit].replace("\n", " ")


def _validate_http_response(response: requests.Response, label: str) -> None:
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise TLEFetchError(
            f"{label} returned HTTP {response.status_code}: "
            f"{_response_preview(response)!r}"
        ) from exc

    content_type = response.headers.get("content-type", "").lower()
    preview = response.text[:200].lower()
    if "html" in content_type or "<html" in preview or "<!doctype" in preview:
        raise TLEFetchError(
            f"{label} returned HTML instead of API data. "
            "Check the credentials and Space-Track account access."
        )


def _parse_gp_json(payload: Any, fetched_at: str) -> list[TLERecord]:
    if not isinstance(payload, list):
        raise TLEFetchError(
            f"Unexpected Space-Track JSON type: {type(payload).__name__}."
        )

    records_by_id: dict[int, TLERecord] = {}
    skipped = 0

    for item in payload:
        if not isinstance(item, dict):
            skipped += 1
            continue

        raw_id = str(item.get("NORAD_CAT_ID") or "").strip()
        line1 = str(item.get("TLE_LINE1") or "").strip()
        line2 = str(item.get("TLE_LINE2") or "").strip()

        try:
            norad_id = int(raw_id)
        except ValueError:
            skipped += 1
            continue

        if not line1.startswith("1 ") or not line2.startswith("2 "):
            skipped += 1
            continue

        name = str(
            item.get("OBJECT_NAME")
            or item.get("OBJECT_ID")
            or f"NORAD {norad_id}"
        ).strip()

        records_by_id[norad_id] = TLERecord(
            norad_id=norad_id,
            name=name,
            line1=line1,
            line2=line2,
            source="spacetrack",
            fetched_at=fetched_at,
            object_id=(str(item.get("OBJECT_ID")).strip() if item.get("OBJECT_ID") else None),
            object_type=(str(item.get("OBJECT_TYPE")).strip() if item.get("OBJECT_TYPE") else None),
            country_code=(str(item.get("COUNTRY_CODE")).strip() if item.get("COUNTRY_CODE") else None),
            epoch=(str(item.get("EPOCH")).strip() if item.get("EPOCH") else None),
        )

    records = sorted(records_by_id.values(), key=lambda r: r.norad_id)
    if not records:
        keys = list(payload[0].keys()) if payload and isinstance(payload[0], dict) else []
        raise TLEFetchError(
            "Space-Track returned no usable GP records with TLE_LINE1/TLE_LINE2. "
            f"Sample keys: {keys}"
        )

    LOGGER.info("Parsed %s Space-Track GP records; skipped %s", len(records), skipped)
    return records


def fetch_from_space_track() -> list[TLERecord]:
    settings.validate_space_track()
    fetched_at = utc_now_iso()

    headers = {
        "User-Agent": "ORBITGUARD/1.0 academic-research",
        "Accept": "application/json",
    }

    with requests.Session() as session:
        session.headers.update(headers)
        login = session.post(
            LOGIN_URL,
            data={
                "identity": settings.space_track_username,
                "password": settings.space_track_password,
            },
            timeout=(15, 60),
        )
        _validate_http_response(login, "Space-Track login")

        response = session.get(GP_QUERY_URL, timeout=(20, 300))
        _validate_http_response(response, "Space-Track GP query")

        try:
            payload = response.json()
        except ValueError as exc:
            raise TLEFetchError(
                "Space-Track GP response was not valid JSON. "
                f"Preview: {_response_preview(response)!r}"
            ) from exc

    return _parse_gp_json(payload, fetched_at)


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    ) as tmp:
        json.dump(payload, tmp, ensure_ascii=False, separators=(",", ":"))
        temp_path = Path(tmp.name)
    temp_path.replace(path)


def save_records(records: Iterable[TLERecord]) -> Path:
    items = list(records)
    payload = {
        "generated_at": utc_now_iso(),
        "source": "spacetrack",
        "count": len(items),
        "records": [asdict(item) for item in items],
    }
    _atomic_write_json(CACHE_FILE, payload)
    return CACHE_FILE


def load_saved_records() -> list[TLERecord]:
    if not CACHE_FILE.exists():
        return []
    try:
        with CACHE_FILE.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        return [TLERecord(**item) for item in payload.get("records", [])]
    except (OSError, json.JSONDecodeError, TypeError) as exc:
        raise TLEFetchError(f"TLE cache is unreadable: {CACHE_FILE}") from exc


def refresh_tles() -> list[TLERecord]:
    LOGGER.info("Downloading GP records from Space-Track")
    records = fetch_from_space_track()
    if len(records) < 100:
        raise TLEFetchError(f"Space-Track returned only {len(records)} usable records.")
    save_records(records)
    LOGGER.info("Saved %s Space-Track records to %s", len(records), CACHE_FILE)
    return records


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    records = refresh_tles()
    print(f"Downloaded {len(records):,} GP records from Space-Track.")
    print(f"Cache: {CACHE_FILE}")


if __name__ == "__main__":
    main()
