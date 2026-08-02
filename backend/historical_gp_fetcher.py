"""Space-Track GP_History downloader for the ORBITGUARD Dataset Engine.

Queries are chunked by NORAD ID and cached as JSON Lines. The downloader does
not run in the live FastAPI process; invoke it through ``ai_dataset_engine_cli``.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import requests

from backend.config import settings
from backend.tle_fetcher import LOGIN_URL, TLEFetchError, _validate_http_response

LOGGER = logging.getLogger(__name__)
BASE_QUERY = "https://www.space-track.org/basicspacedata/query"


def _iso_day(value: datetime) -> str:
    value = value.astimezone(timezone.utc)
    return value.strftime("%Y-%m-%d")


def _chunks(values: list[int], size: int) -> Iterable[list[int]]:
    for index in range(0, len(values), size):
        yield values[index:index + size]


class HistoricalGPFetcher:
    def __init__(self) -> None:
        self.chunk_size = int(getattr(settings, "dataset_engine_query_chunk_size", 40))
        self.request_pause_seconds = float(
            getattr(settings, "dataset_engine_request_pause_seconds", 2.0)
        )

    def _query_url(self, norad_ids: list[int], start: datetime, end: datetime) -> str:
        ids = ",".join(str(value) for value in sorted(set(norad_ids)))
        date_range = f"{_iso_day(start)}--{_iso_day(end)}"
        return (
            f"{BASE_QUERY}/class/gp_history/NORAD_CAT_ID/{ids}/"
            f"EPOCH/{date_range}/orderby/NORAD_CAT_ID,EPOCH/format/json"
        )

    def fetch(
        self,
        norad_ids: Iterable[int],
        *,
        start: datetime,
        end: datetime,
        output_path: Path,
        resume: bool = True,
    ) -> dict[str, Any]:
        settings.validate_space_track()
        ids = sorted({int(value) for value in norad_ids})
        if not ids:
            raise ValueError("At least one NORAD ID is required.")
        if end <= start:
            raise ValueError("Historical end time must be after start time.")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        completed_path = output_path.with_suffix(output_path.suffix + ".completed.json")
        completed: set[int] = set()
        if resume and completed_path.exists():
            completed = {int(value) for value in json.loads(completed_path.read_text()).get("norad_ids", [])}

        headers = {
            "User-Agent": "ORBITGUARD-DatasetEngine/1.0 academic-research",
            "Accept": "application/json",
        }
        total_records = 0
        queried_ids = 0
        mode = "a" if resume and output_path.exists() else "w"

        with requests.Session() as session, output_path.open(mode, encoding="utf-8") as handle:
            session.headers.update(headers)
            login = session.post(
                LOGIN_URL,
                data={"identity": settings.space_track_username, "password": settings.space_track_password},
                timeout=(15, 60),
            )
            _validate_http_response(login, "Space-Track login")

            pending = [value for value in ids if value not in completed]
            for chunk_number, chunk in enumerate(_chunks(pending, self.chunk_size), start=1):
                response = session.get(self._query_url(chunk, start, end), timeout=(20, 300))
                _validate_http_response(response, "Space-Track GP_History query")
                try:
                    payload = response.json()
                except ValueError as exc:
                    raise TLEFetchError("Space-Track GP_History response was not valid JSON.") from exc
                if not isinstance(payload, list):
                    raise TLEFetchError("Unexpected GP_History response type.")

                for record in payload:
                    if isinstance(record, dict):
                        handle.write(json.dumps(record, separators=(",", ":")) + "\n")
                        total_records += 1
                handle.flush()
                completed.update(chunk)
                queried_ids += len(chunk)
                completed_path.write_text(
                    json.dumps({"norad_ids": sorted(completed)}, indent=2),
                    encoding="utf-8",
                )
                LOGGER.info(
                    "GP_History chunk %s: %s IDs, %s records total",
                    chunk_number, len(chunk), total_records,
                )
                if self.request_pause_seconds > 0:
                    time.sleep(self.request_pause_seconds)

        return {
            "output_path": str(output_path),
            "requested_ids": len(ids),
            "queried_ids_this_run": queried_ids,
            "completed_ids": len(completed),
            "records_written_this_run": total_records,
            "start_utc": start.astimezone(timezone.utc).isoformat(),
            "end_utc": end.astimezone(timezone.utc).isoformat(),
        }


def load_gp_history_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number} in {path}") from exc
            if isinstance(record, dict):
                records.append(record)
    return records
