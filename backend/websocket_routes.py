"""Phase 2/3 WebSocket routes for live orbit and conjunction streaming."""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from backend.config import settings
from backend.conjunction_service import conjunction_service
from backend.orbit_service import orbit_service
from backend.websocket_manager import WebSocketClient, utc_now_iso, websocket_manager

LOGGER = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/ws", tags=["Phase 2/3: Live streaming"])

ALLOWED_OBJECT_TYPES = {"PAYLOAD", "DEBRIS", "ROCKET BODY", "UNKNOWN", "TBA"}


def _normalise_types(values: list[str] | set[str]) -> set[str]:
    cleaned = {str(value).strip().upper() for value in values if str(value).strip()}
    return cleaned & ALLOWED_OBJECT_TYPES


def _parse_types(value: str | None) -> set[str]:
    if not value:
        return set()
    return _normalise_types(value.split(","))


def _bounded_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def _bounded_float(value: Any, default: float, minimum: float, maximum: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


async def _snapshot_payload(client: WebSocketClient) -> dict[str, Any]:
    orbit_snapshot, conjunction_snapshot = await asyncio.gather(
        asyncio.to_thread(
            orbit_service.get_stream_snapshot,
            client.max_objects,
            client.object_types,
            client.selected_norad_ids,
        ),
        asyncio.to_thread(
            conjunction_service.get_stream_snapshot,
            settings.conjunction_stream_limit,
        ),
    )
    return {
        "type": "orbit_snapshot",
        "sent_at_utc": utc_now_iso(),
        "client_id": client.client_id,
        **orbit_snapshot,
        "conjunctions": conjunction_snapshot["events"],
        "conjunction_meta": conjunction_snapshot["meta"],
    }


async def _send_snapshot(client: WebSocketClient, force: bool = False) -> bool:
    orbit_epoch = orbit_service.status().get("last_propagation_utc")
    conjunction_epoch = conjunction_service.status().get("last_scan_utc")
    combined_epoch = f"{orbit_epoch}|{conjunction_epoch}"
    if not force and combined_epoch == client.last_epoch_sent:
        return False
    payload = await _snapshot_payload(client)
    await websocket_manager.send(client, payload)
    client.last_epoch_sent = combined_epoch
    return True


async def _send_conjunctions(client: WebSocketClient) -> None:
    snapshot = await asyncio.to_thread(
        conjunction_service.get_stream_snapshot,
        settings.conjunction_stream_limit,
    )
    await websocket_manager.send(
        client,
        {
            "type": "conjunction_snapshot",
            "sent_at_utc": utc_now_iso(),
            **snapshot,
        },
    )


async def _handle_client_message(client: WebSocketClient, message: dict[str, Any]) -> None:
    action = str(message.get("action", "")).strip().lower()

    if action == "ping":
        await websocket_manager.send(client, {"type": "pong", "sent_at_utc": utc_now_iso()})
        return
    if action == "snapshot":
        await _send_snapshot(client, force=True)
        return
    if action == "conjunctions":
        await _send_conjunctions(client)
        return
    if action == "subscribe":
        if "object_types" in message:
            client.object_types = _normalise_types(message.get("object_types") or [])
        if "max_objects" in message:
            client.max_objects = _bounded_int(
                message.get("max_objects"), client.max_objects, 1,
                settings.websocket_max_objects,
            )
        if "selected_norad_ids" in message:
            client.selected_norad_ids = {
                int(value) for value in (message.get("selected_norad_ids") or [])
                if str(value).isdigit()
            }
        if "interval_seconds" in message:
            client.interval_seconds = _bounded_float(
                message.get("interval_seconds"), client.interval_seconds, 1.0, 60.0,
            )
        client.last_epoch_sent = None
        await websocket_manager.send(
            client,
            {
                "type": "subscription_updated",
                "sent_at_utc": utc_now_iso(),
                "subscription": {
                    "object_types": sorted(client.object_types),
                    "max_objects": client.max_objects,
                    "selected_norad_ids": sorted(client.selected_norad_ids),
                    "interval_seconds": client.interval_seconds,
                },
            },
        )
        await _send_snapshot(client, force=True)
        return

    await websocket_manager.send(
        client,
        {
            "type": "error",
            "sent_at_utc": utc_now_iso(),
            "message": "Unknown action. Use ping, snapshot, conjunctions, or subscribe.",
        },
    )


@router.websocket("/orbits")
async def orbit_stream(
    websocket: WebSocket,
    max_objects: int = Query(3000, ge=1),
    object_types: str | None = Query(None),
    interval_seconds: float = Query(5.0, ge=1.0, le=60.0),
) -> None:
    client = await websocket_manager.connect(
        websocket,
        max_objects=min(max_objects, settings.websocket_max_objects),
        object_types=_parse_types(object_types),
        interval_seconds=interval_seconds,
    )
    try:
        await websocket_manager.send(
            client,
            {
                "type": "hello",
                "client_id": client.client_id,
                "sent_at_utc": utc_now_iso(),
                "protocol_version": 2,
                "available_object_types": sorted(ALLOWED_OBJECT_TYPES),
                "max_objects_allowed": settings.websocket_max_objects,
                "message_actions": ["ping", "snapshot", "conjunctions", "subscribe"],
                "features": ["orbits", "conjunction_screening"],
            },
        )
        await _send_snapshot(client, force=True)
        while True:
            try:
                message = await asyncio.wait_for(
                    websocket.receive_json(), timeout=client.interval_seconds,
                )
                if isinstance(message, dict):
                    await _handle_client_message(client, message)
            except asyncio.TimeoutError:
                sent = await _send_snapshot(client)
                if not sent:
                    await websocket_manager.send(
                        client,
                        {
                            "type": "heartbeat",
                            "sent_at_utc": utc_now_iso(),
                            "status": orbit_service.status(),
                            "conjunction_status": conjunction_service.status(),
                        },
                    )
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        LOGGER.exception("WebSocket client failed: %s", client.client_id)
        try:
            await websocket_manager.send(
                client,
                {"type": "error", "sent_at_utc": utc_now_iso(), "message": str(exc)},
            )
        except Exception:
            pass
    finally:
        await websocket_manager.disconnect(client)


@router.get("/stats")
async def websocket_stats() -> dict[str, Any]:
    return await websocket_manager.stats()
