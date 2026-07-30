"""Connection registry and protocol helpers for ORBITGUARD WebSockets and operations."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from fastapi import WebSocket

LOGGER = logging.getLogger(__name__)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class WebSocketClient:
    websocket: WebSocket
    client_id: str = field(default_factory=lambda: uuid4().hex)
    object_types: set[str] = field(default_factory=set)
    max_objects: int = 3000
    selected_norad_ids: set[int] = field(default_factory=set)
    interval_seconds: float = 5.0
    connected_at_utc: str = field(default_factory=utc_now_iso)
    last_epoch_sent: str | None = None


class WebSocketManager:
    """Track live clients without coupling them to the orbit service."""

    def __init__(self) -> None:
        self._clients: dict[str, WebSocketClient] = {}
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket, **kwargs: Any) -> WebSocketClient:
        await websocket.accept()
        client = WebSocketClient(websocket=websocket, **kwargs)
        async with self._lock:
            self._clients[client.client_id] = client
        LOGGER.info("WebSocket connected: %s", client.client_id)
        return client

    async def disconnect(self, client: WebSocketClient) -> None:
        async with self._lock:
            self._clients.pop(client.client_id, None)
        LOGGER.info("WebSocket disconnected: %s", client.client_id)

    async def send(self, client: WebSocketClient, payload: dict[str, Any]) -> None:
        await client.websocket.send_json(payload)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        """Broadcast an operational update without breaking other clients on failure."""
        async with self._lock:
            clients = list(self._clients.values())
        stale: list[WebSocketClient] = []
        for client in clients:
            try:
                await client.websocket.send_json(payload)
            except Exception:
                stale.append(client)
        for client in stale:
            await self.disconnect(client)

    def stats_snapshot(self) -> dict[str, Any]:
        """Return a lock-free count for synchronous health/analytics routes."""
        return {"connected_clients": len(self._clients)}

    async def stats(self) -> dict[str, Any]:
        async with self._lock:
            clients = list(self._clients.values())
        return {
            "connected_clients": len(clients),
            "clients": [
                {
                    "client_id": item.client_id,
                    "connected_at_utc": item.connected_at_utc,
                    "max_objects": item.max_objects,
                    "object_types": sorted(item.object_types),
                    "selected_norad_ids": sorted(item.selected_norad_ids),
                    "interval_seconds": item.interval_seconds,
                }
                for item in clients
            ],
        }


websocket_manager = WebSocketManager()
