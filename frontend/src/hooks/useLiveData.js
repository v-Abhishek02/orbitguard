/**
 * ORBITGUARD Phase 2 live-data adapter.
 *
 * Keeps the existing App.jsx API unchanged while consuming the new
 * /api/v1/ws/orbits WebSocket protocol from the Phase 2 backend.
 */
import { useCallback, useMemo, useState } from "react";
import { DEFAULT_TYPES, useOrbitWebSocket } from "./useOrbitWebSocket";

function normalizeObject(item) {
  const objectType = String(item.object_type || item.type || "UNKNOWN").toUpperCase();
  return {
    ...item,
    id: item.norad_id ?? item.id,
    norad_id: item.norad_id ?? item.id,
    type: objectType,
    object_type: objectType,
    x: item.x_km ?? item.x ?? 0,
    y: item.y_km ?? item.y ?? 0,
    z: item.z_km ?? item.z ?? 0,
    vx: item.vx_km_s ?? item.vx ?? 0,
    vy: item.vy_km_s ?? item.vy ?? 0,
    vz: item.vz_km_s ?? item.vz ?? 0,
    alt: item.altitude_km ?? item.alt ?? 0,
    altitude_km: item.altitude_km ?? item.alt ?? 0,
    speed: item.speed_km_s ?? item.speed ?? 0,
    risk: item.risk ?? "UNASSESSED",
  };
}

function buildStats(streamMeta, backendStatus, objects) {
  const total = streamMeta?.total_available ?? backendStatus?.object_count ?? objects.length;
  return {
    ...(backendStatus || {}),
    total,
    object_count: total,
    streamed_count: streamMeta?.streamed_count ?? objects.length,
    filtered_available: streamMeta?.filtered_available ?? total,
    sampled: Boolean(streamMeta?.sampled),
    source: streamMeta?.source ?? backendStatus?.source ?? "spacetrack",
    last_propagation_utc:
      streamMeta?.epoch_utc ?? backendStatus?.last_propagation_utc ?? null,
    high: objects.filter((item) => item.risk === "HIGH").length,
    med: objects.filter((item) => item.risk === "MED" || item.risk === "MEDIUM").length,
    low: objects.filter((item) => item.risk === "LOW").length,
  };
}

export function useLiveData({
  maxObjects = 3000,
  objectTypes = DEFAULT_TYPES,
  selectedNoradIds = [],
  intervalSeconds = 5,
} = {}) {
  const [alerts, setAlerts] = useState([]);

  const addAlert = useCallback((msg, type = "info", data = {}) => {
    const timestamp = new Date().toUTCString().slice(17, 25);
    setAlerts((previous) => [
      { msg, type, t: `${timestamp} UTC`, data },
      ...previous,
    ].slice(0, 30));
  }, []);

  const {
    connectionState,
    isConnected,
    objects: rawObjects,
    streamMeta,
    backendStatus,
    lastMessageAt,
    error,
    requestSnapshot,
    ping,
    send,
    close,
  } = useOrbitWebSocket({
    maxObjects,
    objectTypes,
    selectedNoradIds,
    intervalSeconds,
  });

  const objects = useMemo(
    () => rawObjects.map(normalizeObject),
    [rawObjects]
  );

  const stats = useMemo(
    () => buildStats(streamMeta, backendStatus, objects),
    [streamMeta, backendStatus, objects]
  );

  const wsStatus = connectionState === "connected" ? "live" : connectionState;

  return {
    objects,
    conjunctions: [],
    stats,
    alerts,
    addAlert,
    wsStatus,
    lastUpdate: lastMessageAt ? lastMessageAt.toISOString() : "",
    scanCount: 0,
    isLive: isConnected,
    wsError: error,
    requestSnapshot,
    ping,
    send,
    close,
  };
}
