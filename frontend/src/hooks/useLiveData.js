/** ORBITGUARD Phase 3 live-data adapter. */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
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

function normalizeConjunction(event) {
  const first = event.object1 || {};
  const second = event.object2 || {};
  return {
    ...event,
    id: event.event_id,
    obj1: first.norad_id,
    obj2: second.norad_id,
    name1: first.name,
    name2: second.name,
    type1: first.object_type,
    type2: second.object_type,
    miss: event.miss_distance_km,
    relativeSpeed: event.relative_velocity_km_s,
    risk: event.risk === "MEDIUM" ? "MED" : event.risk,
    x1: first.x_km,
    y1: first.y_km,
    z1: first.z_km,
    x2: second.x_km,
    y2: second.y_km,
    z2: second.z_km,
  };
}

function buildStats(streamMeta, backendStatus, conjunctionMeta, objects) {
  const total = streamMeta?.total_available ?? backendStatus?.object_count ?? objects.length;
  return {
    ...(backendStatus || {}),
    total,
    object_count: total,
    streamed_count: streamMeta?.streamed_count ?? objects.length,
    filtered_available: streamMeta?.filtered_available ?? total,
    sampled: Boolean(streamMeta?.sampled),
    source: streamMeta?.source ?? backendStatus?.source ?? "spacetrack",
    last_propagation_utc: streamMeta?.epoch_utc ?? backendStatus?.last_propagation_utc ?? null,
    conjunctions: conjunctionMeta?.event_count ?? 0,
    high: conjunctionMeta?.high_count ?? 0,
    med: conjunctionMeta?.medium_count ?? 0,
    low: conjunctionMeta?.low_count ?? 0,
    conjunction_scan_latency_ms: conjunctionMeta?.scan_latency_ms ?? null,
    conjunction_assessment_epoch_utc: conjunctionMeta?.assessment_epoch_utc ?? null,
  };
}

export function useLiveData({
  maxObjects = 3000,
  objectTypes = DEFAULT_TYPES,
  selectedNoradIds = [],
  intervalSeconds = 5,
} = {}) {
  const [alerts, setAlerts] = useState([]);
  const seenHighEventsRef = useRef(new Set());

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
    conjunctions: rawConjunctions,
    conjunctionMeta,
    streamMeta,
    backendStatus,
    lastMessageAt,
    error,
    requestSnapshot,
    requestConjunctions,
    ping,
    send,
    close,
  } = useOrbitWebSocket({
    maxObjects,
    objectTypes,
    selectedNoradIds,
    intervalSeconds,
  });

  const objects = useMemo(() => rawObjects.map(normalizeObject), [rawObjects]);
  const conjunctions = useMemo(
    () => rawConjunctions.map(normalizeConjunction),
    [rawConjunctions]
  );

  useEffect(() => {
    const nextSeen = new Set(seenHighEventsRef.current);
    conjunctions
      .filter((event) => event.risk === "HIGH")
      .slice(0, 10)
      .forEach((event) => {
        if (!event.id || nextSeen.has(event.id)) return;
        nextSeen.add(event.id);
        addAlert(
          `HIGH conjunction ${event.obj1} ↔ ${event.obj2} at ${Number(event.miss).toFixed(3)} km`,
          "danger",
          event
        );
      });
    seenHighEventsRef.current = nextSeen;
  }, [conjunctions, addAlert]);

  const stats = useMemo(
    () => buildStats(streamMeta, backendStatus, conjunctionMeta, objects),
    [streamMeta, backendStatus, conjunctionMeta, objects]
  );

  return {
    objects,
    conjunctions,
    stats,
    alerts,
    addAlert,
    wsStatus: connectionState === "connected" ? "live" : connectionState,
    lastUpdate: lastMessageAt ? lastMessageAt.toISOString() : "",
    scanCount: conjunctionMeta?.event_count ?? 0,
    isLive: isConnected,
    wsError: error,
    requestSnapshot,
    requestConjunctions,
    ping,
    send,
    close,
  };
}
