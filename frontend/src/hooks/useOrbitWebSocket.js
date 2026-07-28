import { useCallback, useEffect, useMemo, useRef, useState } from "react";

const DEFAULT_TYPES = ["PAYLOAD", "DEBRIS", "ROCKET BODY", "UNKNOWN", "TBA"];

function buildDefaultUrl() {
  const explicit = import.meta.env.VITE_WS_URL;
  if (explicit) return explicit;
  const protocol = window.location.protocol === "https:" ? "wss" : "ws";
  return `${protocol}://${window.location.hostname}:8000/api/v1/ws/orbits`;
}

export function useOrbitWebSocket({
  maxObjects = 3000,
  objectTypes = DEFAULT_TYPES,
  selectedNoradIds = [],
  intervalSeconds = 5,
  enabled = true,
} = {}) {
  const socketRef = useRef(null);
  const retryTimerRef = useRef(null);
  const retryCountRef = useRef(0);
  const mountedRef = useRef(false);

  const [connectionState, setConnectionState] = useState("idle");
  const [objects, setObjects] = useState([]);
  const [streamMeta, setStreamMeta] = useState(null);
  const [backendStatus, setBackendStatus] = useState(null);
  const [lastMessageAt, setLastMessageAt] = useState(null);
  const [error, setError] = useState(null);

  const url = useMemo(() => buildDefaultUrl(), []);
  const subscription = useMemo(
    () => ({
      action: "subscribe",
      max_objects: maxObjects,
      object_types: objectTypes,
      selected_norad_ids: selectedNoradIds,
      interval_seconds: intervalSeconds,
    }),
    [maxObjects, objectTypes, selectedNoradIds, intervalSeconds]
  );

  const send = useCallback((message) => {
    const socket = socketRef.current;
    if (socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify(message));
      return true;
    }
    return false;
  }, []);

  const close = useCallback(() => {
    window.clearTimeout(retryTimerRef.current);
    const socket = socketRef.current;
    socketRef.current = null;
    if (socket && socket.readyState < WebSocket.CLOSING) socket.close(1000, "Client close");
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    if (!enabled) return () => { mountedRef.current = false; };

    let cancelled = false;

    const connect = () => {
      if (cancelled) return;
      setConnectionState("connecting");
      const socket = new WebSocket(url);
      socketRef.current = socket;

      socket.onopen = () => {
        if (cancelled) return;
        retryCountRef.current = 0;
        setConnectionState("connected");
        setError(null);
        socket.send(JSON.stringify(subscription));
      };

      socket.onmessage = (event) => {
        if (cancelled) return;
        try {
          const message = JSON.parse(event.data);
          setLastMessageAt(new Date());
          if (message.type === "orbit_snapshot") {
            setObjects(message.objects ?? []);
            setStreamMeta(message);
          } else if (message.type === "heartbeat") {
            setBackendStatus(message.status ?? null);
          } else if (message.type === "error") {
            setError(message.message ?? "WebSocket server error");
          }
        } catch (parseError) {
          setError(`Invalid WebSocket message: ${parseError.message}`);
        }
      };

      socket.onerror = () => {
        if (!cancelled) setError("WebSocket connection error");
      };

      socket.onclose = (event) => {
        if (cancelled) return;
        socketRef.current = null;
        setConnectionState("disconnected");
        if (event.code === 1000) return;
        const attempt = retryCountRef.current++;
        const delay = Math.min(1000 * 2 ** attempt, 15000);
        retryTimerRef.current = window.setTimeout(connect, delay);
      };
    };

    connect();
    return () => {
      cancelled = true;
      mountedRef.current = false;
      close();
    };
  }, [enabled, url, close]);

  useEffect(() => {
    send(subscription);
  }, [subscription, send]);

  return {
    connectionState,
    isConnected: connectionState === "connected",
    objects,
    streamMeta,
    backendStatus,
    lastMessageAt,
    error,
    send,
    requestSnapshot: () => send({ action: "snapshot" }),
    ping: () => send({ action: "ping" }),
    close,
  };
}

export { DEFAULT_TYPES };
