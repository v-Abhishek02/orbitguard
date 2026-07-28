import { useMemo, useState } from "react";
import { DEFAULT_TYPES, useOrbitWebSocket } from "../../hooks/useOrbitWebSocket";
import "./WebSocketPhase2Test.css";

export default function WebSocketPhase2Test() {
  const [selectedId, setSelectedId] = useState(25544);
  const selectedIds = useMemo(() => [Number(selectedId)].filter(Number.isFinite), [selectedId]);
  const {
    connectionState,
    objects,
    streamMeta,
    lastMessageAt,
    error,
    requestSnapshot,
  } = useOrbitWebSocket({
    maxObjects: 3000,
    objectTypes: DEFAULT_TYPES,
    selectedNoradIds: selectedIds,
    intervalSeconds: 5,
  });

  const selected = objects.find((item) => item.norad_id === Number(selectedId));

  return (
    <section className="ws-phase2-panel">
      <header>
        <div>
          <p className="eyebrow">ORBITGUARD PHASE 2</p>
          <h2>Live WebSocket Telemetry</h2>
        </div>
        <span className={`connection-pill ${connectionState}`}>{connectionState}</span>
      </header>

      <div className="metrics-grid">
        <article><span>Streamed</span><strong>{objects.length.toLocaleString()}</strong></article>
        <article><span>Total available</span><strong>{(streamMeta?.total_available ?? 0).toLocaleString()}</strong></article>
        <article><span>Epoch UTC</span><strong>{streamMeta?.epoch_utc ?? "Waiting…"}</strong></article>
        <article><span>Last message</span><strong>{lastMessageAt?.toLocaleTimeString() ?? "—"}</strong></article>
      </div>

      <div className="controls-row">
        <label>
          Selected NORAD ID
          <input value={selectedId} onChange={(event) => setSelectedId(event.target.value)} />
        </label>
        <button type="button" onClick={requestSnapshot}>Request snapshot</button>
      </div>

      {selected && (
        <pre>{JSON.stringify(selected, null, 2)}</pre>
      )}
      {error && <p className="error-text">{error}</p>}
    </section>
  );
}
