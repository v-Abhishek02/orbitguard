import { useState } from "react";
import { useDatabaseHistory } from "../../hooks/useDatabaseHistory";

const riskColor = { HIGH: "#ff3b5c", MED: "#ffb020", LOW: "#00d4ff" };

export default function HistoryPanel() {
  const [hours, setHours] = useState(24);
  const { status, statistics, events, loading, error, refresh } = useDatabaseHistory({ hours, limit: 200 });

  const panel = { width: 370, height: "100%", overflowY: "auto", background: "#020b17ee", borderLeft: "1px solid #0a3a5a", padding: 12 };
  const card = { border: "1px solid #0a3a5a", borderRadius: 5, background: "#030f20", padding: "8px 10px", marginBottom: 7 };

  return (
    <div style={panel}>
      <div style={{ color: "#00d4ff", fontWeight: 700, letterSpacing: 1, marginBottom: 10 }}>▤ MISSION HISTORY</div>
      <div style={{ display: "flex", gap: 6, marginBottom: 10 }}>
        {[6, 24, 168].map(value => (
          <button key={value} onClick={() => setHours(value)} style={{ cursor: "pointer", fontFamily: "inherit", fontSize: 9, color: hours === value ? "#00d4ff" : "#6f8fa8", background: hours === value ? "#051e38" : "#020b17", border: "1px solid #0a3a5a", borderRadius: 4, padding: "4px 8px" }}>
            {value === 168 ? "7 DAYS" : `${value} HOURS`}
          </button>
        ))}
        <button onClick={refresh} style={{ marginLeft: "auto", cursor: "pointer", fontFamily: "inherit", fontSize: 9, color: "#00ff88", background: "#042a10", border: "1px solid #00ff8844", borderRadius: 4 }}>REFRESH</button>
      </div>

      {!status?.enabled && <div style={card}>Database persistence is disabled. Configure DATABASE_URL and set DATABASE_ENABLED=true.</div>}
      {status?.enabled && !status?.connected && <div style={{ ...card, color: "#ff6b6b" }}>Database configured but unavailable: {status?.last_error || "connection failed"}</div>}
      {error && <div style={{ ...card, color: "#ff6b6b" }}>{error}</div>}

      {statistics && (
        <div style={{ ...card, display: "grid", gridTemplateColumns: "repeat(4,1fr)", gap: 6, textAlign: "center" }}>
          {[['TOTAL', statistics.total, '#d0e8ff'], ['HIGH', statistics.high, riskColor.HIGH], ['MED', statistics.medium, riskColor.MED], ['LOW', statistics.low, riskColor.LOW]].map(([label, value, color]) => (
            <div key={label}><div style={{ color, fontWeight: 700, fontSize: 14 }}>{value}</div><div style={{ color: "#6f8fa8", fontSize: 8 }}>{label}</div></div>
          ))}
        </div>
      )}

      {loading && <div style={{ color: "#6f8fa8", padding: 15, textAlign: "center" }}>Loading mission history...</div>}
      {!loading && status?.connected && events.length === 0 && <div style={{ color: "#6f8fa8", padding: 15, textAlign: "center" }}>No persisted events in this window.</div>}

      {events.map(event => (
        <div key={event.event_id} style={card}>
          <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
            <span style={{ color: riskColor[event.risk] || "#d0e8ff", fontWeight: 700 }}>{event.risk}</span>
            <span style={{ color: "#6f8fa8", fontSize: 8 }}>{new Date(event.assessment_epoch_utc).toUTCString().replace("GMT", "UTC")}</span>
          </div>
          <div style={{ color: "#d0e8ff", fontSize: 9 }}>{event.object1_name || event.object1_norad_id} ↔ {event.object2_name || event.object2_norad_id}</div>
          <div style={{ display: "flex", justifyContent: "space-between", marginTop: 5, fontSize: 9 }}>
            <span style={{ color: "#7ba8c0" }}>MISS {Number(event.miss_distance_km).toFixed(3)} km</span>
            <span style={{ color: "#7ba8c0" }}>{event.status}</span>
          </div>
        </div>
      ))}
    </div>
  );
}
