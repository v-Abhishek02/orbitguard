import { useMemo } from "react";
import { useAnalytics } from "../../hooks/useAnalytics";

const C = { high: "#ff4d6d", med: "#ffb84d", low: "#37d67a", cyan: "#00d4ff" };
const panel = { background: "#020b15ee", border: "1px solid #0b3654", borderRadius: 7, padding: 12, minWidth: 0 };

function Metric({ label, value, unit = "", accent = C.cyan }) {
  return <div style={{ ...panel, padding: "10px 12px" }}>
    <div style={{ fontSize: 8, color: "#6d91a8", letterSpacing: 1 }}>{label}</div>
    <div style={{ fontSize: 20, fontWeight: 800, color: accent, marginTop: 5 }}>{value}<span style={{ fontSize: 9, marginLeft: 4, color: "#7691a2" }}>{unit}</span></div>
  </div>;
}

function Bars({ rows = [], maxRows = 8 }) {
  const shown = rows.slice(0, maxRows);
  const max = Math.max(1, ...shown.map(r => Number(r.value ?? r.events ?? r.activities ?? 0)));
  return <div style={{ display: "grid", gap: 7 }}>
    {shown.length === 0 && <div style={{ color: "#496a7f", fontSize: 9 }}>NO DATA IN SELECTED WINDOW</div>}
    {shown.map((r, i) => {
      const value = Number(r.value ?? r.events ?? r.activities ?? 0);
      return <div key={`${r.label || r.name || r.operator}-${i}`}>
        <div style={{ display: "flex", justifyContent: "space-between", gap: 8, fontSize: 8 }}>
          <span style={{ color: "#9cc4d8", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{r.label || r.name || r.operator}</span>
          <b style={{ color: "#d9f4ff" }}>{value}</b>
        </div>
        <div style={{ height: 4, background: "#061827", marginTop: 3, borderRadius: 3, overflow: "hidden" }}>
          <div style={{ width: `${Math.max(2, value / max * 100)}%`, height: "100%", background: "linear-gradient(90deg,#07577a,#00d4ff)" }} />
        </div>
      </div>;
    })}
  </div>;
}

function Trend({ rows = [] }) {
  const points = useMemo(() => {
    if (!rows.length) return "";
    const max = Math.max(1, ...rows.map(r => r.total));
    return rows.map((r, i) => `${(i / Math.max(1, rows.length - 1)) * 100},${42 - (r.total / max) * 36}`).join(" ");
  }, [rows]);
  return <div>
    <svg viewBox="0 0 100 46" preserveAspectRatio="none" style={{ width: "100%", height: 120, display: "block", background: "linear-gradient(180deg,#041421,#020912)" }}>
      {[10,20,30,40].map(y => <line key={y} x1="0" x2="100" y1={y} y2={y} stroke="#0a2940" strokeWidth=".4" />)}
      {points && <polyline points={points} fill="none" stroke="#00d4ff" strokeWidth="1.4" vectorEffect="non-scaling-stroke" />}
    </svg>
    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 7, color: "#54758a", marginTop: 4 }}>
      <span>{rows[0]?.bucket?.slice(0,16) || "—"}</span><span>{rows.at(-1)?.bucket?.slice(0,16) || "—"}</span>
    </div>
  </div>;
}

function Section({ title, children }) {
  return <section style={panel}><div style={{ fontSize: 9, letterSpacing: 1.2, color: "#7ec8e8", marginBottom: 10, fontWeight: 800 }}>{title}</div>{children}</section>;
}

export default function AnalyticsPanel() {
  const { hours, setHours, data, loading, error, refresh } = useAnalytics(24);
  const s = data?.summary || {};
  return <div style={{ position: "absolute", inset: "8px 306px 8px 66px", zIndex: 31, background: "#010711f2", border: "1px solid #0a3a5a", backdropFilter: "blur(14px)", padding: 12, overflow: "auto", boxShadow: "0 20px 80px #000b" }}>
    <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 12 }}>
      <div><div style={{ fontSize: 15, fontWeight: 900, letterSpacing: 2, color: "#d8f6ff" }}>MISSION INTELLIGENCE</div><div style={{ fontSize: 8, color: "#53798f", marginTop: 3 }}>PERSISTED CONJUNCTION + OPERATOR ANALYTICS</div></div>
      <div style={{ display: "flex", gap: 6 }}>
        {[6,24,72,168,720].map(v => <button key={v} onClick={() => setHours(v)} style={{ background: hours===v?"#07324a":"#03111c", color: hours===v?"#00d4ff":"#69899b", border:"1px solid #0b405e", padding:"5px 8px", fontFamily:"inherit", fontSize:8, cursor:"pointer" }}>{v===720?"30D":v===168?"7D":`${v}H`}</button>)}
        <button onClick={refresh} style={{ background:"#041c2a", color:"#9deaff", border:"1px solid #0b405e", padding:"5px 9px", fontFamily:"inherit", cursor:"pointer" }}>↻</button>
      </div>
    </div>
    {error && <div style={{ padding:10, border:"1px solid #7c2638", color:"#ff7b91", marginBottom:10 }}>{error}</div>}
    {loading && !data ? <div style={{ color:C.cyan, padding:30, letterSpacing:2 }}>CALCULATING MISSION ANALYTICS…</div> : <>
      <div style={{ display:"grid", gridTemplateColumns:"repeat(7,minmax(110px,1fr))", gap:8, marginBottom:8 }}>
        <Metric label="TOTAL EVENTS" value={s.total_events ?? 0}/><Metric label="HIGH RISK" value={s.high ?? 0} accent={C.high}/><Metric label="OPEN HIGH" value={s.open_high ?? 0} accent={C.high}/><Metric label="MEDIUM" value={s.medium ?? 0} accent={C.med}/><Metric label="MIN MISS" value={s.minimum_miss_distance_km ?? 0} unit="km"/><Metric label="AVG MISS" value={s.average_miss_distance_km ?? 0} unit="km"/><Metric label="AVG REL V" value={s.average_relative_velocity_km_s ?? 0} unit="km/s"/>
      </div>
      <div style={{ display:"grid", gridTemplateColumns:"1.5fr 1fr 1fr", gap:8, marginBottom:8 }}>
        <Section title="EVENT FREQUENCY TREND"><Trend rows={data?.event_trend}/></Section>
        <Section title="RISK DISTRIBUTION"><Bars rows={data?.risk_distribution}/></Section>
        <Section title="EVENT STATUS"><Bars rows={data?.status_distribution}/></Section>
      </div>
      <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr 1fr 1fr", gap:8 }}>
        <Section title="OBJECT CATEGORIES"><Bars rows={data?.object_type_distribution}/></Section>
        <Section title="ALTITUDE BANDS"><Bars rows={data?.altitude_band_distribution}/></Section>
        <Section title="MOST INVOLVED OBJECTS"><Bars rows={(data?.top_objects || []).map(x=>({name:`${x.name} · ${x.norad_id}`,events:x.events}))}/></Section>
        <Section title="OPERATOR WORKLOAD"><Bars rows={data?.workflow?.operator_workload}/></Section>
      </div>
      <div style={{ marginTop:8, display:"grid", gridTemplateColumns:"repeat(5,1fr)", gap:8 }}>
        <Metric label="OPERATOR ACTIVITIES" value={data?.workflow?.activities ?? 0}/><Metric label="ASSIGNMENTS" value={data?.workflow?.assignments ?? 0}/><Metric label="ACTIVE ASSIGNMENTS" value={data?.workflow?.active_assignments ?? 0}/><Metric label="ACKNOWLEDGEMENTS" value={data?.workflow?.acknowledgements ?? 0}/><Metric label="RESOLVED ACTIONS" value={data?.workflow?.resolved_actions ?? 0}/>
      </div>
      <div style={{ marginTop:8, fontSize:7, color:"#456678", textAlign:"right" }}>GENERATED {data?.generated_at_utc ? new Date(data.generated_at_utc).toUTCString() : "—"} · {data?.records_analyzed ?? 0} RECORDS ANALYZED</div>
    </>}
  </div>;
}
