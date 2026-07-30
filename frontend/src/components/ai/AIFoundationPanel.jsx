import { useState } from "react";
import { useAIStatus } from "../../hooks/useAIStatus";

export default function AIFoundationPanel() {
  const [hours, setHours] = useState(168);
  const { status, dataset, models, loading, error, refresh } = useAIStatus(hours);
  return <aside style={S.panel}>
    <header style={S.header}><div><b>AI FOUNDATION</b><small>PHASE 7A · GOVERNED DATA + MODEL REGISTRY</small></div><button style={S.button} onClick={refresh}>↻</button></header>
    <div style={S.safety}>NO FAKE PROBABILITIES · NO AUTONOMOUS MANEUVERS</div>
    {error && <div style={S.error}>{error}</div>}
    <section style={S.grid}>
      <Card label="FOUNDATION" value={status?.foundation_ready ? "READY" : "OFFLINE"}/>
      <Card label="INFERENCE" value={status?.inference_ready ? "READY" : "STANDBY"}/>
      <Card label="VALID SAMPLES" value={dataset?.valid_samples ?? "—"}/>
      <Card label="REGISTERED MODELS" value={models.length}/>
    </section>
    <div style={S.tabs}>{[[24,"24H"],[168,"7D"],[720,"30D"],[2160,"90D"]].map(([v,l])=><button key={v} style={{...S.tab,...(hours===v?S.active:{})}} onClick={()=>setHours(v)}>{l}</button>)}</div>
    <Section title="DATASET READINESS">
      <Row k="Requested events" v={dataset?.requested_events}/><Row k="Skipped samples" v={dataset?.skipped_samples}/><Row k="Unique pair groups" v={dataset?.unique_object_pair_groups}/><Row k="Training ready" v={dataset?.ready_for_training?"YES":"NO"}/>
      {dataset?.training_blocker && <p style={S.note}>{dataset.training_blocker}</p>}
    </Section>
    <Section title="INPUT CONTRACT"><Row k="Shape" v="20 × 18"/><Row k="Frame" v="TEME Cartesian"/><Row k="Split" v="Chronological + grouped"/><Row k="Test set" v="Untouched"/></Section>
    <Section title="CLASS DISTRIBUTION">{Object.entries(dataset?.class_distribution||{}).map(([k,v])=><Row key={k} k={k} v={v}/>)}{!Object.keys(dataset?.class_distribution||{}).length&&<p style={S.note}>No valid samples yet.</p>}</Section>
    <Section title="MODEL REGISTRY">{models.slice(0,5).map(m=><div key={m.model_id} style={S.model}><b>{m.model_name}</b><span>{m.model_version} · {m.is_active?"ACTIVE":m.status}</span></div>)}{!models.length&&<p style={S.note}>No trained model registered. This is correct before Phase 7B.</p>}</Section>
    {loading && <div style={S.loading}>VALIDATING DATA PIPELINE…</div>}
  </aside>;
}
function Card({label,value}){return <div style={S.card}><small>{label}</small><b>{value}</b></div>}
function Row({k,v}){return <div style={S.row}><span>{k}</span><b>{v??"—"}</b></div>}
function Section({title,children}){return <section style={S.section}><h3>{title}</h3>{children}</section>}
const S={panel:{width:390,height:"100%",overflowY:"auto",background:"#020b16f2",borderLeft:"1px solid #0a3a5a",padding:12,zIndex:25},header:{display:"flex",justifyContent:"space-between",alignItems:"center",borderBottom:"1px solid #0a3a5a",paddingBottom:10},button:{background:"#051e38",color:"#00d4ff",border:"1px solid #0a3a5a",cursor:"pointer"},safety:{margin:"10px 0",padding:8,border:"1px solid #ffb84d55",color:"#ffb84d",fontSize:8,letterSpacing:1},grid:{display:"grid",gridTemplateColumns:"1fr 1fr",gap:7},card:{padding:10,background:"#041425",border:"1px solid #0a3048",display:"flex",flexDirection:"column",gap:6},tabs:{display:"flex",gap:4,margin:"10px 0"},tab:{flex:1,padding:6,background:"transparent",border:"1px solid #0a3a5a",color:"#55798e",cursor:"pointer"},active:{color:"#00d4ff",background:"#05203a"},section:{marginTop:10,padding:10,background:"#03111f",border:"1px solid #092b42"},row:{display:"flex",justifyContent:"space-between",padding:"5px 0",borderBottom:"1px solid #082238",color:"#789ab0"},note:{color:"#789ab0",lineHeight:1.5},model:{display:"flex",justifyContent:"space-between",padding:"7px 0",borderBottom:"1px solid #082238"},loading:{position:"sticky",bottom:0,padding:8,background:"#00121d",color:"#00d4ff",textAlign:"center"},error:{color:"#ff6262",padding:8},sectionTitle:{},};
