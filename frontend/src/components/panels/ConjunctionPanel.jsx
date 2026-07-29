import { RISK_COLOR } from "../../utils/orbital";

export default function ConjunctionPanel({ conjunctions, objects, onSelect }) {
  const S = {
    panel:{padding:12,color:"#d0e8ff",fontFamily:"'Courier New',monospace"},
    title:{fontSize:13,fontWeight:700,color:"#00d4ff",letterSpacing:1,marginBottom:12},
    note:{fontSize:9,color:"#6f8fa8",lineHeight:1.45,marginBottom:10},
    card:{border:"1px solid #0a3a5a",borderRadius:5,background:"#030f20",padding:"8px 10px",marginBottom:6,cursor:"pointer",transition:"border-color .15s"},
    row:{display:"flex",justifyContent:"space-between",gap:10,marginBottom:3},
    k:{color:"#7ba8c0",fontSize:9},
    v:(c)=>({fontSize:10,fontWeight:700,color:c||"#d0e8ff",textAlign:"right"}),
  };

  return (
    <div style={S.panel}>
      <div style={S.title}>⚠ LIVE CONJUNCTION SCREEN ({conjunctions.length})</div>
      <div style={S.note}>
        Instantaneous KD-Tree distance screening. These bands are not a computed collision probability or maneuver authorization.
      </div>
      {conjunctions.length===0 && (
        <div style={{color:"#4a7090",fontSize:10,textAlign:"center",padding:20}}>
          No objects currently inside the configured 50 km screening radius
        </div>
      )}
      {conjunctions.slice(0,500).map((c)=>(
        <div key={c.id} style={S.card}
          onMouseEnter={e=>e.currentTarget.style.borderColor=`${RISK_COLOR[c.risk] || "#00d4ff"}88`}
          onMouseLeave={e=>e.currentTarget.style.borderColor="#0a3a5a"}
          onClick={()=>{
            const o=objects.find(ob=>Number(ob.id)===Number(c.obj1));
            if(o) onSelect(o);
          }}>
          <div style={S.row}>
            <span style={S.k}>PAIR</span>
            <span style={S.v(RISK_COLOR[c.risk])}>{c.obj1} ↔ {c.obj2}</span>
          </div>
          <div style={S.row}>
            <span style={S.k}>OBJECTS</span>
            <span style={S.v()}>{c.name1 || "UNKNOWN"} / {c.name2 || "UNKNOWN"}</span>
          </div>
          <div style={S.row}>
            <span style={S.k}>MISS DIST</span>
            <span style={S.v(RISK_COLOR[c.risk])}>{Number(c.miss).toFixed(3)} km</span>
          </div>
          <div style={S.row}>
            <span style={S.k}>REL SPEED</span>
            <span style={S.v()}>{Number(c.relativeSpeed).toFixed(3)} km/s</span>
          </div>
          <div style={S.row}>
            <span style={S.k}>SCREENING BAND</span>
            <span style={S.v(RISK_COLOR[c.risk])}>{c.risk}</span>
          </div>
        </div>
      ))}
    </div>
  );
}
