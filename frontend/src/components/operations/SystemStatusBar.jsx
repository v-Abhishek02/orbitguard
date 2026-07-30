import { useEffect, useState } from "react";
import { getSystemStatus } from "../../api";

export default function SystemStatusBar({ isLive, wsStatus }) {
  const [status, setStatus] = useState(null);
  useEffect(() => {
    let active = true;
    const load = async () => {
      try { const response = await getSystemStatus(); if (active) setStatus(response.data); }
      catch { /* fall back to live client state */ }
    };
    load();
    const timer = window.setInterval(load, 15000);
    return () => { active = false; window.clearInterval(timer); };
  }, []);

  const fallback = {
    spacetrack:{ok:isLive,label:isLive?"ONLINE":"OFFLINE"},
    propagator:{ok:isLive,label:isLive?"ACTIVE":"OFFLINE"},
    kdtree:{ok:isLive,label:isLive?"ACTIVE":"OFFLINE"},
    database:{ok:false,label:"CHECKING"},
    websocket:{ok:isLive,label:isLive?"ONLINE":String(wsStatus||"OFFLINE").toUpperCase()},
    ai:{ok:false,label:"STANDBY"},
  };
  const current = status || fallback;
  const cells = [["SPACETRACK",current.spacetrack],["PROPAGATOR",current.propagator],["KD-TREE",current.kdtree],["DATABASE",current.database],["WEBSOCKET",current.websocket],["AI",current.ai]];
  return <div style={S.bar}>{cells.map(([name,item])=><div key={name} style={S.cell} title={JSON.stringify(item)}><span>{name}</span><b style={{color:item?.ok?"#00ff88":item?.label==="STANDBY"||item?.label==="CHECKING"?"#ffb84d":"#ff6262"}}>● {item?.label || "UNKNOWN"}</b></div>)}</div>;
}
const S={bar:{position:"absolute",top:7,left:"50%",transform:"translateX(-50%)",zIndex:35,display:"flex",background:"#010912e8",border:"1px solid #0a3a5a",backdropFilter:"blur(10px)",boxShadow:"0 8px 30px #0008"},cell:{padding:"5px 9px",borderRight:"1px solid #0a3a5a",fontSize:7,color:"#55798e",display:"flex",gap:6,letterSpacing:.5,whiteSpace:"nowrap"}}
