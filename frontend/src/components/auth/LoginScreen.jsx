import { useState } from "react";
import { useAuth } from "../../context/AuthContext";

export default function LoginScreen() {
  const { configured, signIn, signUp } = useAuth();
  const [mode, setMode] = useState("signin");
  const [form, setForm] = useState({ email: "", password: "", displayName: "", callsign: "" });
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const submit = async (e) => {
    e.preventDefault(); setBusy(true); setMessage("");
    try {
      const result = mode === "signin"
        ? await signIn(form.email, form.password)
        : await signUp(form.email, form.password, form.displayName, form.callsign);
      if (result.error) throw result.error;
      if (mode === "signup" && !result.data.session) setMessage("Account created. Check your email if confirmation is enabled.");
    } catch (error) { setMessage(error.message || "Authentication failed."); }
    finally { setBusy(false); }
  };
  return <div style={S.root}>
    <div style={S.grid}/><div style={S.glow}/>
    <form style={S.card} onSubmit={submit}>
      <div style={S.mark}>⬟</div><div style={S.title}>ORBITGUARD</div><div style={S.sub}>SECURE MISSION OPERATIONS ACCESS</div>
      {!configured && <div style={S.error}>VITE_SUPABASE_URL and VITE_SUPABASE_ANON_KEY are not configured.</div>}
      {mode === "signup" && <><input style={S.input} placeholder="DISPLAY NAME" value={form.displayName} onChange={e=>setForm({...form,displayName:e.target.value})}/><input style={S.input} placeholder="CALLSIGN (OPTIONAL)" value={form.callsign} onChange={e=>setForm({...form,callsign:e.target.value})}/></>}
      <input style={S.input} type="email" required placeholder="OPERATOR EMAIL" value={form.email} onChange={e=>setForm({...form,email:e.target.value})}/>
      <input style={S.input} type="password" required minLength={6} placeholder="PASSWORD" value={form.password} onChange={e=>setForm({...form,password:e.target.value})}/>
      {message && <div style={S.message}>{message}</div>}
      <button style={S.button} disabled={!configured||busy}>{busy?"AUTHENTICATING...":mode==="signin"?"ENTER MISSION CONTROL":"CREATE OPERATOR ACCOUNT"}</button>
      <button type="button" style={S.link} onClick={()=>setMode(mode==="signin"?"signup":"signin")}>{mode==="signin"?"REQUEST NEW OPERATOR ACCOUNT":"RETURN TO SIGN IN"}</button>
      <div style={S.foot}>AUTHORIZED PERSONNEL ONLY · ALL OPERATIONS ARE AUDITED</div>
    </form>
  </div>;
}
const S={root:{height:"100vh",background:"#000208",display:"grid",placeItems:"center",position:"relative",overflow:"hidden",fontFamily:"'Courier New',monospace",color:"#d8efff"},grid:{position:"absolute",inset:0,backgroundImage:"linear-gradient(#0a3a5a22 1px,transparent 1px),linear-gradient(90deg,#0a3a5a22 1px,transparent 1px)",backgroundSize:"42px 42px",maskImage:"radial-gradient(circle,#000 20%,transparent 75%)"},glow:{position:"absolute",width:650,height:650,borderRadius:"50%",background:"radial-gradient(circle,#0077aa22,transparent 65%)"},card:{width:380,padding:"38px 34px",background:"#020e1fee",border:"1px solid #0b4f73",boxShadow:"0 25px 90px #000,0 0 40px #00aaff12",backdropFilter:"blur(18px)",zIndex:2},mark:{fontSize:28,color:"#00d4ff",textAlign:"center"},title:{fontSize:24,letterSpacing:6,color:"#00d4ff",textAlign:"center",fontWeight:800,marginTop:8},sub:{fontSize:9,letterSpacing:2,color:"#638aa5",textAlign:"center",margin:"7px 0 28px"},input:{boxSizing:"border-box",width:"100%",marginBottom:11,padding:"12px 13px",background:"#031326",border:"1px solid #0a3a5a",color:"#d8efff",outline:"none",fontFamily:"inherit",fontSize:11,letterSpacing:1},button:{width:"100%",padding:12,marginTop:5,background:"#063d58",border:"1px solid #00d4ff88",color:"#aeefff",fontFamily:"inherit",fontSize:10,fontWeight:800,letterSpacing:1.5,cursor:"pointer"},link:{width:"100%",marginTop:12,background:"transparent",border:0,color:"#628ca8",fontFamily:"inherit",fontSize:9,cursor:"pointer"},error:{padding:10,marginBottom:14,border:"1px solid #ef444455",background:"#360b0b",color:"#ff8e8e",fontSize:9},message:{color:"#ffbd59",fontSize:9,marginBottom:10},foot:{fontSize:8,color:"#37556b",textAlign:"center",marginTop:25,letterSpacing:1}}
