import LoginScreen from "./LoginScreen";
import { useAuth } from "../../context/AuthContext";
export default function AuthGuard({ children }) {
  const { session, loading } = useAuth();
  if (loading) return <div style={{height:"100vh",display:"grid",placeItems:"center",background:"#000208",color:"#00d4ff",fontFamily:"monospace",letterSpacing:3}}>VALIDATING OPERATOR SESSION...</div>;
  return session ? children : <LoginScreen/>;
}
