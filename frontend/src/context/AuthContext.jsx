import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { supabase, supabaseConfigured } from "../supabaseClient";

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [session, setSession] = useState(null);
  const [profile, setProfile] = useState(null);
  const [loading, setLoading] = useState(true);
  const [missionSessionId, setMissionSessionId] = useState(null);

  const loadProfile = useCallback(async (accessToken) => {
    if (!accessToken) { setProfile(null); return; }
    const response = await api.get("/api/v1/auth/me", { headers: { Authorization: `Bearer ${accessToken}` } });
    setProfile(response.data);
  }, []);

  useEffect(() => {
    if (!supabaseConfigured) { setLoading(false); return; }
    supabase.auth.getSession().then(async ({ data }) => {
      setSession(data.session);
      try { await loadProfile(data.session?.access_token); } finally { setLoading(false); }
    });
    const { data: listener } = supabase.auth.onAuthStateChange(async (_event, nextSession) => {
      setSession(nextSession);
      if (nextSession?.access_token) await loadProfile(nextSession.access_token);
      else setProfile(null);
      setLoading(false);
    });
    return () => listener.subscription.unsubscribe();
  }, [loadProfile]);

  useEffect(() => {
    const token = session?.access_token;
    if (token) api.defaults.headers.common.Authorization = `Bearer ${token}`;
    else delete api.defaults.headers.common.Authorization;
  }, [session]);

  const signIn = useCallback((email, password) => supabase.auth.signInWithPassword({ email, password }), []);
  const signUp = useCallback((email, password, displayName, callsign) => supabase.auth.signUp({ email, password, options: { data: { display_name: displayName, callsign } } }), []);
  const signOut = useCallback(async () => {
    if (missionSessionId) {
      try { await api.post("/api/v1/auth/session/end", { session_id: missionSessionId }); } catch {}
    }
    setMissionSessionId(null);
    return supabase.auth.signOut();
  }, [missionSessionId]);
  const startMissionSession = useCallback(async () => {
    const response = await api.post("/api/v1/auth/session/start", { client_information: { userAgent: navigator.userAgent, platform: navigator.platform } });
    setMissionSessionId(response.data.session_id);
    return response.data;
  }, []);
  const refreshProfile = useCallback(() => loadProfile(session?.access_token), [loadProfile, session?.access_token]);

  const value = useMemo(() => ({ session, profile, loading, configured: supabaseConfigured, missionSessionId, signIn, signUp, signOut, startMissionSession, refreshProfile }), [session, profile, loading, missionSessionId, signIn, signUp, signOut, startMissionSession, refreshProfile]);
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export const useAuth = () => useContext(AuthContext);
