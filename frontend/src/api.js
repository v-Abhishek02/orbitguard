import axios from "axios";

const BASE = import.meta.env.VITE_API_URL
          || "http://localhost:8000";

export const api = axios.create({ baseURL: BASE });

export const getHealth   = ()       => api.get("/health");
export const getObjects  = ()       => api.get("/objects");
export const detect      = (seqs)   => api.post("/detect",  { sequences: seqs });
export const predict     = (s, dt)  => api.post("/predict", { state0: s, dt_min: dt });
export const avoid       = (sc, db) => api.post("/avoid",   { sc_state: sc, debris_states: db });
export const runPipeline = (body)   => api.post("/pipeline", body);

// Phase 4 mission database APIs
export const getDatabaseStatus = () => api.get("/api/v1/database/status");
export const getDatabaseEvents = (params = {}) => api.get("/api/v1/database/events", { params });
export const getDatabaseStatistics = (hours = 24) => api.get("/api/v1/database/statistics", { params: { hours } });
export const getOrbitHistory = (noradId, limit = 500) => api.get(`/api/v1/database/orbits/${noradId}`, { params: { limit } });
export const updateDatabaseEvent = (eventId, body) => api.patch(`/api/v1/database/events/${eventId}`, body);
