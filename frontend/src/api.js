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

// Phase 5 authenticated mission-operations APIs
export const getCurrentOperator = () => api.get("/api/v1/auth/me");
export const getOperators = () => api.get("/api/v1/operators");
export const acknowledgeEvent = (eventId) => api.post(`/api/v1/operations/events/${eventId}/acknowledge`);
export const changeEventStatus = (eventId, status) => api.patch(`/api/v1/operations/events/${eventId}/status`, { status });
export const assignEvent = (eventId, assignedTo, priority = "NORMAL") => api.post(`/api/v1/operations/events/${eventId}/assign`, { assigned_to: assignedTo, priority });
export const addEventNote = (eventId, content, noteType = "OPERATIONAL") => api.post(`/api/v1/operations/events/${eventId}/notes`, { content, note_type: noteType });
export const getActivityTimeline = (limit = 100) => api.get("/api/v1/activities", { params: { limit } });
export const getNotifications = () => api.get("/api/v1/notifications");

// Phase 6 mission analytics APIs
export const getAnalyticsSummary = (hours = 24) => api.get("/api/v1/analytics/summary", { params: { hours } });
export const getSystemStatus = () => api.get("/api/v1/analytics/system-status");

// Phase 7A governed AI foundation APIs
export const getAIStatus = () => api.get("/api/v1/ai/status");
export const getAIFeatureSchema = () => api.get("/api/v1/ai/schema");
export const getAIDatasetPreview = (hours = 168, limit = 100) => api.get("/api/v1/ai/dataset/preview", { params: { hours, limit } });
export const getAISplitPlan = (hours = 2160, limit = 1000) => api.get("/api/v1/ai/dataset/split-plan", { params: { hours, limit } });
export const getAIModels = () => api.get("/api/v1/ai/models");
export const registerAIModel = (body) => api.post("/api/v1/ai/models", body);
export const activateAIModel = (modelId) => api.post(`/api/v1/ai/models/${modelId}/activate`);
export const getAIEventPrediction = (eventId) => api.get(`/api/v1/ai/events/${eventId}/prediction`);
