import { useCallback, useEffect, useState } from "react";
import { getAIDatasetPreview, getAIModels, getAIStatus } from "../api";

export function useAIStatus(hours = 168) {
  const [status, setStatus] = useState(null);
  const [dataset, setDataset] = useState(null);
  const [models, setModels] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const refresh = useCallback(async () => {
    setLoading(true); setError(null);
    try {
      const [s, d, m] = await Promise.all([getAIStatus(), getAIDatasetPreview(hours, 250), getAIModels()]);
      setStatus(s.data); setDataset(d.data); setModels(m.data || []);
    } catch (err) { setError(err?.response?.data?.detail || err.message || "AI service unavailable"); }
    finally { setLoading(false); }
  }, [hours]);
  useEffect(() => { refresh(); }, [refresh]);
  return { status, dataset, models, loading, error, refresh };
}
