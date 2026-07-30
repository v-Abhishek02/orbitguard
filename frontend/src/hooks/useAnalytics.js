import { useCallback, useEffect, useState } from "react";
import { getAnalyticsSummary, getSystemStatus } from "../api";

export function useAnalytics(initialHours = 24) {
  const [hours, setHours] = useState(initialHours);
  const [data, setData] = useState(null);
  const [systemStatus, setSystemStatus] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const [analyticsResponse, statusResponse] = await Promise.all([
        getAnalyticsSummary(hours),
        getSystemStatus(),
      ]);
      setData(analyticsResponse.data);
      setSystemStatus(statusResponse.data);
      setError("");
    } catch (err) {
      setError(err?.response?.data?.detail || err?.message || "Analytics request failed");
    } finally {
      setLoading(false);
    }
  }, [hours]);

  useEffect(() => {
    refresh();
    const timer = window.setInterval(refresh, 30000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  return { hours, setHours, data, systemStatus, loading, error, refresh };
}
