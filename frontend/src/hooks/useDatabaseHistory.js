import { useCallback, useEffect, useState } from "react";
import { getDatabaseEvents, getDatabaseStatistics, getDatabaseStatus } from "../api";

export function useDatabaseHistory({ hours = 24, limit = 100 } = {}) {
  const [status, setStatus] = useState(null);
  const [statistics, setStatistics] = useState(null);
  const [events, setEvents] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const statusResponse = await getDatabaseStatus();
      setStatus(statusResponse.data);
      if (!statusResponse.data?.enabled || !statusResponse.data?.connected) {
        setEvents([]);
        setStatistics(null);
        setError(null);
        return;
      }
      const [eventResponse, statisticsResponse] = await Promise.all([
        getDatabaseEvents({ hours, limit }),
        getDatabaseStatistics(hours),
      ]);
      setEvents(eventResponse.data?.events || []);
      setStatistics(statisticsResponse.data || null);
      setError(null);
    } catch (requestError) {
      setError(requestError?.response?.data?.detail || requestError.message);
    } finally {
      setLoading(false);
    }
  }, [hours, limit]);

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 30000);
    return () => clearInterval(timer);
  }, [refresh]);

  return { status, statistics, events, loading, error, refresh };
}
