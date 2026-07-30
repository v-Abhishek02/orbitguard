import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
export function useMissionOperations() {
  const [operators,setOperators]=useState([]); const [activities,setActivities]=useState([]); const [loading,setLoading]=useState(false); const [error,setError]=useState(null);
  const refresh=useCallback(async()=>{setLoading(true);setError(null);try{const [a,o]=await Promise.all([api.get("/api/v1/activities",{params:{limit:100}}),api.get("/api/v1/operators").catch(()=>({data:[]}))]);setActivities(a.data);setOperators(o.data);}catch(e){setError(e.response?.data?.detail||e.message);}finally{setLoading(false)}},[]);
  useEffect(()=>{refresh()},[refresh]);
  const acknowledge=(id)=>api.post(`/api/v1/operations/events/${id}/acknowledge`).then(refresh);
  const changeStatus=(id,status)=>api.patch(`/api/v1/operations/events/${id}/status`,{status}).then(refresh);
  const assign=(id,assigned_to,priority="NORMAL")=>api.post(`/api/v1/operations/events/${id}/assign`,{assigned_to,priority}).then(refresh);
  const addNote=(id,content,note_type="OPERATIONAL")=>api.post(`/api/v1/operations/events/${id}/notes`,{content,note_type}).then(refresh);
  return {operators,activities,loading,error,refresh,acknowledge,changeStatus,assign,addNote};
}
