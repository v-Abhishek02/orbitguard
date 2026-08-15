from __future__ import annotations
from typing import Any
from fastapi import APIRouter,HTTPException
from backend.config import settings
from backend.mission_scenario_registry import mission_scenario_registry
from backend.ppo_environment import INTENTS,OrbitGuardManeuverEnvironment
from backend.ppo_scenario_service import ppo_scenario_service
from backend.ppo_service import ppo_service
router=APIRouter(prefix="/api/v1/ppo",tags=["Phase 8B: PPO maneuver planning"])
@router.get("/status")
def status(): return {**ppo_service.status(),"action_space":[x.as_dict() for x in INTENTS],"constraints":{"max_delta_v_m_s":settings.ppo_max_delta_v_m_s,"min_altitude_km":settings.ppo_min_altitude_km,"target_miss_distance_km":settings.ppo_target_miss_distance_km}}
@router.post("/simulate")
def simulate(payload:dict[str,Any]):
    try: s=ppo_scenario_service.from_payload(payload); e=OrbitGuardManeuverEnvironment(s); o,m=e.reset(); return {"scenario_id":s.scenario_id,"observation_shape":list(o.shape),"meta":m,"ranked_intents":e.evaluate_all_intents()}
    except (KeyError,ValueError) as exc: raise HTTPException(422,str(exc))
@router.post("/scenarios/capture")
def capture(payload:dict[str,Any]):
    try:return ppo_scenario_service.capture_payload(payload)
    except (KeyError,ValueError) as exc: raise HTTPException(422,str(exc))
@router.post("/events/{event_id}/capture")
def capture_event(event_id:str):
    try:return ppo_scenario_service.capture_live_event(event_id)
    except KeyError as exc: raise HTTPException(404,str(exc))
@router.get("/scenarios")
def list_scenarios(risk:str|None=None,limit:int=100): return mission_scenario_registry.list(risk=risk,limit=limit)
@router.get("/scenarios/{scenario_id}")
def get_scenario(scenario_id:str):
    try:return mission_scenario_registry.get(scenario_id)
    except KeyError as exc: raise HTTPException(404,str(exc))
@router.get("/scenarios/{scenario_id}/simulate")
def simulate_scenario(scenario_id:str):
    try:s=ppo_scenario_service.from_registry(scenario_id)
    except KeyError as exc: raise HTTPException(404,str(exc))
    e=OrbitGuardManeuverEnvironment(s); o,m=e.reset(); return {"scenario_id":scenario_id,"observation_shape":list(o.shape),"meta":m,"ranked_intents":e.evaluate_all_intents()}
def _recommend_saved_scenario(scenario_id: str):
    normalized_scenario_id = str(scenario_id or "").strip()
    if not normalized_scenario_id:
        raise HTTPException(422, "A non-empty scenario_id is required.")
    try:
        scenario = ppo_scenario_service.from_registry(normalized_scenario_id)
        return ppo_service.recommend(scenario)
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))

@router.get("/scenarios/{scenario_id}/recommend")
def recommend(scenario_id:str):
    return _recommend_saved_scenario(scenario_id)

@router.post("/scenarios/{scenario_id}/recommend")
def recommend_post(scenario_id:str):
    """POST alias for clients that treat recommendation as an action."""
    return _recommend_saved_scenario(scenario_id)

@router.get("/recommendations/{scenario_id}")
def recommendation_alias(scenario_id:str):
    """Unambiguous alias retained for dashboard and CLI integration."""
    return _recommend_saved_scenario(scenario_id)
@router.get("/events/{event_id}/simulate")
def simulate_event(event_id:str):
    try:record=ppo_scenario_service.capture_live_event(event_id); return simulate_scenario(record["scenario_id"])
    except KeyError as exc: raise HTTPException(404,str(exc))
