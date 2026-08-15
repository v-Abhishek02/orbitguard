"""Inference wrapper for trained mission-intent PPO policies."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from backend.config import settings
from backend.ppo_environment import INTENTS, OrbitGuardManeuverEnvironment

class PPOService:
    def latest_policy_dir(self):
        roots=sorted(Path(settings.ai_model_dir).glob("ppo-final-*"),key=lambda p:p.stat().st_mtime)
        return roots[-1]/"selected_model" if roots else None
    def status(self):
        path=self.latest_policy_dir(); return {"phase":"8B.2","label":"POLICY_READY" if path and (path/"policy.keras").exists() else "ENVIRONMENT_READY","training_ready":True,"inference_ready":bool(path and (path/"policy.keras").exists()),"simulation_only":True,"operator_approval_required":True,"autonomous_maneuver_execution":False}
    def recommend(self,scenario):
        path=self.latest_policy_dir()
        if not path: raise RuntimeError("No trained PPO policy is available.")
        import tensorflow as tf
        model=tf.keras.models.load_model(path/"policy.keras",compile=False); env=OrbitGuardManeuverEnvironment(scenario); obs,_=env.reset(); logits,value=model(np.asarray([obs],np.float32),training=False); probs=tf.nn.softmax(logits[0]).numpy(); action=int(np.argmax(probs)); _,reward,_,_,info=env.step(action)
        return {"scenario_id":scenario.scenario_id,"action":action,"intent":INTENTS[action].as_dict(),"policy_probability":float(probs[action]),"state_value":float(value[0,0].numpy()),"reward":reward,"safety":info["safety"],"operator_approval_required":True,"autonomous_maneuver_execution":False}
ppo_service=PPOService()
