"""Risk-aware curriculum and reproducible synthetic scenario generation."""
from __future__ import annotations
import numpy as np
from backend.ppo_environment import ManeuverScenario

STAGES=("LOW","MED","HIGH","MIXED")
class PPOCurriculumService:
    def stage_for_epoch(self, epoch:int,total_epochs:int)->str:
        ratio=epoch/max(total_epochs,1)
        return "LOW" if ratio<.25 else "MED" if ratio<.5 else "HIGH" if ratio<.75 else "MIXED"
    def generate(self,risk:str,count:int,seed:int)->list[ManeuverScenario]:
        rng=np.random.default_rng(seed); risks=[risk] if risk!="MIXED" else ["LOW","MED","HIGH"]
        result=[]
        offsets={"LOW":80.0,"MED":12.0,"HIGH":1.5}
        for i in range(count):
            current=risks[i%len(risks)]; radius=rng.uniform(6800,7600); angle=rng.uniform(0,2*np.pi)
            pos=np.array([radius*np.cos(angle),radius*np.sin(angle),rng.uniform(-50,50)]); speed=np.sqrt(398600.4418/radius)
            vel=np.array([-speed*np.sin(angle),speed*np.cos(angle),rng.normal(0,.01)])
            rel_dir=rng.normal(size=3); rel_dir/=np.linalg.norm(rel_dir)
            rel_pos=rel_dir*rng.uniform(.2*offsets[current],offsets[current]); rel_vel=rng.normal(0,.003 if current=="HIGH" else .01,size=3)
            result.append(ManeuverScenario(f"curriculum-{current.lower()}-{seed}-{i}",np.r_[pos,vel],np.r_[pos+rel_pos,vel+rel_vel],current,{"LOW":.35,"MED":.65,"HIGH":.92}[current],.7))
        return result
ppo_curriculum_service=PPOCurriculumService()
