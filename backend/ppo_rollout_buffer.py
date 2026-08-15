"""Rollout storage and generalized advantage estimation."""
from __future__ import annotations
import numpy as np

class PPORolloutBuffer:
    def __init__(self) -> None:
        self.observations=[]; self.actions=[]; self.rewards=[]; self.values=[]; self.log_probs=[]; self.dones=[]
    def add(self, observation, action, reward, value, log_prob, done=True):
        self.observations.append(np.asarray(observation,dtype=np.float32)); self.actions.append(int(action)); self.rewards.append(float(reward)); self.values.append(float(value)); self.log_probs.append(float(log_prob)); self.dones.append(bool(done))
    def arrays(self, gamma=.99, lam=.95):
        rewards=np.asarray(self.rewards,np.float32); values=np.asarray(self.values,np.float32); dones=np.asarray(self.dones,np.float32)
        advantages=np.zeros_like(rewards); last=0.0
        for i in range(len(rewards)-1,-1,-1):
            next_value=0.0 if i==len(rewards)-1 else values[i+1]
            nonterminal=1.0-dones[i]
            delta=rewards[i]+gamma*next_value*nonterminal-values[i]
            last=delta+gamma*lam*nonterminal*last; advantages[i]=last
        returns=advantages+values
        if advantages.size>1: advantages=(advantages-advantages.mean())/(advantages.std()+1e-8)
        return {"observations":np.asarray(self.observations,np.float32),"actions":np.asarray(self.actions,np.int32),"old_log_probs":np.asarray(self.log_probs,np.float32),"advantages":advantages,"returns":returns}
