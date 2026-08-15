from __future__ import annotations
import argparse, json
from backend.ppo_training_service import train_ppo

def main():
    p=argparse.ArgumentParser(); p.add_argument("--epochs",type=int,default=40); p.add_argument("--episodes-per-epoch",type=int,default=256); p.add_argument("--seeds",default="42,123,2026"); a=p.parse_args(); seeds=tuple(int(x.strip()) for x in a.seeds.split(",") if x.strip()); print(json.dumps(train_ppo(epochs=a.epochs,episodes_per_epoch=a.episodes_per_epoch,seeds=seeds),indent=2))
if __name__=="__main__": main()
