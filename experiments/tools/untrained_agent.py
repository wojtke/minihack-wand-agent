"""An agent with the same network as another one, but with random weights: does the planner need a trained agent at all?

python tools/untrained_agent.py --like runs/generalization/all-s1/latest.npz --seed 1 --out runs/untrained/s1/latest.npz
"""
# // START GENAI — Claude, 25.12.2026
import argparse
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wand_agent.ppo import ActorCritic, load_model, save_model  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--like', type=Path, required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error('Output already exists; choose a new --out')
    torch.manual_seed(a.seed)
    net = ActorCritic(**load_model(a.like).meta)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save_model(net, a.out)
    shutil.copy(a.like.parent / 'config.json', a.out.parent / 'config.json')   # the planner reads the rewards from it


if __name__ == '__main__':
    main()
# // END GENAI
