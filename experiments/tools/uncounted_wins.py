"""How do games on mirrored Easy end, and how often does MiniHack not notice that the minotaur is dead?

    python tools/uncounted_wins.py --agents runs/generalization/all-s1/latest.npz --out runs/uncounted.json

On Easy the kill itself wins the game. MiniHack looks for "You kill the minotaur!" in the last message of the turn only: when the
ray bounces back from the wall right behind the minotaur, the last message is "The death ray bounces!", and the game goes on
until the inputs run out, without a minotaur and without a win. The closer to the wall, the more often. For every agent: how its
games end, and from which distance it shot the minotaur (counted as a win / killed).
"""
# // START GENAI — Claude, 26.12.2026
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wand_agent.agents import load_agent
from wand_agent.env import AgentEnv
from wand_agent.screen_model import monsters_in_view
from wand_agent.truth import killer


def ending(env, metrics):
    if metrics['success']:
        return 'won'
    if metrics['end_status'] == 'DEATH':
        return f'killed by {killer(env.native)}'
    return 'minotaur dead, not counted' if env.kills else 'out of time'


def games(agent, level, seeds):
    """({ending: games}, {distance of the deadly shot: [counted as a win, shots]})"""
    env, ends, shots = AgentEnv(level, macro=agent.macro, on_item=agent.on_item, text=getattr(agent, 'text', False)), Counter(), defaultdict(lambda: [0, 0])
    try:
        for seed in seeds:
            agent.reset()
            obs, done = env.reset(seed), False
            while not done:
                kills, x = env.kills, int(env.raw['blstats'][0])
                far = min((abs(mx - x) for mx, _ in monsters_in_view(env.raw)), default=None)   # the level is one corridor
                obs, _, done, metrics = env.step(agent.act(obs))
                if env.kills > kills or metrics['success']:
                    shots[far][0] += bool(metrics['success'])
                    shots[far][1] += 1
            ends[ending(env, metrics)] += 1
    finally:
        env.close()
    return dict(ends), {str(k): v for k, v in sorted(shots.items(), key=lambda kv: -1 if kv[0] is None else kv[0])}


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--agents', nargs='+', type=Path, required=True)
    p.add_argument('--level', default='EasyMirror')
    p.add_argument('--games', type=int, default=200)
    p.add_argument('--seed-start', type=int, default=100_000_000)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error('Output already exists; choose a new --out')
    torch.set_num_threads(1)
    rows = {}
    for path in a.agents:
        ends, shots = games(load_agent(path, seed=a.seed_start), a.level, range(a.seed_start, a.seed_start + a.games))
        rows[str(path)] = dict(ends=ends, shots=shots)
        print(path, ends, shots, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
# // END GENAI
