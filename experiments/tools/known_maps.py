"""Does an agent know its training maps by heart? It plays the first N maps of every kind again, with dice it has never seen.

    python tools/known_maps.py --model runs/generalization/maps10-s1/latest.npz --maps 10 --out runs/known-maps/maps10-s1-on10.json

The game with seed s plays training map s % N (map_pool.py), as in a training with --map-count N. Compare the result with
runs/generalization/<training>/eval.json (maps never seen), and with agents trained without a limit on the same N maps:
a handful of maps can be easier or harder than the average.
"""
# // START GENAI — Claude, 01.01.2027
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.compare_evals import GROUPS
from wand_agent.agents import load_agent
from wand_agent.env import AgentEnv
from wand_agent.evaluate import outcome


def play(job):
    import torch
    torch.set_num_threads(1)
    model, pool, count, level, seeds = job
    agent = load_agent(model, seed=seeds[0])
    env = AgentEnv(level, macro=agent.macro, on_item=agent.on_item, text=getattr(agent, 'text', False), map_pool=pool, map_count=count)
    rows = []
    try:
        for seed in seeds:
            agent.reset()
            obs, done = env.reset(seed), False
            while not done:
                obs, _, done, metrics = env.step(agent.act(obs))
            rows.append(dict(outcome(env, seed, metrics), map=seed % count))
    finally:
        env.close()
    return level, dict(games=len(rows), wins=sum(row['success'] for row in rows), episodes=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True)
    p.add_argument('--maps', type=int, required=True, help='The first N training maps of every kind')
    p.add_argument('--pool', default='runs/map-pool')
    p.add_argument('--games', type=int, default=200, help='Per kind of maps')
    p.add_argument('--seed-start', type=int, default=368_000_000, help='Only the dice: above the seeds of the training and of the official games')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists(): p.error('Output already exists; choose a new --out')
    if a.seed_start < 300_000_000: p.error('Use dice that nobody has trained or been evaluated on: --seed-start 300000000 or more')
    jobs = [(a.model, a.pool, a.maps, level, range(a.seed_start, a.seed_start + a.games)) for level in GROUPS['new maps']]
    with mp.get_context('spawn').Pool(a.workers) as pool:
        levels = dict(pool.imap(play, jobs))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(model=a.model, maps=a.maps, games_per_level=a.games, seed_start=a.seed_start, policy='greedy',
                                     levels=levels), indent=2) + '\n')
    print(a.out.stem, round(100 * sum(row['wins'] for row in levels.values()) / sum(row['games'] for row in levels.values()), 1))


if __name__ == '__main__': main()
# // END GENAI
