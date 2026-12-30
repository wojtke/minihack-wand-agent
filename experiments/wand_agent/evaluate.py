"""Native-reward evaluation on a separate, explicit seed range.

Works for any agent from agents.load_agent: a checkpoint path, 'random', a planner
('plan:agent=...,model=...') or MuZero with other settings ('search:model=...,simulations=64').
Levels are evaluated in parallel processes; results do not depend on --workers.

Levels from files (MiniHack des-files, e.g. a test set):
    python -m wand_agent.evaluate --model runs/x/latest.npz --level-files tests/*.des --horizon 400 --games 20 --out runs/test.json
A list of games instead of a range of seeds (numbers, or files with numbers):
    python -m wand_agent.evaluate --model runs/x/latest.npz --levels Hard Pro --seeds seeds.txt --out runs/test.json
A seed means the same as in MiniHack(seeds=[...]), that is env.seed(s, s, reseed=False). env.reset(seed=s) alone does not seed
the game in this version of NLE.
Other MiniHack environments by name (MINIHACK_EXTRA=file.py in front of the command: also those that this file registers):
    python -m wand_agent.evaluate --model runs/x/latest.npz --levels MiniHack-Room-Dark-15x15-v0 --games 20 --out runs/room.json
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import re
import sys
from collections import Counter
from pathlib import Path

import gymnasium as gym
import torch

from .agents import load_agent
from .env import AgentEnv
from .map_pool import prepare
from .native import ALL_LEVELS, LEVELS, MAP_LEVEL_NAMES
from .truth import killer


def wilson(wins, games):
    p, z = wins/games, 1.96
    center = (p+z*z/(2*games))/(1+z*z/games)
    margin = z*math.sqrt(p*(1-p)/games+z*z/(4*games*games))/(1+z*z/games)
    return [max(0., center-margin), min(1., center+margin)]


def level_name(name):
    if name in gym.registry:   # any environment by its name; only wins are comparable, rewards may be others
        return name
    if name.partition(':')[0] not in (MAP_LEVEL_NAMES if ':' in name else ALL_LEVELS):
        raise argparse.ArgumentTypeError(f'unknown level {name!r}; choose from {", ".join(ALL_LEVELS)}, or an environment that is registered (MINIHACK_EXTRA)')
    return name


def cause_of_death(env):
    """In the words of NetHack. It is read from the memory of the game, so another build may refuse; that must not end an evaluation."""
    try:
        return killer(env.native)
    except (AttributeError, OSError, ValueError):
        return 'unknown'


def outcome(env, seed, metrics):
    """What is kept of a finished game: its metrics, was the wand taken, was a minotaur killed, and what killed the player."""
    killed = env.kills or metrics['success'] and str(env.level).startswith('Easy')   # there the kill ends the game
    return dict(seed=seed, **metrics, wand=env.armed, killed=bool(killed),
                **(dict(killer=cause_of_death(env)) if metrics['end_status'] == 'DEATH' else {}))


def play_games(agent, level, seeds):
    """Play one game per seed with native reward only; return per-game metrics."""
    if isinstance(level, str) and level.partition(':')[0] in MAP_LEVEL_NAMES:
        prepare(level, seeds)
    if hasattr(agent, 'play'):   # a planner plays several games side by side
        return agent.play(level, seeds)
    env = AgentEnv(level, macro=agent.macro, on_item=agent.on_item, text=getattr(agent, 'text', False))
    rows = []
    try:
        for seed in seeds:
            agent.reset()
            obs = env.reset(seed)
            done = False
            while not done:
                obs, _, done, metrics = env.step(agent.act(obs))
            rows.append(outcome(env, seed, metrics))
    finally:
        env.close()
    return rows


def numbers(words):
    """Seeds from the command line: numbers, or files with numbers (between them anything that is not a digit)."""
    seeds = []
    for word in words:
        seeds += [int(word)] if word.isdigit() else [int(n) for n in re.findall(r'\d+', Path(word).read_text())]
    if not seeds or len(set(seeds)) < len(seeds) or max(seeds) >= 2**31:
        raise ValueError('Seeds must be different numbers below 2**31')
    return seeds


def evaluate_level(args):
    model, level, seeds, sample = args
    torch.set_num_threads(1)
    # Same agent seed for every level, so a level's result does not depend on the others.
    agent, games = load_agent(model, seed=seeds[0], sample=sample), len(seeds)
    rows = play_games(agent, level, seeds)
    wins, ends = sum(row['success'] for row in rows), Counter(row['end_status'] for row in rows)
    extra = dict(planner=agent.totals) if hasattr(agent, 'totals') else {}
    return level if isinstance(level, str) else level.name, dict(extra, games=games, wins=wins, success_rate=wins/games,
                       kills=sum(row['killed'] for row in rows), deaths=ends['DEATH'], step_limit=ends['ABORTED'],
                       wilson_95=wilson(wins, games),
                       native_mean_return=sum(row['native_return'] for row in rows)/games,
                       mean_steps=sum(row['steps'] for row in rows)/games, episodes=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='checkpoints/shared-best.npz', help="Checkpoint path or 'random'")
    p.add_argument('--games', type=int, default=100)
    p.add_argument('--seed-start', type=int, default=100_000_000)
    p.add_argument('--seeds', nargs='+', help='Play these games instead of --games from --seed-start: numbers, or files with numbers. '
                                              'Seeds below 100000000 belong to the training: an agent may have seen such a game')
    p.add_argument('--levels', nargs='+', type=level_name, default=list(LEVELS),
                   help="Original levels and/or generated map levels (maps.MAP_LEVELS), also with other knobs: 'Arena:race=0'")
    p.add_argument('--level-files', nargs='+', type=Path, help='MiniHack des-files to play instead of --levels')
    p.add_argument('--horizon', type=int, default=1000, help='Action limit on --level-files')
    p.add_argument('--autopickup', action='store_true', help='--level-files: pick objects up by walking onto them')
    p.add_argument('--workers', type=int, default=len(LEVELS), help='Levels evaluated at once')
    p.add_argument('--sample', action='store_true', help='PPO: draw actions from the policy instead of the most likely one')
    p.add_argument('--out', type=Path, default=Path('runs/evaluation.json'))
    a = p.parse_args()
    if a.games <= 0 or a.seed_start < 100_000_000 or a.seed_start+a.games > 2**31:
        p.error('Use positive games and held-out seeds in [100000000, 2**31)')
    try:
        seeds = numbers(a.seeds) if a.seeds else range(a.seed_start, a.seed_start+a.games)
    except (OSError, ValueError) as e:
        p.error(f'--seeds: {e}')
    if a.workers <= 0: p.error('Use at least one worker')
    if a.out.exists(): p.error('Output already exists; choose a new --out')
    if a.sample and ':' in a.model: p.error('--sample is only for a checkpoint: a planner chooses by itself')
    report = dict(model=a.model, games_per_level=len(seeds), **(dict(seeds=seeds) if a.seeds else dict(seed_start=a.seed_start)), bonus=0,
                  policy='sample' if a.sample else 'greedy', levels={})
    files = [Path(part.split('=')[-1]) for part in a.model.partition(':')[2].split(',')] if ':' in a.model else [Path(a.model)]
    hashes = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.is_file()}
    if len(files) == 1 and hashes:
        report['checkpoint_sha256'] = next(iter(hashes.values()))
    elif hashes:
        report['checkpoints_sha256'] = hashes
    levels = a.levels
    if a.level_files:
        from .maps import LevelFile
        levels = [LevelFile(str(f), a.horizon, a.autopickup) for f in a.level_files]
        if len({level.name for level in levels}) < len(levels): p.error('Level files need different names')
    jobs = [(a.model, level, seeds, a.sample) for level in levels]
    print(f'{len(seeds)} games per level, seeds {seeds[0]} ... {seeds[-1]}', file=sys.stderr, flush=True)
    with mp.get_context('spawn').Pool(min(a.workers, len(jobs))) as pool:
        for level, result in pool.imap(evaluate_level, jobs):
            report['levels'][level] = result
            print(json.dumps(dict(level=level, **{k: v for k, v in result.items() if k != 'episodes'})),
                  flush=True)
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__': main()
