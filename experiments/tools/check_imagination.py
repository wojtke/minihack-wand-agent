"""Does the imagination tell the truth? The agent plays alone; before its moves the planner imagines how the game goes on.

    python tools/check_imagination.py --model plan:agent=runs/x/latest.npz,model=runs/models/x.npz \
        --levels Pro Ring --games 40 --out runs/planning/x-truth.json

Every imagined score of the agent's own plan is compared with what the agent really collected from that move to
the end of the game (discounted, in the rewards of its training), and so is the estimate of its critic. The table
splits the moves by situation, because the model can be right about a monster in view and wrong about a hidden one.
"""
# // START GENAI — Claude, 24.12.2026
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wand_agent import planning
from wand_agent.env import AgentEnv

DANGER = ('monster in view', 'monster out of sight', 'no monster')


def situation(p):
    """What the player knows at a decision: does it hold the wand, and where is the danger?"""
    s = p.scene
    return ('wand' if s.wand[0] else 'no wand') + ', ' + DANGER[0 if s.alive.any() else 1 if p.threat() else 2]


def play(agent, level, seeds):
    """One list per game of the moves at which the planner thought: (move, situation, imagined, critic, collected afterwards)."""
    agent.plans = lambda p: [planning.Plan(planning.AGENT)]   # only the agent's own plan, so the game goes on as without a planner
    seeds, out = list(seeds), {}
    envs = [AgentEnv(level, on_item=agent.on_item, text=agent.text, **agent.rewards) for _ in range(min(agent.width, len(seeds)))]
    waiting, games = list(enumerate(seeds)), []

    def start(env):
        i, seed = waiting.pop(0)
        obs = env.reset(seed)
        return dict(player=planning.Player(env, agent.policy.initial_state(1), np.random.default_rng([agent.seed, seed])), obs=obs, i=i, seed=seed, thoughts=[], rewards=[])
    try:
        games = [start(env) for env in envs]
        while games:
            for g in games:
                g['player'].scores = None
            for g, action in zip(list(games), agent.moves([g['player'] for g in games], [g['obs'] for g in games])):
                p = g['player']
                if p.scores is not None:
                    g['thoughts'].append((len(g['rewards']), situation(p), float(p.scores[0][1]) - agent.margin, float(p.value)))
                g['obs'], reward, done, metrics = p.env.step(action)
                g['rewards'].append(reward)
                if done:
                    collected, total = [], 0.0
                    for r in reversed(g['rewards']):
                        total = r + agent.gamma * total
                        collected.append(total)
                    collected.reverse()
                    out[g['i']] = dict(seed=g['seed'], won=bool(metrics['success']), steps=len(g['rewards']),
                                       thoughts=[(t, where, round(score, 3), round(value, 3), round(collected[t], 3)) for t, where, score, value in g['thoughts']])
                    games.remove(g)
                    if waiting:
                        games.append(start(p.env))
    finally:
        for env in envs:
            env.close()
    return [out[i] for i in range(len(seeds))]


def table(games):
    """Per situation: moves, games, and the mean imagined score, critic and truth, every game with the same weight in its situation."""
    rows = {}
    for where in sorted({t[1] for g in games for t in g['thoughts']}):
        per_game = [np.mean([t[2:] for t in g['thoughts'] if t[1] == where], 0) for g in games if any(t[1] == where for t in g['thoughts'])]
        every = np.array([t[2:] for g in games for t in g['thoughts'] if t[1] == where])
        imagined, critic, truth = np.mean(per_game, 0)
        error = lambda k: float(np.sqrt(np.mean((every[:, k] - every[:, 2]) ** 2)))
        rows[where] = dict(moves=len(every), games=len(per_game), imagined=float(imagined), critic=float(critic), truth=float(truth),
                           error_imagined=error(0), error_critic=error(1))
    return rows


def show(name, rows):
    print(f'{name:32}{"moves":>7}{"games":>7}{"imagined":>10}{"critic":>8}{"truth":>8}{"error of imagination":>22}{"of critic":>11}')
    for where, r in rows.items():
        print(f'{where:32}{r["moves"]:7}{r["games"]:7}{r["imagined"]:+10.2f}{r["critic"]:+8.2f}{r["truth"]:+8.2f}{r["error_imagined"]:22.2f}{r["error_critic"]:11.2f}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True, help='plan:... as for wand_agent.evaluate')
    p.add_argument('--levels', nargs='+', required=True)
    p.add_argument('--games', type=int, default=40)
    p.add_argument('--seed-start', type=int, default=300_000_000)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    if a.out and a.out.exists():
        raise SystemExit(f'{a.out} already exists')
    levels = {}
    for level in a.levels:
        games = play(planning.load(a.model), level, range(a.seed_start, a.seed_start + a.games))
        levels[level] = dict(won=sum(g['won'] for g in games), table=table(games), games=games)
        show(f'{level} ({levels[level]["won"]} of {a.games} won)', levels[level]['table'])
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(dict(model=a.model, seed_start=a.seed_start, levels=levels)))


if __name__ == '__main__':
    main()
# // END GENAI
