"""Which model knows what one key press leads to? A test of the models that the planner and MuZero search in.

    python tools/judge_moves.py --agent runs/x/latest.npz --screen runs/models/x.npz --muzero runs/muzero/x/latest.npz \
        --levels Arena Ring River Peek4 --states 200 --out runs/judge/x.json

Situations are taken from games that the agent plays by itself. In each of them all 11 inputs are tried in copies of
the real game with new dice: this input, then the agent plays on by itself for --horizon steps, then its critic
estimates the rest. One half of the copies is the truth, the other half is a judge itself: the best that any model
could do with as many tries. Every other judge gives its own value to every input:
    policy          the agent's network: how likely it is to choose this input
    screen model    the same procedure in imagined games of the learned screen model
    latent, 1 step  MuZero's model: reward + value of the next situation, as at the leaves of its search
    latent, rollout this input and then the agent's favourite inputs inside MuZero's model for --latent-steps steps
    search N        the improved policy of MuZero's search with N simulations
Reported: how well a judge orders the inputs of a situation (mean correlation with the truth) and what one move is
worth if it is chosen by the judge instead of the agent (difference of the true values).
"""
# // START GENAI — Claude, 24.12.2026
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wand_agent.env import AgentEnv
from wand_agent.muzero import Fast, load as load_muzero, search
from wand_agent.planning import STEP, Plan, RealCopy, imagine, load
from wand_agent.screen_model import NO_PROMPT, Dream, Root

INPUTS = 11


def real(player, policy, rewards, copies, horizon, rng, parallel):
    """[INPUTS, copies] scores of the inputs in copies of the real game."""
    scores = np.zeros((INPUTS, copies))
    jobs = [(a, k, int(rng.integers(2 ** 31))) for k in range(copies) for a in range(INPUTS)]
    for first in range(0, len(jobs), parallel):
        children = []
        for a, k, seed in jobs[first:first + parallel]:
            read, write = os.pipe()
            child = os.fork()
            if child == 0:
                try:
                    os.close(read)
                    game = RealCopy(policy, player, seed, rewards)
                    score = imagine(game, [Plan(STEP, key=a)], np.zeros(1, int), horizon, 0.99, np.random.default_rng(seed))
                    os.write(write, np.float64(score[0]).tobytes())
                finally:
                    os._exit(0)
            os.close(write)
            children.append((a, k, child, read))
        for a, k, child, read in children:
            data = os.read(read, 8)
            os.close(read)
            os.waitpid(child, 0)
            if len(data) != 8:
                raise RuntimeError('A copy of the game failed')
            scores[a, k] = np.frombuffer(data)[0]
    return scores


def dreamed(source, policy, root, copies, horizon, rng):
    rows, dice = np.repeat(np.arange(INPUTS), copies), np.tile(np.arange(copies), INPUTS)
    game = Dream(source, policy, [root], np.zeros(len(rows), int), rng, dice)
    return imagine(game, [Plan(STEP, key=a) for a in range(INPUTS)], rows, horizon, 0.99, rng, rules=False).reshape(INPUTS, copies).mean(1)


def latent(fast, state, steps):
    """The inputs inside MuZero's model: rewards of `steps` steps and the value at the end."""
    here = tuple(np.repeat(x, INPUTS, 0) for x in state)
    action, score, weight = np.arange(INPUTS), np.zeros(INPUTS), np.ones(INPUTS)
    for _ in range(steps):
        here, reward, go_on, logits, value = fast.imagine(*here, action)
        score += weight * reward
        weight = weight * go_on * 0.99
        action = logits.argmax(1)
    return score + weight * value


def ranks(x):
    """0 for the smallest; equal numbers share their mean rank."""
    _, group, count = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(count) - (count + 1) / 2)[group]


def correlation(a, b):
    """Spearman's: only the order of the inputs counts, as the judges answer in different units (logits, chances, returns)."""
    a, b = ranks(np.round(a, 6)), ranks(np.round(b, 6))
    a, b = a - a.mean(), b - b.mean()
    size = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / size) if size > 1e-9 else 0.0


def judge(a, player, planners, seen, nets, rewards, rng):
    """What every judge thinks of the 11 inputs in this situation; real: [INPUTS, copies]."""
    out = {'policy': player.logits}
    for name, planner in planners.items():
        root = planner.prepare(player, player.logits, player.value)
        out[f'screen model {name}'] = dreamed(planner.source, planner.policy, root, a.imagined, a.horizon, rng)
    for name, (state, logits, value) in seen.items():
        out[f'latent {name}, 1 step'] = latent(nets[name], state, 1)
        out[f'latent {name}, rollout'] = latent(nets[name], state, a.latent_steps)
        for n in a.simulations:
            _, improved, _ = search(nets[name], state, logits, value, n, None, noise=0.0, trust=a.trust)
            out[f'search {name}, {n}'] = improved[0]
    scores = real(player, next(iter(planners.values())).policy, rewards, a.copies, a.horizon, rng, a.parallel)
    return {name: np.asarray(v, float).round(5).tolist() for name, v in dict(out, real=scores).items()}


def summary(rows):
    """{group: {judge: correlation, gain, their standard errors}}, group: all, with and without a monster in view, levels."""
    groups = {'all': rows, 'monster in view': [r for r in rows if r['monster']], 'no monster in view': [r for r in rows if not r['monster']]}
    for level in dict.fromkeys(r['level'] for r in rows):
        groups[level] = [r for r in rows if r['level'] == level]
    out = {}
    for group, members in groups.items():
        found = {}
        for r in members:
            copies = np.array(r['values']['real'])
            truth, judges = copies[:, ::2].mean(1), dict(r['values'], real=copies[:, 1::2].mean(1))
            own = int(np.argmax(judges['policy']))
            for name, value in judges.items():
                found.setdefault(name, []).append((correlation(np.array(value), truth), truth[int(np.argmax(value))] - truth[own]))
        out[group] = {name: dict(situations=len(v), correlation=float(np.mean(v, 0)[0]), gain=float(np.mean(v, 0)[1]),
                                 gain_error=float(np.std(v, 0)[1] / max(1, len(v) - 1) ** 0.5)) for name, v in found.items()}
    return out


def table(report):
    lines = []
    for group, judges in report.items():
        lines.append(f'{group} ({next(iter(judges.values()))["situations"]} situations)' if judges else f'{group}: none')
        for name, v in judges.items():
            lines.append(f'  {name:40s} correlation {v["correlation"]:5.2f}   worth of one move {v["gain"]:+.3f} +- {v["gain_error"]:.3f}')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--agent', required=True)
    p.add_argument('--screen', nargs='+', required=True, help='Screen models')
    p.add_argument('--muzero', nargs='*', default=[], help='MuZero checkpoints of the same agent')
    p.add_argument('--levels', nargs='+', required=True)
    p.add_argument('--states', type=int, default=200)
    p.add_argument('--copies', type=int, default=24, help='Copies of the real game per input')
    p.add_argument('--imagined', type=int, default=24, help='Imagined games per input')
    p.add_argument('--horizon', type=int, default=30)
    p.add_argument('--latent-steps', type=int, default=10)
    p.add_argument('--simulations', type=int, nargs='*', default=[16, 64])
    p.add_argument('--trust', type=float, default=0.1)
    p.add_argument('--seed-start', type=int, default=320_000_000)
    p.add_argument('--parallel', type=int, default=2)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error('Output already exists; choose a new --out')
    torch.set_num_threads(1)
    rng, rows, start = np.random.default_rng(a.seed_start), [], time.monotonic()
    planners = {Path(m).stem: load(f'plan:agent={a.agent},model={m}') for m in a.screen}
    nets = {Path(m).parent.name: Fast(load_muzero(m)) for m in a.muzero}
    # The agent plays by itself, but monsters that go out of sight are followed as the planner does it.
    alone = load(f'plan:agent={a.agent},model=none')
    alone.pace, alone.search = next(iter(planners.values())).pace, 0
    for number, level in enumerate(a.levels):
        env, seed, wanted = AgentEnv(level, on_item=alone.on_item, text=alone.text), a.seed_start, a.states * (number + 1) // len(a.levels)
        while len(rows) < wanted:
            obs, done, taken = env.reset(seed), False, 0
            alone.bind(env)
            memory = {name: [np.zeros((1, net.net.memory), np.float32)] * 2 for name, net in nets.items()}
            while not done:
                player, seen = alone.player, {name: net.observe(np.asarray(obs, np.float32)[None], *memory[name]) for name, net in nets.items()}
                memory = {name: found[0][1:] for name, found in seen.items()}
                action = alone.act(obs)
                if player.scene.mode[0] == NO_PROMPT and taken < 4 and len(rows) < wanted and rng.random() < 0.15:
                    taken += 1
                    rows.append(dict(level=level, seed=seed, step=env.elapsed, monster=bool(player.scene.alive.any()), wand=bool(player.scene.wand[0]),
                                     values=judge(a, player, planners, seen, nets, alone.rewards, rng)))
                obs, _, done, _ = env.step(action)
            seed += 1
        env.close()
        print(level, len(rows), 'situations', round(time.monotonic() - start), 's', flush=True)
    report = summary(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(settings={k: str(v) for k, v in vars(a).items()}, summary=report, rows=rows)) + '\n')
    print(table(report))


if __name__ == '__main__':
    main()
# // END GENAI
