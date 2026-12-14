"""Could a lost game still be won after the agent first saw the minotaur?

    python -m wand_agent.recovery --model runs/.../latest.npz --level Pro --games 200 \
        --solvability runs/eval/wygrywalnosc.json --out runs/eval/recovery.json

For every evaluation game the agent lost (greedy, same seeds as evaluate.py), this
replays the agent's own inputs up to the first screen on which the minotaur is
visible, and from that exact game state lets the oracle (solvability.Oracle, which
knows the true positions) try to win: the plain oracle variants and every lure
square (solvability.spot_search). The game is deterministic for a given input
sequence, so the state is exactly the one the agent was in.

Per lost game it reports what the agent knew at that moment (wand held? wand seen?)
and where the minotaur stood relative to the wand along the single corridor
(between the player and the wand, or beyond it), and whether the oracle won from
there. A win means the game was still winnable at first sight; no win in the tried
plans is evidence, not proof, that it was already lost.
"""
import argparse
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import torch

from .agents import load_agent
from .env import AgentEnv
from .native import KEYS
from .solvability import MINOTAUR, Oracle, bfs, replay_and_play, spot_search, variants
from .trajectory import record_game
from .truth import read_level


def first_sight(game):
    """Index of the first frame with the minotaur on screen, or None."""
    return next((t for t, f in enumerate(game['frames']) if f['minotaur_visible']), None)


def situation(env, seed, prefix):
    """Positions after the inputs `prefix`, and the minotaur's place along the corridor."""
    env.reset(seed)
    for key in prefix:
        env.step(KEYS.index(key))
    level = read_level(env.native)
    walk = level.walkable()
    here = tuple(int(v) for v in env.raw['blstats'][:2])
    minotaur, wands, stairs = level.monster(MINOTAUR, near=here), level.wands(), level.stairs()
    out = dict(player=list(here), minotaur=list(minotaur) if minotaur else None,
               wand=list(wands[0]) if wands else None)
    if minotaur and wands and stairs:
        d = bfs(walk, stairs[0])
        w, m, p = d.get(wands[0]), d.get(minotaur), d.get(here)
        if None not in (w, m, p):
            # Distances to the stairs order the squares of the single corridor.
            out['minotaur_between'] = min(p, w) < m < max(p, w)
            out['path_player_wand'] = abs(p - w)
            out['path_minotaur_player'] = abs(p - m)
    return out


def study(job):
    model, level, seeds, attempts, limit = job
    torch.set_num_threads(1)
    agent = load_agent(model, seed=seeds[0])
    env = AgentEnv(level)
    rows = []
    try:
        for seed in seeds:
            game = record_game(agent, level, seed)
            row = dict(seed=seed, success=game['summary']['success'], end=game['summary']['end_status'])
            if row['success']:
                rows.append(row)
                continue
            t = first_sight(game)
            row['first_sight'] = t
            if t is None:
                held = game['frames'][-1]['has_wand']
                row['case'] = 'nie zobaczył minotaura' + (' (miał różdżkę)' if held else ' (bez różdżki)')
                rows.append(row)
                continue
            frame = game['frames'][t]
            prefix = ''.join(step['keys'] for step in game['steps'][:t])
            row.update(has_wand=frame['has_wand'], wand_seen=any(f['wand_visible'] for f in game['frames'][:t + 1]),
                       **situation(env, seed, prefix))
            if row['player'] != [frame['x'], frame['y']]:
                raise RuntimeError(f'seed {seed}: replaying the inputs did not reach the recorded state')
            row['case'] = ('miał już różdżkę' if frame['has_wand'] else
                           'bez różdżki, minotaur między graczem a różdżką' if row.get('minotaur_between') else
                           'bez różdżki, minotaur za różdżką')
            won, tries, how = False, 0, None
            for variant in variants(attempts):
                tries += 1
                if replay_and_play(env, seed, prefix, Oracle(**variant))['success']:
                    won, how = True, variant
                    break
            if not won:
                won, more, how = spot_search(level, seed, prefix, limit=limit, env=env)
                tries += more
            row.update(recovered=won, tries=tries, how=how)
            rows.append(row)
    finally:
        env.close()
    return rows



def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True, help='Checkpoint path')
    p.add_argument('--level', default='Pro', choices=('Hard', 'Pro'))
    p.add_argument('--games', type=int, default=200)
    p.add_argument('--seed-start', type=int, default=100_000_000)
    p.add_argument('--attempts', type=int, default=24, help='Plain oracle variants tried first')
    p.add_argument('--spots', type=int, default=60, help='Lure squares tried (best first), each with 4 settings')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--solvability', type=Path, help='solvability.py JSON: adds each seed\'s verdict')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    seeds = list(range(a.seed_start, a.seed_start + a.games))
    chunks = [seeds[i:i + 4] for i in range(0, len(seeds), 4)]
    with mp.get_context('spawn').Pool(a.workers) as pool:
        rows = sorted((r for part in pool.imap_unordered(
            study, [(a.model, a.level, c, a.attempts, a.spots) for c in chunks]) for r in part),
            key=lambda r: r['seed'])
    if a.solvability:
        verdicts = {r['seed']: r['verdict'] for r in json.loads(a.solvability.read_text())['levels'][a.level]['seeds']}
        for row in rows:
            row['verdict'] = verdicts.get(row['seed'])
    lost = [r for r in rows if not r['success']]
    table = Counter((r['case'], r.get('recovered')) for r in lost)
    summary = dict(games=len(rows), wins=len(rows) - len(lost), lost=len(lost),
                   cases={f'{case} / {"da się wygrać" if rec else "nie znaleziono wygranej" if rec is False else "–"}': n
                          for (case, rec), n in sorted(table.items(), key=str)})
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(model=a.model, level=a.level, summary=summary, games=rows),
                                indent=1, ensure_ascii=False) + '\n')
    print(a.out)


if __name__ == '__main__':
    main()
