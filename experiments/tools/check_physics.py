"""Which rules of the game has the screen model learned? Its predictions next to what happens in new games of the agent.

    python tools/check_physics.py --agent runs/x/latest.npz --model runs/models/x.npz --steps 60000 --out runs/planning/x-physics.json

Three rules decide the fights: how far the ray reaches, how fast the minotaur comes, and what happens next to it. For the
first two the source of NetHack 3.6.6 gives the true chances (nobody told them to the model):
    ray    the range is drawn from 7 to 13 squares (zap.c, buzz: rn1(7, 7)); a ray that arrives misses armour class 6 with 1/40
    pace   a monster of speed 15 makes one step per turn, and a second one with chance 3/12 (mon.c, mcalcmove)
Levels with one minotaur only: the first one in the line takes two squares off the ray, so the one behind it is safer.
"""
# // START GENAI — Claude, 24.12.2026
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wand_agent.ppo import DEFAULTS
from wand_agent.screen_model import HP_BINS, PATCH, REACH, STILL, ScreenModel, collect, merge


def ray_rule(distance):
    return 0.975 * min(1, max(0, (14 - distance) / 7))


PACE_RULE = (0.0, 0.75, 0.25)


def group(keys, real, model):
    """{key: cases, share in the real games, mean chance of the model}"""
    return {int(k): dict(cases=int((keys == k).sum()), real=round(float(real[keys == k].mean()), 4), model=round(float(model[keys == k].mean()), 4))
            for k in np.unique(keys)}


@torch.no_grad()
def rules(model, lessons):
    run = lambda name, x: getattr(model, name)(torch.from_numpy(x).float()).numpy()
    chance = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)
    out = {}
    x, y = lessons['ray']
    along, way, on = x[:, :REACH + 1].sum(1) - 1, x[:, REACH + 1:2 * (REACH + 1)].sum(1) - 1, x[:, 2 * (REACH + 1) + 3] > 0   # at_least()
    clear = on & (along > 0) & (along <= way)           # a monster in the line of the ray, no wall between
    out['ray'] = group(along[clear], y[clear].astype(float), 1 / (1 + np.exp(-run('ray', x[clear])[:, 0])))
    for k, row in out['ray'].items():
        row['rule'] = round(ray_rule(k), 4)
    x, y = lessons['monster']
    awake = x[:, -STILL:].argmax(1) == 1                 # it has moved in the last turn
    free = x[:, 4 * 25 + 3] > 0                          # and is more than 2 squares away, so that nothing stops it
    keep = awake & free
    squares, z = np.abs(PATCH).max(1), chance(run('monster', x[keep]))
    out['pace'] = {int(k): dict(cases=int(keep.sum()), real=round(float((squares[y[keep]] == k).mean()), 4),
                                model=round(float(z[:, squares == k].sum(1).mean()), 4), rule=PACE_RULE[k]) for k in range(3)}
    x, y = lessons['harm']
    near, time = x[:, HP_BINS + 1:HP_BINS + 5].sum(1) - 1, x[:, -1] > 0
    out['death'] = group(near[time], (y[time] == 0).astype(float), chance(run('harm', x[time]))[:, 0])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--agent', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--levels', nargs='+', help='Default: the levels the agent was trained on, without Horde')
    p.add_argument('--steps', type=int, default=60_000)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error('Output already exists; choose a new --out')
    config = {**DEFAULTS, **json.loads((a.agent.parent / 'config.json').read_text())}
    levels = a.levels or [name for name in dict.fromkeys(config['games']) if not name.startswith('Horde')]
    parts = collect(([str(a.agent)], config, levels, a.steps, [a.seed, 99, 0]))   # other games than the model learned from
    found = rules(ScreenModel.load(a.model), merge(parts[:2]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(agent=str(a.agent), model=str(a.model), levels=levels, steps=a.steps, **found), indent=1))
    for name, title in (('ray', 'Zap at a monster in line, by distance: it dies'), ('pace', 'Squares that an awake monster moves in a turn'),
                        ('death', 'Death in a turn, by the number of monsters next to the player')):
        print(title)
        for k, r in found[name].items():
            print(f'  {k:3}: {r["cases"]:6} cases  real {r["real"]:.3f}  model {r["model"]:.3f}' + (f'  rule of the game {r["rule"]:.3f}' if 'rule' in r else ''))


if __name__ == '__main__':
    main()
# // END GENAI
