"""Evaluate an agent on generated maps: wins, how games end and how far they got.

Run from experiments/:
  python tools/eval_maps.py --model runs/.../latest.npz --maps 50 --out runs/eval/maps.json
Map seeds start at 100,000,000 (the evaluation range); the game seed equals the map seed.
"""
import argparse
import json
import multiprocessing as mp
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wand_agent.agents import load_agent  # noqa: E402
from wand_agent.env import AgentEnv, has_wand  # noqa: E402
from wand_agent.evaluate import wilson  # noqa: E402
from wand_agent.maps import FAMILIES  # noqa: E402
from wand_agent.native import text  # noqa: E402

CONFIGS = [   # every map leaves the player about 3-4 spare turns (maps.RACE); horde more
    ('arena', dict(pillars=0.05)), ('arena', dict(pillars=0.15)),
    ('ring', dict(loops=1)), ('ring', dict(loops=3)),
    ('river', dict(bridges=1)), ('river', dict(bridges=3)),
    ('peek', dict(rooms=4)), ('peek', dict(rooms=6)),
    ('horde', dict(count=2, spread=6)), ('horde', dict(count=3, spread=0)),
]
SEED0 = 100_000_000


def run(job):
    import torch
    torch.set_num_threads(1)
    model, family, knobs, maps = job
    agent = load_agent(model, seed=SEED0)
    rows = []
    for seed in range(SEED0, SEED0 + maps):
        spec = FAMILIES[family](seed, **knobs)
        env = AgentEnv(spec, macro=agent.macro, on_item=agent.on_item, text=getattr(agent, 'text', False))
        try:
            agent.reset()
            obs = env.reset(seed)
            wand = kills = 0
            done = False
            while not done:
                obs, _, done, m = env.step(agent.act(obs))
                if not done:
                    wand = wand or has_wand(env.raw)
                    kills += 'You kill' in text(env.raw['message'])
            rows.append(dict(seed=seed, success=m['success'], end=m['end_status'], steps=m['steps'],
                             wand=bool(wand), kills=kills, race=spec.race))
        finally:
            env.close()
    return family, knobs, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', nargs='+', required=True)
    p.add_argument('--maps', type=int, default=50)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--out', default='runs/eval/maps.json')
    a = p.parse_args()
    jobs = [(model, f, k, a.maps) for model in a.model for f, k in CONFIGS]
    with mp.Pool(a.workers) as pool:
        results = pool.map(run, jobs)
    report = []
    for (model, *_), (family, knobs, rows) in zip(jobs, results):
        wins = sum(r['success'] for r in rows)
        ends = Counter(r['end'] for r in rows)
        line = dict(model=model, family=family, knobs=knobs, games=len(rows), wins=wins,
                    wilson_95=wilson(wins, len(rows)), wand=sum(r['wand'] for r in rows),
                    kills=sum(r['kills'] for r in rows), ends=dict(ends), episodes=rows)
        report.append(line)
        print(f"{Path(model).parent.name if model != 'random' else 'random':22} {family:6} "
              f"{' '.join(f'{k}={v}' for k, v in knobs.items()):22} wygrane {wins:3}/{len(rows)} "
              f"[{line['wilson_95'][0]:.2f}-{line['wilson_95'][1]:.2f}] różdżka {line['wand']:3} "
              f"zabicia {line['kills']:3} | " + ' '.join(f'{k}:{v}' for k, v in ends.items()), flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(out)


if __name__ == '__main__':
    main()
