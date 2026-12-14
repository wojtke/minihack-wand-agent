"""Step-by-step game viewers (the replay.py page) for generated maps, one page per map config.

Run from experiments/:
  python tools/replay_maps.py --model runs/.../s1/latest.npz runs/.../s2/latest.npz --maps 4 --out runs/viz/maps-replay
Every model plays the same maps (map seeds from 100,000,000, as in eval_maps.py); index.html links the pages.
"""
import argparse
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_maps import CONFIGS, SEED0  # noqa: E402
from wand_agent.agents import load_agent  # noqa: E402
from wand_agent.maps import generate  # noqa: E402
from wand_agent.replay import BODY, SCRIPT  # noqa: E402
from wand_agent.trajectory import record_game  # noqa: E402
from wand_agent.viz_html import attach_tiles, page, write  # noqa: E402


def title(family, knobs):
    return f"{family} · " + ', '.join(f'{k}={v}' for k, v in knobs.items())


def play(job):
    import torch
    torch.set_num_threads(1)
    model, family, knobs, seed = job
    agent = load_agent(model, seed=seed)
    game = record_game(agent, generate(family, seed, **knobs), seed,
                       label=f'mapa {seed - SEED0} · {Path(model).parent.name}')
    game['model'] = model
    return job, game


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', nargs='+', required=True)
    p.add_argument('--maps', type=int, default=4)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out', type=Path, default=Path('runs/viz/maps-replay'))
    a = p.parse_args()
    jobs = [(m, f, k, s) for f, k in CONFIGS for s in range(SEED0, SEED0 + a.maps) for m in a.model]
    with mp.Pool(a.workers) as pool:
        done = dict((tuple((j[0], j[1], str(j[2]), j[3])), g) for j, g in pool.imap(play, jobs))
    links = []
    for i, (family, knobs) in enumerate(CONFIGS):
        games = [done[m, family, str(knobs), s] for s in range(SEED0, SEED0 + a.maps) for m in a.model]
        wins = sum(g['summary']['success'] for g in games)
        name = f"{i:02d}-{family}-" + '-'.join(f'{k}{v}' for k, v in knobs.items()) + '.html'
        data = attach_tiles(dict(title=title(family, knobs),
                                 subtitle=f'{len(games)} gier: {a.maps} map × {len(a.model)} checkpointów · greedy · '
                                          f'wygrane {wins}', games=games), games)
        write(a.out / name, page(title(family, knobs), BODY, data, SCRIPT))
        links.append(f'<li><a href="{name}">{title(family, knobs)}</a> — wygrane {wins}/{len(games)}</li>')
        print(name, wins, '/', len(games), flush=True)
    write(a.out / 'index.html', '<!doctype html><meta charset="utf-8"><title>Przebiegi gier na nowych mapach</title>'
          '<body style="font:15px system-ui;background:#14161a;color:#ddd;margin:32px"><style>a{color:#f0c674}</style>'
          f'<h1>Przebiegi gier na nowych mapach</h1><p>{len(a.model)} checkpointów, {a.maps} mapy na konfigurację.</p>'
          f'<ul>{"".join(links)}</ul>')
    print(a.out / 'index.html')


if __name__ == '__main__':
    main()
