"""HTML gallery of generated maps: the full level as NetHack built it and what the agent sees at the start.

Run from experiments/:  python tools/preview_maps.py --out runs/viz/maps.html
"""
import argparse
import base64
import io
import sys
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wand_agent import truth  # noqa: E402
from wand_agent.features import MONSTER  # noqa: E402
from wand_agent.maps import generate, distances  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_maps import CONFIGS  # noqa: E402

with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    from minihack.tiles import GlyphMapper

MAPPER = GlyphMapper()
STONE = 2359  # NLE GLYPH_CMAP_OFF + S_stone

# (family, knobs) rows of the gallery; each row shows several map seeds.
ROWS = CONFIGS


def render(glyphs, box, scale=2):
    x0, y0, x1, y1 = box
    tiles = [[MAPPER.glyph_id_to_rgb(int(g)) for g in row[x0:x1 + 1]] for row in glyphs[y0:y1 + 1]]
    image = np.concatenate([np.concatenate(row, axis=1) for row in tiles], axis=0)
    image = Image.fromarray(image).resize((image.shape[1] * scale // 2, image.shape[0] * scale // 2),
                                          Image.NEAREST)
    stream = io.BytesIO()
    image.save(stream, format='PNG', optimize=True)
    return base64.b64encode(stream.getvalue()).decode('ascii')


def snapshot(family, knobs, seed):
    spec = generate(family, seed, **knobs)
    from wand_agent.maps import make_env
    env = make_env(spec)
    try:
        raw, _ = env.reset(seed=seed)
        level = truth.read_level(env, raw)
        player = tuple(map(int, raw['blstats'][:2]))
        full = level.glyphs(raw['glyphs'], player)
    finally:
        env.close()
    ys, xs = np.nonzero(full != STONE)
    box = (xs.min(), ys.min(), xs.max(), ys.max())
    seen = MONSTER[raw['glyphs']].copy()
    seen[player[1], player[0]] = False
    d = distances(spec.grid, spec.start)
    stats = dict(start_wand=int(d[spec.wand[1], spec.wand[0]]),
                 start_stairs=int(d[spec.stairs[1], spec.stairs[0]]),
                 monster_seen=bool(seen.any()),
                 size=f'{spec.grid.shape[1]}×{spec.grid.shape[0]}')
    stats['race'] = spec.race
    return render(full, box), render(raw['glyphs'], box), stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--out', default='runs/viz/maps.html')
    args = parser.parse_args()
    sections = []
    for family, knobs in ROWS:
        cards = []
        for seed in range(100_000_000, 100_000_000 + args.seeds):   # evaluation seeds, never trained on
            full, view, s = snapshot(family, knobs, seed)
            cards.append(f'''<figure><img src="data:image/png;base64,{full}"><img class="view" src="data:image/png;base64,{view}">
<figcaption>seed {seed} · {s["size"]} · start→różdżka {s["start_wand"]} · start→schody {s["start_stairs"]} ·
potwór widoczny na starcie: {"tak" if s["monster_seen"] else "nie"}<br>
przewaga: {s["race"]:+} tury</figcaption></figure>''')
        title = f'{family} — ' + ', '.join(f'{k}={v}' for k, v in knobs.items())
        sections.append(f'<section><h2>{title}</h2><div class="row">{"".join(cards)}</div></section>')
        print(title, flush=True)
    html = f'''<!doctype html><html lang="pl"><head><meta charset="utf-8"><title>Podgląd map</title><style>
body{{background:#14161a;color:#d8dade;font:14px system-ui;margin:24px}}
h1{{font-size:20px}} h2{{font-size:16px;margin:28px 0 8px;color:#f0c674}}
.row{{display:flex;flex-wrap:wrap;gap:18px}} figure{{margin:0;background:#1d2026;padding:10px;border-radius:8px}}
img{{display:block;image-rendering:pixelated;margin-bottom:6px}} img.view{{opacity:.9}}
figcaption{{font-size:12px;color:#9aa0a8;max-width:520px}} .ok{{color:#8fd18f}} .no{{color:#e88}}
</style></head><body><h1>Podgląd generowanych map</h1>
<p>Przewaga = ile tur zostaje nam po dojściu do różdżki, podniesieniu jej i strzale, zanim minotaur stanie obok (0,8 × (jego droga do różdżki − 1) − (nasza droga + 2); minotaur jest o 25% szybszy). W peek nasza droga obejmuje zaglądanie do pokoi po kolei; przy kilku minotaurach liczona dla najbliższego. Każda karta: u góry pełna mapa (tak, jak zbudował ją NetHack, z różdżką i potworem), pod nią to, co agent widzi w pierwszym kroku.</p>
{"".join(sections)}</body></html>'''
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding='utf-8')
    print(out)


if __name__ == '__main__':
    main()
