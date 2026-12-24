"""A page that replays games of the planner and shows what it imagines before it moves.

    python tools/watch_planning.py --model plan:agent=runs/x/latest.npz,model=runs/models/x.npz \
        --games Arena@300000001 River@300000004 --out runs/viz/planning.html [--lang pl]

At every decision the page lists all plans with the scores of their imagined games. Semi-transparent figures
act out the imagined games of the selected plan on the real map: the player and the minotaurs as the learned
model expects them. The file needs no server and no network, like the pages of wand_agent.replay.
"""
# // START GENAI — Claude, 24.12.2026
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.show_decision import Notebook, describe
from wand_agent import planning
from wand_agent.env import AgentEnv
from wand_agent.native import KEYS, text
from wand_agent.trajectory import _Screen
from wand_agent.viz_html import attach_tiles, page, write

GHOSTS = 6    # imagined games per plan that are drawn; the scores are those of all games
WORDS = {
    'en': dict(title='What the agent imagines', won='won after {} moves', lost='lost after {} moves', plans='Plans', move='Move', of='of',
               intro='Before a move the agent tries out several plans in a model of the game that it learned from its own games, and starts the one '
                     'with the best mean score. The transparent figures are imagined.',
               decided='Decision', following='Following the plan', alone='The agent moves by itself', games='imagined games per plan',
               alive='player alive at the end', score='score', chosen='chosen', imagine='show imagined games', play='Play', pause='Pause',
               hint='Click a plan to watch its imagined games. Arrow keys: previous and next move, space: play.'),
    'pl': dict(title='Co wyobraża sobie agent', won='wygrana po {} krokach', lost='przegrana po {} krokach', plans='Plany', move='Krok', of='z',
               intro='Przed ruchem agent sprawdza kilka planów w modelu gry, którego nauczył się z własnych gier, i zaczyna ten, który ma najlepszy '
                     'średni wynik. Półprzezroczyste postacie są wyobrażone.',
               decided='Decyzja', following='Agent wykonuje plan', alone='Agent gra sam', games='wyobrażone gry na plan',
               alive='gracz żyje na końcu', score='wynik', chosen='wybrany', imagine='pokaż wyobrażone gry', play='Odtwórz', pause='Pauza',
               hint='Kliknij plan, żeby zobaczyć jego wyobrażone gry. Strzałki: poprzedni i następny krok, spacja: odtwarzanie.')}

STYLE = """<style>
main { padding: 20px 4vw 40px; } h1 { font-size: 26px; } .sub { font-size: 15px; margin: 6px 0 14px; max-width: 900px; }
.viewer { grid-template-columns: minmax(0, 1fr) 390px; gap: 28px; } @media (max-width: 960px) { .viewer { grid-template-columns: 1fr; } }
.plan { display: grid; grid-template-columns: 136px 1fr 44px; gap: 10px; align-items: center; width: 100%; border: 0; border-left: 3px solid transparent;
  padding: 3px 4px 3px 8px; text-align: left; font-size: 13px; background: none; }
.plan[aria-pressed="true"] { box-shadow: none; background: var(--wash); border-left-color: var(--mark, #8a8f95); }
.plan .v { text-align: right; font-variant-numeric: tabular-nums; color: var(--muted); } .plan b { font-weight: 600; }
.strip { position: relative; height: 16px; } .strip::before { content: ""; position: absolute; left: 0; right: 0; top: 7.5px; border-top: 1px solid var(--line); }
.strip i { position: absolute; top: 3px; width: 1.5px; height: 10px; background: var(--mark, #a5abb1); opacity: .6; }
.strip u { position: absolute; top: 3px; width: 10px; height: 10px; margin-left: -5px; border-radius: 50%; background: var(--mark, #8a8f95); }
.plans { max-height: 520px; overflow: auto; } .says { font-size: 14px; min-height: 42px; margin: 10px 0 8px; } .says b { font-weight: 600; }
.stale { opacity: .45; } .is-chosen { --mark: #e8642a; } .is-agent { --mark: #2a78d6; }
.key { display: flex; gap: 18px; font-size: 13px; color: var(--muted); margin: 0 0 6px 11px; } .key span::before { content: ""; display: inline-block; width: 9px; height: 9px;
  border-radius: 50%; margin-right: 6px; background: var(--mark); }
</style>"""

BODY = """{style}
<h1>{title}</h1>
<p class="sub">{intro}</p>
<div class="tabs" id="tabs"></div>
<div class="viewer">
  <div>
    <div class="board">
      <div class="hud"><span id="name"></span><span id="step"></span><span id="result"></span></div>
      <div class="mapbox" id="box"><canvas id="map"></canvas></div>
      <div class="msg" id="msg"></div>
    </div>
    <div class="controls">
      <button id="back" aria-label="-1">◀</button><button id="play" class="primary">{play}</button><button id="next" aria-label="+1">▶</button>
      <input type="range" id="slider" min="0" value="0" aria-label="{move}">
      <label class="toggle"><input type="checkbox" id="ghosts" checked>{imagine}</label>
    </div>
    <p class="note">{hint}</p>
  </div>
  <div class="side">
    <h3>{plans}</h3>
    <p class="says" id="says"></p>
    <div class="key"><span class="is-chosen" id="key-chosen"></span><span class="is-agent" id="key-agent"></span></div>
    <div class="plans" id="plans"></div>
  </div>
</div>"""

SCRIPT = r"""
const W = DATA.words, $ = id => document.getElementById(id), calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const query = new URLSearchParams(location.search);
let game, t = 0, selected = 0, playing = false, clock = 0, last = 0, cell = 16, wait = 0;
const now = () => game.frames[t], decision = () => now().d === null ? null : game.decisions[now().d];
const COLORS = { chosen: '#ff8a4c', agent: '#6db3ff', other: '#e6e6e6' };
const role = (d, k) => k === d.chosen ? 'chosen' : k === 0 ? 'agent' : 'other';

DATA.games.forEach((g, i) => {
  g._glyphs = [Uint16Array.from(g.map.glyphs)];
  g.map.diffs.forEach((diff, k) => {   // the squares that changed since the last screen: place, glyph, place, glyph ...
    const next = g._glyphs[k].slice();
    for (let j = 0; j < diff.length; j += 2) next[diff[j]] = diff[j + 1];
    g._glyphs.push(next);
  });
  const b = document.createElement('button');
  b.textContent = g.name; b.onclick = () => open(i); $('tabs').appendChild(b);
});
$('key-agent').textContent = DATA.agent; $('key-chosen').textContent = W.chosen;

function open(i, at = 0) {
  game = DATA.games[i]; [...$('tabs').children].forEach((b, k) => b.setAttribute('aria-pressed', k === i));
  $('slider').max = game.frames.length - 1; $('name').textContent = game.name;
  $('result').innerHTML = `<span class="badge ${game.won ? 'b-win' : 'b-death'}">${game.result}</span>`;
  stop(); go(at);
}
function go(k) {
  t = Math.max(0, Math.min(game.frames.length - 1, k)); clock = 0; wait = 0;
  const d = decision(); selected = d ? d.chosen : 0;
  $('slider').value = t; $('step').textContent = `${W.move} ${t + 1} ${W.of} ${game.frames.length}`;
  $('msg').textContent = now().message || ' ';
  list(); draw();
}
function list() {
  const d = decision(), root = $('plans'); root.textContent = '';
  root.classList.toggle('stale', !!d && !now().fresh);
  if (!d) { $('says').textContent = W.alone; return; }
  const p = d.plans[d.chosen];
  $('says').innerHTML = now().fresh ? `<b>${W.decided}: ${p.name}</b><br>${d.copies} ${W.games}` : now().follows ? `${W.following}: <b>${p.name}</b>` : W.alone;
  const place = v => 100 * (Math.max(-1.2, Math.min(1.4, v)) + 1.2) / 2.6;
  d.plans.map((_, k) => k).sort((a, b) => d.plans[b].mean - d.plans[a].mean).forEach(k => {
    const q = d.plans[k], b = document.createElement('button');
    b.className = 'plan is-' + role(d, k); b.setAttribute('aria-pressed', k === selected);
    b.innerHTML = `<span>${k === d.chosen ? `<b>${q.name}</b>` : q.name}</span><span class="strip">` +
      q.scores.map(v => `<i style="left:${place(v)}%"></i>`).join('') + `<u style="left:${place(q.mean)}%"></u></span><span class="v">${q.mean.toFixed(2).replace('.', DATA.comma)}</span>`;
    b.title = `${W.alive}: ${Math.round(100 * q.alive)}%`;
    b.onclick = () => { stop(); selected = k; clock = 0; list(); draw(); };
    root.appendChild(b);
  });
}
function sprite(ctx, char, x, y, alpha) {
  const g = DATA.sprites[char], slot = TILES && TILES.index[g], [x0, y0] = game.box;
  if (slot === undefined || !TILES.ready) return;
  const s = TILES.size; ctx.globalAlpha = alpha;
  ctx.drawImage(TILES.img, (slot % TILES.cols) * s, Math.floor(slot / TILES.cols) * s, s, s, (x - x0) * cell, (y - y0) * cell, cell, cell);
  ctx.globalAlpha = 1;
}
function draw() {
  const [x0, y0, x1, y1] = game.box, w = x1 - x0 + 1, h = y1 - y0 + 1;
  cell = boardCell($('box'), w);
  const ctx = setupCanvas($('map'), w * cell, h * cell);
  drawGlyphs(ctx, game._glyphs[t], game.map.width, game.box, cell);
  const d = decision();
  if (!d || !now().fresh || !$('ghosts').checked) return;
  const plan = d.plans[selected], upto = calm ? 1e9 : clock, mid = v => (v + 0.5) * cell;
  const line = (points, color, shift, alpha, width) => {
    ctx.strokeStyle = color; ctx.globalAlpha = alpha; ctx.lineWidth = width; ctx.lineJoin = 'round'; ctx.beginPath();
    for (let i = 0; i + 1 < points.length && i / 2 <= upto; i += 2) ctx[i ? 'lineTo' : 'moveTo'](mid(points[i] - x0) + shift, mid(points[i + 1] - y0) + shift);
    ctx.stroke(); ctx.globalAlpha = 1;
  };
  if (plan.target) {   // where the plan leads
    ctx.strokeStyle = COLORS[role(d, selected)]; ctx.lineWidth = 2;
    ctx.strokeRect((plan.target[0] - x0) * cell + 1, (plan.target[1] - y0) * cell + 1, cell - 2, cell - 2);
  }
  plan.games.forEach((q, i) => {
    const shift = (i - (plan.games.length - 1) / 2) * cell / 9;
    q.monsters.forEach(m => line(m, '#fff', shift, 0.4, 1.2));
    line(q.player, COLORS[role(d, selected)], shift, 0.95, 2);
  });
  plan.games.forEach(q => {
    const at = points => { const i = Math.min(Math.floor(upto), points.length / 2 - 1); return [points[2 * i], points[2 * i + 1], upto < points.length / 2]; };
    q.monsters.forEach(m => { const [x, y, on] = at(m); if (on || calm) sprite(ctx, 'H', x, y, 0.45); });
    const [x, y] = at(q.player); sprite(ctx, '@', x, y, 0.6);
  });
}
const longest = () => { const d = decision(); return d ? Math.max(...d.plans[selected].games.map(q => q.player.length / 2)) : 0; };
function tick(time) {
  const passed = Math.min(100, time - last); last = time;
  const imagining = decision() && now().fresh && $('ghosts').checked && !calm;
  if (imagining && clock <= longest()) { clock += passed * (playing ? 0.03 : 0.012); draw(); }
  else if (imagining && !playing) { wait += passed; if (wait > 1200) { clock = 0; wait = 0; } }
  else if (playing) { wait += passed; if (wait > (imagining ? 350 : 220)) t + 1 < game.frames.length ? go(t + 1) : stop(); }
  requestAnimationFrame(tick);
}
function stop() { playing = false; $('play').textContent = W.play; }
$('play').onclick = () => { if (playing) return stop(); if (t + 1 >= game.frames.length) go(0); playing = true; clock = 0; $('play').textContent = W.pause; };
$('back').onclick = () => { stop(); go(t - 1); }; $('next').onclick = () => { stop(); go(t + 1); };
$('slider').oninput = e => { stop(); go(+e.target.value); }; $('ghosts').onchange = draw; addEventListener('resize', draw);
addEventListener('keydown', e => { const f = { ArrowLeft: 'back', ArrowRight: 'next', ' ': 'play' }[e.key]; if (f && e.target.id !== 'slider') { e.preventDefault(); $(f).click(); } });
open(+(query.get('game') || 0), +(query.get('t') || 0));
if (TILES) TILES.whenReady(draw);
requestAnimationFrame(tick);
"""


def record(agent, level, seed, lang):
    """Play one game with the planner and keep the screens and everything it imagined."""
    agent.watch = notebook = Notebook()
    env = AgentEnv(level, on_item=agent.on_item, text=agent.text)
    try:
        obs, done, frames = env.reset(seed), False, []
        agent.reset()
        agent.bind(env)
        screen = _Screen(env.raw)
        while not done:
            if frames:
                screen.add(env.raw)
            before, message = len(notebook.decisions), ' '.join(text(env.raw['message']).split())
            action = agent.act(obs)
            fresh = len(notebook.decisions) > before
            frames.append(dict(message=message, key=KEYS[action], fresh=fresh, follows=bool(agent.player.planned),
                               d=len(notebook.decisions) - 1 if notebook.decisions else None))
            obs, _, done, metrics = env.step(action)
    finally:
        env.close()
        agent.watch = None
    shown = np.array(screen.first).reshape(screen.height, screen.width)
    used = np.array([chars != 32 for chars in (np.vectorize(lambda g: screen.legend[int(g)][0])(shown),)])[0]
    cells = {i for diff in screen.diffs for i in diff[::2]} | set(np.flatnonzero(used))
    ys, xs = np.divmod(np.array(sorted(cells)), screen.width)
    box = [int(max(0, xs.min() - 1)), int(max(0, ys.min() - 1)), int(min(screen.width - 1, xs.max() + 1)), int(min(screen.height - 1, ys.max() + 1))]
    words = WORDS[lang]
    return dict(name=f'{level} · {seed}', won=metrics['success'], result=words['won' if metrics['success'] else 'lost'].format(metrics['steps']),
                map=screen.to_dict(), box=box, frames=frames, decisions=[pack(d, lang) for d in notebook.decisions])


def pack(d, lang):
    """A decision of the Notebook for the page: names, scores and at most GHOSTS imagined games per plan."""
    plans, s = [], d['scene']
    start = [int(s.x[0]), int(s.y[0])]
    monsters = {m: [int(s.mx[0, m]), int(s.my[0, m])] for m in np.nonzero(s.alive[0])[0]}
    for k, plan in enumerate(d['plans']):
        paths, games = d['paths'][k * d['copies']:(k + 1) * d['copies']], []
        for path in paths[:GHOSTS]:
            player, others = list(start), {m: list(place) for m, place in monsters.items()}
            for step, (x, y, _, seen) in enumerate(path, 1):
                player += [x, y]
                for m, mx, my in seen:
                    others.setdefault(int(m), [mx, my] * step).extend((mx, my))   # a monster out of sight stands at its guess
            games.append(dict(player=player, monsters=list(others.values())))
        plans.append(dict(name=describe(plan, s, lang), mean=round(float(d['scores'][k].mean()), 3), scores=[round(float(v), 2) for v in d['scores'][k]],
                          alive=round(float(np.mean([path[-1][2] for path in paths])), 2), games=games,
                          target=None if plan.target is None else [int(v) for v in plan.target]))
    return dict(plans=plans, chosen=int(d['chosen']), copies=int(d['copies']))


def build(games, lang):
    words = WORDS[lang]
    data = attach_tiles(dict(games=games, words=words, comma=',' if lang == 'pl' else '.', agent=describe(planning.Plan(planning.AGENT), None, lang)), games)
    data['sprites'] = {chr(char): int(glyph) for glyph, (char, _) in data['legend'].items() if chr(char) in '@H'}
    return page(words['title'], BODY.format(style=STYLE, **words), data, SCRIPT, 'pl')   # the words are already in the right language


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True)
    p.add_argument('--games', nargs='+', required=True, help='LEVEL@SEED ...')
    p.add_argument('--lang', choices=('en', 'pl'), default='en')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    games = []
    for name in a.games:
        level, _, seed = name.partition('@')
        games.append(record(planning.load(a.model), level, int(seed), a.lang))
        print(f'{level} {seed}: {games[-1]["result"]}, {len(games[-1]["decisions"])} decisions', flush=True)
    write(a.out, build(games, a.lang))
    print(f'{a.out} ({a.out.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
# // END GENAI
