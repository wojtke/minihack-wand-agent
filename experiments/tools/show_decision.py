"""Draw one decision of the planner: what the agent alone would do, the best plan, and the scores of all plans.

    python tools/show_decision.py --model plan:agent=runs/x/latest.npz,model=runs/models/x.npz --level Ring --seed 300000003 --out runs/figures/decision
    python tools/show_decision.py ... --list          # the decisions of the game with the largest gains
    python tools/show_decision.py ... --decision 4    # another one than the largest gain

Lines are imagined games: the player in the colour of the plan, the minotaur in gray. The minotaur's moves are drawn
from what the model has learned, so they differ between the imagined games.
"""
# // START GENAI — Claude, 24.12.2026
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.report_figures import BASE, BLUE, GRAY, INK, ORANGE, SIGNS, style
from wand_agent import planning
from wand_agent.screen_model import FLOOR, UNKNOWN, WALL, WATER

KEYS = {'en': ('up', 'right', 'down', 'left', 'up right', 'down right', 'down left', 'up left'),
        'pl': ('w górę', 'w prawo', 'w dół', 'w lewo', 'w górę w prawo', 'w dół w prawo', 'w dół w lewo', 'w górę w lewo')}
WORDS = {'en': dict(alone='as the agent', rules='by the rules', wand='to the wand', stairs='to the stairs', square='to square {}', step='step {}', zap='zap {}',
                    lives='alive after {} steps: {:.0f}%', score='mean score of the imagined games', plans='all plans',
                    signs=('player', 'wand', 'minotaur', 'stairs', 'imagined way of the minotaur')),
         'pl': dict(alone='tak jak agent', rules='według reguł', wand='do różdżki', stairs='do schodów', square='na pole {}', step='krok {}', zap='strzał {}',
                    lives='żyje po {} krokach: {:.0f}%', score='średni wynik wyobrażonych gier', plans='wszystkie plany',
                    signs=('gracz', 'różdżka', 'minotaur', 'schody', 'wyobrażona droga minotaura'))}


def describe(plan, scene, lang):
    words = WORDS[lang]
    if plan.kind == planning.AGENT:
        return words['alone']
    if plan.kind == planning.RULES:
        return words['rules']
    if plan.kind == planning.STEP:
        return words['step'].format(KEYS[lang][plan.key])
    if plan.kind == planning.SHOT:
        return words['zap'].format(KEYS[lang][plan.key])
    for name, xs, ys, there in (('wand', scene.ox, scene.oy, scene.present & scene.is_wand), ('stairs', scene.ex, scene.ey, scene.exits)):
        if any(on and (x, y) == plan.target for x, y, on in zip(xs[0], ys[0], there[0])):
            return words[name]
    return words['square'].format(f'({plan.target[0]}, {plan.target[1]})')


class Notebook:
    """Keeps every decision of one game."""

    def __init__(self):
        self.decisions = []

    def __call__(self, players, best, rows, scores, slices, trace):
        (player,), (first, count, row, copies) = players, slices[0]
        plans = [plan for plan, _ in player.scores]
        table = scores[row:row + count * copies].reshape(count, copies)
        paths = [[] for _ in rows]   # per imagined game: (x, y, chance to be alive, monsters as (slot, x, y))
        for going, s, weight in trace:
            for i, r in enumerate(going):
                paths[r].append((int(s.x[i]), int(s.y[i]), float(weight[i]),
                                 [(m, int(s.mx[i, m]), int(s.my[i, m])) for m in np.nonzero(s.alive[i])[0]]))
        chosen = next(k for k, plan in enumerate(plans) if plan is best[0])
        self.decisions.append(dict(scene=player.scene, plans=plans, scores=table, paths=paths, copies=copies, chosen=chosen,
                                   move=player.env.elapsed, gain=float(table[chosen].mean() - table[0].mean())))


def view(axis, d, k, color, title, box):
    """The screen with the imagined games of plan k."""
    from matplotlib.colors import ListedColormap
    s, (x0, y0, x1, y1) = d['scene'], box
    colors = {FLOOR: '#f3f1ec', UNKNOWN: 'white', WALL: '#8d8d8d', WATER: '#a9d3f5'}
    axis.imshow(s.terrain[0], cmap=ListedColormap([colors[c] for c in range(4)]), vmin=0, vmax=3, interpolation='nearest')
    rng = np.random.default_rng(0)
    for path in d['paths'][k * d['copies']:(k + 1) * d['copies']]:
        shift = rng.uniform(-0.22, 0.22, 2)
        line = np.array([(s.x[0], s.y[0])] + [(x, y) for x, y, *_ in path]) + shift
        axis.plot(*line.T, color=color, linewidth=1.3, alpha=0.75)
        for m, on in enumerate(s.alive[0]):
            steps = [(s.mx[0, m], s.my[0, m])] + [(x, y) for *_, monsters in path for i, x, y in monsters if i == m] if on else []
            if len(steps) > 1:
                axis.plot(*(np.array(steps) + shift).T, color=INK, linewidth=0.9, alpha=0.4)
    points = lambda xs, ys, there: [(x, y) for x, y, on in zip(xs[0], ys[0], there[0]) if on]
    things = [(s.x[0], s.y[0])], points(s.ox, s.oy, s.present & s.is_wand), points(s.mx, s.my, s.alive), points(s.ex, s.ey, s.exits)
    for (_, ink, marker, size), places in zip(SIGNS, things):
        axis.plot([x for x, _ in places], [y for _, y in places], marker, color=ink, markersize=size + 1, markeredgecolor='white', markeredgewidth=0.7)
    axis.set_xlim(x0, x1)
    axis.set_ylim(y1, y0)
    axis.set_title(title)
    axis.set_axis_off()


def draw(d, lang, plans=8):
    plt, words = style(), WORDS[lang]
    ys, xs = np.nonzero(d['scene'].terrain[0] != UNKNOWN)
    box = xs.min() - 0.6, ys.min() - 0.6, xs.max() + 0.6, ys.max() + 0.6
    means, chosen = d['scores'].mean(1), d['chosen']
    size = 3.9 / (box[2] - box[0])
    tall = size * (box[3] - box[1])
    height = max(2 * tall + 1.25, 0.24 * plans + 1.2)
    figure = plt.figure(figsize=(6.8, height))
    for row, k in enumerate((0, chosen)):
        paths = d['paths'][k * d['copies']:(k + 1) * d['copies']]
        alive = 100 * np.mean([path[-1][2] for path in paths])
        title = f'{describe(d["plans"][k], d["scene"], lang)}   ({words["lives"].format(max(map(len, paths)), alive)})'
        axis = figure.add_axes([0, (height - (row + 1) * (tall + 0.42)) / height, 3.9 / 6.8, tall / height])
        view(axis, d, k, BLUE if k == 0 else ORANGE, title, box)
    handles = [plt.Line2D([], [], marker=marker, color=ink, markersize=size, linestyle='none') for _, ink, marker, size in SIGNS]
    handles.append(plt.Line2D([], [], color=INK, linewidth=0.9, alpha=0.4))
    figure.legend(handles, words['signs'], loc='lower left', bbox_to_anchor=(0, 0), borderaxespad=0, borderpad=0, ncols=5,
                  handletextpad=0.3, columnspacing=1.0)
    order = [k for k in np.argsort(-means) if k not in (0, chosen)][:plans - 2] + [0, chosen]
    order.sort(key=lambda k: means[k])
    axis = figure.add_axes([5.35 / 6.8, 0.75 / height, 1.4 / 6.8, (height - 1.17) / height])
    for i, k in enumerate(order):
        color = ORANGE if k == chosen else BLUE if k == 0 else BASE
        axis.plot(d['scores'][k], np.full(d['copies'], i), '|', color=color, markersize=6, alpha=0.7)
        axis.plot(means[k], i, 'o', color=color, markersize=6.5, markeredgecolor='white', markeredgewidth=0.8)
    axis.set_yticks(range(len(order)), [describe(d['plans'][k], d['scene'], lang) for k in order])
    axis.tick_params(axis='y', labelcolor=INK)
    axis.set_ylim(-0.6, len(order) - 0.4)
    axis.grid(axis='y', visible=False)
    axis.set_title(words['plans'])
    axis.set_xlabel(words['score'], color=GRAY, loc='right')
    return figure


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True)
    p.add_argument('--level', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--decision', type=int, help='Number of the decision in the game (default: the largest gain)')
    p.add_argument('--list', action='store_true')
    p.add_argument('--lang', choices=('en', 'pl'), default='en')
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    player = planning.load(a.model)
    player.watch = notebook = Notebook()
    result = player.play(a.level, [a.seed])[0]
    order = np.argsort([-d['gain'] for d in notebook.decisions])
    print(f'{a.level} {a.seed}: {"won" if result["success"] else "lost"} after {result["steps"]} moves, {len(order)} decisions')
    for i in order[:12] if a.list else ():
        d = notebook.decisions[i]
        print(f'decision {i} at move {d["move"]}: {d["plans"][d["chosen"]]} +{d["gain"]:.2f} over the agent, '
              f'{len(d["plans"])} plans, {int(d["scene"].alive.sum())} monsters in view')
    if a.out:
        d = notebook.decisions[order[0] if a.decision is None else a.decision]
        a.out.parent.mkdir(parents=True, exist_ok=True)
        figure = draw(d, a.lang)
        for kind in ('pdf', 'png'):
            figure.savefig(f'{a.out}.{kind}')
        print(f'{a.out}.pdf, .png')


if __name__ == '__main__':
    main()
# // END GENAI
