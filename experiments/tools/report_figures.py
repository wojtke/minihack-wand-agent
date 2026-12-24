"""Figures of the final report, drawn from the results in runs/ (see tools/make_queue.py for the jobs that write them).

    python tools/report_figures.py --out runs/figures            # every figure whose results exist
    python tools/report_figures.py --out runs/figures planning race

A dot or a line is the mean over the training seeds, a thin line or band the range from the worst to the best seed.
Evaluation figures count greedy games on the official evaluation seeds; learning curves count training games.
"""
# // START GENAI — Claude, 24.12.2026
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.compare_evals import GROUPS, rates, read, seed_of

INK, GRAY, GRID, BASE = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'
KINDS = (('all', 'all 14 levels', BLUE), ('easypro', 'only Easy–Pro', ORANGE),
         ('noriver', 'without River', AQUA), ('nopeek', 'without Peek', YELLOW))
LEVELS = [level for group in ('Easy-Pro', 'new maps', 'mirrored') for level in GROUPS[group]]


def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': ['Helvetica Neue', 'Arial', 'DejaVu Sans'], 'font.size': 9, 'axes.titlesize': 9.5, 'axes.titleweight': 'bold',
        'axes.titlelocation': 'left', 'text.color': INK, 'axes.labelcolor': GRAY, 'xtick.color': GRAY, 'ytick.color': GRAY,
        'axes.edgecolor': BASE, 'axes.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'xtick.major.size': 0, 'ytick.major.size': 0,
        'legend.frameon': False, 'legend.fontsize': 8.5, 'legend.labelcolor': GRAY, 'lines.linewidth': 1.8, 'pdf.fonttype': 42,
        'figure.dpi': 150, 'savefig.bbox': 'tight', 'savefig.facecolor': 'white'})
    return plt


def found(pattern):
    """The evaluations that match, or {} when there are none yet."""
    try:
        return read(str(pattern))
    except SystemExit:
        return {}


def percent(axis, which='y'):
    getattr(axis, f'set_{which}lim')(-2, 102)
    getattr(axis, f'set_{which}ticks')([0, 25, 50, 75, 100], ['0%', '25%', '50%', '75%', '100%'])


def line(axis, x, runs, color, label, marker='o'):
    """runs: one list of values per training seed."""
    values = np.array(runs, float)
    axis.fill_between(x, np.nanmin(values, 0), np.nanmax(values, 0), color=color, alpha=0.15, linewidth=0)
    axis.plot(x, np.nanmean(values, 0), color=color, label=label, marker=marker, markersize=5, markeredgecolor='white', markeredgewidth=0.8)


# --- the figures; each returns None as long as its results are missing ----------------------------------

def learning(plt, runs):
    """Win share in training games of the 12 runs."""
    curves = defaultdict(dict)   # kind -> training seed -> {group: values per million moves}
    for kind, _, _ in KINDS:
        for folder in sorted((runs / 'generalization').glob(f'{kind}-s*')):
            curves[kind][seed_of(folder)] = shares(folder / 'episodes.jsonl')
    if not any(curves.values()):
        return None
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for axis, (group, title) in zip(axes, (('Easy-Pro', 'Easy, Medium, Hard, Pro'), ('new maps', 'the ten new kinds of maps'))):
        for kind, label, color in KINDS:
            series = [c[group] for c in curves[kind].values() if group in c]
            if series:
                length = min(map(len, series))
                line(axis, np.arange(length) + 0.5, [s[:length] for s in series], color, label, marker=None)
        axis.set_title(title)
        axis.set_xlabel('million moves')
        axis.set_xlim(left=0)
        percent(axis)
    axes[0].set_ylabel('games won in training')
    axes[1].legend(*axes[0].get_legend_handles_labels(), loc='upper left', bbox_to_anchor=(1.01, 1.0))
    return figure


def shares(path, block=1_000_000):
    """{group of levels: win share per block of moves}: the mean over the levels that were trained."""
    count = defaultdict(lambda: np.zeros(2))
    with path.open() as file:
        for text in file:
            try:
                row = json.loads(text)
            except json.JSONDecodeError:   # the last line of a run in progress
                continue
            count[row['level'], row['global_step'] // block] += row['success'], 1
    blocks = max((b for _, b in count), default=0)   # the last block is not complete
    out = {}
    for group in ('Easy-Pro', 'new maps'):
        levels = [level for level in GROUPS[group] if any((level, b) in count for b in range(blocks))]
        if levels and blocks:
            table = np.array([[count[l, b][0] / count[l, b][1] if (l, b) in count else np.nan for b in range(blocks)] for l in levels])
            out[group] = (100 * np.nanmean(table, 0)).tolist()
    return out


def planning(plt, runs, kind='all'):
    """One row per level: the agent alone, with the rule, with imagined games, with copies of the real game."""
    players = (('none', 'agent alone', BLUE, 'o'), ('rule', 'rule: walk to the wand, then to the stairs', AQUA, 'o'),
               ('model', 'planning in the learned model', ORANGE, 'o'), ('real', 'planning in copies of the real game', INK, '|'))
    data = {name: found(runs / ('real' if name == 'real' else 'planning') / f'{kind}-s*-{name}.json') for name, *_ in players}
    if not data['none'] or not data['model']:
        return None
    levels = [level for level in LEVELS if all(level in run for run in data['none'].values())]
    figure, axis = plt.subplots(figsize=(6.6, 0.27 * len(levels) + 0.9))
    where = {}
    for i, level in enumerate(levels):   # a gap between the groups of levels
        where[level] = -i - 0.6 * sum(level not in GROUPS[g] and i > max(map(levels.index, set(GROUPS[g]) & set(levels)), default=99)
                                      for g in GROUPS)
    for name, label, color, marker in players:
        rows = [(where[level], rates(data[name], [level])) for level in levels if data[name]]
        rows = [(y, r) for y, r in rows if r]
        if rows:
            axis.hlines([y for y, _ in rows], [min(r) for _, r in rows], [max(r) for _, r in rows], color=color, linewidth=1.2, alpha=0.5)
            axis.plot([np.mean(r) for _, r in rows], [y for y, _ in rows], marker, color=color, label=label, markersize=11 if marker == '|' else 7,
                      markeredgecolor=color if marker == '|' else 'white', markeredgewidth=2 if marker == '|' else 0.8)
    axis.set_yticks(list(where.values()), list(where))
    axis.tick_params(axis='y', labelcolor=INK)
    axis.grid(axis='y', visible=False)
    axis.set_xlabel('games won')
    percent(axis, 'x')
    axis.legend(loc='lower center', bbox_to_anchor=(0.45, 1.0), ncols=2)
    return figure


def more(plt, runs):
    """What does more processor time bring: ordinary training, learning from the planner, or MuZero?"""
    # The first row is the plain agent, as in the other rows; planning/...-none.json also breaks loops.
    rows = (('after 30M moves', 'generalization/all-s*/eval.json', 'planning/all-s*-model.json'),
            ('30M more moves of the same training', 'more/all-s*/eval.json', None),
            ('learning from the planner', 'apprentice-eval/all-s*-alone.json', 'apprentice-eval/all-s*-planning.json'),
            ('MuZero, 10M moves', 'muzero-eval/all-s*-0.json', 'muzero-eval/all-s*-16.json'))
    data = [(label, *(found(runs / f) if f else {} for f in files)) for label, *files in rows]
    data = [row for row in data if row[1]]
    if len(data) < 2:
        return None
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 0.36 * len(data) + 1.0), sharey=True)
    for axis, (group, title) in zip(axes, (('Easy-Pro', 'Easy, Medium, Hard, Pro'), ('new maps', 'the ten new kinds of maps'))):
        for k, (color, label) in enumerate(((BLUE, 'without looking ahead'), (ORANGE, 'with planning (MuZero: with its search)')), 1):
            points = [(-i, rates(row[k], GROUPS[group])) for i, row in enumerate(data) if row[k]]
            axis.hlines([y for y, _ in points], [min(r) for _, r in points], [max(r) for _, r in points], color=color, linewidth=1.2, alpha=0.5)
            axis.plot([np.mean(r) for _, r in points], [y for y, _ in points], 'o', color=color, label=label, markersize=7,
                      markeredgecolor='white', markeredgewidth=0.8)
        axis.set_title(title)
        axis.set_yticks([-i for i in range(len(data))], [row[0] for row in data])
        axis.tick_params(axis='y', labelcolor=INK)
        axis.grid(axis='y', visible=False)
        axis.set_ylim(0.5 - len(data), 0.5)
        axis.set_xlabel('games won')
        percent(axis, 'x')
    figure.legend(*axes[0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, 0.98), ncols=2)
    return figure


def study(axis, runs, xs, files, levels, color, label):
    """One line: the mean win rate on `levels` for every x; files: x -> evaluations, one per training seed."""
    data = {x: found(files(x)) for x in xs}
    seeds = sorted(set.intersection(*(set(d) for d in data.values()))) if all(data.values()) else []
    if not seeds:
        return False
    line(axis, range(len(xs)), [[rates({s: data[x][s]}, levels)[0] for x in xs] for s in seeds], color, label)
    return True


def imagination(plt, runs):
    """How many imagined games, and how far ahead?"""
    levels = ['Pro', 'Arena', 'Ring', 'River', 'Peek4', 'Peek6', 'Horde2']
    usual = runs / 'planning' / 'all-s*-model.json'
    figure, axes = plt.subplots(1, 2, figsize=(5.6, 2.5), sharey=True)
    drawn = False
    for axis, name, xs, normal, title in ((axes[0], 'copies', (1, 4, 16), 4, 'imagined games per plan'),
                                          (axes[1], 'horizon', (5, 15, 30, 60), 30, 'steps looked ahead')):
        files = lambda x: usual if x == normal else runs / 'study-imagination' / f'all-s*-{name}{x}.json'
        drawn |= study(axis, runs, xs, files, levels, ORANGE, 'planning')
        alone = [rates({s: r}, levels)[0] for s, r in found(runs / 'planning' / 'all-s*-none.json').items()]
        if alone:
            axis.axhline(np.mean(alone), color=BLUE, linewidth=1.4)
            axis.annotate('agent alone', (0, np.mean(alone)), xytext=(2, -11), textcoords='offset points', color=GRAY, fontsize=8.5)
        axis.set_xticks(range(len(xs)), xs)
        axis.set_xlabel(title)
        percent(axis)
    axes[0].set_ylabel('games won, mean of 7 levels')
    return figure if drawn else None


def lessons(plt, runs):
    """How much does the model have to know?"""
    levels = ['Pro', 'Arena', 'Ring', 'River', 'Peek4', 'Peek6', 'Horde2']
    figure, axis = plt.subplots(figsize=(3.2, 2.5))
    files = lambda x: runs / 'planning' / 'all-s*-model.json' if x == '1M' else runs / 'study-lessons' / f'all-s*-{x}.json'
    if not study(axis, runs, ('10k', '100k', '1M'), files, levels, ORANGE, 'planning'):
        return None
    alone = [rates({s: r}, levels)[0] for s, r in found(runs / 'planning' / 'all-s*-none.json').items()]
    axis.axhline(np.mean(alone), color=BLUE, linewidth=1.4)
    axis.annotate('agent alone', (0, np.mean(alone)), xytext=(2, -11), textcoords='offset points', color=GRAY, fontsize=8.5)
    axis.set_xticks(range(3), ('10 000', '100 000', '1 000 000'))
    axis.set_xlabel('moves from which the model was learned')
    axis.set_ylabel('games won, mean of 7 levels')
    percent(axis)
    return figure


def race(plt, runs):
    """Arena: who reaches the wand first?"""
    starts = range(-2, 5)
    figure, axis = plt.subplots(figsize=(4.4, 2.6))
    drawn = False
    for name, label, color in (('none', 'agent alone', BLUE), ('model', 'planning', ORANGE), ('rule', 'rule', AQUA)):
        data = found(runs / 'study-race' / f'all-s*-{name}.json')
        if data:
            line(axis, list(starts), [[rates({s: r}, [f'Arena:race={x}'])[0] for x in starts] for s, r in data.items()], color, label)
            drawn = True
    axis.set_xticks(list(starts), [f'{x:+d}' if x else '0' for x in starts])
    axis.set_xlabel('steps by which the player is closer to the wand than the minotaur')
    axis.set_ylabel('games won')
    percent(axis)
    axis.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0))
    return figure if drawn else None


def maps(plt, runs):
    """How many different maps does an agent need?"""
    counts = ('10', '100', '1000', 'all')
    files = lambda x: runs / 'generalization' / (f'maps{x}-s*' if x != 'all' else 'all-s*') / 'eval.json'
    figure, axis = plt.subplots(figsize=(4.4, 2.6))
    drawn = [study(axis, runs, counts, files, GROUPS[group], color, label) for group, label, color in
             (('Easy-Pro', 'Easy–Pro', BLUE), ('new maps', 'new kinds of maps', ORANGE))]
    axis.set_xticks(range(4), ('10', '100', '1000', 'whole pool'))
    axis.set_xlabel('training maps per level')
    axis.set_ylabel('games won on maps never seen')
    percent(axis)
    axis.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0))
    return figure if any(drawn) else None


def judges(plt, runs):
    """Which model knows what one key press leads to?"""
    files = sorted((runs / 'judge').glob('*.json'))
    if not files:
        return None
    found_, order = defaultdict(list), []
    for path in files:
        for name, v in json.loads(path.read_text())['summary']['all'].items():
            label = judge_label(name)
            order += [label] if label not in order else []
            found_[label].append(v['correlation'])
    order.sort(key=lambda name: np.mean(found_[name]))
    figure, axis = plt.subplots(figsize=(5.2, 0.3 * len(order) + 0.6))
    means = [np.mean(found_[name]) for name in order]
    axis.barh(range(len(order)), means, height=0.55, color=[BASE if name.startswith('copies') else BLUE for name in order])
    for i, m in enumerate(means):
        axis.annotate(f'{m:.2f}', (max(m, 0), i), xytext=(4, 0), textcoords='offset points', va='center', color=GRAY, fontsize=8.5)
    axis.axvline(0, color=BASE, linewidth=0.8)
    axis.set_yticks(range(len(order)), order)
    axis.tick_params(axis='y', labelcolor=INK)
    axis.grid(axis='y', visible=False)
    axis.set_xlim(min(0, *means) * 1.2, 1)
    axis.set_xlabel('correlation with the true worth of the 11 inputs')
    return figure


def judge_label(name):
    """The same name for the judges of every agent: 'latent all-s1, 1 step' -> 'MuZero, 1 step'."""
    kind, _, rest = name.partition(' ')
    detail = rest.partition(', ')[2]
    return {'policy': "the agent's own network", 'real': 'copies of the real game', 'screen': 'learned screen model',
            'latent': f'MuZero, {detail}', 'search': f'MuZero, search with {detail} simulations'}[kind]


FIGURES = dict(learning=learning, planning=planning, more=more, imagination=imagination, lessons=lessons, race=race, maps=maps, judges=judges)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('names', nargs='*', choices=[[], *FIGURES], help=f'Default: all of {", ".join(FIGURES)}')
    p.add_argument('--runs', type=Path, default=Path('runs'))
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    plt = style()
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.names or FIGURES:
        figure = FIGURES[name](plt, a.runs)
        if figure is None:
            print(f'{name}: no results yet')
            continue
        for kind in ('pdf', 'png'):
            figure.savefig(a.out / f'{name}.{kind}')
        print(f'{name}: {a.out / name}.pdf, .png')
        plt.close('all')


if __name__ == '__main__':
    main()
# // END GENAI
