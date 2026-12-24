"""Figures of the final report, drawn from the results in runs/ (see tools/make_queue.py for the jobs that write them).

    python tools/report_figures.py --out runs/figures            # every figure whose results exist
    python tools/report_figures.py --out runs/figures planning race
    python tools/report_figures.py --out runs/figures --lang pl   # Polish labels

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
LANGUAGE = 'en'
POLISH = {
    'all 14 levels': 'wszystkie 14 poziomów', 'only Easy–Pro': 'tylko Easy–Pro', 'without River': 'bez River', 'without Peek': 'bez Peek',
    'the ten new kinds of maps': 'dziesięć nowych rodzajów map', 'million moves': 'mln kroków', 'games won': 'wygrane gry',
    'games won in training': 'wygrane gry w treningu', 'agent alone': 'sam agent', 'planning': 'planowanie', 'rule': 'reguła',
    'rule: walk to the wand, then to the stairs': 'reguła: idź do różdżki, potem do schodów',
    'planning in the learned model': 'planowanie w wyuczonym modelu', 'planning in copies of the real game': 'planowanie w kopiach prawdziwej gry',
    'after 30M moves': 'po 30 mln kroków', '30M more moves of the same training': 'kolejne 30 mln kroków treningu',
    'learning from the planner': 'uczenie się od planisty', 'MuZero, 10M moves': 'MuZero, 10 mln kroków',
    'without looking ahead': 'bez patrzenia w przód', 'with planning (MuZero: with its search)': 'z planowaniem (MuZero: z przeszukiwaniem)',
    'imagined games per plan': 'wyobrażone gry na plan', 'steps looked ahead': 'kroki w przód',
    'games won, mean of 7 levels': 'wygrane gry, średnia z 7 poziomów',
    'moves from which the model was learned': 'kroki, z których uczono model',
    'spare turns of the player in the race to the wand': 'zapas tur gracza w wyścigu do różdżki',
    'Easy–Pro': 'Easy–Pro', 'new kinds of maps': 'nowe rodzaje map', 'whole pool': 'cała pula', 'training maps per level': 'mapy treningowe na poziom',
    'games won on maps never seen': 'wygrane gry na nowych mapach', "the agent's own network": 'sama sieć agenta',
    'copies of the real game': 'kopie prawdziwej gry', 'learned screen model': 'wyuczony model ekranu', '1 step': '1 krok',
    'rollout': 'gra do końca', 'search with': 'przeszukiwanie,', 'simulations': 'symulacji',
    'correlation with the true worth of the 11 inputs': 'korelacja z prawdziwą wartością 11 wejść',
    'won: minotaur killed': 'wygrana: minotaur zabity', 'won without a kill': 'wygrana bez zabicia',
    'killed by the minotaur': 'zabity przez minotaura', 'killed by the own ray': 'zabity własnym promieniem', 'out of moves': 'limit kroków',
    'rule in the source of the game': 'reguła w kodzie gry', 'real games': 'prawdziwe gry', 'learned model': 'wyuczony model',
    'squares to the minotaur': 'pola do minotaura', 'a zap in its direction kills it': 'zap w jego stronę go zabija',
    'squares per turn': 'pola na turę', 'moves of the awake minotaur': 'ruch obudzonego minotaura',
    'critic of the agent': 'krytyk agenta', 'imagined games in the learned model': 'wyobrażone gry w wyuczonym modelu',
    'error of the forecast with a minotaur near (rewards still to come)': 'błąd prognozy, gdy minotaur jest blisko (suma przyszłych nagród)',
    'moves to win': 'kroki do\nwygranej', 'player': 'gracz', 'wand': 'różdżka', 'minotaur': 'minotaur', 'stairs': 'schody', 'wall': 'ściana', 'water': 'woda'}


def say(text):
    return POLISH[text] if LANGUAGE == 'pl' else text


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
    for axis, (group, title) in zip(axes, (('Easy-Pro', 'Easy, Medium, Hard, Pro'), ('new maps', say('the ten new kinds of maps')))):
        for kind, label, color in KINDS:
            series = [c[group] for c in curves[kind].values() if group in c]
            if series:
                length = min(map(len, series))
                line(axis, np.arange(length) + 0.5, [s[:length] for s in series], color, say(label), marker=None)
        axis.set_title(title)
        axis.set_xlabel(say('million moves'))
        axis.set_xlim(left=0)
        percent(axis)
    axes[0].set_ylabel(say('games won in training'))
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
            axis.plot([np.mean(r) for _, r in rows], [y for y, _ in rows], marker, color=color, label=say(label), markersize=11 if marker == '|' else 7,
                      markeredgecolor=color if marker == '|' else 'white', markeredgewidth=2 if marker == '|' else 0.8)
    axis.set_yticks(list(where.values()), list(where))
    axis.tick_params(axis='y', labelcolor=INK)
    axis.grid(axis='y', visible=False)
    axis.set_xlabel(say('games won'))
    percent(axis, 'x')
    axis.legend(loc='lower center', bbox_to_anchor=(0.45, 1.0), ncols=2)
    return figure


ENDINGS = (('won: minotaur killed', '#00806a'), ('won without a kill', '#7fd9c6'),   # won in colour, lost in grays
           ('killed by the minotaur', '#5b5b5b'), ('killed by the own ray', '#9a9a9a'), ('out of moves', '#d6d6d6'))


def ending(game):
    """Which of ENDINGS is this evaluation game? (index)"""
    if game['success']:
        return 0 if game['killed'] else 1
    return 4 if game['end_status'] != 'DEATH' else 3 if 'ray' in game.get('killer', '') else 2


def endings(plt, runs, kind='all'):
    """How the games end, with and without planning, and how long the won ones take."""
    players = (('none', 'agent alone'), ('rule', 'rule'), ('model', 'planning'))
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 1.5), sharey=True, gridspec_kw=dict(wspace=0.38))
    drawn = False
    for axis, (group, title) in zip(axes, (('Easy-Pro', 'Easy, Medium, Hard, Pro'), ('new maps', say('the ten new kinds of maps')))):
        for y, (name, _) in enumerate(players):
            files = sorted((runs / 'planning').glob(f'{kind}-s*-{name}.json'))
            games = [g for f in files for level, row in json.loads(f.read_text())['levels'].items() if level in GROUPS[group] for g in row['episodes']]
            if not games:
                continue
            share, left, drawn = 100 * np.bincount([ending(g) for g in games], minlength=len(ENDINGS)) / len(games), 0, True
            for k, (label, color) in enumerate(ENDINGS):
                axis.barh(-y, share[k], left=left, height=0.62, color=color, edgecolor='white', linewidth=1, label=say(label))
                if share[k] >= 9:
                    axis.annotate(f'{share[k]:.0f}', (left + share[k] / 2, -y), ha='center', va='center', fontsize=8,
                                  color='white' if k in (0, 2) else INK)
                left += share[k]
            moves = np.median([g['steps'] for g in games if g['success']] or [np.nan])
            axis.annotate(f'{moves:.0f}', (103, -y), va='center', fontsize=8.5, color=INK, annotation_clip=False)
        axis.annotate(say('moves to win'), (103, 0.5), va='bottom', fontsize=8, color=GRAY, annotation_clip=False)
        axis.set_title(title)
        axis.set_yticks([-y for y in range(len(players))], [say(label) for _, label in players])
        axis.tick_params(axis='y', labelcolor=INK)
        axis.grid(visible=False)
        axis.spines['bottom'].set_visible(False)
        axis.set_xticks([])
        axis.set_xlim(0, 100)
    legend = {label: handle for axis in axes for handle, label in zip(*axis.get_legend_handles_labels())}
    figure.legend(legend.values(), legend, loc='upper center', bbox_to_anchor=(0.5, 0.08), ncols=3)
    return figure if drawn else None


def more(plt, runs):
    """What does more processor time bring: ordinary training, learning from the planner, or MuZero?"""
    # The first row is the plain agent, as in the other rows; planning/...-none.json also breaks loops.
    rows = (('after 30M moves', 'generalization/all-s*/eval.json', 'planning/all-s*-model.json'),
            ('30M more moves of the same training', 'more/all-s*/eval.json', None),
            ('learning from the planner', 'apprentice-eval/all-s*-alone.json', 'apprentice-eval/all-s*-planning.json'),
            ('MuZero, 10M moves', 'muzero-eval/all-s*-0.json', 'muzero-eval/all-s*-16.json'))
    data = [(say(label), *(found(runs / f) if f else {} for f in files)) for label, *files in rows]
    data = [row for row in data if row[1]]
    if len(data) < 2:
        return None
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 0.36 * len(data) + 1.0), sharey=True)
    for axis, (group, title) in zip(axes, (('Easy-Pro', 'Easy, Medium, Hard, Pro'), ('new maps', say('the ten new kinds of maps')))):
        for k, (color, label) in enumerate(((BLUE, 'without looking ahead'), (ORANGE, 'with planning (MuZero: with its search)')), 1):
            points = [(-i, rates(row[k], GROUPS[group])) for i, row in enumerate(data) if row[k]]
            axis.hlines([y for y, _ in points], [min(r) for _, r in points], [max(r) for _, r in points], color=color, linewidth=1.2, alpha=0.5)
            axis.plot([np.mean(r) for _, r in points], [y for y, _ in points], 'o', color=color, label=say(label), markersize=7,
                      markeredgecolor='white', markeredgewidth=0.8)
        axis.set_title(title)
        axis.set_yticks([-i for i in range(len(data))], [row[0] for row in data])
        axis.tick_params(axis='y', labelcolor=INK)
        axis.grid(axis='y', visible=False)
        axis.set_ylim(0.5 - len(data), 0.5)
        axis.set_xlabel(say('games won'))
        percent(axis, 'x')
    figure.legend(*axes[0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, 0.98), ncols=2)
    return figure


def study(axis, runs, xs, files, levels, color, label):
    """One line: the mean win rate on `levels` for every x; files: x -> evaluations, one per training seed."""
    data = {x: found(files(x)) for x in xs}
    seeds = sorted(set.intersection(*(set(d) for d in data.values()))) if all(data.values()) else []
    if not seeds:
        return False
    line(axis, range(len(xs)), [[rates({s: data[x][s]}, levels)[0] for x in xs] for s in seeds], color, say(label))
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
            axis.annotate(say('agent alone'), (0, np.mean(alone)), xytext=(2, -11), textcoords='offset points', color=GRAY, fontsize=8.5)
        axis.set_xticks(range(len(xs)), xs)
        axis.set_xlabel(say(title))
        percent(axis)
    axes[0].set_ylabel(say('games won, mean of 7 levels'))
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
    axis.annotate(say('agent alone'), (0, np.mean(alone)), xytext=(2, -11), textcoords='offset points', color=GRAY, fontsize=8.5)
    axis.set_xticks(range(3), ('10 000', '100 000', '1 000 000'))
    axis.set_xlabel(say('moves from which the model was learned'))
    axis.set_ylabel(say('games won, mean of 7 levels'))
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
            line(axis, list(starts), [[rates({s: r}, [f'Arena:race={x}'])[0] for x in starts] for s, r in data.items()], color, say(label))
            drawn = True
    axis.set_xticks(list(starts), [f'{x:+d}' if x else '0' for x in starts])
    axis.set_xlabel(say('spare turns of the player in the race to the wand'))
    axis.set_ylabel(say('games won'))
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
    axis.set_xticks(range(4), ('10', '100', '1000', say('whole pool')))
    axis.set_xlabel(say('training maps per level'))
    axis.set_ylabel(say('games won on maps never seen'))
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
    axis.barh(range(len(order)), means, height=0.55, color=[BASE if name == say('copies of the real game') else BLUE for name in order])
    for i, m in enumerate(means):
        axis.annotate(f'{m:.2f}'.replace('.', ',' if LANGUAGE == 'pl' else '.'), (max(m, 0), i), xytext=(4, 0), textcoords='offset points', va='center', color=GRAY, fontsize=8.5)
    axis.axvline(0, color=BASE, linewidth=0.8)
    axis.set_yticks(range(len(order)), order)
    axis.tick_params(axis='y', labelcolor=INK)
    axis.grid(axis='y', visible=False)
    axis.set_xlim(min(0, *means) * 1.2, 1)
    axis.set_xlabel(say('correlation with the true worth of the 11 inputs'))
    return figure


def judge_label(name):
    """The same name for the judges of every agent: 'latent all-s1, 1 step' -> 'MuZero, 1 step'."""
    kind, _, rest = name.partition(' ')
    detail = rest.partition(', ')[2]
    if kind == 'latent':
        return f'MuZero, {say(detail)}'
    if kind == 'search':
        return f'MuZero, {say("search with")} {detail} {say("simulations")}'
    return say({'policy': "the agent's own network", 'real': 'copies of the real game', 'screen': 'learned screen model'}[kind])


def rules(plt, runs):
    """What the model has learned about the ray and the minotaur, next to real games and the source of NetHack (tools/check_physics.py)."""
    files = sorted((runs / 'physics').glob('*.json'))
    if not files:
        return None
    data = [json.loads(f.read_text()) for f in files]
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 2.3), sharey=True, gridspec_kw=dict(width_ratios=(13, 4), wspace=0.1))
    for axis, name, title, label in ((axes[0], 'ray', 'a zap in its direction kills it', 'squares to the minotaur'),
                                     (axes[1], 'pace', 'moves of the awake minotaur', 'squares per turn')):
        xs = sorted({int(k) for d in data for k in d[name]})
        rows = {x: [d[name][str(x)] for d in data if str(x) in d[name]] for x in xs}
        cases = {x: np.array([r['cases'] for r in rows[x]], float) for x in xs}
        mean = lambda key: [100 * np.average([r[key] for r in rows[x]], weights=cases[x]) for x in xs]
        real, error = np.array(mean('real')), [100 * 1.96 * np.sqrt(max(p * (1 - p), 0.01) / cases[x].sum()) for x, p in zip(xs, np.array(mean('real')) / 100)]
        axis.plot(xs, mean('rule'), '_', color=BASE, markersize=17, markeredgewidth=5, label=say('rule in the source of the game'))
        axis.errorbar(xs, real, error, fmt='o', color=INK, markersize=4, linewidth=1, label=say('real games'))
        axis.plot(xs, mean('model'), 'o', color=ORANGE, markersize=6, markerfacecolor='none', markeredgewidth=1.6, label=say('learned model'))
        axis.set_title(say(title))
        axis.set_xlabel(say(label))
        axis.set_xticks(xs)
        axis.set_xlim(min(xs) - 0.7, max(xs) + 0.7)
        axis.grid(axis='x', visible=False)
        percent(axis)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.98), ncols=3, handlelength=1.2)
    return figure


def forecast(plt, runs, kind='easypro'):
    """Who knows better how the game will go on: the agent's critic or the imagined games (tools/check_imagination.py)?"""
    files = sorted((runs / 'truth').glob(f'{kind}-s*.json'))
    if not files:
        return None
    error = defaultdict(list)   # level -> per training seed: error of the imagination, of the critic
    for path in files:
        for level, row in json.loads(path.read_text())['levels'].items():
            games = [np.array([t[2:] for t in g['thoughts'] if 'no monster' not in t[1]]) for g in row['games']]
            squares = [((g[:, :2] - g[:, 2:]) ** 2).mean(0) for g in games if len(g)]   # every game counts the same
            if squares:
                error[level].append(np.sqrt(np.mean(squares, 0)))
    levels = [level for level in LEVELS if level in error]
    figure, axis = plt.subplots(figsize=(6.6, 0.27 * len(levels) + 0.9))
    where = {level: -i - 0.6 * sum(level not in GROUPS[g] and i > max(map(levels.index, set(GROUPS[g]) & set(levels)), default=99) for g in GROUPS)
             for i, level in enumerate(levels)}
    for k, label, color in ((1, 'critic of the agent', BLUE), (0, 'imagined games in the learned model', ORANGE)):
        rows = [(where[level], [e[k] for e in error[level]]) for level in levels]
        axis.hlines([y for y, _ in rows], [min(r) for _, r in rows], [max(r) for _, r in rows], color=color, linewidth=1.2, alpha=0.5)
        axis.plot([np.mean(r) for _, r in rows], [y for y, _ in rows], 'o', color=color, label=say(label), markersize=7, markeredgecolor='white', markeredgewidth=0.8)
    axis.set_yticks(list(where.values()), list(where))
    axis.tick_params(axis='y', labelcolor=INK)
    axis.grid(axis='y', visible=False)
    axis.set_xlim(left=0)
    if LANGUAGE == 'pl':
        axis.xaxis.set_major_formatter(lambda x, _: f'{x:.2f}'.replace('.', ','))
    axis.set_xlabel(say('error of the forecast with a minotaur near (rewards still to come)'))
    axis.legend(loc='lower center', bbox_to_anchor=(0.45, 1.0), ncols=2)
    return figure


def kinds(plt, runs, seed=400_000_000):
    """One map of every new kind, drawn from the generator (no results needed)."""
    from matplotlib.colors import ListedColormap
    from wand_agent.maps import FLOOR, MAP_LEVELS, WATER, map_for
    specs = {level: map_for(level, seed) for level in MAP_LEVELS}
    rows = [list(specs.items())[i:i + 2] for i in range(0, len(specs), 2)]
    size, title, column = 0.066, 0.3, 3.4   # inches: one square, the space for a title, the second column
    heights = [size * (2 + max(spec.grid.shape[0] for _, spec in row)) + title for row in rows]
    width, height = 6.6, sum(heights) + title
    figure = plt.figure(figsize=(width, height))
    for (level, spec), k in ((item, 2 * i + j) for i, row in enumerate(rows) for j, item in enumerate(row)):
        h, w = np.array(spec.grid.shape) + 2
        top = height - title - sum(heights[:k // 2]) - title
        axis = figure.add_axes([k % 2 * column / width, (top - size * h) / height, size * w / width, size * h / height])
        open_ = np.pad((spec.grid == FLOOR) | (spec.grid == WATER), 1)
        near = np.zeros_like(open_)   # the game draws walls on the stone next to floor
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                near |= np.roll(open_, (dy, dx), (0, 1))
        picture = np.where(open_, 0, np.where(near, 2, 3))
        picture[1:-1, 1:-1][spec.grid == WATER] = 1
        axis.imshow(picture, cmap=ListedColormap(['#f3f1ec', '#a9d3f5', '#8d8d8d', 'white']), vmin=0, vmax=3, interpolation='nearest')
        for (name, color, marker, points), places in zip(SIGNS, ([spec.start], [spec.wand], [place for _, place in spec.monsters], [spec.stairs])):
            axis.plot([x + 1 for x, _ in places], [y + 1 for _, y in places], marker, color=color, markersize=points, label=say(name),
                      markeredgecolor='white', markeredgewidth=0.6, linestyle='none')
        axis.set_title(level)
        axis.set_axis_off()
    figure.legend(*axis.get_legend_handles_labels(), loc='upper left', bbox_to_anchor=(0, 1), borderaxespad=0, borderpad=0, ncols=4)
    return figure


SIGNS = (('player', BLUE, 'o', 6.5), ('wand', ORANGE, '*', 10), ('minotaur', INK, '^', 7), ('stairs', AQUA, 's', 6))

FIGURES = dict(kinds=kinds, learning=learning, planning=planning, endings=endings, more=more, imagination=imagination, lessons=lessons,
               race=race, maps=maps, judges=judges, rules=rules, forecast=forecast)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('names', nargs='*', choices=[[], *FIGURES], help=f'Default: all of {", ".join(FIGURES)}')
    p.add_argument('--runs', type=Path, default=Path('runs'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--lang', choices=('en', 'pl'), default='en')
    a = p.parse_args()
    global LANGUAGE
    LANGUAGE = a.lang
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
