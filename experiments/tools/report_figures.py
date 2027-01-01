"""Figures of the final report, drawn from the results in runs/ (see tools/make_queue.py for the jobs that write them).

    python tools/report_figures.py --out runs/figures            # every figure whose results exist
    python tools/report_figures.py --out runs/figures planning race
    python tools/report_figures.py --out runs/figures --lang pl   # Polish labels

A dot or a line is the mean over the training seeds, a thin line or band the range from the worst to the best seed.
Evaluation figures count greedy games on the official evaluation seeds; learning curves count training games.
"""
# // START GENAI — Claude, 24.12.2026
import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.compare_evals import GROUPS, rates, read, seed_of
from tools.make_queue import STUDY

INK, GRAY, GRID, BASE = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'
KINDS = (('all', 'all 14 levels', BLUE), ('easypro', 'only Easy–Pro', ORANGE),
         ('noriver', 'without River', AQUA), ('nopeek', 'without Peek', YELLOW))
LEVELS = [level for group in ('Easy-Pro', 'new maps', 'mirrored') for level in GROUPS[group]]
LANGUAGE = 'en'
POLISH = {
    '… without going round in circles': '… bez chodzenia w kółko',
    '… a simple rule: to the wand, then to the stairs': '… prosta reguła: po różdżkę, potem do schodów',
    '… rules with the learned model': '… reguły z wyuczonym modelem',
    '… the fight solved exactly in the model': '… walka rozwiązana dokładnie w modelu',
    '… whole walks compared as well': '… a przy szukaniu porównywanie tras',
    'rules with the learned model': 'reguły z wyuczonym modelem',
    'exact play in the learned model': 'dokładne rozwiązanie w modelu',
    'trained on Easy–Pro': 'trening na Easy–Pro',
    'trained on all 14 levels': 'trening na 14 poziomach',
    '10k': '10 tys.', '100k': '100 tys.', '1M': '1 mln',
    'ordinary training (PPO)': 'zwykły trening (PPO)', 'learning from the planner, two rounds': 'uczenie się od planisty, dwa obiegi',
    'ten new kinds of maps': 'dziesięć nowych rodzajów map', '250k': '250 tys.', '500k': '500 tys.', '750k': '750 tys.', 'moves': 'kroki',
    'its planner': 'jego planista',
    'turns looked ahead': 'tury w przód',
    'all 14 levels': 'wszystkie 14 poziomów', 'only Easy–Pro': 'tylko Easy–Pro', 'without River': 'bez River', 'without Peek': 'bez Peek',
    'the ten new kinds of maps': 'dziesięć nowych rodzajów map', 'seed': 'ziarno', 'million moves': 'mln kroków', 'games won': 'wygrane gry',
    'games won in training': 'wygrane gry w treningu', 'agent alone': 'sam agent', 'agent alone, no circles': 'agent bez pętli', 'planning': 'planowanie', 'rule': 'reguła',
    'rule: walk to the wand, then to the stairs': 'reguła: idź do różdżki, potem do schodów',
    'planning in the learned model': 'planowanie w wyuczonym modelu', 'planning in copies of the real game': 'planowanie w kopiach prawdziwej gry',
    'after 30M moves': 'po 30 mln kroków', '30M more moves of the same training': 'kolejne 30 mln kroków treningu',
    'learning from the planner': 'uczenie się od planisty', 'MuZero, 10M moves': 'MuZero, 10 mln kroków',
    'without looking ahead': 'bez patrzenia w przód', 'with planning (MuZero: with its search)': 'z planowaniem (MuZero: z przeszukiwaniem)',
    'imagined games per plan': 'wyobrażone gry na plan', 'steps looked ahead': 'kroki w przód',
    'games won, mean of 6 new maps': 'wygrane gry, średnia z 6 nowych map', 'games won, mean of 14 levels': 'wygrane gry, średnia z 14 poziomów',
    'control: PPO alone': 'kontrola: samo PPO', 'weak target': 'słaby cel', 'imitates itself': 'naśladuje siebie', 'search only plays': 'tylko gra',
    'search only teaches': 'tylko cel', 'only the difference': 'tylko różnica', 'search plays and teaches': 'gra i cel',
    '… only when it is loud': '… tylko głośne rady', '… only when it is quiet': '… tylko ciche rady', '… loud, 5 times as strong': '… głośne, 5 razy silniej',
    '… 5 times as strong': '… 5 razy silniej', 'as published': 'jak w oryginale', '… with a memory of games': '… z pamięcią gier', '… and no reward for being unsure': '… bez premii za niepewność', '… and rescaled values': '… i z rozciąganiem wartości', 'before': 'na starcie',
    'moves from which the model was learned': 'kroki, z których uczono model',
    'spare turns of the player in the race to the wand': 'zapas tur gracza w wyścigu do różdżki',
    'Easy–Pro': 'Easy–Pro', 'new kinds of maps': 'nowe rodzaje map', 'training maps per level': 'mapy treningowe na poziom',
    'maps from its training': 'mapy z jego treningu', 'maps never seen': 'nowe mapy', 'no limit': 'bez limitu', "the agent's own network": 'sama sieć agenta',
    'copies of the real game': 'kopie prawdziwej gry', 'learned screen model': 'wyuczony model ekranu', '1 step': '1 krok',
    'rollout': 'dalsza gra w modelu', 'search with': 'przeszukiwanie,', 'simulations': 'symulacji',
    'correlation with the true worth of the 11 inputs': 'korelacja z prawdziwą wartością 11 wejść',
    'won: minotaur killed': 'wygrana: minotaur zabity', 'won without a kill': 'wygrana bez zabicia',
    'killed by the minotaur': 'zabity przez minotaura', 'killed by the own ray': 'zabity własnym promieniem', 'out of moves': 'limit kroków',
    'rule in the source of the game': 'reguła w kodzie gry', 'real games': 'prawdziwe gry', 'learned model': 'wyuczony model',
    'squares to the minotaur': 'pola do minotaura', 'a zap in its direction kills it': 'strzał w jego stronę go zabija',
    'squares per turn': 'pola na turę', 'moves of the awake minotaur': 'ruch obudzonego minotaura',
    'critic of the agent': 'krytyk agenta', 'imagined games in the learned model': 'wyobrażone gry w wyuczonym modelu',
    'error of the forecast with a minotaur near (rewards still to come)': 'błąd prognozy, gdy minotaur jest blisko (suma przyszłych nagród)',
    'with the wand in hand': 'z różdżką w ręku', 'the best move: a step': 'najlepszy ruch: krok', 'a zap': 'strzał', 'without the wand: the race to it': 'bez różdżki: wyścig do niej',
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
    """The evaluations that match, or {} when there are none yet. Two files of one training seed are an error, not a gap in the figure."""
    return read(str(pattern)) if glob.glob(str(pattern)) else {}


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
    """Win share in training games, one line per training: a mean would hide that some of them get stuck."""
    curves = defaultdict(dict)   # kind -> training seed -> {group: values per million moves}
    for kind, _, _ in KINDS:
        for folder in sorted((runs / 'generalization').glob(f'{kind}-s?')):
            curves[kind][seed_of(folder)] = shares(folder / 'episodes.jsonl')
    if not any(curves.values()):
        return None
    kinds = [kind for kind in KINDS if any('new maps' in c for c in curves[kind[0]].values())]
    figure, axes = plt.subplots(1, len(kinds), figsize=(6.6, 2.3), sharey=True, squeeze=False, gridspec_kw=dict(wspace=0.08))
    for axis, (kind, label, color) in zip(axes[0], kinds):
        for seed, c in sorted(curves[kind].items()):
            y = c.get('new maps', [])
            axis.plot(np.arange(len(y)) + 0.5, y, color=color, linewidth=1.6)
            if len(y) and y[-1] < 70:   # name the ones that fell behind
                axis.annotate(f'{say("seed")} {seed}', (len(y) - 0.5, y[-1]), xytext=(0, 4), textcoords='offset points', ha='right', fontsize=8.5, color=INK)
        axis.set_title(say(label))
        axis.set_xlabel(say('million moves'))
        axis.set_xlim(0, 30)
        axis.set_xticks((0, 10, 20))   # 30 would touch the 0 of the next one
        percent(axis)
    axes[0][0].set_ylabel(say('games won in training'))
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


# The players, each with one thing more than the one before (make_queue.py: Queue.ladder): label, colour, its evaluations.
LADDER = dict(alone=('agent alone', BLUE, 'generalization/{}-s?/eval.json'),
              none=('… without going round in circles', BLUE, 'ladder/{}-s?-none.json'),
              rule=('… a simple rule: to the wand, then to the stairs', AQUA, 'ladder/{}-s?-rule.json'),
              rules=('… rules with the learned model', YELLOW, 'ladder/{}-s?-rules.json'),
              fight=('… the fight solved exactly in the model', ORANGE, 'ladder/{}-s?-fight.json'),
              solver=('… whole walks compared as well', ORANGE, 'planning/{}-s?-solver.json'))


def named(name):
    """What a player of the ladder is called in the other figures, where not everything below it is shown."""
    return dict(none='agent alone, no circles', solver='exact play in the learned model').get(name) or LADDER[name][0].removeprefix('… ')


AGENTS = (('easypro', 'trained on Easy–Pro'), ('all', 'trained on all 14 levels'))
SIX = [level for level in STUDY.split() if level != 'Pro']   # new kinds of maps


def dots(axis, points, color, label=None, marker='o'):
    """points: (y, one value per training seed); a dot for the mean, a thin line from the worst to the best seed."""
    points = [(y, r) for y, r in points if r]
    if points:
        axis.hlines([y for y, _ in points], [min(r) for _, r in points], [max(r) for _, r in points], color=color, linewidth=1.2, alpha=0.5)
        axis.plot([np.mean(r) for _, r in points], [y for y, _ in points], marker, color=color, label=label, markersize=7,
                  markeredgecolor='white', markeredgewidth=0.8)


def player(runs, name, kind):
    return found(runs / LADDER[name][2].format(kind))


def ladder(plt, runs):
    """What does every part of the planner add? Mean over the ten new kinds of maps, for both kinds of agents."""
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 0.3 * len(LADDER) + 0.7), sharey=True, gridspec_kw=dict(wspace=0.12))
    drawn = False
    for axis, (kind, title) in zip(axes, AGENTS):
        for y, (name, (_, color, _)) in enumerate(LADDER.items()):
            data = player(runs, name, kind)
            if data:
                values, drawn = rates(data, GROUPS['new maps']), True
                dots(axis, [(-y, values)], color)
                axis.annotate(f'{np.mean(values):.0f}%', (max(values), -y), xytext=(6, 0), textcoords='offset points', va='center', fontsize=8.5, color=INK)
        axis.set_title(say(title))
        axis.set_yticks([-y for y in range(len(LADDER))], [say(label) for label, *_ in LADDER.values()])
        axis.tick_params(axis='y', labelcolor=INK)
        axis.grid(axis='y', visible=False)
        axis.set_ylim(0.5 - len(LADDER), 0.5)
        axis.set_xlabel(say('games won'))
        percent(axis, 'x')
        axis.set_xlim(-2, 112)
    return figure if drawn else None


def planning(plt, runs):
    """One row per level: the agent alone, rules with the learned model, exact play in it."""
    players = 'alone', 'rules', 'solver'
    if not any(player(runs, 'solver', kind) for kind, _ in AGENTS):
        return None
    where, y = {}, 0
    for group in ('Easy-Pro', 'new maps', 'mirrored'):   # a gap between the groups of levels
        for level in GROUPS[group]:
            where[level] = y
            y -= 1
        y -= 0.6
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 0.25 * len(where) + 0.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    for axis, (kind, title) in zip(axes, AGENTS):
        for name in players:
            data = player(runs, name, kind)
            dots(axis, [(where[level], rates(data, [level])) for level in where if data and all(level in run for run in data.values())],
                 LADDER[name][1], say(named(name)))
        axis.set_title(say(title))
        axis.set_yticks(list(where.values()), list(where))
        axis.tick_params(axis='y', labelcolor=INK)
        axis.grid(axis='y', visible=False)
        axis.set_xlabel(say('games won'))
        percent(axis, 'x')
    figure.legend(*axes[1].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, 0.95), ncols=3)
    return figure


ENDINGS = (('won: minotaur killed', '#00806a'), ('won without a kill', '#7fd9c6'),   # won in colour, lost in grays
           ('killed by the minotaur', '#5b5b5b'), ('killed by the own ray', '#9a9a9a'), ('out of moves', '#d6d6d6'))


def ending(game):
    """Which of ENDINGS is this evaluation game? (index)"""
    if game['success']:
        return 0 if game['killed'] else 1
    return 4 if game['end_status'] != 'DEATH' else 3 if 'ray' in game.get('killer', '') else 2


def endings(plt, runs):
    """How the games on the new maps end, and how long the won ones take. (The evaluations of the trainings do not say how a game ended.)"""
    players = 'none', 'rules', 'solver'
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 1.5), sharey=True, gridspec_kw=dict(wspace=0.38))
    drawn = False
    for axis, (kind, title) in zip(axes, AGENTS):
        for y, name in enumerate(players):
            files = sorted(runs.glob(LADDER[name][2].format(kind)))
            games = [g for f in files for level, row in json.loads(f.read_text())['levels'].items() if level in GROUPS['new maps'] for g in row['episodes']]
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
        axis.set_title(say(title))
        axis.set_yticks([-y for y in range(len(players))], [say(named(name)) for name in players])
        axis.tick_params(axis='y', labelcolor=INK)
        axis.grid(visible=False)
        axis.spines['bottom'].set_visible(False)
        axis.set_xticks([])
        axis.set_xlim(0, 100)
    legend = {label: handle for axis in axes for handle, label in zip(*axis.get_legend_handles_labels())}
    figure.legend(legend.values(), legend, loc='upper center', bbox_to_anchor=(0.5, 0.08), ncols=3)
    return figure if drawn else None


def more(plt, runs):
    """Can the agent take over what its planner does? The agent alone after more and more moves (log scale): two rounds of lessons from the
    planner against ordinary training, all from the same agent, which knows only Easy-Pro. PPO is two trainings: 1M moves, and 20M or more.
    Before each round of lessons the planner's model learns from 1M moves of its own; they count, and the network stays the same meanwhile."""
    start, quarters = 'generalization/easypro-s?/eval.json', ((0.25, '250k'), (0.5, '500k'), (0.75, '750k'))
    ways = (('learning from the planner, two rounds', AQUA,
             {0: start, 1: start, **{1 + x: f'apprentice-curve/easypro-s?-keep-{n}.json' for x, n in quarters},
              **dict.fromkeys((2, 3), 'apprentice-eval/easypro-s?-keep-alone.json'),
              **{3 + x: f'apprentice-curve/easypro-s?-second-{n}.json' for x, n in quarters}, 4: 'apprentice-eval/easypro-s?-second-alone.json'}),
            ('ordinary training (PPO)', BLUE, {0: start, **{x: f'control-curve/easypro-s?-{n}.json' for x, n in quarters}, 1: 'control/easypro-s?/eval.json'}),
            (None, BLUE, {**{x: f'control20-curve/easypro-s?-{x}m.json' for x in (2, 5, 10)}, 20: 'control20/easypro-s?/eval.json',
                          40: 'control40/easypro-s?/eval.json'}))
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True, gridspec_kw=dict(wspace=0.08))
    drawn, place = False, lambda x: np.log2(x) if x else -3.2   # 0 has no place on a log scale: it stands a little to the left
    for axis, (title, group) in zip(axes, (('ten new kinds of maps', GROUPS['new maps']), ('Easy–Pro', GROUPS['Easy-Pro']))):
        for label, color, files in ways:
            data = {x: found(runs / name) for x, name in files.items()}
            data = {x: d for x, d in data.items() if d}
            seeds = sorted(set.intersection(*map(set, data.values()))) if len(data) > 1 else []
            if seeds:
                line(axis, [place(x) for x in data], [[rates({s: d[s]}, group)[0] for d in data.values()] for s in seeds], color, label and say(label))
                drawn = True
        axis.set_title(say(title))
        ticks = (0, 0.25, 0.5, 1, 2, 5, 10, 20, 40)
        axis.set_xticks([place(x) for x in ticks], [f'{x:g}'.replace('.', ',' if LANGUAGE == 'pl' else '.') for x in ticks])
        axis.set_xlabel(say('million moves'))
        percent(axis, 'y')
    planner = rates(found(runs / LADDER['solver'][2].format('easypro')), GROUPS['new maps'])
    if planner:
        axes[0].axhline(np.mean(planner), color=ORANGE, linewidth=1.4, linestyle='--')
        axes[0].annotate(say('its planner'), (place(0), np.mean(planner)), xytext=(0, 3), textcoords='offset points', fontsize=8, color=INK)
    axes[0].set_ylabel(say('games won'))
    axes[1].legend(loc='lower right')
    return figure if drawn else None


def study(axis, xs, files, levels, color, label):
    """One line: the mean win rate on `levels` for every x; files: x -> evaluations, one per training seed."""
    data = {x: found(files(x)) for x in xs}
    seeds = sorted(set.intersection(*(set(d) for d in data.values()))) if all(data.values()) else []
    if seeds:
        line(axis, range(len(xs)), [[rates({s: data[x][s]}, levels)[0] for x in xs] for s in seeds], color, say(label))
    return bool(seeds)


def lessons(plt, runs):
    """How much must the model know, and what is it worth to look further ahead?"""
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True, gridspec_kw=dict(wspace=0.08))
    moves, turns = ('0k', '10k', '100k', '1000k'), (1, 2, 4, 8, 16, 32, 100)
    drawn = [study(axes[0], moves, lambda x: runs / 'study-lessons' / f'easypro-s?-{name}-{x}.json', SIX, LADDER[name][1], named(name))
             for name in ('rules', 'solver')]
    deep = lambda x: runs / 'study-lessons' / 'easypro-s?-solver-1000k.json' if x == 100 else runs / 'study-depth' / f'easypro-s?-depth{x}.json'
    drawn.append(study(axes[1], turns, deep, SIX, ORANGE, named('solver')))
    if not any(drawn):
        return None
    alone = rates(player(runs, 'alone', 'easypro'), SIX)
    for axis, ticks, title in ((axes[0], ('0', say('10k'), say('100k'), say('1M')), 'moves from which the model was learned'), (axes[1], turns, 'turns looked ahead')):
        axis.axhline(np.mean(alone), color=BLUE, linewidth=1.4)
        axis.set_xticks(range(len(ticks)), ticks)
        axis.set_xlabel(say(title))
        percent(axis)
    axes[1].annotate(say('agent alone'), (6, np.mean(alone)), xytext=(0, 4), textcoords='offset points', ha='right', color=GRAY, fontsize=8.5)
    axes[0].set_ylabel(say('games won, mean of 6 new maps'))
    figure.legend(*axes[0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, 0.9), ncols=2)
    return figure


def race(plt, runs):
    """Arena: who reaches the wand first?"""
    starts, drawn = range(-2, 5), False
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True, gridspec_kw=dict(wspace=0.08))
    for axis, (kind, title) in zip(axes, AGENTS):
        for name in ('none', 'rules', 'solver'):
            data = found(runs / 'study-race' / f'{kind}-s?-{name}.json')
            if data:
                line(axis, list(starts), [[rates({s: r}, [f'Arena:race={x}'])[0] for x in starts] for s, r in data.items()], LADDER[name][1],
                     say(named(name)))
                drawn = True
        axis.set_title(say(title))
        axis.set_xticks(list(starts), [f'{x:+d}' if x else '0' for x in starts])
        axis.set_xlabel(say('spare turns of the player in the race to the wand'))
        percent(axis)
    axes[0].set_ylabel(say('games won'))
    if drawn:
        figure.legend(*axes[1].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, 0.95), ncols=3)
    return figure if drawn else None


def maps(plt, runs):
    """How many different maps does an agent need? One pair of points per training: a mean would hide the ones that got stuck."""
    counts, drawn = (('10', 10), ('100', 100), ('1000', 1000), ('all', 1000)), False   # without a limit: the first 1000 maps of the pool
    figure, axis = plt.subplots(figsize=(4.8, 2.7))
    for x, (name, known) in enumerate(counts):
        kind = name if name == 'all' else f'maps{name}'
        new = found(runs / 'generalization' / f'{kind}-s?' / 'eval.json')
        own = found(runs / 'known-maps' / f'{kind}-s?-on{known}.json')
        for i, seed in enumerate(sorted(set(new) & set(own))):
            at = x + 0.22 * (i - 1)
            low, high = (rates({seed: data[seed]}, GROUPS['new maps'])[0] for data in (new, own))
            axis.plot([at, at], [low, high], color=BASE, linewidth=1.4, zorder=1)
            for y, color, label in ((high, BLUE, 'maps from its training'), (low, ORANGE, 'maps never seen')):
                axis.plot(at, y, 'o', color=color, markersize=6, markeredgecolor='white', markeredgewidth=0.8, label=None if drawn else say(label))
            drawn = True
    axis.set_xticks(range(len(counts)), [say('no limit') if name == 'all' else name for name, _ in counts])
    axis.set_xlim(-0.5, len(counts) - 0.5)
    axis.grid(False, axis='x')
    axis.set_xlabel(say('training maps per level'))
    axis.set_ylabel(say('games won'))
    percent(axis)
    if drawn:
        axis.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncols=2)
    return figure if drawn else None


TRIALS = dict(none='control: PPO alone', self='imitates itself', behave='search only plays', weak='weak target', target='search only teaches',
              both='search plays and teaches', pure='as published', replay='… with a memory of games', certain='… and no reward for being unsure', rescaled='… and rescaled values', advice='only the difference', advice5='… 5 times as strong',
              loud='… only when it is loud', quiet='… only when it is quiet', loud5='… loud, 5 times as strong')


def trials(plt, runs):
    """MuZero, one change at a time: what is left of 1M moves of PPO when the search plays or teaches?"""
    wins = lambda name: rates(found(runs / 'pilots-eval' / f'{name}-s?-0.json'), GROUPS['Easy-Pro'] + GROUPS['new maps'])
    data = {name: wins(name) for name in TRIALS if wins(name)}
    if 'none' not in data:
        return None
    figure, axis = plt.subplots(figsize=(4.6, 0.27 * len(data) + 0.6))
    axis.axvspan(min(data['none']), max(data['none']), color=GRID, linewidth=0)
    for y, name in enumerate(data):
        dots(axis, [(y, data[name])], GRAY if name == 'none' else BLUE)
    start = wins('start')
    if start:
        axis.axvline(np.mean(start), color=INK, linewidth=1, linestyle='--')
        axis.annotate(say('before'), (np.mean(start), -0.5), xytext=(-4, 0), textcoords='offset points', ha='right', va='top', fontsize=8.5, color=INK)
    axis.set_yticks(range(len(data)), [say(TRIALS[name]) for name in data])
    axis.set_ylim(len(data) - 0.5, -0.6)
    axis.tick_params(axis='y', labelcolor=INK)
    axis.grid(axis='y', visible=False)
    percent(axis, 'x')
    axis.set_xlim(0, 80)
    axis.set_xlabel(say('games won, mean of 14 levels'))
    return figure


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
    files = sorted((runs / 'truth').glob(f'{kind}-s?.json'))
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


def worth(plt, runs, level='ArenaPillars', seed=400_000_003):
    """The exact play of solver.py on one map: from which squares does the player win, and what should they do there?"""
    from matplotlib.colors import LinearSegmentedColormap
    from wand_agent import screen_model as sm
    from wand_agent.maps import FLOOR, WATER, map_for
    from wand_agent.solver import Duel, Physics
    files = sorted((runs / 'models').glob('all-s?.npz')) or sorted((runs / 'dev').glob('model-all-*.npz'))[-1:]   # the newest trial
    if not files:
        return None
    spec = map_for(level, seed)
    h, w = spec.grid.shape
    terrain = np.full((sm.H, sm.W), sm.WALL)
    terrain[1:h + 1, 1:w + 1] = np.where(spec.grid == FLOOR, sm.FLOOR, np.where(spec.grid == WATER, sm.WATER, sm.WALL))
    ways, at = sm.Ways(terrain), lambda place: (place[0] + 1, place[1] + 1)
    wand, stairs, minotaur = at(spec.wand), at(spec.stairs), at(spec.monsters[0][1])
    duel, m = Duel(Physics(sm.ScreenModel.load(files[0])), terrain, ways, (stairs,), wand, more=False), int(ways.index[minotaur[1], minotaur[0]])
    duel.without_wand()
    left, right, top, bottom = ways.x.min() - 1.5, ways.x.max() + 1.5, ways.y.min() - 1.5, ways.y.max() + 1.5
    figure, axes = plt.subplots(2, 1, figsize=(6.6, 2 * 6.2 / (right - left) * (bottom - top) + 0.6), gridspec_kw=dict(hspace=0.14))
    colors = LinearSegmentedColormap.from_list('worth', ['#ffffff', '#dbe9fb', '#a9cdf5', '#74aeec'])
    for axis, armed, title in zip(axes, (True, False), ('with the wand in hand', 'without the wand: the race to it')):
        value = (duel.armed if armed else duel.unarmed)[:, m]
        picture = np.full((sm.H, sm.W), np.nan)
        picture[ways.y, ways.x] = value
        axis.imshow(np.where(terrain == sm.WALL, 1, np.nan), cmap='Greys', vmin=0, vmax=2, interpolation='nearest')
        shown = axis.imshow(picture, cmap=colors, vmin=0, vmax=1, interpolation='nearest')
        steps, zaps = [], []
        for i in range(len(ways.x)):
            if i == m or value[i] < 0.02:
                continue
            what, hit = duel.moves(i, m, 0, armed)
            what[8:16] *= duel.shots(i) * (hit > 0.05)
            best = int(what.argmax())
            if best < 16:
                (steps if best < 8 else zaps).append((ways.x[i], ways.y[i], *sm.MOVES[best % 8]))
        for rows, color in ((steps, INK), (zaps, '#c2410c')):
            if rows:
                x, y, dx, dy = np.array(rows, float).T
                long = 0.62 / np.hypot(dx, dy)
                axis.quiver(x - dx * long / 2, y - dy * long / 2, dx * long, dy * long, color=color, angles='xy', scale_units='xy', scale=1,
                            width=0.0016, headwidth=5, headlength=5, headaxislength=4.4)
        for (name, color, marker, points), place in zip(SIGNS, (at(spec.start), wand, minotaur, stairs)):
            if not armed or name in ('minotaur', 'stairs'):
                axis.plot(*place, marker, color=color, markersize=points, markeredgecolor='white', markeredgewidth=0.8, linestyle='none', label=say(name))
        axis.set_xlim(left, right)
        axis.set_ylim(bottom, top)
        axis.set_title(say(title))
        axis.set_axis_off()
    bar = figure.colorbar(shown, ax=axes, fraction=0.02, pad=0.015, ticks=(0, 0.5, 1))
    bar.ax.set_yticklabels(['0%', '50%', '100%'])
    bar.outline.set_visible(False)
    for color, name in ((INK, 'the best move: a step'), ('#c2410c', 'a zap')):
        axis.plot([], [], marker=r'$\rightarrow$', color=color, markersize=9, linestyle='none', label=say(name))
    figure.legend(*axis.get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.47, 0.035), ncols=6, handletextpad=0.2, columnspacing=1.2)
    return figure


SIGNS = (('player', BLUE, 'o', 6.5), ('wand', ORANGE, '*', 10), ('minotaur', INK, '^', 7), ('stairs', AQUA, 's', 6))

FIGURES = dict(kinds=kinds, worth=worth, learning=learning, ladder=ladder, planning=planning, endings=endings, more=more, lessons=lessons,
               race=race, maps=maps, trials=trials, judges=judges, rules=rules, forecast=forecast)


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
