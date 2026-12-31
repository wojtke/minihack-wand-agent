"""The tables of the report as rows for LaTeX, from the evaluations and logs of the runs.

    python tools/report_tables.py trainings     # games won (%) of every training on every level
    python tools/report_tables.py sides         # new maps with the stairs to the right or to the left of the start
    python tools/report_tables.py trials        # MuZero trials on the new maps: minotaur killed, and what came of it
    python tools/report_tables.py advice        # is the advice of MuZero's search right? (situations of judge_moves.py)
"""
# // START GENAI — Claude, 26.12.2026
import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.compare_evals import GROUPS, read
from wand_agent.maps import map_for

KINDS = dict(all='wszystkie 14 poziomów', easypro='tylko Easy--Pro', noriver='bez River', nopeek='bez Peek')
PARTS = {'Easy-Pro': 'średnia: Easy--Pro', 'new maps': 'średnia: nowe mapy', 'mirrored': None}


def share(games):
    return str(int(100 * np.mean(list(games)) + 0.5 + 1e-9))


def trainings(runs):
    """One row per level, one number per training seed; the levels that a training did not see are in italics."""
    data = {kind: read(str(runs / 'generalization' / f'{kind}-s*' / 'eval.json')) for kind in KINDS}
    unseen = dict(all='mirrored', easypro='mirrored new maps', noriver='mirrored River River3', nopeek='mirrored Peek4 Peek6')
    for part, mean in PARTS.items():
        for level in GROUPS[part]:
            cells = []
            for kind, seeds in data.items():
                numbers = ' & '.join(share(seeds[s][level].values()) for s in sorted(seeds))
                new = part in unseen[kind] or level in unseen[kind].split()
                cells.append(' & '.join(rf'\textit{{{x}}}' for x in numbers.split(' & ')) if new else numbers)
            yield f'{level} & {" & ".join(cells)}'
        if mean:
            yield f'{mean} & ' + ' & '.join(share([np.mean(list(seeds[s][level].values())) for level in GROUPS[part]])
                                            for seeds in data.values() for s in sorted(seeds))


@lru_cache(None)
def to_the_right(level, seed):
    spec = map_for(level, seed)
    return spec.stairs[0] > spec.start[0]


def sides(runs):
    """Every generated map is flipped by chance; as built, its stairs are to the right of the start."""
    for kind in KINDS:
        for seed, levels in sorted(read(str(runs / 'generalization' / f'{kind}-s*' / 'eval.json')).items()):
            won = dict(right=[], left=[])
            for level in GROUPS['new maps']:
                games = dict(right=[], left=[])
                for game, success in levels[level].items():
                    games['right' if to_the_right(level, game) else 'left'].append(success)
                for side in won:
                    won[side].append(np.mean(games[side]))
            yield f'{KINDS[kind]}, ziarno {seed} & {share(won["right"])} & {share(won["left"])}'


def trials(runs):
    """Of the games on the new maps, how many with a killed minotaur? Of these, how many ended on the stairs, how many ran out of time?"""
    for name in ('start', 'none', 'weak', 'self', 'behave', 'target', 'advice', 'loud', 'quiet', 'loud5', 'both', 'advice5', 'pure', 'replay', 'certain', 'rescaled'):
        cells = []
        for path in sorted((runs / 'pilots-eval').glob(f'{name}-s*-0.json')):
            levels = json.loads(path.read_text())['levels']
            games = [game for level in GROUPS['new maps'] for game in levels[level]['episodes']]
            killed = [game for game in games if game['killed']]
            cells.append((len(killed) / len(games), np.mean([game['success'] for game in killed]), np.mean([game['end_status'] == 'ABORTED' for game in killed])))
        if cells:
            span = lambda x: '--'.join(dict.fromkeys((share([min(x)]), share([max(x)]))))
            yield f'{name} ({len(cells)}) & ' + ' & '.join(span(x) for x in zip(*cells))


def advice(runs, simulations=16, loud=0.2):
    """What the search would change (advantages under the policy) against the true worth of the inputs: correlation, weighted by the policy."""
    found = []
    for path in sorted((runs / 'judge').glob('*.json')):
        for row in json.loads(path.read_text())['rows']:
            values = {name: np.array(value, float) for name, value in row['values'].items()}
            own = values['policy'] - np.log(np.exp(values['policy'] - values['policy'].max()).sum()) - values['policy'].max()
            search = next(value for name, value in values.items() if name.startswith('search') and name.endswith(f' {simulations}'))
            truth, chance = np.array(row['values']['real'])[:, ::2].mean(1), np.exp(own)
            a, b = (x - (chance * x).sum() for x in (np.log(np.maximum(search, 1e-12)) - own, truth))
            size, spread = ((chance * x ** 2).sum() ** 0.5 for x in (a, b))
            found.append((size, (chance * a * b).sum() / (size * spread) if min(size, spread) > 1e-9 else 0.0, row['monster'], row['wand']))
    size, right, monster, wand = (np.array(x) for x in zip(*found))
    thirds, far = np.quantile(size, [1 / 3, 2 / 3]), wand & ~monster
    for name, which in (('all', size >= 0), ('quietest third', size < thirds[0]), ('loudest third', size >= thirds[1]), (f'from {loud}', size >= loud),
                        (f'below {loud}', size < loud), ('monster in view', monster), ('monster in view, loud', monster & (size >= loud)),
                        ('wand in hand, no monster in view', far), ('wand in hand, no monster in view, quiet', far & (size < loud))):
        if which.any():
            yield f'{name} ({which.sum()}) & ${right[which].mean():+.2f} \\pm {right[which].std() / which.sum() ** 0.5:.2f}$'
    yield f'sizes at the thirds & {thirds[0]:.2f} and {thirds[1]:.2f}'


TABLES = dict(trainings=trainings, sides=sides, trials=trials, advice=advice)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('table', choices=TABLES)
    p.add_argument('--runs', type=Path, default=Path('runs'))
    a = p.parse_args()
    for row in TABLES[a.table](a.runs):
        print(row, r'\\')


if __name__ == '__main__':
    main()
# // END GENAI
