"""The tables of the report as rows for LaTeX, from the evaluations and logs of the runs.

    python tools/report_tables.py trainings     # games won (%) of every training on every level
    python tools/report_tables.py sides         # new maps with the stairs to the right or to the left of the start
"""
# // START GENAI — Claude, 26.12.2026
import argparse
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


TABLES = dict(trainings=trainings, sides=sides)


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
