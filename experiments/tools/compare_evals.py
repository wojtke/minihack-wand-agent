"""Compare evaluations: win rate per level for several variants, each averaged over its training seeds.

    python tools/compare_evals.py "alone=runs/generalization/all-s*/eval.json" "planning=runs/planning/all-s*-model.json"

Every argument is name=files (wildcards allowed; one file per training seed). A cell is the mean win rate in
percent over the seeds and, in brackets, the lowest and the highest seed. "difference" compares each variant
with the first one: the mean over seeds present in both, for the levels both have, with a 95% interval from
resampling whole games (paired by level and game seed), so it covers the luck of the games, not of the training.
--json writes the numbers for figures.
"""
# // START GENAI — Claude, 24.12.2026
import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np

GROUPS = {   # rows below the single levels
    'Easy-Pro': ('Easy', 'Medium', 'Hard', 'Pro'),
    'mirrored': ('EasyMirror', 'MediumMirror', 'HardMirror'),
    'new maps': ('Arena', 'ArenaPillars', 'Ring', 'Ring3', 'River', 'River3', 'Peek4', 'Peek6', 'Horde2', 'Horde3'),
}


def seed_of(path):
    """The training seed in a path like .../all-s2/eval.json or all-s2-model.json."""
    found = re.findall(r'-s(\d+)', str(path))
    return int(found[-1]) if found else 0


def read(pattern):
    """{training seed: {level: {game seed: won}}}"""
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f'No files match {pattern}')
    out = {}
    for path in files:
        levels = json.loads(Path(path).read_text())['levels']
        out[seed_of(path)] = {level: {e['seed']: bool(e['success']) for e in row['episodes']} for level, row in levels.items()}
    if len(out) < len(files):
        raise SystemExit(f'{pattern}: two files of the same training seed')
    return out


def rates(runs, levels):
    """Win rate (%) of every training seed on these levels: each level counts the same."""
    return [100 * np.mean([np.mean(list(run[level].values())) for level in levels]) for run in runs.values()
            if all(level in run for level in levels)]


def difference(first, other, levels, rng, draws=2000):
    """(mean difference in percentage points, low, high) of other - first over the same games."""
    pairs = []   # one array of paired differences per (training seed, level)
    for seed in sorted(set(first) & set(other)):
        for level in levels:
            a, b = first[seed].get(level), other[seed].get(level)
            if a and b:
                common = sorted(set(a) & set(b))
                pairs.append(np.array([float(b[g]) - float(a[g]) for g in common]))
    if not pairs:
        return None
    resampled = np.mean([rng.choice(p, (draws, len(p))).mean(1) for p in pairs], 0)
    return [100 * float(x) for x in (np.mean([p.mean() for p in pairs]), *np.percentile(resampled, (2.5, 97.5)))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('variants', nargs='+', help='name=files')
    p.add_argument('--json', type=Path)
    a = p.parse_args()
    data = {name: read(pattern) for name, _, pattern in (v.partition('=') for v in a.variants)}
    names, rng = list(data), np.random.default_rng(0)
    if len({tuple(sorted(runs)) for runs in data.values()}) > 1:   # the differences below use only the seeds that both have
        print('Not the same training seeds, so the means cannot be compared: ' + '; '.join(f'{name} {sorted(runs)}' for name, runs in data.items()))
    seen = {level for runs in data.values() for run in runs.values() for level in run}
    known = [level for group in GROUPS.values() for level in group]
    levels = [level for level in known if level in seen] + sorted(seen - set(known))
    rows = [(level, [level]) for level in levels]
    rows += [(f'mean {name}', list(group)) for name, group in GROUPS.items() if set(group) <= seen]
    report = {}
    width = max(16, *(len(n) + 2 for n in names))
    print(f'{"":18}' + ''.join(f'{n:>{width}}' for n in names))
    for title, group in rows:
        cells = []
        for name in names:
            values = rates(data[name], group)
            report.setdefault(name, {})[title] = values
            cells.append('-' if not values else f'{np.mean(values):.0f}' + (f' ({min(values):.0f}-{max(values):.0f})' if len(values) > 1 else ''))
        print(f'{title:18}' + ''.join(f'{c:>{width}}' for c in cells))
    if len(names) > 1:
        print(f'\ndifference to {names[0]}, percentage points [95% interval over games, for just these agents: new trainings may differ more]')
        for title, group in rows[len(levels):] or rows:
            cells = []
            for name in names[1:]:
                d = difference(data[names[0]], data[name], group, rng)
                report.setdefault('difference', {}).setdefault(name, {})[title] = d
                cells.append('-' if d is None else f'{d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]')
            print(f'{title:18}' + ''.join(f'{c:>26}' for c in cells))
    if a.json:
        a.json.write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
# // END GENAI
