"""Evaluates checkpoints of runs while they train, for learning curves on all 14 levels.

Every `every` million steps the first checkpoint at or after that point is evaluated greedily on
`games` test seeds per level (checkpoint-evals/step-*.json); once a run has finished, its latest.npz
is evaluated on `final` games per level (eval.json). Finished evaluations are skipped, so the
script can be restarted. It exits when every run has finished and everything is evaluated.
    python tools/eval_while_training.py RUN_DIR [RUN_DIR ...] [--every 5] [--games 100] [--final 200]
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from wand_agent.native import ALL_LEVELS


def pending(run, every, total):
    """(checkpoint, output, games) still to evaluate for one run, oldest first."""
    steps = sorted(int(re.search(r'step-(\d+)', p.name).group(1)) for p in run.glob('step-*.npz'))
    for m in range(every, total + 1, every):
        after = [s for s in steps if s >= m * 1_000_000]
        if after and after[0] < (m + every / 2) * 1_000_000:
            out = run / 'checkpoint-evals' / f'step-{after[0]:09d}.json'
            if not out.exists():
                yield run / f'step-{after[0]:09d}.npz', out, None
    summary = run / 'summary.json'
    if summary.exists() and not (run / 'eval.json').exists():
        yield run / 'latest.npz', run / 'eval.json', 'final'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+', type=Path)
    p.add_argument('--every', type=int, default=5)
    p.add_argument('--total', type=int, default=30)
    p.add_argument('--games', type=int, default=100)
    p.add_argument('--final', type=int, default=200)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    while True:
        todo = [job for run in a.runs for job in pending(run, a.every, a.total)]
        if not todo:
            if all((run / 'summary.json').exists() for run in a.runs):
                print('DONE', time.strftime('%H:%M'), flush=True)
                return
            time.sleep(60)
            continue
        model, out, kind = todo[0]
        out.parent.mkdir(exist_ok=True)
        games = a.final if kind == 'final' else a.games
        started = time.monotonic()
        temporary = out.with_suffix('.tmp.json')
        subprocess.run([sys.executable, '-m', 'wand_agent.evaluate', '--model', str(model), '--games', str(games),
                        '--workers', str(a.workers), '--levels', *ALL_LEVELS, '--out', str(temporary)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        temporary.replace(out)
        levels = json.loads(out.read_text())['levels']
        wins = ' '.join(f"{lv}={levels[lv]['wins']}" for lv in ALL_LEVELS)
        print(f'{time.strftime("%H:%M")} {model} ({games}/level, {time.monotonic() - started:.0f}s): {wins}',
              flush=True)


if __name__ == '__main__':
    main()
