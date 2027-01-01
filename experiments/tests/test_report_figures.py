"""tools/report_figures.py draws every figure from made-up results."""
# // START GENAI — Claude, 24.12.2026
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tools import report_figures as figures
from tools import report_tables as tables
from wand_agent.screen_model import ScreenModel


def made_up_results(runs, games=40, seeds=(1, 2, 3)):
    """A results folder with invented numbers, only to test the drawing."""
    rng = np.random.default_rng(0)
    (runs / 'models').mkdir(parents=True)
    ScreenModel().save(runs / 'models' / 'all-s1.npz')

    def evaluation(path, chance, levels=figures.LEVELS):
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = {level: dict(episodes=[dict(seed=i, success=bool(rng.random() < min(0.99, chance + 0.03 * (hash(level) % 7))), steps=int(rng.integers(20, 200)),
                                           killed=bool(rng.random() < 0.8), **[dict(end_status='ABORTED'), dict(end_status='DEATH', killer='minotaur'),
                                                                               dict(end_status='DEATH', killer='death ray')][i % 3]) for i in range(games)])
                for level in levels}
        path.write_text(json.dumps(dict(levels=rows)))
    for s in seeds:
        for kind in 'easypro', 'all':
            for k, name in enumerate(('none', 'rule', 'rules', 'fight', 'solver')):
                evaluation(runs / ('planning' if name == 'solver' else 'ladder') / f'{kind}-s{s}-{name}.json', 0.2 + 0.15 * k)
                if name != 'rule':
                    evaluation(runs / 'study-race' / f'{kind}-s{s}-{name}.json', 0.2 + 0.18 * k, [f'Arena:race={r}' for r in range(-2, 5)])
        for path, chance in {f'control/easypro-s{s}/eval': 0.3, f'control20/easypro-s{s}/eval': 0.8,
                             **{f'apprentice-eval/easypro-s{s}-{name}alone': 0.5 for name in ('', 'keep-', 'second-', '20m-')},
                             **{f'{way}easypro-s{s}-{name}{n}k': 0.1 + n / 2500 for way, name in (('apprentice-curve/', 'keep-'), ('apprentice-curve/', 'second-'), ('control-curve/', ''))
                                for n in (250, 500, 750)},
                             **{f'control20-curve/easypro-s{s}-{n}m': 0.3 + n / 25 for n in (2, 5, 10)},
                             **{f'study-lessons/easypro-s{s}-{name}-{moves}': 0.1 * k for name in ('rules', 'solver') for k, moves in enumerate(('0k', '10k', '100k', '1000k'), 3)},
                             **{f'study-depth/easypro-s{s}-depth{n}': 0.3 + 0.01 * n for n in (1, 2, 4, 8, 16, 32)}}.items():
            evaluation(runs / f'{path}.json', chance)
        for k, name in enumerate(('start', *reversed(figures.TRIALS))):
            evaluation(runs / 'pilots-eval' / f'{name}-s{s}-0.json', 0.1 + 0.04 * k)
        for name, chance in dict(maps10=0.2, maps100=0.4, maps1000=0.6, all=0.7).items():
            evaluation(runs / 'generalization' / f'{name}-s{s}' / 'eval.json', chance)
            evaluation(runs / 'known-maps' / f'{name}-s{s}-on{"1000" if name == "all" else name[4:]}.json', 0.8)
        for kind, _, _ in figures.KINDS:
            folder = runs / 'generalization' / f'{kind}-s{s}'
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / 'episodes.jsonl').open('w') as file:
                for step in range(0, 5_000_000, 10_000):
                    level = str(rng.choice(figures.LEVELS[:14]))
                    file.write(json.dumps(dict(global_step=step, level=level, success=bool(rng.random() < step / 6e6))) + '\n')
                file.write('{"global_step": 50')   # a run in progress
            if not (folder / 'eval.json').exists():
                evaluation(folder / 'eval.json', 0.3)
        for name in 'judge', 'physics', 'truth':
            (runs / name).mkdir(exist_ok=True)
        ray = {k: dict(cases=50, real=float(rng.uniform(0.3, 0.9)), model=0.6, rule=0.6) for k in range(1, 14)}
        (runs / 'physics' / f'all-s{s}.json').write_text(json.dumps(dict(ray=ray, pace={k: dict(cases=900, real=r, model=r, rule=r) for k, r in enumerate((0, .75, .25))})))
        thoughts = [(t, where, float(rng.normal()), float(rng.normal()), 0.5) for t, where in enumerate(('no wand, no monster', 'wand, monster in view'))]
        (runs / 'truth' / f'easypro-s{s}.json').write_text(json.dumps(dict(levels={
            level: dict(games=[dict(thoughts=thoughts), dict(thoughts=thoughts[:1])]) for level in figures.LEVELS})))
        (runs / 'judge' / f'all-s{s}.json').write_text(json.dumps(dict(summary=dict(all={
            name: dict(correlation=c + 0.01 * s) for name, c in
            {'policy': 0.2, 'real': 0.8, f'screen model all-s{s}': 0.6, f'latent all-s{s}, 1 step': 0.1, f'search all-s{s}, 16': -0.05}.items()}))))


class FigureTests(unittest.TestCase):
    def draw(self, runs, out, *names):
        with mock.patch('sys.argv', ['figures', '--runs', str(runs), '--out', str(out), *names]):
            figures.main()
        return {f.name for f in Path(out).iterdir()}

    def test_every_figure_is_drawn_and_missing_results_are_skipped(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.draw(Path(folder, 'runs'), Path(folder, 'none')), {'kinds.pdf', 'kinds.png'})   # needs no results
            made_up_results(Path(folder, 'runs'))
            for language in 'en', 'pl':
                self.assertEqual(self.draw(Path(folder, 'runs'), Path(folder, language), '--lang', language),
                                 {f'{n}.{kind}' for n in figures.FIGURES for kind in ('pdf', 'png')})

    def test_tables(self):
        with tempfile.TemporaryDirectory() as folder:
            runs = Path(folder)
            for kind in tables.KINDS:
                for seed in 1, 2:
                    path = runs / 'generalization' / f'{kind}-s{seed}' / 'eval.json'
                    path.parent.mkdir(parents=True)
                    path.write_text(json.dumps(dict(levels={level: dict(episodes=[
                        dict(seed=s, success=level not in figures.GROUPS['new maps'] or tables.to_the_right(level, s) or (seed == 2 and s % 2 == 0))
                        for s in range(8)]) for level in figures.LEVELS})))
            rows = {row.split(' & ')[0]: row.split(' & ')[1:] for row in tables.trainings(runs)}
            self.assertEqual(rows['Easy'], ['100'] * 8)
            self.assertEqual(rows['River'][4:6], [rf'\textit{{{x}}}' for x in rows['River'][:2]])   # never seen by the third kind of agents
            self.assertEqual([len(r) for r in rows.values()], [8] * (len(figures.LEVELS) + 2))
            self.assertTrue(all(row.split(' & ')[1:] == ['100', '0'] for row in tables.sides(runs) if 'ziarno 1' in row))
            (runs / 'pilots-eval').mkdir()
            ends = [(True, 'TASK_SUCCESSFUL'), (True, 'ABORTED'), (True, 'DEATH'), (True, 'TASK_SUCCESSFUL'), (False, 'DEATH')]
            for seed in 1, 2:
                (runs / 'pilots-eval' / f'none-s{seed}-0.json').write_text(json.dumps(dict(levels={level: dict(episodes=[
                    dict(killed=killed, end_status=end, success=end == 'TASK_SUCCESSFUL') for killed, end in ends[seed - 1:]]) for level in figures.LEVELS})))
            self.assertEqual(list(tables.trials(runs)), ['none (2) & 75--80 & 33--50 & 25--33'])
            (runs / 'judge').mkdir()   # two inputs; the search is right when it changes much and wrong when it changes little
            rows = [dict(monster=big, wand=True, values={'policy': [3.0, 3.0], 'search x, 16': [0.5 + s, 0.5 - s], 'real': [[1.0, 0.0], [0.0, 0.0]]})
                    for s, big in ((0.3, True), (-0.02, False))]
            (runs / 'judge' / 'x.json').write_text(json.dumps(dict(rows=rows)))
            said = dict(row.split(' & ') for row in tables.advice(runs))
            self.assertEqual((said['from 0.2 (1)'], said['below 0.2 (1)']), (r'$+1.00 \pm 0.00$', r'$-1.00 \pm 0.00$'))

    def test_shares_count_complete_blocks_and_every_level_the_same(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'episodes.jsonl')
            rows = [(10, 'Easy', 1)] * 9 + [(10, 'Pro', 0), (1_000_001, 'Easy', 1), (1_000_002, 'Pro', 1), (2_000_001, 'Pro', 1)]
            path.write_text(''.join(json.dumps(dict(global_step=s, level=l, success=bool(w))) + '\n' for s, l, w in rows))
            self.assertEqual(figures.shares(path), {'Easy-Pro': [50.0, 100.0]})


if __name__ == '__main__':
    unittest.main()
# // END GENAI
