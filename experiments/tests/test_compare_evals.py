"""The comparison table must average seeds, pair games and report intervals correctly."""
# // START GENAI — Claude, 24.12.2026
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

spec = importlib.util.spec_from_file_location('compare_evals', Path(__file__).parents[1] / 'tools' / 'compare_evals.py')
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def write(path, wins):
    """wins: {level: list of 0/1 for game seeds 0, 1, ...}"""
    levels = {level: dict(episodes=[dict(seed=i, success=bool(w)) for i, w in enumerate(row)]) for level, row in wins.items()}
    Path(path).write_text(json.dumps(dict(levels=levels)))


class CompareTests(unittest.TestCase):
    def test_rates_and_paired_difference(self):
        with tempfile.TemporaryDirectory() as folder:
            write(f'{folder}/all-s1-none.json', dict(Arena=[0, 0, 1, 1], Ring=[0, 0, 0, 0]))
            write(f'{folder}/all-s2-none.json', dict(Arena=[1, 1, 1, 1], Ring=[0, 0, 0, 0]))
            write(f'{folder}/all-s1-model.json', dict(Arena=[1, 0, 1, 1], Ring=[1, 1, 0, 0]))
            write(f'{folder}/all-s2-model.json', dict(Arena=[1, 1, 1, 1], Ring=[1, 1, 0, 0]))
            none, model = compare.read(f'{folder}/all-s*-none.json'), compare.read(f'{folder}/all-s*-model.json')
        self.assertEqual(sorted(none), [1, 2])
        self.assertEqual(compare.rates(none, ['Arena']), [50, 100])
        self.assertEqual(compare.rates(model, ['Arena', 'Ring']), [62.5, 75])
        mean, low, high = compare.difference(none, model, ['Arena', 'Ring'], np.random.default_rng(0))
        self.assertAlmostEqual(mean, (25 + 50 + 0 + 50) / 4)
        self.assertTrue(low < mean < high)
        same = compare.difference(none, none, ['Arena', 'Ring'], np.random.default_rng(0))
        self.assertEqual(same, [0, 0, 0])

    def test_a_game_played_alike_by_three_agents_counts_once(self):
        rng = np.random.default_rng(1)
        a, b = ({'Arena': {g: bool(w) for g, w in enumerate(rng.random(200) < share)}} for share in (0.4, 0.6))
        width = lambda seeds: np.diff(compare.difference({s: a for s in seeds}, {s: b for s in seeds}, ['Arena'], np.random.default_rng(0))[1:])[0]
        self.assertAlmostEqual(width([1]), width([1, 2, 3]))

    def test_files_without_a_common_seed_or_level(self):
        a, b = {1: dict(Arena={0: True})}, {2: dict(Arena={0: True})}
        self.assertIsNone(compare.difference(a, b, ['Arena'], np.random.default_rng(0)))
        self.assertEqual(compare.rates(a, ['Ring']), [])

    def test_says_when_the_means_are_not_of_the_same_agents(self):
        with tempfile.TemporaryDirectory() as folder:
            for seed in (1, 2):
                write(f'{folder}/all-s{seed}-none.json', dict(Arena=[0, 1]))
            write(f'{folder}/all-s2-model.json', dict(Arena=[1, 1]))
            for names, said in (('none', 'model'), True), (('none', 'none2'), False):
                shown = io.StringIO()
                with mock.patch('sys.argv', ['compare_evals', *(f'{n}={folder}/all-s*-{n.rstrip("2")}.json' for n in names)]), redirect_stdout(shown):
                    compare.main()
                self.assertEqual('Not the same training seeds' in shown.getvalue(), said)


if __name__ == '__main__':
    unittest.main()
# // END GENAI
