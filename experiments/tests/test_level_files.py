"""Evaluation on levels from files and on maps with changed settings."""
# // START GENAI — Claude, 24.12.2026
import argparse
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from wand_agent.env import AgentEnv
from wand_agent.evaluate import level_name, numbers, play_games
from wand_agent.agents import load_agent
from wand_agent.maps import LevelFile, level_knobs, map_for

ROOT = Path(__file__).resolve().parents[1]


class LevelFileTests(unittest.TestCase):
    def test_a_file_plays_like_the_map_it_was_written_from(self):
        spec, keys, screens = map_for('Horde2', 7), np.random.default_rng(0).integers(11, size=60), []
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'two.des').write_text(spec.to_des())
            for level in (spec, LevelFile(f'{folder}/two.des', horizon=spec.horizon)):
                env = AgentEnv(level, text=True)
                env.reset(100_000_007)
                seen = [env.raw['chars'].copy()]
                for key in keys:
                    _, _, done, _ = env.step(int(key))
                    seen.append(env.raw['chars'].copy())
                    if done:
                        break
                screens.append(np.stack(seen))
                env.close()
        np.testing.assert_array_equal(*screens)

    def test_files_that_are_no_levels_are_explained(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'x.des').write_text('Hello\n')
            with self.assertRaisesRegex(ValueError, 'no level'):
                LevelFile(f'{folder}/x.des').to_des()
            Path(folder, 'y.des').write_text(map_for('Arena', 1).to_des() + 'TRAP:"a trap that nobody knows",(3,3)\n')
            with self.assertRaisesRegex(RuntimeError, 'y.des.*line .*nobody knows'):   # MiniHack would play another level
                AgentEnv(LevelFile(f'{folder}/y.des'))

    def test_evaluate_command_plays_files(self):
        with tempfile.TemporaryDirectory() as folder:
            for i, level in enumerate(('Arena', 'River')):
                Path(folder, f'test{i}.des').write_text(map_for(level, 3).to_des())
            command = [sys.executable, '-W', 'ignore', '-m', 'wand_agent.evaluate', '--model', 'random', '--games', '2', '--horizon', '30',
                       '--level-files', f'{folder}/test0.des', f'{folder}/test1.des', '--workers', '2', '--out', f'{folder}/out.json']
            subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
            report = json.loads(Path(folder, 'out.json').read_text())
        self.assertEqual(set(report['levels']), {'test0', 'test1'})
        self.assertTrue(all(e['steps'] <= 30 for level in report['levels'].values() for e in level['episodes']))

    def test_a_list_of_seeds_gives_the_same_games_as_a_range(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'seeds.txt').write_text('seeds: 100000002,\n17\n')
            command = [sys.executable, '-W', 'ignore', '-m', 'wand_agent.evaluate', '--model', 'checkpoints/shared-best.npz', '--levels', 'Hard', 'Arena',
                       '--workers', '2']
            subprocess.run([*command, '--seeds', '100000001', f'{folder}/seeds.txt', '--out', f'{folder}/list.json'], cwd=ROOT, check=True, capture_output=True)
            subprocess.run([*command, '--seed-start', '100000001', '--games', '2', '--out', f'{folder}/range.json'], cwd=ROOT, check=True, capture_output=True)
            listed, ranged = (json.loads(Path(folder, f'{name}.json').read_text()) for name in ('list', 'range'))
        self.assertEqual(listed['seeds'], [100000001, 100000002, 17])
        for level in ('Hard', 'Arena'):
            self.assertEqual(listed['levels'][level]['games'], 3)
            self.assertEqual(listed['levels'][level]['episodes'][:2], ranged['levels'][level]['episodes'])
        for bad in (['5', '5'], [], ['nothing.txt'], [str(2**31)]):
            with self.assertRaises((ValueError, OSError)):
                numbers(bad)


class KnobTests(unittest.TestCase):
    def test_changed_knobs_give_other_maps_and_the_same_names_work(self):
        self.assertEqual(level_knobs('Arena:race=-2')[1], dict(pillars=0.05, race=-2.0))
        self.assertEqual(level_knobs('River3:river_width=3')[1]['river_width'], 3)
        races = {race: np.mean([map_for(f'Arena:race={race}', seed).race for seed in range(8)]) for race in (-2, 3.5)}
        self.assertLess(races[-2], 0)
        self.assertGreater(races[3.5], 2.5)
        self.assertEqual(level_name('Arena:race=0'), 'Arena:race=0')
        for bad in ('Moon', 'Pro:race=0'):
            with self.assertRaises(argparse.ArgumentTypeError):
                level_name(bad)

    def test_play_games_on_changed_knobs(self):
        rows = play_games(load_agent('random'), 'Ring:race=1', range(100_000_000, 100_000_002))
        self.assertEqual([r['seed'] for r in rows], [100_000_000, 100_000_001])


if __name__ == '__main__':
    unittest.main()
# // END GENAI
