"""tools/make_queue.py: the list of all runs fits together."""
# // START GENAI — Claude, 24.12.2026
import json
import re
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import make_queue
from tools.compare_evals import seed_of
from wand_agent import evaluate
from wand_agent.planning import parse


class MakeQueueTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()

    def make(self, *options):
        with mock.patch('sys.argv', ['make_queue', '--code', f'{self.folder}/a', '--planning-code', f'{self.folder}/b', '--runs', f'{self.folder}/runs',
                                     '--muzero', '--imitate 0.1', '--out', f'{self.folder}/queue.json', *options]):
            make_queue.main()
        return json.loads((self.folder / 'queue.json').read_text())

    def test_every_input_of_a_job_is_the_output_of_an_earlier_job_that_it_waits_for(self):
        jobs = self.make()['jobs']
        self.assertEqual(len({j['name'] for j in jobs}), len(jobs))
        self.assertEqual(len({j['result'] for j in jobs}), len(jobs))
        made, waits = {}, {}   # output -> the job that writes it; job -> all jobs that must be done before it
        for job in jobs:
            own = re.findall(r'--out (\S+)', job['command'][-1])
            cleaned = re.search(r'for f in (.*?); do', job['command'][-1])[1].split()
            script = re.sub(r'for f in .*?; done', '', job['command'][-1])
            goes_on = re.findall(r'--resume --out (\S+)', job['command'][-1])   # a training
            self.assertEqual(set(own) - set(cleaned), set(goes_on), job['name'])
            earlier = waits[job['name']] = set().union(*({a} | waits[a] for a in job.get('after', [])))
            for path in re.findall(rf'{self.folder}/runs/[^\s",;]+', script):
                path = re.sub(r'/(latest|step-\d+|round-\d+)\.npz$', '', path)
                if path not in own + cleaned and not path.endswith('map-pool'):
                    self.assertIn(made[path], earlier, f'{job["name"]} needs {path}')
            for path in set(own + cleaned):   # a job may write a file into a folder that it moved aside before
                self.assertNotIn(path, made)
                made[path] = job['name']
                if 'eval' in path or 'planning' in path or 'study' in path:
                    self.assertGreater(seed_of(path), 0, path)

    def test_the_players_and_levels_exist(self):
        players, levels = set(), set()
        for job in self.make()['jobs']:
            for part in job['command'][-1].split(' && '):
                if 'wand_agent.evaluate' in part:
                    words = shlex.split(part)
                    players.add(words[words.index('--model') + 1])
                    levels.update(words[words.index('--levels') + 1:words.index('--games')])
        for player in players:
            if player.startswith('plan:'):
                parse(player)
        for setting in 'solve=1', 'hunt=0', 'horizon=30', 'rules=0', 'sweeps=1', 'model=real', 'simulations=16', 'noise=1', 'rescale=1':
            self.assertTrue(any(setting in p for p in players), setting)
        self.assertIn('Arena:race=-2', levels)
        for level in levels:
            evaluate.level_name(level)

    def test_only_results_for_the_report_use_the_official_games(self):
        for job in self.make()['jobs']:
            for part in job['command'][-1].split(' && '):
                if 'wand_agent.evaluate' in part:
                    trial = any(folder in part for folder in ('/pilots-eval/', '/pilots-drawn/', '/trials/'))
                    self.assertEqual('--seed-start 360000000' in part, trial, part)

    def test_a_network_plays_with_the_values_it_was_trained_with(self):
        for job in self.make()['jobs']:
            for player in re.findall(r'--model "(search:[^"]*simulations=[1-9][^"]*)"', job['command'][-1]):
                self.assertEqual('rescale=1' in player, '/rescaled-s' in player, player)

    def test_a_part_of_the_jobs_can_go_to_another_computer(self):
        jobs = self.make('--groups', 'maps', 'long', '--python', '/other/python')['jobs']
        self.assertEqual([j['name'] for j in jobs], ['maps10-s1', 'maps100-s1', 'maps1000-s1', 'maps10-s2', 'maps100-s2', 'maps1000-s2',
                                                   'maps10-s3', 'maps100-s3', 'maps1000-s3', 'long-s1'])
        self.assertTrue(all('/other/python -W ignore -m' in j['command'][-1] and '/Users/' not in j['command'][-1] for j in jobs))

    def test_what_an_interrupted_job_left_behind_is_moved_aside(self):
        """Not next to the results: there the tools that read all-s* would take it for one more training."""
        queue = make_queue.Queue(self.folder / 'runs', self.folder, 'true')
        out = self.folder / 'runs/generalization/all-s1'
        out.mkdir(parents=True)
        (out / 'latest.npz').write_text('half')
        queue.add('all-s1', [f'mkdir {out}'], [out])
        subprocess.run(queue.jobs[0]['command'], check=True)
        self.assertEqual(list(out.iterdir()), [])
        saved, = (self.folder / 'runs/aside').iterdir()
        self.assertTrue(saved.name.startswith('all-s1-all-s1.'))
        self.assertEqual((saved / 'latest.npz').read_text(), 'half')

    def test_jobs_in_progress_keep_their_command(self):
        first = self.make()
        first['jobs'][0]['command'] = ['the command it was started with']
        (self.folder / 'queue.json').write_text(json.dumps(first))
        (self.folder / 'queue.state.json').write_text(json.dumps(dict(running={'all-s1': 1})))
        second = self.make('--day', '50')
        self.assertEqual(second['jobs'][0]['command'], ['the command it was started with'])
        self.assertEqual(second['jobs'][1], first['jobs'][1])
        self.assertEqual(second['limits']['day'], 50)


if __name__ == '__main__':
    unittest.main()
# // END GENAI
