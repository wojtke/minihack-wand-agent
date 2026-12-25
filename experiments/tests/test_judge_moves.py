"""tools/judge_moves.py: which model knows what a key press leads to?"""
# // START GENAI — Claude, 24.12.2026
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from tools import judge_moves
from wand_agent.features import obs_dim
from wand_agent.muzero import MuZeroNet, save as save_muzero
from wand_agent.ppo import ActorCritic, save_model
from wand_agent.screen_model import ScreenModel


class JudgeTests(unittest.TestCase):
    def test_a_judge_who_knows_the_truth_gains_and_the_agent_itself_does_not(self):
        rng, rows = np.random.default_rng(0), []
        for i in range(60):
            truth = rng.normal(size=11)
            rows.append(dict(level='AB'[i % 2], monster=i % 3 == 0, values=dict(
                policy=rng.normal(size=11).tolist(), good=(2 * truth + 5).tolist(), wrong=(-truth).tolist(),
                real=(truth[:, None] + 0.1 * rng.normal(size=(11, 8))).tolist())))
        report = judge_moves.summary(rows)
        self.assertEqual({g: v['good']['situations'] for g, v in report.items()},
                         {'all': 60, 'monster in view': 20, 'no monster in view': 40, 'A': 30, 'B': 30})
        judges = report['all']
        self.assertEqual(judges['policy']['gain'], 0)
        self.assertGreater(judges['good']['correlation'], 0.99)
        self.assertGreater(judges['real']['correlation'], 0.98)
        self.assertLess(judges['wrong']['correlation'], -0.99)
        self.assertGreater(judges['good']['gain'], 1)
        self.assertGreater(judges['good']['gain'], judges['wrong']['gain'] + 2)
        self.assertIn('good', judge_moves.table(report))

    def test_from_checkpoints_to_a_report(self):
        torch.manual_seed(0)
        agent = ActorCritic(obs_dim(False, True), 11, shared=True, lstm=16, value_heads=2).eval()
        with tempfile.TemporaryDirectory() as folder:
            save_model(agent, Path(folder, 'agent.npz'))
            ScreenModel().save(Path(folder, 'screen.npz'))
            save_muzero(MuZeroNet(agent, width=16), Path(folder, 'mz', 'latest.npz'))
            with mock.patch('sys.argv', ['judge', '--agent', f'{folder}/agent.npz', '--screen', f'{folder}/screen.npz', '--muzero', f'{folder}/mz/latest.npz',
                                         '--levels', 'Medium', 'Arena', '--states', '4', '--copies', '2', '--imagined', '2', '--horizon', '3',
                                         '--simulations', '4', '--out', f'{folder}/out.json']):
                judge_moves.main()
            data = json.loads(Path(folder, 'out.json').read_text())
        self.assertEqual([r['level'] for r in data['rows']], ['Medium', 'Medium', 'Arena', 'Arena'])
        self.assertEqual(set(data['rows'][0]['values']), {'policy', 'screen model screen', 'latent mz, 1 step', 'latent mz, rollout', 'search mz, 4', 'real'})
        self.assertEqual(np.shape(data['rows'][0]['values']['real']), (11, 2))

    def test_the_unit_of_a_judge_does_not_matter(self):
        truth, rng = np.array([0.5, -1.0, 0.2, 0.2, 3.0, -0.4]), np.random.default_rng(0)
        self.assertAlmostEqual(judge_moves.correlation(np.exp(5 * truth), truth), 1)      # chances and logits order the inputs alike
        self.assertAlmostEqual(judge_moves.correlation(-truth ** 3, truth), -1)
        self.assertEqual(judge_moves.correlation(np.zeros(6), truth), 0)                   # no opinion
        np.testing.assert_array_equal(judge_moves.ranks(np.array([7., 1., 7., 3.])), [2.5, 0, 2.5, 1])


if __name__ == '__main__':
    unittest.main()
# // END GENAI
