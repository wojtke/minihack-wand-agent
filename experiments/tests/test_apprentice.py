"""The agent that learns from its own planner."""
# // START GENAI — Claude, 24.12.2026
import json
import tempfile
import unittest
from collections import defaultdict
from copy import copy
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from wand_agent import apprentice
from wand_agent.apprentice import Lesson, batch, exam, learn, lessons_for, losses, pad, play, teachers
from wand_agent.env import AgentEnv
from wand_agent.features import obs_dim
from wand_agent.planning import AGENT, SHOT, WALK, Execution, Plan, Player, load
from wand_agent.ppo import DEFAULTS, ActorCritic, load_model, save_model
from wand_agent.screen_model import ScreenModel, steps_to

CONFIG = {**DEFAULTS, 'gamma': 0.99, 'text': True, 'visit_bonus': 0.01, 'bonus_cap': 4.0, 'wand_bonus': 0.5, 'death_penalty': 1.0, 'kill_bonus': 0.5}
LEVELS = ['Medium', 'Arena']


def policy(seed=0):
    torch.manual_seed(seed)
    return ActorCritic(obs_dim(False, True), 11, shared=True, lstm=16, value_heads=2).eval()


class Recorder(AgentEnv):
    """Remembers what was really played: [(level, inputs, rewards)] in the order in which games ended."""
    games = []

    def reset(self, seed):
        self.played = []
        return super().reset(seed)

    def step(self, action):
        out = super().step(action)
        self.played.append((action, out[1]))
        if out[2]:
            Recorder.games.append((self.level, *map(np.array, zip(*self.played))))
        return out


class ApprenticeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = policy()
        torch.manual_seed(1)
        Recorder.games = []
        with mock.patch.object(apprentice, 'AgentEnv', Recorder):
            cls.lessons, cls.totals = play((cls.net, ScreenModel(), CONFIG, LEVELS, 1500, 0.5,
                                            dict(copies=2, horizon=4, width=4, search=2, margin=-5., doubt=0.), [5]))   # never the agent's plan

    def test_the_planner_plays_some_games_and_watches_the_others(self):
        moves = {l: sum(len(x) for x in self.lessons if x.level == l) for l in LEVELS}
        self.assertGreaterEqual(sum(moves.values()), 1500)
        self.assertLess(max(moves.values()), 3 * min(moves.values()), moves)
        self.assertEqual({x.watched for x in self.lessons}, {True, False})
        differs = 0
        for x, (level, played, rewards) in zip(self.lessons, Recorder.games):
            self.assertEqual((x.level, len(x)), (level, len(played)))
            if x.watched:   # the agent moved, the planner only said what it would do
                differs += int((played != x.said).sum())
                self.assertTrue(np.isnan(x.returns).all())
                np.testing.assert_array_equal(played[~x.planned], x.said[~x.planned])
            else:
                np.testing.assert_array_equal(played, x.said)
                self.assertAlmostEqual(float(x.returns[0]), float(sum(r * 0.99 ** t for t, r in enumerate(rewards))), 4)
        self.assertGreater(differs, 10)
        self.assertGreater(sum(x.planned.sum() for x in self.lessons), 100)

    def test_batches_give_every_level_the_same_weight(self):
        by_level = defaultdict(list)
        for x in self.lessons:
            by_level[x.level].append(x)
        parts = list(batch(by_level, 300, np.random.default_rng(0)))
        self.assertAlmostEqual(sum(float(b['weight'].sum()) for b in parts), 1, 5)
        for b in parts:
            real = b['weight'] > 0
            self.assertTrue((b['inputs'][~real] == 0).all())
            lengths = real.sum(0)
            self.assertLessEqual(int(lengths.max()), 2 * int(lengths.min()))

    def test_without_plans_there_is_nothing_to_learn(self):
        x = max(self.lessons, key=len)
        same = Lesson(x.level, list(zip(x.inputs.unpack(), x.said, np.zeros(len(x), bool), x.logits, np.zeros(len(x)))), 0.99, True, False)
        net = policy()
        for b in batch({x.level: [same]}, 10, np.random.default_rng(0)):
            loss, value, _, plans = losses(net, b)
            loss.backward()
            self.assertEqual((float(value), float(plans)), (0, 0))
        self.assertLess(max(float(p.grad.abs().max()) for p in net.actor.parameters()), 1e-4)

    def test_the_network_learns_what_the_planner_said(self):
        """Told to press another key on every level, it soon does, also in games that it was not trained on."""
        net, lessons = policy(), []
        for x in self.lessons:
            lessons.append(copy(x))
            lessons[-1].said, lessons[-1].planned = np.full(len(x), LEVELS.index(x.level)), np.ones(len(x), bool)
        report = learn(net, lessons, 80, np.random.default_rng(0), size=600, learning_rate=3e-3)
        self.assertLess(report['before']['like_the_planner'], 0.7)
        self.assertGreater(report['after']['like_the_planner'], 0.9)
        self.assertLess(report['after']['policy'], 0.5 * report['before']['policy'])
        self.assertEqual(report['after']['policy'], min(c['policy'] for c in report['checks']))   # the best one is kept
        self.assertLess(report['after']['value'], report['before']['value'])

    def test_the_better_player_teaches(self):
        won = dict(planner=dict(Pro=(9, 24), Arena=(101, 105), Easy=(10, 10), Hard=(59, 70), Ring=(285, 300), Horde2=(0, 0)),
                   agent=dict(Pro=(8, 11), Arena=(1, 95), Easy=(12, 12), Hard=(61, 82), Ring=(85, 100), Horde2=(3, 9)))
        # Hard: better by a tenth, but that may be luck; Ring: the same difference in more games
        self.assertEqual(teachers(won), dict(Pro=False, Arena=True, Easy=False, Hard=False, Ring=True, Horde2=False))
        old, new = [], []
        for number, group in ((1, old), (2, new)):
            for x in self.lessons:
                group.append(copy(x))
                group[-1].round, group[-1].planned = number, np.ones(len(x), bool)
        follow = {level: level == LEVELS[0] for level in LEVELS}
        chosen = lessons_for(old + new, 2, follow)
        self.assertEqual({(x.level, x.round) for x in chosen}, {(LEVELS[0], 1), (LEVELS[0], 2)} | {(level, 2) for level in LEVELS[1:]})
        for x in chosen:   # where the network is to stay as it is, nothing counts as said by the planner
            self.assertEqual(bool(pad([(x, 1.0)])['planned'].any()), follow[x.level])

    def test_a_kept_agent_teaches_where_the_planner_does_not(self):
        other, lessons = policy(7), []
        for x in self.lessons:
            lessons.append(copy(x))
            lessons[-1].round = 1
        follow, kept = {level: level == LEVELS[0] for level in LEVELS}, dict.fromkeys(LEVELS, other)
        chosen = lessons_for(lessons, 2, follow, kept)
        self.assertEqual(len(chosen), len(lessons))   # its advice never changes, so the lessons of earlier rounds count as well
        for x in chosen:
            b = pad([(x, 1.0)])
            says = other.sequence(b['inputs'], other.initial_state(1))[0][:, 0].detach().numpy()
            same = np.abs(b['logits'][:, 0].numpy() - says).max() < 1e-4
            self.assertEqual((same, bool(b['planned'].any())), (not x.follow, x.follow and bool(x.planned.any())))
        flipped = lessons_for(lessons, 3, dict.fromkeys(LEVELS, True), kept)   # later the planner is the better one after all
        for x in flipped:
            np.testing.assert_array_equal(pad([(x, 1.0)])['logits'][:, 0].numpy(), x.logits)

    def test_the_exam_is_the_same_for_every_agent(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder, f'{i}.npz') for i in range(2)]
            for path in paths:
                save_model(self.net, path)
            marks = [exam((str(path), ['Easy', 'Arena'], 3, [0, 13])) for path in paths]
        self.assertEqual(marks[0], marks[1])
        self.assertEqual({level: games for level, (_, games) in marks[0].items()}, dict(Easy=3, Arena=3))

    def test_a_shot_that_was_not_fired_is_forgotten_but_a_walk_goes_on(self):
        env = AgentEnv('Arena', text=True)
        env.reset(1)
        player = Player(env, None)
        player.look()
        field = steps_to(player.scene.terrain[0], (int(player.scene.x[0]), int(player.scene.y[0])))
        for plan, stays in ((Plan(WALK, (1, 1), field), True), (Plan(SHOT, key=1), False), (Plan(AGENT), False)):
            player.execution = Execution([plan], np.zeros(1, int))
            player.overruled()
            self.assertEqual(player.execution is not None, stays)
        env.close()

    def test_command_line_writes_checkpoints_that_play(self):
        with tempfile.TemporaryDirectory() as folder:
            save_model(self.net, Path(folder, 'agent', 'latest.npz'))
            Path(folder, 'agent', 'config.json').write_text(json.dumps({**CONFIG, 'games': ['Medium']}))
            ScreenModel().save(Path(folder, 'model.npz'))
            with mock.patch('sys.argv', ['apprentice', '--agent', f'{folder}/agent/latest.npz', '--model', f'{folder}/model.npz', '--moves', '200',
                                         '--rounds', '2', '--updates', '3', '--workers', '1', '--plan', 'copies=1,horizon=2', '--out', f'{folder}/out']):
                apprentice.main()
            rows = [json.loads(line) for line in Path(folder, 'out', 'metrics.jsonl').read_text().splitlines()]
            self.assertEqual([r['round'] for r in rows], [1, 2])
            self.assertEqual(json.loads(Path(folder, 'out', 'config.json').read_text())['games'], ['Medium'])
            last, second = load_model(Path(folder, 'out', 'latest.npz')), load_model(Path(folder, 'out', 'round-2.npz'))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(last.parameters(), second.parameters())))
            self.assertFalse(torch.equal(last.actor.weight, self.net.actor.weight))
            self.assertEqual(load(f'plan:agent={folder}/out/latest.npz,model={folder}/model.npz').rewards['death_penalty'], 1.0)
            save_model(policy(3), Path(folder, 'other.npz'))
            with mock.patch('sys.argv', ['apprentice', '--agent', f'{folder}/out/latest.npz', '--model', f'{folder}/model.npz', '--moves', '100',
                                         '--rounds', '1', '--updates', '2', '--workers', '1', '--plan', 'copies=1,horizon=2', '--exam', '2',
                                         '--keep', f'{folder}/agent/latest.npz', f'{folder}/other.npz', '--out', f'{folder}/second']):
                apprentice.main()
            marks = json.loads(Path(folder, 'second', 'exam.json').read_text())
            self.assertEqual(len(marks['marks']), 2)
            self.assertIn(marks['best']['Medium'], marks['marks'])


if __name__ == '__main__':
    unittest.main()
# // END GENAI
