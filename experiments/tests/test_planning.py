"""The learned screen model and the planner that uses it."""
# // START GENAI — Claude, 24.12.2026
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from wand_agent.env import AgentEnv
from wand_agent.features import MONSTER, encode_message, obs_dim
from wand_agent.maps import MapSpec
from wand_agent.native import text
from wand_agent.planning import (AGENT, FAR, SHOT, STEP, WALK, Execution, Plan, PlanningAgent, imagine, parse, steps_to)
from wand_agent.ppo import ActorCritic, save_model
from wand_agent.screen_model import (FIRE, FLOOR, MOVES, PICKUP, WALL, ZAP, Dream, GameRecord, Root, Scenes, ScreenModel,
                                     Tracker, bounce_inputs, check, learn, merge, monster_inputs, ray_inputs, turn)

REWARDS = dict(wand_bonus=0.5, death_penalty=1.0, kill_bonus=0.5, visit_bonus=0.01, bonus_cap=4.0)


def policy(seed=0):
    torch.manual_seed(seed)
    return ActorCritic(obs_dim(text=True), 11, (32, 32), 'relu', True, 16, 2).eval()


def hall(monster=(12, 2), wand=(3, 2), width=16, asleep=False):
    """One lit hall, player at (1, 2), stairs at the right end; places as (x, y) in the hall."""
    grid = np.full((5, width), ' ')
    grid[1:-1, 1:-1] = '.'
    return MapSpec('hall', {}, grid, (1, 2), wand, (width - 2, 1), [('minotaur', monster)], horizon=100, asleep=asleep)


def random_games(levels, games, moves=80, seed=0):
    """Records of random games, with the environment that played them."""
    rng, records = np.random.default_rng(seed), []
    for level in levels:
        env = AgentEnv(level, text=True, **REWARDS)
        for game in range(games):
            env.reset(1000 + game)
            record, done = GameRecord(env), False
            while not done and len(record.steps) < moves:
                action = int(rng.integers(11) if rng.random() < 0.5 else rng.integers(8))
                _, reward, done, info = env.step(action)
                record.add(env, action, reward, done, info)
            records.append(record)
        env.close()
    return records


class SceneTests(unittest.TestCase):
    def test_imagined_screens_are_encoded_like_real_ones(self):
        """Dream.encode must give the policy exactly the numbers of PublicMemory.encode."""
        model, net, rng, screens = ScreenModel(['']).eval(), policy(), np.random.default_rng(0), 0
        for level in ('Easy', 'Pro', 'Horde3', 'River3', 'Peek6'):
            env = AgentEnv(level, text=True)
            for seed in range(2):
                env.reset(seed)
                tracker, done = Tracker(), False
                while not done and env.elapsed < 60:
                    mode, before = env.memory.mode(env.raw), encode_message(text(env.raw['message']))
                    action = int(rng.integers(11))
                    obs, _, done, _ = env.step(action)
                    if done:
                        break
                    scene = Scenes.of_screen(env.raw, env.memory, tracker)
                    root = Root(scene, env.raw, env.memory, env.elapsed, net.initial_state(1), np.zeros(11), 0.0)
                    dream = Dream(model, net, [root], np.zeros(2, int), rng)
                    dream.last_message = np.repeat(before[None], 2, 0)
                    dream.visits[:, scene.y[0], scene.x[0]] -= 1   # encode counts this visit itself
                    got = dream.encode(np.full(2, action), np.full(2, mode), np.repeat(root.message[None], 2, 0))
                    np.testing.assert_allclose(got[0], obs, atol=1e-6)
                    np.testing.assert_array_equal(got[0], got[1])
                    screens += 1
            env.close()
        self.assertGreater(screens, 150)

    def test_tracker_follows_monsters_and_counts_turns_without_moving(self):
        tracker = Tracker()
        tracker.update([(5, 5), (20, 3)], True)
        self.assertEqual(tracker.codes([(5, 5), (20, 3)]), [0, 0])            # just appeared
        self.assertEqual(tracker.update([(6, 5), (20, 3)], True), {(5, 5): (6, 5), (20, 3): (20, 3)})
        self.assertEqual(tracker.codes([(6, 5), (20, 3)]), [1, 2])            # moved, stood still once
        tracker.update([(6, 5), (20, 3)], False)                              # no game time: nothing changes
        self.assertEqual(tracker.codes([(6, 5), (20, 3)]), [1, 2])
        self.assertEqual(tracker.update([(9, 9)], True), {})                  # too far to be one of them
        self.assertEqual(tracker.codes([(9, 9)]), [0])

    def test_directions_are_turned_to_one(self):
        """After turning, the way to the player always points right and at most 45 degrees down."""
        for dx in range(-4, 5):
            for dy in range(-4, 5):
                inside = turn(np.array([dx]), np.array([dy]), np.array([(1, 0), (0, 1)]))[0]
                a, b = inside[0] @ (dx, dy), inside[1] @ (dx, dy)
                self.assertTrue(a >= b >= 0, (dx, dy))

    def test_ray_inputs_depend_on_the_line_not_on_the_direction(self):
        env = AgentEnv(hall(monster=(6, 2)), text=True)
        env.reset(0)
        scene = Scenes.of_screen(env.raw, env.memory, Tracker())
        env.close()
        right, left = 1, 3   # KEYS: k l j h ...
        _, hit = ray_inputs(scene, np.array([right]))
        _, miss = ray_inputs(scene, np.array([left]))
        self.assertEqual((hit[0, 5], hit[0, -3]), (1, 1))      # five squares ahead, on the line
        self.assertEqual(miss[0, -3], 0)
        self.assertEqual(bounce_inputs(scene, np.array([left]))[0].argmax(), 0)   # the wall is next to us


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        records = random_games(('Arena', 'Horde2', 'Medium'), 6)
        cls.lessons = merge([r.lessons() for r in records])
        cls.model, _ = learn(cls.lessons, steps=250)

    def test_lessons_fit_together(self):
        for name, (inputs, answers) in self.lessons.items():
            self.assertEqual(len(inputs), len(answers), name)
            self.assertTrue(set(np.unique(inputs)) <= {0, 1}, name)
        self.assertGreater(len(self.lessons['monster'][0]), 50)

    def test_learns_what_moves_do(self):
        report = check(self.model, self.lessons)
        for name in ('moved', 'time', 'mode'):
            self.assertGreater(report[name], 0.97, name)
        self.assertGreater(report['monster_right_square'], 0.6)
        self.assertLess(report['reward_error'], 0.01)

    def test_file_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            self.model.save(Path(folder, 'x.npz'))
            again = ScreenModel.load(Path(folder, 'x.npz'))
        self.assertEqual(again.messages, self.model.messages)
        for a, b in zip(self.model.state_dict().values(), again.state_dict().values()):
            torch.testing.assert_close(a, b)

    def test_plans_from_one_game_do_not_touch_another(self):
        """Two real games imagined in one batch keep their own maps and stay inside them."""
        net, rng, roots = policy(), np.random.default_rng(0), []
        for level in ('Arena', 'Medium'):
            env = AgentEnv(level, text=True)
            env.reset(5)
            scene = Scenes.of_screen(env.raw, env.memory, Tracker())
            roots.append(Root(scene, env.raw, env.memory, 0, net.initial_state(1), np.zeros(11), 0.0))
            env.close()
        dream = Dream(self.model, net, roots, np.array([0, 0, 0, 1, 1, 1]), rng)
        for _ in range(30):
            dream.step(rng.integers(8, size=dream.n))
            np.testing.assert_array_equal(dream.s.map, [0, 0, 0, 1, 1, 1])
            on = dream.s.ground(dream.s.x[:, None], dream.s.y[:, None])[:, 0]
            self.assertTrue((on[dream.weight > 0.5] == FLOOR).all())


class EdgeTests(unittest.TestCase):
    def test_a_wrong_model_cannot_leave_the_map(self):
        """A model that lets every step succeed must not crash the search at the edge of the screen (Peek4, 24.12)."""
        model, net = ScreenModel(), policy()
        for layer in model.player:
            if hasattr(layer, 'weight'):
                torch.nn.init.zeros_(layer.weight), torch.nn.init.zeros_(layer.bias)
        with torch.no_grad():
            model.player[-1].bias[:4] = torch.tensor([30., 30., -30., -30.])   # moves, takes time, picks nothing up, never wins
        env = AgentEnv(hall(), text=True)
        obs, tracker = env.reset(5), Tracker()
        logits, values, state = net.step(torch.from_numpy(obs)[None], net.initial_state(1))
        root = Root(Scenes.of_screen(env.raw, env.memory, tracker), env.raw, env.memory, 0, state,
                    logits[0].detach().numpy(), values[0, 0].item())
        env.close()
        dream = Dream(model, net, [root], np.zeros(8, int), np.random.default_rng(0))
        for _ in range(90):
            dream.step(np.arange(8))   # one row in each direction, far beyond every edge
        self.assertTrue(((dream.s.x >= 0) & (dream.s.x < 79) & (dream.s.y >= 0) & (dream.s.y < 21)).all())
        self.assertEqual((dream.s.y[0], dream.s.y[2]), (0, 20))   # up and down did reach the edges


class PlanTests(unittest.TestCase):
    def test_steps_to_goes_around_walls(self):
        terrain = np.full((21, 79), WALL)
        terrain[2:9, 2:9] = FLOOR
        terrain[2:8, 5] = WALL
        field = steps_to(terrain, (3, 3))
        self.assertEqual((field[3, 3], field[4, 4], field[0, 0]), (0, 1, FAR))
        self.assertEqual(field[3, 7], 10)   # down to the gap in row 8 and up again

    def test_execution_walks_picks_up_and_zaps(self):
        env = AgentEnv(hall(monster=(13, 2), wand=(4, 3), asleep=True), text=True)
        env.reset(0)
        tracker = Tracker()
        scene = Scenes.of_screen(env.raw, env.memory, tracker)
        wand = next((int(x), int(y)) for x, y, w in zip(scene.ox[0], scene.oy[0], scene.is_wand[0]) if w)
        walk = Execution([Plan(WALK, wand, steps_to(scene.terrain[0], wand))], np.zeros(1, int))
        keys = []
        while walk.busy[0]:
            keys.append(int(walk.actions(Scenes.of_screen(env.raw, env.memory, tracker), np.array([0]))[0]))
            env.step(keys[-1])
        self.assertEqual(keys[-1], PICKUP)
        self.assertEqual(len(keys), 4)
        self.assertIn(b'wand', bytes(np.concatenate(env.raw['inv_strs'])))
        shot = Execution([Plan(SHOT, key=1)], np.zeros(1, int))
        self.assertEqual([int(shot.actions(scene, np.array([0]))[0]) for _ in range(3)], [ZAP, FIRE, 1])
        self.assertFalse(shot.busy[0])
        env.close()

    def test_copies_of_the_real_game_prefer_the_zap_that_kills(self):
        """With the true game as the model, zapping towards the minotaur must look best and the game must go on unchanged."""
        env = AgentEnv(hall(monster=(8, 2), wand=(1, 2), asleep=True), text=True, **REWARDS)
        agent = PlanningAgent(policy(), 'real', copies=2, horizon=6)
        obs = env.reset(3)
        agent.bind(env)
        env.step(PICKUP)
        obs, _, _, _ = env.step(1)
        before = env.raw['chars'].copy()
        agent.moves([agent.player], [obs])
        scores = {repr(plan): score for plan, score in agent.player.scores}
        np.testing.assert_array_equal(before, env.raw['chars'])
        self.assertEqual(max(scores, key=scores.get), 'zap l')
        self.assertGreater(scores['zap l'], scores['zap k'] + 0.3)
        env.close()

    def test_rule_wins_an_easy_hall_and_the_agent_alone_does_not(self):
        with tempfile.TemporaryDirectory() as folder:
            save_model(policy(), Path(folder, 'p.npz'))
            from wand_agent.agents import load_agent
            agent = load_agent(f'plan:agent={folder}/p.npz,model=rule')
            self.assertEqual((agent.source, agent.text), ('rule', True))
        env = AgentEnv(hall(asleep=True), text=True)
        obs, done = env.reset(0), False
        agent.bind(env)
        while not done and not env.has_wand:
            obs, _, done, _ = env.step(agent.act(obs))
            env.has_wand = any(b'wand' in bytes(r) for r in env.raw['inv_strs'])
        self.assertTrue(env.has_wand)
        env.close()

    def test_games_side_by_side_equal_games_one_by_one_without_chance(self):
        """The agent alone (no plans, no loops broken by dice within the first moves) plays the same in any width."""
        one, many = PlanningAgent(policy(), 'none', width=1), PlanningAgent(policy(), 'none', width=4)
        a = one.play('Easy', range(100, 106))
        b = many.play('Easy', range(100, 106))
        self.assertEqual([r['seed'] for r in a], [r['seed'] for r in b])
        self.assertEqual(len(b), 6)

    def test_settings_are_checked(self):
        self.assertEqual(parse('plan:agent=a.npz,model=real,copies=8'), dict(agent='a.npz', model='real', copies=8))
        with self.assertRaises(ValueError):
            parse('plan:agent=a.npz,depth=3')
        with self.assertRaises(ValueError):
            parse('plan:model=real')


if __name__ == '__main__':
    unittest.main()
# // END GENAI
