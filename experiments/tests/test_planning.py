"""The learned screen model and the planner that uses it."""
# // START GENAI — Claude, 24.12.2026
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from wand_agent import planning
from wand_agent.env import AgentEnv
from wand_agent.evaluate import outcome
from wand_agent.features import MONSTER, encode_message, obs_dim
from wand_agent.maps import MapSpec
from wand_agent.native import text
from wand_agent.planning import (AGENT, SHOT, STEP, WALK, Execution, Plan, Player, PlanningAgent, RealCopy, imagine, parse)
from wand_agent.ppo import ActorCritic, save_model
from wand_agent.screen_model import (DARK_STEPS, FAR, FIRE, FLOOR, HP_BINS, MOVES, PICKUP, PLACE_INPUTS, UNKNOWN, WALL, ZAP, H, W, Dream, GameRecord, Guesses,
                                     Places, Root, Scenes, ScreenModel, Tracker, Ways, approach, bounce_inputs, check,
                                     edge_of_known, in_sight, learn, learn_places, merge, monster_inputs, ray_inputs, steps_to, turn)

REWARDS = dict(wand_bonus=0.5, death_penalty=1.0, kill_bonus=0.5, visit_bonus=0.01, bonus_cap=4.0)


def policy(seed=0):
    torch.manual_seed(seed)
    return ActorCritic(obs_dim(text=True), 11, (32, 32), 'relu', True, 16, 2).eval()


def hall(monster=(12, 2), wand=(3, 2), width=16, asleep=False, stairs=None):
    """One lit hall, player at (1, 2), stairs at the right end if not said otherwise; places as (x, y) in the hall."""
    grid = np.full((5, width), ' ')
    grid[1:-1, 1:-1] = '.'
    return MapSpec('hall', {}, grid, (1, 2), wand, stairs or (width - 2, 1), [('minotaur', monster)], horizon=100, asleep=asleep)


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
            self.assertTrue(set(np.unique(inputs)) <= (set(range(4)) if name == 'place' else {0, 1}), name)   # place: a map
        self.assertGreater(len(self.lessons['monster'][0]), 50)

    def test_learns_what_moves_do(self):
        report = check(self.model, self.lessons)
        for name in ('moved', 'time', 'mode'):
            self.assertGreater(report[name], 0.97, name)
        self.assertGreater(report['monster_right_square'], 0.6)
        self.assertLess(report['reward_error'], 0.01)

    def test_learned_rules_are_compared_with_the_game(self):
        """tools/check_physics.py finds distances and squares in the inputs of the networks."""
        from tools import check_physics
        self.assertEqual([round(check_physics.ray_rule(d), 3) for d in (1, 7, 8, 13, 14)], [0.975, 0.975, 0.836, 0.139, 0])
        env = AgentEnv(hall(monster=(9, 2), wand=(2, 2), asleep=True), text=True, **REWARDS)
        env.reset(3)
        record = GameRecord(env)
        for key in 'l,zfl':                                       # a zap from 7 squares, which always arrives
            action = 'kljhunby,zf'.index(key)
            _, reward, done, info = env.step(action)
            record.add(env, action, reward, done, info)
        env.close()
        found = check_physics.rules(self.model, merge([record.lessons(), self.lessons]))
        self.assertEqual((found['ray'][7]['cases'], found['ray'][7]['real'], found['ray'][7]['rule']), (1, float(record.steps[-1]['kill']), 0.975))
        self.assertAlmostEqual(sum(r['real'] for r in found['pace'].values()), 1, 3)
        self.assertAlmostEqual(sum(r['model'] for r in found['pace'].values()), 1, 3)
        self.assertGreater(found['death'][1]['real'], 0.5)       # next to a minotaur nobody lives long
        self.assertLess(found['death'][0]['real'], 0.05)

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
        moves = walls = 0
        for _ in range(30):
            x, y = dream.s.x.copy(), dream.s.y.copy()
            dream.step(rng.integers(8, size=dream.n))
            np.testing.assert_array_equal(dream.s.map, [0, 0, 0, 1, 1, 1])
            moved = ((dream.s.x != x) | (dream.s.y != y)) & (dream.weight > 0.5)
            on = dream.s.ground(dream.s.x[:, None], dream.s.y[:, None])[:, 0]
            moves, walls = moves + int(moved.sum()), walls + int((moved & (on != FLOOR)).sum())
        self.assertGreater(moves, 50)
        self.assertLess(walls / moves, 0.04)   # a model from so few games walks through a wall now and then


    def test_a_kill_that_wins_teaches_the_ray_and_the_goal(self):
        """In Easy the kill is the goal. Before 24.12 it was taught as "the step reached the stairs", so that in imagined
        games every second zap won, even at a monster far away."""
        env, keys = AgentEnv('Easy', text=True), 'kljhunby,zf'
        for seed in range(300, 330):
            env.reset(seed)
            record, done = GameRecord(env), False
            for key in 'zfl' * 2:
                _, reward, done, info = env.step(keys.index(key))
                record.add(env, keys.index(key), reward, done, info)
                if done:
                    break
            if done and info['success']:
                break
        env.close()
        self.assertTrue(info['success'])
        lessons = record.lessons()
        self.assertEqual(lessons['player'][1][-1, [0, 3]].tolist(), [0, 0])   # did not move, did not reach the stairs
        self.assertTrue(lessons['ray'][1][-1] and lessons['goal'][1][-1])
        self.assertFalse(lessons['bounce'][1][-1])


PACE = np.array([[0., 1., 0.]] * 5)   # every monster: one square per turn


def corner():
    """A corridor with a room above its middle; the player stands in the corridor below the door, a minotaur far left."""
    grid = np.full((9, 21), ' ')
    grid[1:4, 8:13] = '.'          # room
    grid[4, 10] = grid[5, 10] = '.'   # way down from the room
    grid[6, 1:20] = '.'            # corridor
    return MapSpec('corner', {}, grid, (10, 6), (9, 1), (19, 6), [('minotaur', (1, 6))], horizon=100)


class HiddenTests(unittest.TestCase):
    def test_line_of_sight_agrees_with_the_real_screen(self):
        """On the first screen of a new map the player sees exactly what is in sight."""
        for level in ('Arena', 'ArenaPillars', 'River', 'Peek4', 'Peek6', 'Horde3'):
            env, right, squares = AgentEnv(level, text=True), 0, 0
            for seed in range(4):
                env.reset(seed)
                x, y = map(int, env.raw['blstats'][:2])
                grid, whole = env.spec.grid, np.full((21, 79), WALL)
                top, left = y - env.spec.start[1], x - env.spec.start[0]
                whole[top:top + grid.shape[0], left:left + grid.shape[1]] = np.where(np.isin(grid, list('.<>}')), FLOOR, WALL)
                scene = Scenes.of_screen(env.raw, env.memory, Tracker())
                scene.terrain = whole[None]
                ys, xs = np.nonzero(whole == FLOOR)
                seen = in_sight(scene, np.zeros(len(xs), int), xs, ys)
                right, squares = right + int((seen == (env.raw['chars'][ys, xs] != 32)).sum()), squares + len(xs)
            env.close()
            self.assertGreater(right / squares, 0.95, level)

    def test_ways_are_the_shortest(self):
        rng = np.random.default_rng(0)
        for _ in range(5):
            terrain = np.where(rng.random((21, 79)) < 0.45, WALL, FLOOR)
            terrain[:, 30:] = WALL
            ways, target = Ways(terrain), (12, 9)
            terrain[target[1], target[0]] = FLOOR
            ways = Ways(terrain)
            field = steps_to(terrain, target)
            mine = ways.steps[ways.index, ways.index[target[1], target[0]]].astype(int)
            np.testing.assert_array_equal(np.where(mine == 255, FAR, mine), field)

    def test_pursuit_goes_around_the_wall_and_stops_next_to_the_player(self):
        terrain = np.full((21, 79), FLOOR)
        terrain[1:, 10] = WALL                       # the only way is over the top row
        ways, x, y = Ways(terrain), np.array([5, 5]), np.array([3, 3])
        before = ways.steps[ways.index[3, 5], ways.index[3, 15]]
        for turn in range(1, 40):
            x, y = approach(ways, x, y, np.full(2, 15), np.full(2, 3), np.array([1, 2]), np.random.default_rng(turn))
            left = ways.steps[ways.index[y, x], ways.index[3, 15]].astype(int)
            np.testing.assert_array_equal(left, np.maximum(1, before - turn * np.array([1, 2])))

    def test_a_monster_behind_the_corner_is_remembered_and_comes_closer(self):
        env = AgentEnv(corner(), text=True)
        env.reset(3)
        player, rng = Player(env, None), np.random.default_rng(0)
        player.look(PACE, rng)
        self.assertEqual((int(player.scene.alive.sum()), len(player.hidden)), (1, 0))
        gaps = []
        for key in 'kkkh':                           # up into the room, then left, out of sight
            env.step('kljhunby,zf'.index(key))
            player.look(PACE, rng)
            if player.scene.alive.any():
                break
            self.assertEqual(len(player.hidden), 1)
            places = player.hidden[0].places
            self.assertFalse(in_sight(player.scene, np.zeros(len(places), int), *places.T).any())
            ways, s = player.known_ways(), player.scene
            gaps.append(int(ways.steps[ways.index[places[:, 1], places[:, 0]], ways.index[s.y[0], s.x[0]]].min()))
        env.close()
        self.assertGreater(len(gaps), 2)
        self.assertLess(gaps[-1], gaps[0])

    def test_imagined_games_know_the_hidden_monster_but_do_not_show_it(self):
        env, net = AgentEnv(corner(), text=True), policy()
        obs = env.reset(3)
        player, rng = Player(env, None), np.random.default_rng(0)
        player.look(PACE, rng)
        for key in 'kk':
            obs, *_ = env.step('kljhunby,zf'.index(key))
            player.look(PACE, rng)
        logits, values, state = net.step(torch.from_numpy(obs)[None], net.initial_state(1))
        root = Root(player.scene, env.raw, env.memory, 2, state, logits[0].detach().numpy(), values[0, 0].item(), player.hidden)
        env.close()
        dream = Dream(ScreenModel(), net, [root], np.zeros(6, int), rng)
        self.assertEqual((int(player.scene.alive.sum()), int(dream.s.alive.sum()), int(dream.seen.sum())), (0, 6, 0))
        seen = []
        dream._observe = lambda action, mode, code: seen.append(dream.encode(action, mode, code)[:, 2 * 81:3 * 81].sum())
        dream.step(np.full(6, 10))                   # a key that moves nobody
        self.assertEqual(seen, [0.])


def explore(env, seed, steps=150, things=1):
    """A game that walks to the nearest unknown part of the map until the wand (2: and the stairs) has been seen."""
    env.reset(seed)
    record, done = GameRecord(env), False
    while not done and None in record.found[:things] and len(record.steps) < steps:
        s = record.scenes[-1]
        terrain, x, y = s.terrain[0], int(s.x[0]), int(s.y[0])
        far = np.where(edge_of_known(terrain, env.memory.visits), steps_to(terrain, (x, y)), FAR)
        if far.min() == FAR:
            break
        ty, tx = np.unravel_index(far.argmin(), far.shape)
        way = steps_to(terrain, (tx, ty))
        action = min(range(8), key=lambda k: way[min(max(y + MOVES[k][1], 0), 20), min(max(x + MOVES[k][0], 0), 78)])
        _, reward, done, info = env.step(action)
        record.add(env, action, reward, done, info)
    return record


class DarkTests(unittest.TestCase):
    """The wand that has not been found yet."""

    @classmethod
    def setUpClass(cls):
        cls.env = AgentEnv('Peek4:asleep=1', text=True, **REWARDS)
        cls.records = [explore(cls.env, 1000 + i) for i in range(40)]

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_places_are_unseen_and_their_way_starts_on_known_floor(self):
        self.env.reset(5)
        player = Player(self.env, None)
        player.look(PACE)
        terrain, s = player.scene.terrain[0], player.scene
        places = Places(terrain, player.looked)
        self.assertGreater(len(places), 10)
        self.assertTrue((terrain[places.y, places.x] == UNKNOWN).all())
        self.assertFalse(in_sight(s, np.zeros(len(places), int), places.x, places.y, dark=True, sure=True).any())
        self.assertTrue((terrain[places.entry[:, 1], places.entry[:, 0]] == FLOOR).all())
        for i in range(0, len(places), 5):
            way = steps_to(places.carve(i), tuple(places.entry[i]))
            self.assertEqual(way[places.y[i], places.x[i]], places.steps[i])
        picture = places.inputs(0)
        self.assertEqual(picture.shape, (len(places), PLACE_INPUTS))
        flipped = places.inputs(0, (-1, 1))[:, :81].reshape(-1, 9, 9)
        np.testing.assert_array_equal(flipped[:, :, ::-1], picture[:, :81].reshape(-1, 9, 9))

    def test_the_model_learns_behind_which_door_the_wand_can_be(self):
        lessons = [r.lessons() for r in self.records]
        known, answers = merge(lessons)['place']
        self.assertGreater(len(known), 60)
        for (terrain, looked), (x, y, _) in zip(known[:20], answers):
            places = Places(terrain, looked > 0)
            self.assertTrue(((places.x == x) & (places.y == y)).any())
        torch.manual_seed(0)
        model = ScreenModel()
        learn_places(model.place, known, answers, 200, np.random.default_rng(0))
        nothing = {k: (np.zeros((0, 1)), []) for k in ('player', 'monster', 'ray', 'bounce', 'goal', 'harm', 'message')}
        report = check(model, {**nothing, 'place': (known, answers), 'worth': (np.zeros((1, 8)), np.zeros(1))})
        self.assertGreater(report['place'], 4 * report['place_even'], report)   # on the games it has learned from: they are few

    def test_games_teach_where_the_stairs_are_too(self):
        grid = corner().grid
        env = AgentEnv(MapSpec('nook', {}, grid, (3, 6), (2, 6), (9, 1), [], horizon=100), text=True, **REWARDS)   # stairs in the room
        record = explore(env, 1000, 100, 2)
        env.close()
        known, answers = record.lessons()['place']
        self.assertEqual(set(answers[:, 2]), {1})                 # the wand was in view at once
        self.assertGreater(len(known), 1)
        self.assertTrue((np.diff((known[:, 0] == UNKNOWN).sum((1, 2))) < 0).all(), (known[:, 0] == UNKNOWN).sum((1, 2)))   # less and less is unknown
        for terrain, looked in known:
            self.assertTrue(len(Places(terrain, looked > 0)))

    def test_imagined_games_find_the_wand_only_at_the_guessed_place(self):
        net, rng = policy(), np.random.default_rng(3)
        self.env.reset(5)
        player = Player(self.env, net.initial_state(1))
        player.look(PACE)
        s, places = player.scene, Places(player.scene.terrain[0], player.looked)
        guesses = Guesses(0, places, np.ones(len(places)), 12, rng)
        root = Root(s, self.env.raw, self.env.memory, 0, net.initial_state(1), np.zeros(11), 0.0, guesses=guesses)
        reach = steps_to(s.terrain[0], (int(s.x[0]), int(s.y[0])))
        entries = sorted({tuple(map(int, e)) for e in guesses.entry}, key=lambda e: reach[e[1], e[0]])
        self.assertGreater(len(entries), 2)
        x, y = entries[0]                                    # everybody walks to the nearest one
        model = ScreenModel()
        model.player = Walker()
        dream = Dream(model, net, [root], np.zeros(12, int), rng)
        walk = Execution([Plan(WALK, (x, y), steps_to(s.terrain[0], (x, y)))], np.zeros(12, int))
        for _ in range(int(reach[y, x])):
            dream.step(walk.actions(dream.s, np.full(12, 8)))
        there = (dream.s.x == x) & (dream.s.y == y)
        self.assertTrue(there.all())
        right = (guesses.entry == (x, y)).all(1)
        self.assertTrue((~dream.searching[right]).all() and dream.searching.any())
        for i in np.nonzero(~dream.searching)[0]:
            self.assertTrue((dream.s.present & dream.s.is_wand)[i].any())
            way = steps_to(dream.s.terrain[dream.s.map[i]], (x, y))
            self.assertLess(way[guesses.y[i], guesses.x[i]], FAR)
        self.assertFalse((dream.s.present & dream.s.is_wand)[dream.searching].any())
        # What has come into view is taken, whatever the plan was; the others go on with their plan (here: wait).
        found = ~dream.searching
        np.testing.assert_array_equal(dream.fetching, found)
        for _ in range(3 * DARK_STEPS):
            dream.step(dream.fetch(np.full(12, 9)))
        np.testing.assert_array_equal(dream.s.wand, found)
        self.assertTrue(((dream.s.x == x) & (dream.s.y == y))[~found].all())
        self.assertTrue((dream.fetch(np.full(12, 9)) == 9).all())
        # A game in which the wand was found ends there: longer looking does not change its score. Until 24.12 the player
        # then stood at the edge of the known map for up to 80 imagined moves, and finding the wand looked bad.
        model.harm, model.worth[1] = Unhurt(), -0.01        # nobody dies; bumping into the dark costs a little
        s.alive[:] = False                                  # with a monster near the game would go on
        plan, steps = Plan(WALK, (x, y), steps_to(s.terrain[0], (x, y))), int(reach[y, x])
        far, further = (imagine(Dream(model, net, [root], np.zeros(12, int), np.random.default_rng(4)), [plan], np.zeros(12, int), steps + more, 0.99,
                                np.random.default_rng(4)) for more in (30, 60))
        np.testing.assert_allclose(far[right], further[right])
        self.assertGreater(np.abs(far - further)[~right].max(), 0.01)


class Walker(torch.nn.Module):
    """Instead of the player network: every step and every "pick up" works."""

    def forward(self, x):
        out = torch.full((len(x), 9), -30.)
        out[:, 0] = out[:, 1] = out[:, 4] = 30.
        out[:, 2] = torch.where(x[:, 5 + 3 + PICKUP - 7] > 0, 30., -30.)
        return out


class Unhurt(torch.nn.Module):
    """Instead of the harm network: the player always stays at full strength."""

    def forward(self, x):
        out = torch.full((len(x), HP_BINS + 1), -30.)
        out[:, -1] = 30.
        return out


class WandTests(unittest.TestCase):
    def test_evaluations_note_how_the_game_was_won_or_lost(self):
        def last(keys, level=None, **options):
            env, i = AgentEnv(level or hall(**options), text=True), 0
            env.reset(7)
            for i, key in enumerate(keys):
                _, _, done, metrics = env.step('kljhunby,zf'.index(key))
                if done:
                    break
            row = outcome(env, 7, metrics)
            env.close()
            return row
        ray = last('ll,' + 'zfh' * 6, asleep=True, monster=(37, 1), width=40)   # the ray comes back from the wall
        self.assertEqual((ray['end_status'], ray['killer'], ray['seed'], ray['wand'], ray['killed']), ('DEATH', 'death ray', 7, True, False))
        caught = last('jk' * 20, monster=(4, 2), wand=(9, 1))
        self.assertEqual((caught['killer'], caught['wand'], caught['killed']), ('minotaur', False, False))
        self.assertNotIn('killer', last('h'))
        easy = last('zfl', 'Easy')   # the kill itself wins
        self.assertEqual((easy['success'], easy['wand'], easy['killed']), (True, True, True))
        far = dict(monster=(30, 3), width=40, asleep=True, stairs=(5, 2), wand=(2, 2))
        self.assertEqual([last(keys, **far)[k] for keys in ('llll', 'l,lll') for k in ('success', 'wand', 'killed')],
                         [True, False, False, True, True, False])   # past the minotaur to the stairs
        fight = last('l,' + 'zfl' * 3 + 'l' * 12, monster=(6, 2), asleep=True, wand=(2, 2), width=40, stairs=(12, 2))
        self.assertEqual((fight['success'], fight['wand'], fight['killed']), (True, True, True))

    def test_a_kill_is_noticed_when_the_ray_bounces_afterwards(self):
        """Until 24.12 the planner feared the ghost of every minotaur whose "You kill" message had been overwritten."""
        rng, overwritten, seen = np.random.default_rng(0), 0, 0
        for seed in range(16):
            env = AgentEnv(hall(monster=(7, 2), wand=(2, 2), width=10, asleep=True), text=True, **REWARDS)
            env.reset(seed)
            player, record, done = Player(env, None), GameRecord(env), False
            player.look(ScreenModel().pace.numpy(), rng)
            for key in 'l,' + 3 * 'zfl':
                if done or env.kills:
                    break
                action = 'kljhunby,zf'.index(key)
                _, reward, done, info = env.step(action)
                record.add(env, action, reward, done, info)
                if not done:
                    player.look(ScreenModel().pace.numpy(), rng)
            if env.kills and not done:
                seen += 1
                overwritten += 'You kill' not in text(env.raw['message'])
                self.assertEqual((env.kills, env.killed), (1, 'You kill' in text(env.raw['message'])))
                self.assertEqual((player.hidden, player.threat()), ([], False))
                lessons = record.lessons()
                self.assertTrue(lessons['ray'][1][-1] and len(lessons['goal'][1]) == 1)
            env.close()
        self.assertGreater(overwritten, 2)
        self.assertGreater(seen, overwritten)

    def test_a_kill_beside_another_monster_leaves_the_other_one(self):
        player = Player.__new__(Player)
        player.scene = Scenes.of_screen(*self._screen(hall()))
        x, y = int(player.scene.x[0]), int(player.scene.y[0])
        order = sorted([(x + 5, y + 1), (x + 6, y), (x + 3, y), (x + 2, y + 1), (x + 4, y - 4)], key=lambda place: player._off_line(*place))
        self.assertEqual(order, [(x + 3, y), (x + 4, y - 4), (x + 6, y), (x + 2, y + 1), (x + 5, y + 1)])

    @staticmethod
    def _screen(level):
        env = AgentEnv(level, text=True)
        env.reset(0)
        env.close()
        return env.raw, env.memory, Tracker()

    def test_zaps_and_an_empty_wand_are_counted(self):
        """On 24.12 the planner emptied the wand at a sleeping monster far away and did not notice."""
        env = AgentEnv(hall(monster=(37, 1), wand=(2, 2), width=40, asleep=True), text=True)   # no wall within reach of the ray
        env.reset(11)
        player, keys, seen = Player(env, None), 'kljhunby,zf', []
        player.look()
        def press(text_):
            for key in text_:
                env.step(keys.index(key))
                player.look()
        press('l,')
        self.assertTrue(player.scene.wand[0])
        for _ in range(12):                    # a wand holds 4 to 8 charges
            press('zf')
            if player.scene.mode[0] != 2:      # no question about the direction
                break
            press('l')
            seen.append(int(player.scene.zaps[0]))
        env.close()
        self.assertEqual(seen, list(range(1, len(seen) + 1)))
        self.assertTrue(4 <= len(seen) <= 8 and player.scene.empty[0], (len(seen), player.scene.empty[0]))

    def test_imagined_games_count_zaps_too(self):
        class Answer(torch.nn.Module):
            """Instead of the player network: time passes and the next question on the screen is `mode`."""
            def __init__(self, mode):
                super().__init__()
                self.mode = mode

            def forward(self, x):
                out = torch.full((len(x), 9), -30.)
                out[:, 1] = out[:, 4 + self.mode] = 30.
                return out
        env, net = AgentEnv(hall(), text=True), policy()
        env.reset(5)
        root = Root(Scenes.of_screen(env.raw, env.memory, Tracker()), env.raw, env.memory, 0, net.initial_state(1), np.zeros(11), 0.0)
        env.close()
        model = ScreenModel()
        dream, seen = Dream(model, net, [root], np.zeros(2, int), np.random.default_rng(0)), []
        dream.s.wand[:] = True
        for action, question in ((ZAP, 1), (FIRE, 2), (1, 0), (ZAP, 1), (FIRE, 0)):   # one zap, then the wand is empty
            model.player = Answer(question)
            dream.step(np.full(2, action))
            seen.append((int(dream.s.zaps[0]), bool(dream.s.empty[0])))
        self.assertEqual(seen, [(0, False), (0, False), (1, False), (1, False), (1, True)])


class Counter:
    """A game that pays 1 per step, for imagine(); the agent's own estimate is 10. Row 2 ends after 3 steps."""

    def __init__(self, n):
        self.s, self.visits, self.logits, self.values = Position(n), np.zeros((n, H, W), int), np.zeros((n, 11)), np.full(n, 10.)
        self.over, self.weight, self.rows, self.t = np.zeros(n, bool), np.ones(n), np.arange(n), 0

    def step(self, action):
        self.t += 1
        self.over |= (self.rows == 2) & (self.t >= 3)
        return np.where((self.rows == 2) & (self.t > 3), 0., 1.)

    def keep(self, rows):
        self.s = Position(len(rows))
        for name in ('visits', 'logits', 'values', 'over', 'weight', 'rows'):
            setattr(self, name, getattr(self, name)[rows])


class Position:
    def __init__(self, n):
        self.x = self.y = self.mode = np.zeros(n, int)


class PlanTests(unittest.TestCase):
    def test_every_imagined_game_looks_ahead_as_far_as_told(self):
        scores = imagine(Counter(4), [Plan(AGENT)], np.zeros(4, int), np.array([2, 5, 9, 5]), 0.9, np.random.default_rng(0))
        expected = [sum(0.9 ** k for k in range(n)) + 0.9 ** n * last for n, last in ((2, 10), (5, 10), (3, 0), (5, 10))]
        np.testing.assert_allclose(scores, expected)

    def test_the_critic_may_judge_from_the_moment_of_the_discovery(self):
        class Finder(Counter):
            """Row 1 finds the hidden thing in step 2."""
            fetching = property(lambda self: (self.rows == 1) & (self.t >= 2))
        for fetch, steps in ((True, 5), (False, 2)):
            scores = imagine(Finder(2), [Plan(AGENT)], np.zeros(2, int), 5, 0.9, np.random.default_rng(0), fetch)
            np.testing.assert_allclose(scores, [sum(0.9 ** k for k in range(n)) + 0.9 ** n * 10 for n in (5, steps)])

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

    def test_after_the_kill_the_rule_goes_to_the_stairs_in_evaluation_too(self):
        """Until 24.12 only games with a kill bonus noticed the kill, so the rule played worse than it should."""
        env = AgentEnv(hall(monster=(9, 2), wand=(2, 2), asleep=True), text=True)
        env.reset(3)
        player, keys, agent = Player(env, None), 'kljhunby,zf', PlanningAgent(policy(), 'rule')
        player.look()
        for key in 'l,' + 4 * 'zfl':
            if env.kills:
                break
            self.assertIsNot(agent.rule(player).target, None) if not player.scene.wand[0] else self.assertEqual(agent.rule(player).kind, AGENT)
            env.step(keys.index(key))
            player.look()
        self.assertTrue(env.kills)
        s, plan = player.scene, agent.rule(player)
        self.assertEqual((plan.kind, plan.target), (WALK, (int(s.ex[0, 0]), int(s.ey[0, 0]))))
        self.assertEqual(env.shaping_total, 0)
        root = Root(s, env.raw, env.memory, env.elapsed, policy().initial_state(1), np.zeros(11), 0.0, killed=env.kills > 0)
        self.assertTrue(Dream(ScreenModel(), policy(), [root], np.zeros(2, int), np.random.default_rng(0)).killed.all())
        env.close()

    def test_copies_of_the_real_game_are_paid_like_training(self):
        env, net = AgentEnv(hall(monster=(9, 2), wand=(2, 2), asleep=True), text=True), policy()
        env.reset(3)
        player = Player(env, net.initial_state(1))
        player.look()
        player.root = Root(player.scene, env.raw, env.memory, 0, player.state, np.zeros(11), np.zeros(1)[0])
        copy = RealCopy(net, player, 5)
        step, pick = copy.step([1]), copy.step([8])               # l: onto the wand; pick it up
        self.assertAlmostEqual(float(step[0]), 0.01)              # a new square
        self.assertAlmostEqual(float(pick[0]), 0.5)
        env.close()

    def test_games_side_by_side_equal_games_one_by_one_without_chance(self):
        """The agent alone (no plans, no loops broken by dice within the first moves) plays the same in any width."""
        one, many = PlanningAgent(policy(), 'none', width=1), PlanningAgent(policy(), 'none', width=4)
        a = one.play('Easy', range(100, 106))
        b = many.play('Easy', range(100, 106))
        self.assertEqual([r['seed'] for r in a], [r['seed'] for r in b])
        self.assertEqual(len(b), 6)

    def test_a_game_that_the_planner_cannot_handle_goes_on_as_the_agent(self):
        class Odd(PlanningAgent):
            def plans(self, p):
                if p.env is self.odd:
                    raise IndexError('a map from another world')
                return super().plans(p)
        level = hall(monster=(5, 2), wand=(3, 2))
        for safe in (0, 1):
            agent = Odd(policy(), ScreenModel(), horizon=5, safe=safe)
            envs = [AgentEnv(level, text=True) for _ in range(2)]
            players, observations = [], [env.reset(7) for env in envs]
            agent.odd = envs[1]
            players = [Player(env, agent.policy.initial_state(1)) for env in envs]
            if safe:
                self.assertEqual(len(agent.moves(players, observations)), 2)
                self.assertEqual(agent.totals['failed'], 2)      # both together, then the odd one
                self.assertEqual(players[1].execution.kind[0], AGENT)
                self.assertGreater(len(players[0].scores), 1)
            else:
                self.assertRaises(IndexError, agent.moves, players, observations)
            for env in envs:
                env.close()

    def test_a_decision_can_be_watched_and_drawn(self):
        """tools/show_decision.py: the picture shows the imagined games that were scored."""
        from tools import show_decision
        env, note = AgentEnv(hall(), text=True), show_decision.Notebook()
        env.reset(0)
        net = policy()
        agent, player = PlanningAgent(net, ScreenModel(['']).eval(), horizon=6, copies=3), Player(env, net.initial_state(1))
        agent.watch = note
        agent.moves([player], [env.memory.encode(env.raw)])
        env.close()
        (d,) = note.decisions
        self.assertEqual((len(d['paths']), d['scores'].shape), (3 * len(d['plans']), (len(d['plans']), 3)))
        self.assertTrue(all(1 <= len(path) <= 6 for path in d['paths']))   # an untrained model wins or dies early
        self.assertEqual(d['plans'][0].kind, AGENT)
        for lang in 'en', 'pl':
            names = [show_decision.describe(plan, d['scene'], lang) for plan in d['plans']]
            self.assertIn({'en': 'to the wand', 'pl': 'do różdżki'}[lang], names)
            self.assertEqual(len(show_decision.draw(d, lang).axes), 3)

    def test_a_game_can_be_watched_in_a_page(self):
        """tools/watch_planning.py: one screen per move, and every imagined game starts at the player of that move."""
        from tools import watch_planning
        agent = PlanningAgent(policy(), ScreenModel(['']).eval(), horizon=5, copies=2)
        game = watch_planning.record(agent, hall(), 3, 'pl')
        self.assertIsNone(agent.watch)
        self.assertEqual(len(game['frames']), len(game['map']['diffs']) + 1)
        fresh = [f['d'] for f in game['frames'] if f['fresh']]
        self.assertEqual(fresh, list(range(len(game['decisions']))))
        for d in game['decisions']:
            starts = {tuple(q['player'][:2]) for plan in d['plans'] for q in plan['games']}
            self.assertEqual(len(starts), 1)
            for plan in d['plans']:
                self.assertEqual((len(plan['games']), len(plan['scores'])), (min(d['copies'], watch_planning.GHOSTS), d['copies']))
                self.assertTrue(all(len(q['player']) % 2 == 0 and len(q['player']) >= 4 for q in plan['games']))
        html = watch_planning.build([game], 'pl')
        self.assertIn('Co wyobraża sobie agent', html)
        self.assertNotIn('{intro}', html)

    def test_imagined_results_are_compared_with_real_ones(self):
        """tools/check_imagination.py: what was collected after a move, and the same weight for every game."""
        from tools import check_imagination
        agent = PlanningAgent(policy(), ScreenModel(['']).eval(), horizon=3, copies=1, gamma=0.5, width=2, rewards=dict(visit_bonus=0.01, death_penalty=1.0))
        games = check_imagination.play(agent, hall(asleep=True), range(3))
        self.assertEqual([g['seed'] for g in games], [0, 1, 2])
        for g in games:
            self.assertEqual(g['thoughts'][0][0], 0)
            self.assertTrue(all(t[0] < g['steps'] and t[1] == 'no wand, monster in view' for t in g['thoughts']))
            self.assertLess(max(abs(t[4]) for t in g['thoughts']), 2)
        near, far = (0, 'near', -1.0, 0.0, -1.0), (5, 'far', 0.5, 0.0, 1.0)
        rows = check_imagination.table([dict(thoughts=[near] * 3 + [far]), dict(thoughts=[(0, 'near', 1.0, 0.0, 1.0)])])
        self.assertEqual({k: (r['moves'], r['games'], r['truth'], r['error_imagined']) for k, r in rows.items()}, dict(near=(4, 2, 0.0, 0.0), far=(1, 1, 1.0, 0.5)))
        self.assertEqual((rows['near']['error_critic'], rows['far']['error_critic']), (1.0, 1.0))

    def test_two_equal_goals_do_not_turn_the_player_round(self):
        """On 24.12 the planner walked between two places for 500 moves because their scores changed places by chance."""
        env = AgentEnv(hall(monster=(37, 1), wand=(20, 2), width=40, asleep=True), text=True)
        env.reset(1)
        agent = PlanningAgent(policy(), ScreenModel(['']).eval(), copies=4)
        agent.bind(env)
        p = agent.player
        p.look()
        x, y = int(p.scene.x[0]), int(p.scene.y[0])
        goals = [Plan(WALK, (x + dx, y), steps_to(p.scene.terrain[0], (x + dx, y))) for dx in (5, 9)]
        agent.plans = lambda player: [Plan(AGENT), *goals]
        scores = []
        original, planning.imagine = planning.imagine, lambda game, plans, rows, *_: np.array(scores)[rows] + np.tile([0.1, -0.1], len(rows) // 2)
        try:
            for near in (True, False):   # with a monster near only a better plan counts, not the one under way
                p.threat = lambda: near
                for mine, other in ((0, 1), (1, 0)):
                    p.execution, p.goal = Execution([goals[mine]], np.zeros(1, int)), goals[mine].target
                    p.root = Root(p.scene, env.raw, env.memory, 0, policy().initial_state(1), np.zeros(11), 0.0)
                    scores[:] = [0.5, 0.0, 0.0]
                    scores[1 + mine], scores[1 + other] = 0.6, 0.61      # a little better: go on
                    self.assertIs(agent.think([p])[0], goals[mine])
                    scores[1 + other] = 0.7                              # clearly better: turn round
                    self.assertIs(agent.think([p])[0], goals[other])
                    scores[0], scores[1 + other] = 0.61, 0.0             # the agent's own plan is a little better
                    self.assertEqual(agent.think([p])[0].kind, AGENT if near else WALK)
        finally:
            planning.imagine = original
            env.close()

    def test_settings_are_checked(self):
        self.assertEqual(parse('plan:agent=a.npz,model=real,copies=8'), dict(agent='a.npz', model='real', copies=8))
        with self.assertRaises(ValueError):
            parse('plan:agent=a.npz,depth=3')
        with self.assertRaises(ValueError):
            parse('plan:model=real')


if __name__ == '__main__':
    unittest.main()
# // END GENAI
