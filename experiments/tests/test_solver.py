"""The exact play against a known monster (solver.py) and what the planner does with it."""
# // START GENAI — Claude, 25.12.2026
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from wand_agent.env import AgentEnv
from wand_agent.maps import MapSpec
from wand_agent.planning import SHOT, Execution, Hidden, Plan, Player, PlanningAgent
from wand_agent.ppo import ActorCritic
from wand_agent.features import obs_dim
from wand_agent.screen_model import (DIRECTION, FIRE, FLOOR, MOVES, NO_PROMPT, NO_WAY, PATCH, REACH, UNKNOWN, WALL, WHICH_WAND, ZAP, H, W,
                                     Dream, ScreenModel, Tracker, Ways, monster_inputs, steps_to)
from wand_agent.solver import GAMMA, LITTLE, PRICE, SOME, UNSEEN, Duel, Habits, Physics

SIZE = REACH + 1


class Chaser:
    """A monster that comes one square closer on the shortest way. lost: how often the model says a square off the known map."""

    def __init__(self, lost=0.):
        self.lost = lost

    def moves(self, terrain, ways):
        n = len(ways.x)
        near = np.stack([np.arange(n)] + [ways.index[ways.y + dy, ways.x + dx] for dx, dy in MOVES], 1)       # [monster, 9]
        left = np.where(near[..., None] == np.arange(n), NO_WAY, ways.steps[near][..., :n].astype(int))       # [monster, 9, player]
        goes = np.full((n, n, SOME), n)
        goes[..., 0] = near[np.arange(n), left.argmin(1).T]
        chance = np.zeros((n, n, SOME), np.float32)
        chance[..., 0], chance[..., 1] = 1 - self.lost, self.lost
        return chance, goes


def physics(hit=1., back=0., death=(1., 0., 0., 0.), wins=0., habits=None):
    """Rules that we choose, in place of those learned by the networks."""
    far, way = np.mgrid[0:SIZE, 0:SIZE]
    table = np.where((far > 0) & (far <= way), hit, 0.)
    return SimpleNamespace(habits=habits or Chaser(), hit=np.stack([table, table], 2), back=np.full((SIZE, 2), back), death=np.array(death),
                           wakes=0.1, asleep=np.zeros(5), wins=lambda terrain, exits: np.full((SIZE, SIZE), wins))


def ground(*rows, x=5, y=5):
    """'.' floor, '#' wall, ' ' not seen; the first sign is at (x, y)."""
    terrain = np.full((H, W), UNKNOWN, np.int8)
    for j, row in enumerate(rows):
        for i, sign in enumerate(row):
            terrain[y + j, x + i] = {'.': FLOOR, '#': WALL, ' ': UNKNOWN}[sign]
    return terrain


ROOM = '#######', '#....##', '#.#...#', '#....##', '#######'


def slowly(duel, rules, terrain, exits, armed, take=None, turns=150):
    """The same values, written down square by square as the game goes: a move, the danger next to the monster, its move."""
    ways, n = duel.ways, duel.n
    chance, goes = rules.habits.moves(terrain, ways)
    square = lambda x, y: int(ways.index[y, x])
    ends = [square(*e) for e in exits]
    rest = [max((GAMMA ** float(ways.steps[p, e]) for e in ends if ways.steps[p, e] < NO_WAY), default=UNSEEN) for p in range(n)]
    value = {(p, m): float(p in ends) for p in range(n) for m in range(n)}

    def after(p, m):
        dx, dy = abs(int(ways.x[p] - ways.x[m])), abs(int(ways.y[p] - ways.y[m]))
        close = 0 if max(dx, dy) <= 1 else {2: 1 if ways.steps[p, m] == 2 else 2, 3: 2}.get(max(dx, dy), 3)
        return 0. if p == m else (1 - rules.death[close]) * sum(float(c) * value[p, int(g) if g < n else m] for c, g in zip(chance[p, m], goes[p, m]) if c)

    def zap(p, m):
        dx, dy = int(ways.x[m] - ways.x[p]), int(ways.y[m] - ways.y[p])
        far = max(abs(dx), abs(dy))
        if not far or far > REACH or not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
            return 0.
        sx, sy, way = np.sign(dx), np.sign(dy), 0
        while way < REACH and terrain[ways.y[p] + (way + 1) * sy, ways.x[p] + (way + 1) * sx] == FLOOR:
            way += 1
        hit = float(rules.hit[far, way, int(sx != 0 and sy != 0)])
        return 0. if hit <= LITTLE else (1 - float(rules.back[way, 0])) * (1 - PRICE) * (hit * rest[p] + (1 - hit) * after(p, m))
    for _ in range(turns):
        new = {}
        for p, m in value:
            best = max((after(square(ways.x[p] + dx, ways.y[p] + dy), m) for dx, dy in MOVES if terrain[ways.y[p] + dy, ways.x[p] + dx] == FLOOR), default=0.)
            if armed:
                best = max(best, zap(p, m))
            elif p == duel.wand:
                best = max(best, float(take[p, m]))
            new[p, m] = 1. if p in ends else GAMMA * best
        value = new
    return np.array([[value[p, m] for m in range(n)] for p in range(n)])


class DuelTests(unittest.TestCase):
    def test_the_values_agree_with_a_slow_and_simple_calculation(self):
        terrain, exits, wand = ground(*ROOM), ((10, 7),), (6, 8)
        rules = physics(hit=0.7, back=0.2, death=(0.9, 0.3, 0.1, 0.))
        ways = Ways(terrain)
        duel = Duel(rules, terrain, ways, exits, wand)
        armed = slowly(duel, rules, terrain, exits, True)
        np.testing.assert_allclose(duel.armed, armed, atol=0.01)
        self.assertGreater(np.ptp(armed), 0.8)            # not all the same
        duel.without_wand()
        np.testing.assert_allclose(duel.unarmed, slowly(duel, rules, terrain, exits, False, duel.after_armed), atol=0.01)

    def test_a_monster_does_not_leave_the_known_map(self):
        """Whatever the network says about squares that nobody has seen: a far square of the map must not matter."""
        rules, near = physics(habits=Chaser(lost=0.5)), ground('.........')
        far = near.copy()
        far[H - 2, W - 3] = FLOOR                         # the last floor square of the map, without a way there
        a, b = (Duel(rules, t, Ways(t), ((5, 5),)) for t in (near, far))
        self.assertEqual((a.n, b.n), (9, 10))
        np.testing.assert_allclose(a.armed, b.armed[:9, :9], atol=1e-6)
        np.testing.assert_allclose(a.after_armed[:9], b.after_armed[:9, :9], atol=1e-6)

    def test_looking_farther_ahead_never_looks_worse(self):
        """With n sweeps only what can be won within n turns counts; so the values grow with n up to the full ones."""
        terrain = ground(*ROOM)
        duels = [Duel(physics(hit=0.7, back=0.1), terrain, Ways(terrain), ((10, 7),), sweeps=n) for n in (1, 2, 4, 8, 100)]
        for few, many in zip(duels, duels[1:]):
            self.assertGreaterEqual((many.armed - few.armed).min(), -1e-6)
        self.assertLess(duels[0].armed.mean(), 0.7 * duels[-1].armed.mean())

    def test_nobody_zaps_at_nobody_to_let_a_turn_pass(self):
        terrain = ground(*ROOM)
        duel = Duel(physics(), terrain, Ways(terrain), ((10, 7),))
        p, m = np.nonzero((duel.hit <= LITTLE) & ~np.isin(np.arange(duel.n), duel.exits)[:, None])
        self.assertGreater(len(p), 20)
        np.testing.assert_allclose(duel.armed[p, m], GAMMA * duel.after_armed[duel.next[p], m[:, None]].max(1), atol=2e-3)

    def test_the_stairs_may_be_in_what_has_not_been_seen(self):
        """In Easy the kill wins and there are no stairs. A small known part of another map looks the same, but there it goes on."""
        terrain, rules = ground('.........'), physics(wins=0.5)
        at = lambda more: Duel(rules, terrain, Ways(terrain), more=more).killed[0, 5]
        self.assertAlmostEqual(at(False), 0.5, 5)
        self.assertAlmostEqual(at(True), 0.5 + 0.5 * UNSEEN, 5)

    def test_without_monsters_the_wand_comes_first(self):
        terrain = ground('.........')
        duel = Duel(physics(), terrain, Ways(terrain), ((13, 5),), (5, 5))
        left, right = 3, 1                                # 'h' and 'l' of the keys kljhunby
        unarmed, armed = duel.alone(4, False), duel.alone(4, True)
        self.assertGreater(unarmed[left], unarmed[right])
        self.assertGreater(armed[right], armed[left])
        self.assertEqual(unarmed[0], 0)                   # a wall
        self.assertAlmostEqual(unarmed[left], GAMMA ** (3 + 8), 5)

    def test_habits_are_what_the_network_says(self):
        """Answers are kept by the kind of surroundings; on another map and for all eight ways to look they must stay right."""
        torch.manual_seed(3)
        model = ScreenModel(['']).eval()
        habits = Habits(model.monster)
        for terrain in ground(*ROOM), ground('.... ....', '#........', '..#.....#', x=20, y=9):
            ways = Ways(terrain)
            chance, goes = habits.moves(terrain, ways)
            n = len(ways.x)
            p, m = (i.ravel() for i in np.mgrid[0:n, 0:n])
            keep = p != m
            p, m, one = p[keep], m[keep], np.ones((keep.sum(), 1), int)
            s = SimpleNamespace(alive=one > 0, mx=ways.x[m][:, None], my=ways.y[m][:, None], map=np.zeros(len(p), int), terrain=terrain[None], still=one)
            _, x, offsets = monster_inputs(s, ways.x[p], ways.y[p])
            with torch.inference_mode():
                says = model.monster(torch.from_numpy(x)).softmax(1).numpy()
            likely = np.sort(says, 1)[:, ::-1][:, :SOME]
            np.testing.assert_allclose(np.sort(chance[p, m], 1)[:, ::-1], likely / likely.sum(1, keepdims=True), atol=1e-5)
            best = offsets[np.arange(len(p)), says.argmax(1)]
            index = ways.index[ways.y[m] + best[:, 1], ways.x[m] + best[:, 0]]
            np.testing.assert_array_equal(goes[p, m, 0], index)


def halls(monsters, wand=(2, 2), asleep=True, width=16, stairs=None):
    grid = np.full((5, width), ' ')
    grid[1:-1, 1:-1] = '.'
    return MapSpec('hall', {}, grid, (1, 2), wand, stairs or (width - 2, 1), [('minotaur', m) for m in monsters], horizon=100, asleep=asleep)


class MemoryTests(unittest.TestCase):
    def test_a_monster_that_is_stuck_is_not_asleep(self):
        tracker = Tracker()
        for place in (9, 3), (8, 3), (8, 3), (8, 3), (8, 3):
            tracker.update([place, (20, 5)], True)
        self.assertEqual((tracker.codes([(8, 3)]), tracker.awake), ([4], {(8, 3)}))   # the other one has never moved
        lost = Hidden((8, 3), 4, awake=True)
        self.assertEqual((lost.still, Hidden((20, 5), 4).still), (1, 4))               # and out of sight it goes on walking

    def test_a_zap_is_given_up_when_the_game_does_not_ask(self):
        """An empty wand: "You wrest.." or "Nothing happens" and no question. The third input would be a step to the monster."""
        own, keys = np.array([3]), []
        for modes in (NO_PROMPT, WHICH_WAND, DIRECTION), (NO_PROMPT, WHICH_WAND, NO_PROMPT), (NO_PROMPT, NO_PROMPT, NO_PROMPT):
            shot = Execution([Plan(SHOT, key=1)], np.zeros(1, int))
            keys.append([int(shot.actions(SimpleNamespace(mode=np.array([mode])), own)[0]) for mode in modes])
            self.assertFalse(shot.busy[0])
        self.assertEqual(keys, [[ZAP, FIRE, 1], [ZAP, FIRE, 3], [ZAP, 3, 3]])

    def test_one_ray_can_kill_two(self):
        """Both are gone from the screen, and none of them is looked for behind a corner."""
        env, both = AgentEnv(halls([(6, 2), (8, 2)]), text=True), 0
        for seed in range(12):
            env.reset(seed)
            player, done = Player(env, None), False
            pace, rng = np.full((5, 3), 1 / 3), np.random.default_rng(0)
            player.look(pace, rng)
            for key in 'l,zfl':
                _, _, done, _ = env.step('kljhunby,zf'.index(key))
                if done:
                    break
                player.look(pace, rng)
            if not done and env.kills and not player.scene.alive.any():
                both += 1
                self.assertEqual(player.hidden, [])
        env.close()
        self.assertGreater(both, 0)


class AgentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.net = ActorCritic(obs_dim(text=True), 11, (32, 32), 'relu', True, 16, 2).eval()
        self.model = ScreenModel(['']).eval()

    def test_a_game_does_not_depend_on_the_games_beside_it(self):
        def games(width):
            agent = PlanningAgent(self.net, self.model, copies=0, solve=1, width=width)
            return [(r['steps'], r['end_status']) for r in agent.play(halls([(12, 2)], asleep=False), range(5))]
        self.assertEqual(games(1), games(4))

    def test_the_planner_can_do_without_the_rules(self):
        """rules=0: imagined games go on as the agent's own network would; nobody tells them how the game is played."""
        agent, guided = PlanningAgent(self.net, self.model, copies=2, horizon=5, rules=0), []
        old = Dream.guide
        Dream.guide = lambda game, own, free: guided.append(bool(np.any(free))) or old(game, own, free)
        try:
            agent.play(halls([(12, 2)], asleep=False), range(1))
        finally:
            Dream.guide = old
        self.assertGreater(len(guided), 10)
        self.assertFalse(any(guided))
        with self.assertRaises(ValueError):
            PlanningAgent(self.net, self.model, copies=0, rules=0)

    def test_errors_never_stop_a_safe_player(self):
        """On an unknown level nothing may break the evaluation: the agent goes on alone and the errors are counted."""
        for broken in ('look', 'solved', 'by_rules', 'prepare', 'think', '_time_to_think'):
            agent = PlanningAgent(self.net, self.model, copies=0, solve=int(broken != 'by_rules'), safe=1)

            def fail(*args):
                raise RuntimeError('an unknown map')
            old = Player.look
            if broken == 'look':
                Player.look = fail
            else:
                setattr(agent, broken, fail)
            try:
                rows = agent.play(halls([(12, 2)], asleep=False), range(1))
            finally:
                Player.look = old
            self.assertEqual(len(rows), 1)
            self.assertGreater(agent.totals['failed'], 0, broken)

    def test_the_time_of_the_solver_is_counted(self):
        agent = PlanningAgent(self.net, self.model, copies=0, solve=1)
        agent.play(halls([(12, 2)], asleep=False), range(1))
        self.assertGreater(agent.totals['seconds'], 0)
        self.assertGreater(agent.totals['moves'], 0)


if __name__ == '__main__':
    unittest.main()
# // END GENAI
