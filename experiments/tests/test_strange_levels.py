"""Levels as somebody else may write them: doors, darkness, trees, boulders, traps, big maps, no wand."""
# // START GENAI — Claude, 26.12.2026
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from nle import nethack

from wand_agent.env import AgentEnv
from wand_agent.evaluate import level_name
from wand_agent.features import obs_dim
from wand_agent.maps import LevelFile
from wand_agent.planning import Execution, Plan, Player, PlanningAgent, WALK
from wand_agent.ppo import ActorCritic
from wand_agent.screen_model import (AWKWARD, CLOSED, DOOR, FAR, FLOOR, MOVES, NO_WAY, UNKNOWN, WALL, WATER, H, W, ScreenModel, Ways, door_moves,
                                     follow, is_dark, steps_to, terrain_of)
from wand_agent.solver import MANY

ROOT, SEED = Path(__file__).resolve().parents[1], 363_000_000


def level(*rows, more='', lit=True, name='mylevel', folder):
    """A des-file with this map, written into folder."""
    path = Path(folder, f'level{len(os.listdir(folder))}.des')
    path.write_text(f'MAZE: "{name}", \' \'\nFLAGS:hardfloor\nINIT_MAP: solidfill,\' \'\nGEOMETRY:center,center\nMAP\n' + '\n'.join(rows) +
                    f'\nENDMAP\nREGION:(0,0,{len(rows[0]) - 1},{len(rows) - 1}),{"lit" if lit else "unlit"},"ordinary"\n{more}')
    return LevelFile(str(path), horizon=300)


def brain():
    torch.manual_seed(0)
    return ActorCritic(obs_dim(False, True), 11, hidden=(16,), lstm=16)


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def play(self, spec, moves=300, seed=SEED, **settings):
        """A game of the planner that has learned nothing: rules and the shortest ways only. -> its player and the last metrics"""
        torch.manual_seed(1)
        agent = PlanningAgent(brain(), ScreenModel(), copies=0, **settings)
        env = AgentEnv(spec, text=True)
        self.addCleanup(env.close)
        obs, player, metrics = env.reset(seed), Player(env, agent.policy.initial_state(1), np.random.default_rng(0)), {}
        self.places = [tuple(map(int, env.raw['blstats'][:2]))]
        for _ in range(moves):
            obs, _, done, metrics = env.step(agent.moves([player], [obs])[0])
            self.places.append(tuple(map(int, env.raw['blstats'][:2])))
            if done:
                break
        return player, metrics


class SymbolTests(Case):
    def test_ground_by_symbol(self):
        kinds = {0: UNKNOWN, 1: WALL, 11: WALL, 12: FLOOR, 13: FLOOR, 14: FLOOR, 15: WALL, 16: WALL, 17: WALL, 18: WALL, 19: FLOOR, 20: FLOOR,
                 21: FLOOR, 22: FLOOR, 24: FLOOR, 28: FLOOR, 31: FLOOR, 32: WATER, 34: WATER, 41: WATER, 50: FLOOR}
        glyphs = np.full((H, W), nethack.GLYPH_CMAP_OFF)
        glyphs[0, :len(kinds)] += list(kinds)
        np.testing.assert_array_equal(terrain_of(glyphs)[0, :len(kinds)], list(kinds.values()))
        self.assertEqual((DOOR.sum(), CLOSED.sum()), (4, 2))
        self.assertTrue(AWKWARD[nethack.GLYPH_CMAP_OFF + 54])   # a hole

    def test_the_known_levels_look_as_before(self):
        rng = np.random.default_rng(0)
        for name in ('Pro', 'River', 'Peek6', 'ArenaPillars', 'HardMirror'):
            env = AgentEnv(name, text=True)
            env.reset(SEED)
            for _ in range(150):
                chars, glyphs = env.raw['chars'], env.raw['glyphs']
                plain = np.full((H, W), FLOOR)
                plain[chars == ord(' ')], plain[np.isin(chars, (124, 45))], plain[chars == ord('}')] = UNKNOWN, WALL, WATER
                plain[nethack.glyph_is_monster(glyphs) | nethack.glyph_is_object(glyphs)] = FLOOR
                np.testing.assert_array_equal(terrain_of(glyphs), plain)
                self.assertFalse(is_dark(glyphs, *map(int, env.raw['blstats'][:2])), name)
                if env.step(int(rng.integers(8)))[2]:
                    env.reset(SEED + 1)
            env.close()


class WayTests(Case):
    def test_ways_with_refused_moves(self):
        rng = np.random.default_rng(1)
        terrain = np.full((H, W), UNKNOWN, np.int8)
        terrain[3:12, 5:17] = np.where(rng.random((9, 12)) < 0.75, FLOOR, WALL)
        doors = np.zeros((H, W), bool)
        ys, xs = np.nonzero(terrain == FLOOR)
        pick = rng.choice(len(xs), 10, replace=False)
        doors[ys[pick], xs[pick]] = True
        refused = {(int(xs[i]), int(ys[i]), int(rng.integers(8))) for i in rng.choice(len(xs), 25, replace=False)}
        shut = door_moves(doors, refused)
        ways = Ways(terrain, shut)
        for b in range(0, len(ways.x), 7):   # the same distances square by square and all at once
            field = steps_to(terrain, (int(ways.x[b]), int(ways.y[b])), shut)
            steps = ways.steps[:-1, b].astype(int)
            np.testing.assert_array_equal(np.where(steps == NO_WAY, FAR, steps), field[ways.y, ways.x])
            for a in range(len(ways.x)):     # and there is a way: every step down the field is allowed and leads one square closer
                x, y = int(ways.x[a]), int(ways.y[a])
                if 0 < field[y, x] < FAR:
                    s = type('Scene', (), dict(x=np.array([x]), y=np.array([y]), alive=np.zeros((1, 1), bool), mx=np.zeros((1, 1), int), my=np.zeros((1, 1), int)))
                    (key,), (there,), (stuck,) = follow(s, np.zeros(1, int), field[None], shut=shut[None])
                    self.assertFalse(there or stuck or shut[y, x, key])
                    self.assertEqual(field[y + MOVES[key][1], x + MOVES[key][0]], field[y, x] - 1)
        self.assertIsNone(door_moves(np.zeros((H, W), bool)))
        self.assertFalse(shut[ys, xs][:, :4].sum() > len(refused))   # straight moves through doors are fine

    def test_through_every_kind_of_door(self):
        rows = '-----------', '|....|....|', '|....|....|', '|....|....|', '-----------'
        for kind in ('open', 'closed', 'nodoor', 'broken'):
            spec = level(*rows, more=f'DOOR:{kind},(5,2)\nBRANCH:(4,1,4,1),(0,0,0,0)\nSTAIR:(6,1),down\n', folder=self.folder)
            player, metrics = self.play(spec)
            self.assertTrue(metrics['success'], kind)
            self.assertLessEqual(len(player.refused), 1, kind)
            self.assertLess(metrics['steps'], 40, kind)      # a closed door may be stuck a few times

    def test_a_locked_door_is_tried_once(self):
        rows = '-----------', '|....|....|', '|....|....|', '|....|....|', '|---.|.----', '   |...|   ', '   -----   '
        spec = level(*rows, more='DOOR:locked,(5,2)\nBRANCH:(1,2,1,2),(0,0,0,0)\nSTAIR:(9,2),down\n', folder=self.folder)
        player, metrics = self.play(spec)
        self.assertTrue(metrics['success'])
        self.assertLess(metrics['steps'], 60)

    def test_trees_and_boulders(self):
        rows = '-----------', '|....T....|', '|....T....|', '|....T....|', '|.........|', '-----------'
        spec = level(*rows, more='BRANCH:(1,1,1,1),(0,0,0,0)\nSTAIR:(9,1),down\n', folder=self.folder)
        _, metrics = self.play(spec)
        self.assertTrue(metrics['success'])
        rows = '-----------', '|.........|', '-----------'         # no way round: it is pushed
        spec = level(*rows, more='BRANCH:(1,1,1,1),(0,0,0,0)\nSTAIR:(4,1),down\nOBJECT:(\'`\',"boulder"),(3,1)\n', folder=self.folder)
        player, metrics = self.play(spec)
        self.assertTrue(metrics['success'] and player.push)

    def test_traps_are_walked_round_when_possible(self):
        rows = '-----------', '|.........|', '|.........|', '-----------'
        spec = level(*rows, more='BRANCH:(1,1,1,1),(0,0,0,0)\nSTAIR:(9,1),down\n', folder=self.folder)
        env = AgentEnv(spec, text=True)
        self.addCleanup(env.close)
        env.reset(SEED)
        player = Player(env, None)
        x, y = map(int, env.raw['blstats'][:2])
        env.raw['glyphs'][y, x + 1] = nethack.GLYPH_CMAP_OFF + 54   # as if we saw a hole
        env.raw['inv_strs'][0, :4] = list(b'wand')
        player.env.memory.exits = {(x + 8, y)}
        player.look()
        self.assertEqual((player.walk[y, x + 1], player.scene.terrain[0][y, x + 1], player.push), (WALL, FLOOR, False))
        player.env.memory.exits = {(x + 1, y)}                      # what we want lies on it
        player.look()
        self.assertTrue(player.push and player.walk[y, x + 1] == FLOOR)


class LightTests(Case):
    def test_exploring_in_the_dark(self):
        rows = '--------------', '|............|', '|............|', '|............|', '|............|', '|............|', '--------------'
        spec = level(*rows, more='BRANCH:(1,1,1,1),(0,0,0,0)\nSTAIR:(12,5),down\n', lit=False, folder=self.folder)
        player, metrics = self.play(spec)
        self.assertTrue(player.dark and metrics['success'])
        self.assertLess(metrics['steps'], 120)

    def test_a_corridor_without_light(self):
        rows = '-----              ', '|...|   ###### ----', '|...#####    #+...|', '|...|         |...|', '-----         -----'
        spec = level(*rows, more='REPLACE_TERRAIN:(4,2,4,2),\'#\',\'.\',100%\nDOOR:closed,(14,2)\nBRANCH:(1,1,1,1),(0,0,0,0)\nSTAIR:(16,3),down\n',
                     folder=self.folder)
        player, metrics = self.play(spec)
        self.assertTrue(metrics['success'])


    def test_mazes_in_bare_rock(self):
        """No walls are drawn there: behind a square that must be rock there may be another corridor."""
        rows = '.......', '.     .', '. ... .', '. . . .', '. . ...', '.      ', '.......'
        spec = level(*rows, more='BRANCH:(6,6,6,6),(0,0,0,0)\nSTAIR:(2,4),down\n', folder=self.folder)
        _, metrics = self.play(spec)
        self.assertTrue(metrics['success'])
        self.assertLess(metrics['steps'], 80)


class PlannerTests(Case):
    def test_a_large_map_is_cut(self):
        rows = ['.' * 70] * 17
        spec = level(*rows, more='BRANCH:(1,1,1,1),(0,0,0,0)\nSTAIR:(68,15),down\nOBJECT:(\'/\',"death"),(10,10),blessed\n', folder=self.folder)
        player, metrics = self.play(spec)
        self.assertTrue(metrics['success'])
        ways = player.known_ways()
        self.assertLessEqual(len(ways.x), MANY)
        self.assertLess(ways.index[int(player.scene.y[0]), int(player.scene.x[0])], len(ways.x))

    def test_to_the_stairs_when_there_is_no_wand(self):
        rows = '-------------------', '|.................|', '-------------------'
        spec = level(*rows, more='BRANCH:(8,1,8,1),(0,0,0,0)\nSTAIR:(17,1),down\n', folder=self.folder)
        _, metrics = self.play(spec)
        self.assertTrue(metrics['success'])
        self.assertLessEqual(metrics['steps'], 12)

    def test_wands_are_never_cut_from_the_list_of_objects(self):
        rows = '-------------', '|...........|', '|...........|', '-------------'
        gems = ''.join(f"OBJECT:'*',({x},{y})\n" for x in range(2, 7) for y in (1, 2))
        spec = level(*rows, more=f'BRANCH:(1,1,1,1),(0,0,0,0)\n{gems}OBJECT:(\'/\',"death"),(11,2),blessed\nSTAIR:(11,1),down\n', folder=self.folder)
        player, metrics = self.play(spec)
        self.assertTrue(player.env.armed and metrics['success'])

    def test_walks_do_not_go_through_doors_diagonally(self):
        doors = np.zeros((H, W), bool)
        doors[5, 5] = True
        terrain = np.full((H, W), FLOOR, np.int8)
        terrain[:, 5] = WALL
        terrain[5, 5] = FLOOR
        shut = door_moves(doors)
        plan = Plan(WALK, (6, 4), steps_to(terrain, (6, 4), shut), shut=shut)
        self.assertEqual(plan.field[4, 4], 4)
        self.assertEqual(steps_to(terrain, (6, 4))[4, 4], 2)
        self.assertTrue(Execution([plan], np.zeros(3, int)).shut[0, 5, 5, 4])


class SourceTests(Case):
    def test_relative_paths_and_other_names(self):
        spec = level('-----', '|...|', '-----', more='BRANCH:(1,1,1,1),(0,0,0,0)\nSTAIR:(3,1),down\n', name='somebody\'s level', folder=self.folder)
        before = os.getcwd()
        os.chdir(self.folder)
        try:
            env = AgentEnv(LevelFile(os.path.basename(spec.path)), text=True)
        finally:
            os.chdir(before)
        env.reset(SEED)
        self.assertEqual(int((env.raw['chars'] == ord('>')).sum()), 1)
        env.close()

    def test_environments_by_name(self):
        self.assertEqual(level_name('MiniHack-Room-5x5-v0'), 'MiniHack-Room-5x5-v0')
        with self.assertRaisesRegex(Exception, 'no such environment'):
            level_name('MiniHack-Moon-v0')
        _, metrics = self.play('MiniHack-Room-Random-5x5-v0')
        self.assertTrue(metrics['success'])

    def test_the_practice_levels_load(self):
        files = sorted((ROOT / 'levels' / 'rehearsal').glob('*.des'))
        self.assertEqual(len(files), 5)
        for file in files:
            env = AgentEnv(LevelFile(str(file)), text=True)
            env.reset(SEED)
            env.close()


if __name__ == '__main__':
    unittest.main()
# // END GENAI
