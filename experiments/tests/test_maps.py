import unittest

import numpy as np

from wand_agent import maps
from wand_agent.env import AgentEnv
from wand_agent.native import MAP_LEVEL_NAMES
from wand_agent.truth import read_level


class MapLevels(unittest.TestCase):
    def test_names_match(self):
        self.assertEqual(tuple(maps.MAP_LEVELS), MAP_LEVEL_NAMES)

    def test_head_start(self):
        # Maps with one minotaur leave the player 3-4 spare turns, give or take the placement tolerance.
        for name, (family, _) in maps.MAP_LEVELS.items():
            if family == 'horde':
                continue
            races = [maps.map_for(name, s).race for s in range(100_000_000, 100_000_020)]
            self.assertGreaterEqual(min(races), 2.5, name)

    def test_training_and_evaluation_maps_differ(self):
        # Ring once had 3 layouts in all, so most evaluation maps were also training maps.
        def key(m):
            return m.grid.tobytes(), m.grid.shape, str(m.start), str(m.wand), str(m.stairs), str(m.monsters)
        for name in maps.MAP_LEVELS:
            train = [key(maps.map_for(name, s)) for s in range(1000)]
            evaluation = [key(maps.map_for(name, s)) for s in range(100_000_000, 100_000_100)]
            seen = set(train)
            self.assertLessEqual(sum(k in seen for k in evaluation), 2, name)
            self.assertGreaterEqual(len({k[0] for k in train}), 50, name)   # distinct layouts, not only placements

    def test_training_without_flips(self):
        for options, flips in (({}, {'', 'x', 'y', 'xy'}), ({'mirror_maps': False}, {''})):
            env = AgentEnv('Arena', **options)
            try:
                seen = set()
                for seed in range(40):
                    env.reset(seed)
                    seen.add(env.spec.mirror)
                    start = tuple(map(int, env.raw['blstats'][:2]))
                    stairs = read_level(env.native, env.raw).stairs()[0]
                    self.assertEqual(start[0] > stairs[0], 'x' in env.spec.mirror)
                self.assertEqual(seen, flips)
            finally:
                env.close()

    def test_seed_picks_a_flip_and_the_game_shows_it(self):
        flips = {maps.map_for('Arena', s).mirror for s in range(100_000_000, 100_000_040)}
        self.assertEqual(flips, {'', 'x', 'y', 'xy'})
        plain = maps.generate('arena', 7, mirror=False, pillars=0.05)
        flipped = maps.mirrored(plain, flip_x=True)
        self.assertEqual(flipped.race, plain.race)
        self.assertEqual(maps.race_of(flipped.grid, flipped.start, flipped.monsters[0][1], flipped.wand),
                         maps.race_of(plain.grid, plain.start, plain.monsters[0][1], plain.wand))
        env = AgentEnv('Arena')
        try:
            for seed in range(100_000_000, 100_000_040):
                spec = maps.map_for('Arena', seed)
                env.reset(seed)
                x, y = map(int, env.raw['blstats'][:2])
                # The stairs may be out of sight (behind pillars): read them from the game itself.
                stairs = read_level(env.native, env.raw).stairs()[0]
                self.assertEqual(x > stairs[0], 'x' in spec.mirror, (seed, spec.mirror))   # start on the right
                self.assertEqual(y > stairs[1], spec.start[1] > spec.stairs[1], (seed, spec.mirror))
        finally:
            env.close()

    def test_new_map_every_reset(self):
        env = AgentEnv('Ring3')
        try:
            seen = []
            for seed in (5, 6, 5):
                env.reset(seed)
                level = read_level(env.native, env.raw)
                spec = maps.map_for('Ring3', seed)
                self.assertEqual(int((level.walkable()).sum()), int((spec.grid == maps.FLOOR).sum()))
                seen.append(level.wands()[0])
            self.assertEqual(seen[0], seen[2])     # same seed, same map
            self.assertEqual(env.level, 'Ring3')
        finally:
            env.close()


class Truth(unittest.TestCase):
    def test_the_closest_minotaur_and_its_own_track(self):
        from wand_agent.truth import Level
        monsters = [(10, 5, 0, 'minotaur'), (40, 5, 0, 'minotaur')]   # memory order: leftmost first
        level = Level(None, None, [], monsters, {(10, 5): [(9, 5)], (40, 5): [(41, 5)]})
        self.assertEqual(level.monster('minotaur'), (10, 5))
        self.assertEqual(level.monster('minotaur', near=(38, 6)), (40, 5))
        self.assertEqual(level.track('minotaur', near=(38, 6)), [(41, 5)])
        self.assertIsNone(level.monster('ogre', near=(1, 1)))


class MirroredLevels(unittest.TestCase):
    def test_mirror_is_the_original_flipped(self):
        for level in ('Easy', 'Medium', 'Hard'):
            screens = []
            for name in (level, level + 'Mirror'):
                env = AgentEnv(name)
                try:
                    env.reset(100_000_000)
                    chars = env.raw['chars'].copy()
                finally:
                    env.close()
                chars[chars == ord('@')] = ord('.')   # Hard: the start square is random in its room
                ys, xs = np.nonzero(chars != 32)
                screens.append(chars[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
            plain, mirror = screens
            if level == 'Hard':   # the wand lies in a random square of the start room
                plain, mirror = plain.copy(), mirror.copy()
                plain[plain == ord('/')] = mirror[mirror == ord('/')] = ord('.')
            np.testing.assert_array_equal(mirror, plain[:, ::-1], level)


if __name__ == '__main__':
    unittest.main()
