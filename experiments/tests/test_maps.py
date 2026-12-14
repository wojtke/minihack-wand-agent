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


if __name__ == '__main__':
    unittest.main()
