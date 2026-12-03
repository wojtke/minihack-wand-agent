import unittest

import numpy as np

from wand_agent.agents import load_agent, parse_oracle
from wand_agent.env import AgentEnv
from wand_agent.native import KEYS
from wand_agent.solvability import Oracle, classify, oracle_spec, play, start_facts, variants
from wand_agent.trajectory import record_game
from wand_agent.truth import read_level

SEEDS = range(100_000_000, 100_000_008)


class TruthTests(unittest.TestCase):
    def test_level_from_memory_matches_the_screen(self):
        for level in ('Hard', 'Pro'):
            env = AgentEnv(level)
            try:
                for seed in SEEDS:
                    env.reset(seed)
                    truth = read_level(env.native, env.raw)   # raises if walls/floor disagree
                    self.assertEqual(len(truth.wands()), 1)
                    self.assertIsNotNone(truth.monster('minotaur'))
                    self.assertEqual(len(truth.stairs(down=True)), 1)
                    screen = env.raw['glyphs']
                    player = tuple(int(v) for v in env.raw['blstats'][:2])
                    full = truth.glyphs(screen, player)
                    shown = screen != screen[0, 0]
                    np.testing.assert_array_equal(full[shown], screen[shown])
                    (x, y), = truth.wands()
                    if chr(env.raw['chars'][y, x]) != '@':
                        visible = np.argwhere(env.raw['chars'] == ord('/'))
                        if len(visible):
                            self.assertEqual([y, x], visible[0].tolist())
            finally:
                env.close()

    def test_reading_memory_does_not_change_the_game(self):
        games = []
        for read in (False, True):
            env = AgentEnv('Pro')
            try:
                env.reset(100_000_003)
                screens = []
                for t in range(60):
                    if read:
                        read_level(env.native)
                    env.step(KEYS.index('kljh'[t % 4]))
                    screens.append(env.raw['glyphs'].copy())
                games.append(screens)
            finally:
                env.close()
        for a, b in zip(*games):
            np.testing.assert_array_equal(a, b)


class SolvabilityTests(unittest.TestCase):
    def test_hard_wand_in_wall_is_found_and_classified(self):
        env = AgentEnv('Hard')
        try:
            facts = start_facts(env, 100_000_006)
        finally:
            env.close()
        self.assertTrue(facts['wand_in_wall'])
        row = classify(dict(seed=100_000_006, **facts, winning_variant=None, endings={}), set())
        self.assertEqual(row['verdict'], 'unwinnable: wand in wall')
        # An agent's win would be a proof, whatever the oracle did.
        row = classify(dict(seed=1, wand_in_wall=False, winning_variant=None, endings={}), {'run'})
        self.assertEqual((row['verdict'], row['proof']), ('winnable', 'agent'))

    def test_oracle_wins_ordinary_seeds(self):
        for level, seed in (('Hard', 100_000_000), ('Pro', 100_000_003)):
            self.assertTrue(play(level, seed, Oracle())['success'], (level, seed))

    def test_oracle_spec_round_trip_and_replay_records_the_full_map(self):
        variant = variants(7)[6]
        self.assertEqual(parse_oracle(oracle_spec(variant)), variant)
        agent = load_agent('oracle')
        game = record_game(agent, 'Hard', 100_000_000)
        self.assertTrue(game['result']['success'])
        self.assertIsNotNone(game['truth'])
        self.assertEqual(len(game['truth']['diffs']), len(game['frames']) - 1)
        self.assertIsNotNone(game['frames'][0]['true_wand'])
        self.assertIsNotNone(game['frames'][0]['true_minotaur'])
        # The oracle's chosen input has probability 1 in the viewer.
        self.assertEqual(sorted(game['steps'][0]['probs'])[-1], 1.0)


if __name__ == '__main__':
    unittest.main()
