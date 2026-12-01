"""Training rewards read from the game: kill_bonus (the "You kill" message) and drop_penalty (items leaving the inventory)."""
import unittest

from wand_agent.agents import load_agent
from wand_agent.env import AgentEnv, inventory_count
from wand_agent.native import HORIZONS, KEYS
from wand_agent.vector import VectorEnv


def play_keys(keys, level='Easy', seed=0, **options):
    env = AgentEnv(level, **options)
    env.reset(seed)
    shaping = []
    for key in keys:
        _, _, done, metrics = env.step(KEYS.index(key))
        shaping.append(metrics['shaping'])
        if done:
            break
    env.close()
    return shaping, metrics


class KillBonusTests(unittest.TestCase):
    def test_paid_once_when_the_minotaur_dies_and_never_in_native_return(self):
        # Medium seed 210000000: the shared DQN agent kills the minotaur and wins.
        agent = load_agent('checkpoints/shared-best.npz')
        returns = []
        for kill_bonus in (0.0, 0.5):
            env = AgentEnv('Medium', kill_bonus=kill_bonus)
            agent.reset()
            obs = env.reset(210000000)
            for _ in range(HORIZONS['Medium']):
                obs, _, done, metrics = env.step(agent.act(obs))
                if done:
                    break
            env.close()
            self.assertTrue(metrics['success'])
            returns.append(metrics['native_return'])
            self.assertAlmostEqual(metrics['shaping'], kill_bonus)
        self.assertEqual(returns[0], returns[1])


class DropPenaltyTests(unittest.TestCase):
    def test_start_inventory_counts_stacks(self):
        env = AgentEnv('Easy')
        env.reset(0)
        # Easy seed 0: club, sling, 16 flint stones, 30 rocks, armor and the wand
        self.assertEqual(inventory_count(env.raw), 1 + 1 + 16 + 30 + 1 + 1)
        env.close()

    def test_every_thrown_item_is_charged_and_a_zap_is_not(self):
        # f fires a flint stone from the quiver, h is the direction: one stone leaves per throw.
        shaping, _ = play_keys('fhfh', drop_penalty=0.1)
        self.assertEqual(shaping, [0.0, -0.1, -0.1, -0.2])
        shaping, metrics = play_keys('zfl', drop_penalty=0.1)
        self.assertTrue(metrics['success'])
        self.assertEqual(shaping[-1], 0.0)
        self.assertEqual(play_keys('fhfh')[0], [0.0] * 4)  # off by default

    def test_options_reach_the_vector_env_and_negative_values_are_refused(self):
        with VectorEnv(['Easy'], processes=False, drop_penalty=0.1, kill_bonus=0.5) as env:
            env.reset()
            self.assertEqual((env.games[0].env.drop_penalty, env.games[0].env.kill_bonus), (0.1, 0.5))
        for option in ('kill_bonus', 'drop_penalty'):
            with self.assertRaises(ValueError):
                AgentEnv('Easy', **{option: -0.1})


class WastePenaltyTests(unittest.TestCase):
    def test_wasted_inputs_are_charged_from_the_first_and_a_valid_zap_is_not(self):
        # Easy seed 0: the player stands on the up stairs next to a wall above.
        self.assertEqual(play_keys(',', waste_penalty=0.1)[0], [-0.1])      # stairs are fixed
        self.assertEqual(play_keys('kk', waste_penalty=0.1)[0], [-0.1, -0.2])  # It's a wall
        self.assertEqual(play_keys('zfz', waste_penalty=0.1)[0], [0.0, 0.0, -0.1])  # strange direction
        self.assertEqual(play_keys('fz', waste_penalty=0.1)[0], [0.0, -0.1])  # cancelled throw
        shaping, metrics = play_keys('zfl', waste_penalty=0.1)
        self.assertTrue(metrics['success'])
        self.assertEqual(shaping, [0.0] * 3)
        self.assertEqual(play_keys('kk')[0], [0.0, 0.0])  # off by default

    def test_option_reaches_the_vector_env_and_negative_is_refused(self):
        with VectorEnv(['Easy'], processes=False, waste_penalty=0.1) as env:
            env.reset()
            self.assertEqual(env.games[0].env.waste_penalty, 0.1)
        with self.assertRaises(ValueError):
            AgentEnv('Easy', waste_penalty=-0.1)


if __name__ == '__main__':
    unittest.main()
