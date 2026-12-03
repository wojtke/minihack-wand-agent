"""Training penalty for inputs that take no game time (frozen_penalty)."""
import unittest

from wand_agent.env import FROZEN_FREE, AgentEnv
from wand_agent.native import KEYS


def play(keys, level='Easy', seed=0, **options):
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


class FrozenPenaltyTests(unittest.TestCase):
    def test_a_valid_zap_is_never_charged(self):
        # Easy seed 0: the wand is in the inventory and zapping east wins.
        shaping, metrics = play('zfl', frozen_penalty=0.5)
        self.assertTrue(metrics['success'])
        self.assertEqual(shaping[-1], 0.0)

    def test_inputs_without_game_time_are_charged_after_the_free_ones(self):
        # z opens the item prompt; u is not an item, so the prompt stays and no time passes.
        shaping, metrics = play('zuuuu', frozen_penalty=0.5)
        self.assertEqual(FROZEN_FREE, 2)
        self.assertEqual(shaping, [0.0, 0.0, -0.5, -1.0, -1.5])
        native, _ = play('zuuuu')
        self.assertEqual(native, [0.0] * 5)  # off by default; native reward unchanged
        self.assertEqual(metrics['native_return'], play('zuuuu')[1]['native_return'])

    def test_an_input_that_takes_time_resets_the_count(self):
        # Medium seed 0: nothing to pick up at the start (no time), a step east takes time,
        # then z without a wand (no time). Values are the shaping total so far.
        shaping, _ = play(',,,lzzz', level='Medium', frozen_penalty=0.5)
        self.assertEqual(shaping, [0.0, 0.0, -0.5, -0.5, -0.5, -0.5, -1.0])

    def test_negative_penalty_is_refused(self):
        with self.assertRaises(ValueError):
            AgentEnv('Easy', frozen_penalty=-1)


if __name__ == '__main__':
    unittest.main()
