"""Game message input (text=True): hashed bag of words of the current and previous message."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from wand_agent.agents import PPOAgent
from wand_agent.env import AgentEnv
from wand_agent.evaluate import play_games
from wand_agent.features import (DIM, MESSAGE_BUCKETS, TEXT_DIM, encode_message, layout, message_tokens, obs_dim,
                                 token_buckets)
from wand_agent.native import KEYS
from wand_agent.ppo import ActorCritic, load_model, save_model
from wand_agent.rnd import RND
from wand_agent.trajectory import record_game
from wand_agent.vector import VectorEnv

ROOT = Path(__file__).resolve().parents[1]

# Messages seen in agent and random games on all four levels.
MESSAGES = [
    "It's a wall.", 'What do you want to throw? [a or ?*] ', "You don't have anything to zap.", 'In what direction? ',
    'There is nothing here to pick up.', 'What do you want to zap? [f or ?*] ', 'What a strange direction!',
    'You see here an uncursed flint stone.', 'c - an uncursed flint stone (in quiver pouch).',
    'The stairs are solidly fixed to the floor.', 'There is a staircase up here.', 'That is a silly thing to zap.',
    'You kill the minotaur!  Welcome to experience level 2.', 'You see here a brass wand.', 'The death ray bounces!',
    'You see here a minotaur corpse.', 'f - a brass wand.', 'The flint stone misses the minotaur.',
    'What a strange direction!  The steel wand glows and fades.', 'Really attack the minotaur? [yn] (n)',
]


class EncodingTests(unittest.TestCase):
    def test_words_are_lowercase_without_digits_or_punctuation(self):
        self.assertEqual(message_tokens('You kill the minotaur!  Welcome to experience level 2.'),
                         ['you', 'kill', 'the', 'minotaur', 'welcome', 'to', 'experience', 'level'])

    def test_encoding_is_fixed_binary_and_empty_message_is_zero(self):
        vector = encode_message('You see here a brass wand.')
        self.assertEqual(vector.shape, (MESSAGE_BUCKETS,))
        self.assertTrue(set(np.unique(vector)) <= {0.0, 1.0})
        self.assertFalse(encode_message('').any())
        # Fixed hash (not Python's salted hash()): the same buckets in every process.
        script = 'from wand_agent.features import token_buckets; print(token_buckets("wand"))'
        other = subprocess.run([sys.executable, '-c', script], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(other.stdout.strip(), str(token_buckets('wand')))

    def test_no_two_known_words_share_both_buckets_and_messages_differ(self):
        words = sorted({w for m in MESSAGES for w in message_tokens(m)})
        signatures = {frozenset(token_buckets(w)) for w in words}
        self.assertEqual(len(signatures), len(words))
        self.assertEqual(len({encode_message(m).tobytes() for m in MESSAGES}), len(MESSAGES))
        # The wand's random appearance does not hide the word "wand".
        for name in ('brass', 'oak', 'iridium'):
            vector = encode_message(f'You see here a {name} wand.')
            self.assertTrue(vector[list(token_buckets('wand'))].all())

    def test_layout_is_found_from_the_number_of_inputs(self):
        self.assertEqual(layout(DIM), (False, False))
        self.assertEqual(layout(DIM + 1), (True, False))
        self.assertEqual(layout(DIM + TEXT_DIM), (False, True))
        self.assertEqual(layout(DIM + 1 + TEXT_DIM), (True, True))
        self.assertEqual(layout(3), (False, False))  # e.g. the memory task


class EnvTests(unittest.TestCase):
    def test_text_input_holds_current_and_previous_message(self):
        # Easy starts with the wand: z asks which item, f asks the direction.
        env = AgentEnv('Easy', text=True)
        start = env.reset(0)
        zap, _, _, _ = env.step(KEYS.index('z'))
        direction, _, _, _ = env.step(KEYS.index('f'))
        env.close()
        self.assertEqual(start.shape, (DIM + TEXT_DIM,))
        self.assertFalse(start[DIM + MESSAGE_BUCKETS:].any())  # nothing before the first observation
        np.testing.assert_array_equal(zap[DIM:DIM + MESSAGE_BUCKETS], encode_message('What do you want to zap? [f or ?*] '))
        np.testing.assert_array_equal(direction[DIM:DIM + MESSAGE_BUCKETS], encode_message('In what direction? '))
        np.testing.assert_array_equal(direction[DIM + MESSAGE_BUCKETS:], zap[DIM:DIM + MESSAGE_BUCKETS])

    def test_text_leaves_the_other_inputs_and_the_game_unchanged(self):
        plain, with_text = AgentEnv('Medium'), AgentEnv('Medium', text=True)
        a, b = plain.reset(3), with_text.reset(3)
        np.testing.assert_array_equal(a, b[:DIM])
        for key in 'lljj,zf':
            (a, ra, da, ma), (b, rb, db, mb) = plain.step(KEYS.index(key)), with_text.step(KEYS.index(key))
            np.testing.assert_array_equal(a, b[:DIM])
            self.assertEqual((ra, da, ma), (rb, db, mb))
        plain.close()
        with_text.close()

    def test_vector_env_and_on_item_order(self):
        with VectorEnv(['Medium'], processes=False, text=True) as vector:
            self.assertEqual((vector.obs_dim, vector.reset().shape), (DIM + TEXT_DIM, (1, DIM + TEXT_DIM)))
        env = AgentEnv('Medium', on_item=True, text=True)
        self.assertEqual(env.reset(0).shape, (obs_dim(True, True),))
        env.close()


class CheckpointTests(unittest.TestCase):
    def save(self, d, dim):
        torch.manual_seed(0)
        path = Path(d) / f'm{dim}.npz'
        save_model(ActorCritic(dim, len(KEYS)), path)
        return PPOAgent(load_model(path))

    def test_agent_detects_text_from_checkpoint_and_old_ones_stay_without(self):
        with tempfile.TemporaryDirectory() as d:
            for dim, expected in ((DIM, (False, False)), (DIM + 1, (True, False)), (DIM + TEXT_DIM, (False, True))):
                agent = self.save(d, dim)
                self.assertEqual((agent.on_item, agent.text), expected)
            agent = self.save(d, DIM + TEXT_DIM)
            rows = play_games(agent, 'Easy', [100_000_000])
            self.assertEqual(len(rows), 1)
            game = record_game(agent, 'Easy', 100_000_000)
            self.assertTrue(game['text'])
            self.assertFalse(record_game(self.save(d, DIM), 'Easy', 100_000_000)['text'])

    def test_rnd_ignores_inputs_after_its_own(self):
        torch.manual_seed(0)
        rnd = RND(DIM)
        obs = torch.rand(5, DIM + TEXT_DIM)
        changed = obs.clone()
        changed[:, DIM:] = torch.rand(5, TEXT_DIM)
        rnd.update_obs_stats(obs)
        torch.testing.assert_close(rnd.error(obs), rnd.error(changed))

    def test_short_training_run_with_text(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'run'
            subprocess.run([sys.executable, '-m', 'wand_agent.ppo', '--config', 'configs/ppo.json', '--out', str(out),
                            '--steps', '896', '--text', '--rnd'], cwd=ROOT, check=True, capture_output=True, text=True)
            self.assertTrue(json.loads((out / 'config.json').read_text())['text'])
            self.assertEqual(load_model(out / 'latest.npz').meta['obs_dim'], DIM + TEXT_DIM)


if __name__ == '__main__':
    unittest.main()
