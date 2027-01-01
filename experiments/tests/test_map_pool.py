"""Maps compiled ahead of time must give exactly the games that MiniHack's own script gives."""
# // START GENAI — Claude, 24.12.2026
import os
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from wand_agent.env import AgentEnv
from tools import known_maps
from wand_agent.map_pool import MapPool, archive, compile_levels, install, prepare, prepared
from wand_agent.maps import map_for
from wand_agent.native import MAP_LEVEL_NAMES


def play(env, seed, steps=60):
    """All observations, rewards and ends of a game played with fixed random inputs."""
    rng = np.random.default_rng(seed)
    out, done = [env.reset(seed)], False
    while not done and len(out) < steps:
        obs, reward, done, metrics = env.step(int(rng.integers(env.n_actions)))
        out += [obs, np.array([reward, done])]
    return np.concatenate([np.ravel(o) for o in out])


class MapPoolTests(unittest.TestCase):
    def test_same_level_and_same_game_as_minihack_script(self):
        env = AgentEnv('River')
        native = env.native.unwrapped
        path = Path(native.nethack._vardir, 'nhdat')

        def observations(seed):
            rng = np.random.default_rng(seed)
            raw, _ = env.native.reset(seed=seed)
            out, done = [raw], False
            while not done and len(out) < 40:
                raw, reward, terminated, truncated, _ = env.native.step(int(rng.integers(8)))
                out.append({**raw, 'reward': reward})
                done = terminated or truncated
            return b''.join(np.asarray(frame[key]).tobytes() for frame in out for key in sorted(frame))

        try:
            for level in MAP_LEVEL_NAMES:
                text = map_for(level, 7).to_des()
                compiled = compile_levels([text])[0]
                with TemporaryDirectory(prefix='wand-level-') as folder, chdir(folder):
                    native.update(text)
                data = path.read_bytes()
                start, end = (int(line.split()[-1]) for line in data[:200].split(b'\n')[3:5])
                # The script overwrites the level file in place: bytes of a longer previous level can follow.
                self.assertTrue(data[start:end].startswith(compiled), level)
                expected = observations(7)
                install(env.native, compiled)
                self.assertFalse(os.path.islink(path))
                self.assertEqual(path.read_bytes(), archive(compiled))
                self.assertEqual(observations(7), expected, level)
        finally:
            env.close()

    def test_many_maps_in_one_call_equal_single_calls(self):
        texts = [map_for('Peek4', seed).to_des() for seed in range(5)]
        self.assertEqual(compile_levels(texts), [compile_levels([t])[0] for t in texts])

    def test_pool_plays_the_same_games(self):
        with TemporaryDirectory(prefix='wand-pool-') as folder:
            compiled = compile_levels([map_for('Arena', seed).to_des() for seed in range(4)])
            Path(folder, 'Arena.lev').write_bytes(b''.join(compiled))
            np.save(Path(folder, 'Arena.ends.npy'), np.cumsum([len(c) for c in compiled]))
            self.assertEqual([MapPool(folder, 'Arena')[i] for i in range(4)], compiled)
            pooled, plain = AgentEnv('Arena', map_pool=folder), AgentEnv('Arena')
            try:
                for seed in (0, 3):
                    np.testing.assert_array_equal(play(pooled, seed), play(plain, seed))
                # Seed 4 plays map 0 again, with other dice.
                a, b = pooled.reset(0), pooled.reset(4)
                np.testing.assert_array_equal(a, b)
                self.assertFalse(np.array_equal(play(pooled, 0)[:3000], play(pooled, 1)[:3000]))
            finally:
                pooled.close()
                plain.close()
            with self.assertRaises(ValueError):
                MapPool(folder, 'Arena', count=5)
            # tools/known_maps.py: new dice, but only the first maps.
            level, result = known_maps.play(('random', folder, 2, 'Arena', range(300_000_000, 300_000_003)))
            self.assertEqual((level, result['games'], [row['map'] for row in result['episodes']]), ('Arena', 3, [0, 1, 0]))

    def test_one_environment_for_all_map_levels(self):
        shared, seeds = AgentEnv('Arena'), (3, 8)
        try:
            for level in ('Peek4', 'Horde3', 'Arena', 'River'):
                own = AgentEnv(level)
                shared.set_level(level)
                for seed in seeds:
                    np.testing.assert_array_equal(play(shared, seed), play(own, seed), level)
                own.close()
            with self.assertRaises(ValueError):
                shared.set_level('Pro')
        finally:
            shared.close()

    def test_prepared_maps_are_the_same_maps(self):
        level, seeds = 'Peek4:race=1', [100000003, 100000004]
        env = AgentEnv(level)
        alone = [play(env, seed) for seed in seeds]
        self.assertIsNone(prepared(level, seeds[0]))
        prepare(level, seeds)
        self.assertEqual(prepared(level, seeds[1]), compile_levels([map_for(level, seeds[1], True).to_des()])[0])
        for seed, game in zip(seeds, alone):
            np.testing.assert_array_equal(play(env, seed), game)
        env.close()

    def test_archive_header(self):
        data = archive(b'x' * 1206)
        self.assertEqual(len(data), int(data[:40].split()[4]))


if __name__ == '__main__':
    unittest.main()
# // END GENAI
