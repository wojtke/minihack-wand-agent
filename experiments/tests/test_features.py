"""The fast input code must give exactly what the first, plainer version gave: trained agents depend on it."""
import unittest

import numpy as np

from wand_agent.env import AgentEnv, has_wand, inventory_count
from wand_agent.features import MESSAGE_BUCKETS, MONSTER, OBJECT, PublicMemory, encode_message
from wand_agent.native import ALL_LEVELS, KEYS, text


class PlainMemory(PublicMemory):
    """PublicMemory as it was until 24.12.2026."""

    @staticmethod
    def mode(raw):
        message=text(raw['message'])
        return (1 if "What do you want to zap?" in message else
                2 if "In what direction?" in message else
                3 if "What do you want to" in message else
                4 if "[yn" in message else 0)

    def encode(self, raw, elapsed=0):
        x, y = map(int, raw["blstats"][:2])
        chars, glyphs = raw["chars"], raw["glyphs"]
        monsters, objects = MONSTER[glyphs].copy(), OBJECT[glyphs].copy()
        monsters[y, x] = False
        # A visible object is remembered when the player stands over its glyph.
        self.objects.update((int(xx), int(yy)) for yy, xx in zip(*np.where(objects)))
        if self.on_item and text(raw['message']).startswith('You see here'):
            self.objects.add((x, y))  # also an object never seen before the player stepped on it
        self.exits.update((int(xx),int(yy)) for yy,xx in zip(*np.where(chars==ord('>'))))
        items = set(map(int, raw["inv_letters"][raw["inv_letters"] != 0]))
        # A new inventory item means the object underfoot was picked up; the starting kit is not one.
        if self.previous_items is not None and items - self.previous_items:
            self.objects.discard((x, y))
        self.previous_items = items
        self.objects = {(xx, yy) for xx, yy in self.objects
                        if objects[yy, xx] or (xx == x and yy == y) or chars[yy, xx] == 32}
        self.visits[y, x] += 1
        solid = np.isin(chars, [32, 124, 45, 125])   # unknown stone, walls and water (}) block the way
        channels = np.stack([solid, chars != 32, monsters, objects,
                             np.minimum(self.visits, 8)/8.]).astype(np.float32)
        padded = np.zeros((5, 29, 87), dtype=np.float32)
        padded[0] = 1.  # Outside the screen is indistinguishable from public unknown stone.
        padded[:, 4:-4, 4:-4] = channels
        local = padded[:, y:y+9, x:x+9].reshape(-1)
        def relative(points, count):
            ordered = sorted(points, key=lambda p: ((p[0]-x)**2+(p[1]-y)**2, p[1]-y, p[0]-x))[:count]
            values = [[1., np.clip(xx-x, -20, 20)/20., np.clip(yy-y, -20, 20)/20.]
                      for xx, yy in ordered]
            values += [[0., 0., 0.]] * (count-len(values))
            return np.asarray(values, np.float32).reshape(-1)
        enemy = relative([(int(xx), int(yy)) for yy, xx in zip(*np.where(monsters))], 2)
        item_positions = relative(self.objects, 3)
        inventory = np.array([ord(key) in items for key in KEYS], dtype=np.float32)
        mode = self.mode(raw)
        modes = np.eye(5, dtype=np.float32)[mode]
        previous = np.zeros(11, dtype=np.float32)
        if self.previous_action is not None:
            previous[self.previous_action] = 1.
        hp, maximum = map(float, raw["blstats"][[10, 11]])
        other = np.array([hp/max(1., maximum), min(elapsed/1000., 1.),
                          min(len(items)/10., 1.), self.command == "z", self.command == "f"], np.float32)
        old_mode=np.zeros(5,np.float32)
        if self.previous_mode is not None:old_mode[self.previous_mode]=1.
        encoded = np.concatenate([local, enemy, item_positions, inventory, modes, previous, other,
                                  relative(self.exits,2),old_mode])
        if self.on_item:
            encoded = np.append(encoded, np.float32((x, y) in self.objects))
        if self.text:
            # A message shows for one observation only; the previous one is kept as a short memory.
            current = encode_message(text(raw['message']))
            encoded = np.concatenate([encoded, current, self.previous_message])
            self.previous_message = current
        assert encoded.shape == (self.dim,) and np.isfinite(encoded).all()
        return encoded


def plain_has_wand(raw):
    return any(b'wand' in bytes(row) for row in raw['inv_strs'])


def plain_inventory_count(raw):
    total = 0
    for row, letter in zip(raw['inv_strs'], raw['inv_letters']):
        if letter:
            words = bytes(row).split(b'\0', 1)[0].split(maxsplit=1)
            total += int(words[0]) if words and words[0].isdigit() else 1
    return total


# // START GENAI — Claude, 24.12.2026
class SameInputsTests(unittest.TestCase):
    def test_random_games_on_every_level(self):
        rng, compared, seen = np.random.default_rng(0), 0, set()
        for on_item in (False, True):
            for level in ALL_LEVELS:
                env, plain = AgentEnv(level, on_item=on_item, text=True), PlainMemory(on_item, True)
                obs, done = env.reset(int(rng.integers(1000))), False
                np.testing.assert_array_equal(obs, plain.encode(env.raw))
                # Mostly steps that lead somewhere, with the wand keys and picking up often enough to matter.
                chance = np.array([2, 2, 2, 6, 1, 1, 1, 1, 3, 2, 2]) / 23
                for _ in range(120):
                    if done:
                        break
                    obs, _, done, _ = env.step(int(rng.choice(11, p=chance)))
                    self.assertEqual((has_wand(env.raw), inventory_count(env.raw)), (plain_has_wand(env.raw), plain_inventory_count(env.raw)))
                    if done:
                        break
                    for name in ('command', 'previous_action', 'previous_mode'):
                        setattr(plain, name, getattr(env.memory, name))
                    expected = plain.encode(env.raw, env.elapsed)
                    np.testing.assert_array_equal(obs, expected, level)
                    self.assertEqual((obs.dtype, env.memory.objects, env.memory.exits), (np.float32, plain.objects, plain.exits))
                    compared += 1
                    seen.add((plain.mode(env.raw), bool(plain.objects), has_wand(env.raw)))
                env.close()
        self.assertGreater(compared, 1500)
        self.assertGreater(len(seen), 5)   # different questions, objects in view or not, wand in hand or not


if __name__ == '__main__':
    unittest.main()
# // END GENAI
