"""Observation-only features shared by every difficulty; no map or level input."""
import hashlib
import re

import numpy as np
from nle import nethack
from .native import KEYS, text

MONSTER = nethack.glyph_is_monster(np.arange(nethack.MAX_GLYPH + 1))
OBJECT = nethack.glyph_is_object(np.arange(nethack.MAX_GLYPH + 1))
DIM = 463
ON_ITEM_DIM = DIM + 1  # with on_item=True: one more input, 1 when an object lies under the player
# with text=True: hashed bag of words of the game message, current and previous observation
MESSAGE_BUCKETS = 64
TEXT_DIM = 2 * MESSAGE_BUCKETS


def obs_dim(on_item=False, text=False):
    return DIM + int(on_item) + TEXT_DIM * int(text)


def layout(dim):
    """(on_item, text) of a policy that takes dim inputs; other sizes (CartPole, memory task) have neither."""
    for on_item in (False, True):
        for text_input in (False, True):
            if obs_dim(on_item, text_input) == dim:
                return on_item, text_input
    return False, False


def message_tokens(message):
    """Lowercase words of a game message; digits and punctuation are dropped."""
    return re.findall(r'[a-z]+', message.lower())


def token_buckets(token, buckets=MESSAGE_BUCKETS):
    """Two buckets per word from blake2b (fixed across processes, unlike Python's salted hash()).

    Two buckets make it unlikely that two words look the same to the policy: for the
    observed vocabulary no two words share both buckets (tests/test_text.py).
    """
    digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
    return (int.from_bytes(digest[:4], 'little') % buckets, int.from_bytes(digest[4:], 'little') % buckets)


def encode_message(message, buckets=MESSAGE_BUCKETS):
    """Hashed bag of words: 1 in both buckets of every word of the message, else 0."""
    out = np.zeros(buckets, np.float32)
    for token in message_tokens(message):
        out[list(token_buckets(token, buckets))] = 1.
    return out


class PublicMemory:
    """Generic visible entity/terrain memory; no action choice or path search."""
    def __init__(self, on_item=False, text=False):
        self.on_item, self.text = on_item, text
        self.dim = obs_dim(on_item, text)
        self.previous_message = np.zeros(MESSAGE_BUCKETS, np.float32)  # no message before the game
        self.visits = np.zeros((21, 79), dtype=np.int32)
        self.objects = set()
        self.exits = set()
        self.previous_items = None  # unknown before the first observation
        self.previous_action = None
        self.previous_mode = None
        self.command = None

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
