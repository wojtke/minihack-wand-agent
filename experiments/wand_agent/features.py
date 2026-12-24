"""Observation-only features shared by every difficulty; no map or level input."""
import hashlib
import re
from functools import lru_cache

import numpy as np
from nle import nethack
from .native import KEYS, text

MONSTER = nethack.glyph_is_monster(np.arange(nethack.MAX_GLYPH + 1))
OBJECT = nethack.glyph_is_object(np.arange(nethack.MAX_GLYPH + 1))
SOLID = np.isin(np.arange(256), [32, 124, 45, 125])   # characters of unknown stone, walls and water (}): they block the way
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


@lru_cache(maxsize=4096)
def read_message(message):
    """(question on screen, encode_message) of the bytes of a message; games show the same few hundred again and again."""
    shown = message.decode('utf-8', errors='replace')
    code = encode_message(shown)
    code.flags.writeable = False
    return (1 if "What do you want to zap?" in shown else
            2 if "In what direction?" in shown else
            3 if "What do you want to" in shown else
            4 if "[yn" in shown else 0), code


def message_bytes(raw):
    return raw['message'].tobytes().split(b'\0', 1)[0]


def relative(points, x, y, count):
    """(there is one, dx, dy) of the nearest `count` points, as a flat list."""
    points = sorted(points, key=lambda p: ((p[0]-x)**2+(p[1]-y)**2, p[1]-y, p[0]-x))[:count]
    values = []
    for xx, yy in points:
        values += (1., min(max(xx-x, -20), 20)/20., min(max(yy-y, -20), 20)/20.)
    return values + [0.] * (3 * (count-len(points)))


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
        return read_message(message_bytes(raw))[0]

    def encode(self, raw, elapsed=0):
        """The inputs of the agent (tests/test_features.py keeps the first, plainer version of this function)."""
        x, y = map(int, raw["blstats"][:2])
        chars, glyphs = raw["chars"], raw["glyphs"]
        monsters, objects = MONSTER[glyphs], OBJECT[glyphs]
        monsters[y, x] = False
        # A visible object is remembered when the player stands over its glyph.
        rows, columns = np.nonzero(objects)
        self.objects.update(zip(columns.tolist(), rows.tolist()))
        if self.on_item and text(raw['message']).startswith('You see here'):
            self.objects.add((x, y))  # also an object never seen before the player stepped on it
        rows, columns = np.nonzero(chars == ord('>'))
        self.exits.update(zip(columns.tolist(), rows.tolist()))
        items = set(raw["inv_letters"].tolist())
        items.discard(0)
        # A new inventory item means the object underfoot was picked up; the starting kit is not one.
        if self.previous_items is not None and items - self.previous_items:
            self.objects.discard((x, y))
        self.previous_items = items
        self.objects = {(xx, yy) for xx, yy in self.objects
                        if objects[yy, xx] or (xx == x and yy == y) or chars[yy, xx] == 32}
        self.visits[y, x] += 1
        out = np.zeros(self.dim, np.float32)
        # The 9 x 9 squares around the player; outside the screen is indistinguishable from public unknown stone.
        local = out[:405].reshape(5, 9, 9)
        local[0] = 1.
        top, left = max(0, y-4), max(0, x-4)
        seen = slice(top, min(21, y+5)), slice(left, min(79, x+5))
        place = slice(top-y+4, seen[0].stop-y+4), slice(left-x+4, seen[1].stop-x+4)
        near = chars[seen]
        local[0][place], local[1][place] = SOLID[near], near != 32
        local[2][place], local[3][place] = monsters[seen], objects[seen]
        local[4][place] = np.minimum(self.visits[seen], 8)/8.
        rows, columns = np.nonzero(monsters)
        mode, code = read_message(message_bytes(raw))
        hp, maximum = map(float, raw["blstats"][[10, 11]])
        rest = relative(zip(columns.tolist(), rows.tolist()), x, y, 2) + relative(self.objects, x, y, 3)
        rest += [float(ord(key) in items) for key in KEYS]
        rest += [float(k == mode) for k in range(5)]
        rest += [float(k == self.previous_action) for k in range(11)]
        rest += (hp/max(1., maximum), min(elapsed/1000., 1.), min(len(items)/10., 1.), self.command == "z", self.command == "f")
        rest += relative(self.exits, x, y, 2)
        rest += [float(k == self.previous_mode) for k in range(5)]
        if self.on_item:
            rest.append(float((x, y) in self.objects))
        end = 405+len(rest)
        out[405:end] = rest
        if self.text:
            # A message shows for one observation only; the previous one is kept as a short memory.
            out[end:end+MESSAGE_BUCKETS], out[end+MESSAGE_BUCKETS:] = code, self.previous_message
            self.previous_message = code
        assert end+TEXT_DIM*self.text == self.dim and np.isfinite(out).all()
        return out
