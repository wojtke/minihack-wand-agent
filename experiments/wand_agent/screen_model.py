"""A learned model of the screen: what will the player see after this input?

Used to look ahead before a move (planning.py). The model is learned only from the agent's own
training games and knows only what the player has seen. Nobody has told it how a minotaur moves or when a zap hits. Written
by hand is how a screen is read: which symbols are floor, wall, water or a door, that nobody goes through a door
diagonally, what is in view, and that the shortest way is the best.

It does not predict 21 x 79 characters. One input changes only a few things, and each of them has
its own small network that looks only at what is near it, so that what was learned on one map can
hold on another:
    player   does the step succeed, does game time pass, which question does the game ask next,
             is the object picked up, is the level finished
    monster  the square a monster goes to: how much closer to the player is every square around it, is it free
    ray      is a monster killed by a zap
    bounce   does the ray come back and kill the player
    goal     does a kill win the level
    harm     the player's hit points once the monsters have moved (0: dead)
    message  which of the known game messages is shown
    reward   what the change is worth (linear in the events above)
    place    which of the squares that have not been seen are floor: the wand (the stairs) can lie there
Directions are turned and mirrored so that all eight look the same to the networks.

Scenes holds many situations as arrays, real or imagined; Dream plays many imagined games at once,
with the agent's own network choosing the inputs.

A monster behind a corner is not on the screen, but it is still there. That it is in view when the straight line to it
is free (in_sight) is assumed, not learned. Out of view it goes on moving as the network says that monsters move; the planner
follows the chances (planning.Hidden). Only in imagined games it comes after the player on the shortest known way, at its
learned speed (approach).
"""
# // START GENAI — Claude, 24.12.2026
import json
from pathlib import Path

import numpy as np
import torch
from nle import nethack
from torch import nn
from torch.nn import functional as F

from .features import DIM, MESSAGE_BUCKETS, MONSTER, PublicMemory, encode_message
from .native import KEYS, text

H, W = 21, 79
FLOOR, UNKNOWN, WALL, WATER = range(4)          # what a square is to somebody who wants to enter it
MOVES = np.array([(0, -1), (1, 0), (0, 1), (-1, 0), (1, -1), (1, 1), (-1, 1), (-1, -1)])   # KEYS[:8]: k l j h u n b y
PICKUP, ZAP, FIRE = (KEYS.index(k) for k in ',zf')
NO_PROMPT, WHICH_WAND, DIRECTION = 0, 1, 2       # PublicMemory.mode
REACH = 13                                        # squares of a ray that the networks see
HP_BINS = 8                                       # hit points as a fraction, in eighths; 0 = dead
STILL = 5                                         # just appeared, or 0, 1, 2, 3+ turns without moving
NO_WAY, FAR = 255, 9999                                      # walking distance without a known way
MAX_MONSTERS, MAX_OBJECTS, MAX_EXITS = 4, 6, 2
MAX_ZAPS = 8                                      # counted; more look the same
EVENTS = ('time', 'no_time', 'success', 'death', 'wand', 'kill', 'new_square', 'lost_item')   # lost_item: thrown away
N_MESSAGES = 64

PATCH = np.array([(dx, dy) for dy in range(-2, 3) for dx in range(-2, 3)])   # squares a monster can reach in one turn
WINDOW = np.array([(dx, dy) for dy in range(-4, 5) for dx in range(-4, 5)])  # the policy's local view, row by row


_eyes = {}


def one_hot(index, size):
    if size not in _eyes:
        _eyes[size] = np.eye(size, dtype=np.float32)
    return _eyes[size][np.minimum(np.maximum(index, 0), size - 1)]


def at_least(number, size):
    """[n, size] number >= 0, 1, ..., size - 1. For amounts and distances: what was learned about 7 holds for 8 as well until
    the lessons say otherwise, while with one_hot a rare number tells the network nothing."""
    return (np.asarray(number)[:, None] >= np.arange(size)).astype(np.float32)


def hp_bin(fraction):
    return np.ceil(np.clip(fraction, 0, 1) * HP_BINS - 1e-6).astype(int)


def _symbols():
    """For every symbol of the game (nle.nethack glyph): what kind of ground is it, is it a door, is it in the way? The numbers
    are those of NetHack's defsym.h. The characters alone do not tell: an open door looks like a wall, a tree like a corridor."""
    first, ground = nethack.GLYPH_CMAP_OFF, np.full(nethack.MAX_GLYPH + 1, FLOOR, np.int8)     # also under monsters and objects
    ground[first] = UNKNOWN
    ground[first + 1:first + 12] = WALL
    ground[first + 15:first + 19] = WALL                   # closed doors, iron bars, trees
    ground[first + 37:first + 39] = WALL                   # raised drawbridges
    ground[first + np.array([32, 34, 41])] = WATER         # and lava
    door, closed, awkward, light, dim = (np.zeros(len(ground), bool) for _ in range(5))
    door[first + 13:first + 17] = True                     # nobody goes through a door diagonally, unless it is broken
    closed[first + 15:first + 17] = True                   # opens when somebody walks into it
    awkward[first + 42:first + 64] = True                  # traps
    boulder = next(i for i in range(nethack.NUM_OBJECTS) if nethack.OBJ_NAME(nethack.objclass(i)) == 'boulder')
    ground[nethack.GLYPH_OBJ_OFF + boulder], awkward[nethack.GLYPH_OBJ_OFF + boulder] = WALL, True
    light[first + np.array([19, 22])] = True               # floor in view and lit corridors
    dim[first + np.array([20, 21])] = True                 # floor that is remembered, not seen, and dark corridors
    return ground, door, closed, awkward, light, dim


GROUND, DOOR, CLOSED, AWKWARD, LIGHT, DIM_FLOOR = _symbols()


def terrain_of(glyphs):
    """Class of every square; under the player, a monster or an object we assume floor."""
    return GROUND[glyphs]


class Tracker:
    """What the screen alone does not tell: how long each monster in view has stood still, and how often the
    wand was used (it holds only a few charges)."""

    def __init__(self):
        self.monsters = {}   # (x, y) -> turns without moving, None when it has just appeared
        self.awake = set()   # (x, y) of those that have moved since they were seen first: one that stands still now is stuck, not asleep
        self.zaps, self.empty = 0, False

    def use(self, memory, mode, time_passed):
        """After an input: was it a zap, or an attempt that failed? mode: the question on the new screen."""
        if memory.command == 'z' and memory.previous_action is not None:
            if memory.previous_mode == DIRECTION and memory.previous_action < 8 and time_passed:
                self.zaps += 1
            elif memory.previous_mode == WHICH_WAND and memory.previous_action == FIRE and mode == NO_PROMPT:
                self.empty = True   # the game did not even ask for a direction

    def update(self, places, time_passed):
        """places: monsters in view now. Returns {old place: new place} of those seen before."""
        pairs = sorted((max(abs(a[0] - b[0]), abs(a[1] - b[1])), a, b) for a in self.monsters for b in places)
        match, used = {}, set()
        for distance, old, new in pairs:
            if distance <= 2 and old not in match and new not in used:
                match[old] = new
                used.add(new)
        still, awake = {}, set()
        for new in places:
            old = next((o for o, n in match.items() if n == new), None)
            if old is not None and (old != new or old in self.awake):
                awake.add(new)
            if old is None:
                still[new] = None
            elif old != new:
                still[new] = 0
            else:
                still[new] = self.monsters[old] if not time_passed else (self.monsters[old] or 0) + 1
        self.monsters, self.awake = still, awake
        return match

    def codes(self, places):
        return [0 if self.monsters.get(p) is None else 1 + min(self.monsters[p], STILL - 2) for p in places]


def monsters_in_view(raw):
    x, y = map(int, raw['blstats'][:2])
    seen = MONSTER[raw['glyphs']].copy()
    seen[y, x] = False
    return [(int(xx), int(yy)) for yy, xx in zip(*np.nonzero(seen))]


class Scenes:
    """B situations as arrays [B] or [B, places]. terrain [maps, 21, 79] is never changed; row i is on terrain[map[i]].

    x, y, hp (0-1), mode (the question on screen), command, wand (in hand), zaps, empty (Tracker.use): the player;
    mx, my, alive, still: monsters; ox, oy, present, is_wand: objects; ex, ey, exits: stairs down."""
    FIELDS = ('map', 'x', 'y', 'hp', 'mode', 'command', 'wand', 'zaps', 'empty', 'mx', 'my', 'alive', 'still',
              'ox', 'oy', 'present', 'is_wand', 'ex', 'ey', 'exits')

    def __init__(self, terrain, **fields):
        self.terrain = terrain
        for name in self.FIELDS:
            setattr(self, name, fields[name])

    def __len__(self):
        return len(self.x)

    @classmethod
    def of_screen(cls, raw, memory, tracker):
        """The single situation of a real screen and the agent's own memory of the game."""
        x, y = map(int, raw['blstats'][:2])
        near = lambda points: sorted(points, key=lambda p: ((p[0] - x) ** 2 + (p[1] - y) ** 2, p[1] - y, p[0] - x))
        monsters = near(monsters_in_view(raw))[:MAX_MONSTERS]
        objects, exits = near(memory.objects), near(memory.exits)[:MAX_EXITS]
        wands = [p for p in objects if wand_seen(raw, p, memory)]          # they stay when there is not enough room for all objects
        objects = near(wands[:MAX_OBJECTS] + [p for p in objects if p not in wands][:max(0, MAX_OBJECTS - len(wands))])
        hp, maximum = map(float, raw['blstats'][[10, 11]])

        def column(points, k, size):
            return np.array([[p[k] for p in points] + [-99] * (size - len(points))])

        def filled(values, size, kind=bool):
            return np.array([list(values) + [0] * (size - len(values))], kind)
        return cls(terrain_of(raw['glyphs'])[None], map=np.zeros(1, int), x=np.array([x]), y=np.array([y]),
                   hp=np.array([hp / max(1., maximum)]), mode=np.array([PublicMemory.mode(raw)]),
                   command=np.array([{None: 0, 'z': 1, 'f': 2}[memory.command]]),
                   wand=np.array([has_wand(raw)]), zaps=np.array([tracker.zaps]), empty=np.array([tracker.empty]),
                   mx=column(monsters, 0, MAX_MONSTERS), my=column(monsters, 1, MAX_MONSTERS),
                   alive=filled([1] * len(monsters), MAX_MONSTERS),
                   still=filled(tracker.codes(monsters), MAX_MONSTERS, int),
                   ox=column(objects, 0, MAX_OBJECTS), oy=column(objects, 1, MAX_OBJECTS),
                   present=filled([1] * len(objects), MAX_OBJECTS),
                   is_wand=filled([p in wands for p in objects], MAX_OBJECTS),
                   ex=column(exits, 0, MAX_EXITS), ey=column(exits, 1, MAX_EXITS),
                   exits=filled([1] * len(exits), MAX_EXITS))

    @classmethod
    def join(cls, scenes):
        first = np.cumsum([0] + [len(s.terrain) for s in scenes[:-1]])
        fields = {k: np.concatenate([getattr(s, k) for s in scenes]) for k in cls.FIELDS if k != 'map'}
        return cls(np.concatenate([s.terrain for s in scenes]), map=np.concatenate([s.map + f for s, f in zip(scenes, first)]), **fields)

    def take(self, rows):
        """These rows as new arrays (the maps stay shared)."""
        return Scenes(self.terrain, **{k: getattr(self, k)[rows] for k in self.FIELDS})

    # --- questions about squares, all vectorised over B rows and any number of squares per row ---

    def ground(self, x, y):
        """Terrain class of squares [B, ...]; outside the screen counts as unknown."""
        inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        maps = self.map.reshape(-1, *[1] * (x.ndim - 1))
        return np.where(inside, self.terrain[maps, np.minimum(np.maximum(y, 0), H - 1), np.minimum(np.maximum(x, 0), W - 1)], UNKNOWN)

    def monster_at(self, x, y):
        """[B, S] squares -> is a living monster there."""
        return (self.alive[:, None] & (self.mx[:, None] == x[:, :, None]) & (self.my[:, None] == y[:, :, None])).any(-1)

    def object_at(self, x, y):
        return (self.present[:, None] & (self.ox[:, None] == x[:, :, None]) & (self.oy[:, None] == y[:, :, None])).any(-1)

    def in_window(self, x, y, there):
        """[B, 81]: on which squares of WINDOW around the player are these things [B, things]?"""
        dx, dy = x - self.x[:, None], y - self.y[:, None]
        r, k = np.nonzero(there & (np.abs(dx) <= 4) & (np.abs(dy) <= 4))
        out = np.zeros((len(self.x), len(WINDOW)), bool)
        out[r, 9 * (dy[r, k] + 4) + dx[r, k] + 4] = True
        return out

    def exit_at(self, x, y):
        return (self.exits[:, None] & (self.ex[:, None] == x[:, :, None]) & (self.ey[:, None] == y[:, :, None])).any(-1)


def has_wand(raw):
    return b'wand' in raw['inv_strs'].tobytes()


def wand_seen(raw, place, memory):
    """Is the object on this square a wand, as far as the screen or an earlier look tells?"""
    known = memory.__dict__.setdefault('wand_places', set())
    x, y = map(int, raw['blstats'][:2])
    if raw['chars'][place[1], place[0]] == ord('/'):
        known.add(place)
    if place == (x, y):
        message = text(raw['message'])
        if message.startswith('You see here') and 'wand' in message:
            known.add(place)
    return place in known


# --- what the screen does not show --------------------------------------------------------

def edge_of_known(terrain, visits):
    """[H, W] floor squares next to unknown ones where the player has not been yet: from there new squares come into view."""
    dark = np.zeros((H + 2, W + 2), bool)
    dark[1:-1, 1:-1] = terrain == UNKNOWN
    edge = np.zeros((H, W), bool)
    for dx, dy in MOVES:
        edge |= dark[1 + dy:H + 1 + dy, 1 + dx:W + 1 + dx]
    return edge & (terrain == FLOOR) & (visits == 0)


def in_sight(s, row, x, y, dark=False, sure=False):
    """[n] does the player of scene row[i] see a monster on the square (x[i], y[i])? Yes when no wall or unknown
    square is on the straight line between them; the line is drawn from both ends, as they round differently.
    dark: unknown squares do not count; False then means that a wall is in the way.
    sure: both lines must be free (otherwise one is enough, which is closer to the real game)."""
    dx, dy = x - s.x[row], y - s.y[row]
    far = np.maximum(np.abs(dx), np.abs(dy))
    longest = int(far.max(initial=0))
    if longest < 2:
        return np.ones(len(row), bool)
    k, n = np.arange(1, longest)[None], np.maximum(far, 1)[:, None]
    maps, lines = s.map[row][:, None], []
    ax, ay = 2 * k * dx[:, None], 2 * k * dy[:, None]
    for qx, qy in (((ax + n) // (2 * n), (ay + n) // (2 * n)), (-((n - ax) // (2 * n)), -((n - ay) // (2 * n)))):
        ground = s.terrain[maps, np.clip(s.y[row][:, None] + qy, 0, H - 1), np.clip(s.x[row][:, None] + qx, 0, W - 1)]
        lines.append(~(((ground == WALL) | (ground == UNKNOWN) & (not dark)) & (k < n)).any(1))
    return lines[0] & lines[1] if sure else lines[0] | lines[1]


class Ways:
    """Walking distances between all known floor squares of one map, in 8 directions. shut: see door_moves."""

    def __init__(self, terrain, shut=None):
        self.shut, (self.y, self.x) = shut, np.nonzero(terrain == FLOOR)
        n = len(self.y)
        self.index = np.full((H, W), n)                        # n: not a floor square
        self.index[self.y, self.x] = np.arange(n)
        wide = np.full((H + 2, W + 2), n)
        wide[1:-1, 1:-1] = self.index
        near = np.stack([wide[self.y + 1 + dy, self.x + 1 + dx] for dx, dy in MOVES])   # [8, n] neighbours
        if shut is not None:
            near[shut[self.y, self.x].T] = n
        self.next = near.T                                     # [n, 8], n: no way there
        self.steps = np.full((n + 1, n + 1), NO_WAY, np.uint8)
        edge = np.zeros((n + 1, n), bool)                      # [square, start]: reached in exactly d steps
        edge[np.arange(n), np.arange(n)] = True
        fresh = ~edge
        fresh[n] = False
        self.steps[:, :n][edge] = 0
        for d in range(1, NO_WAY):
            grown = np.zeros_like(edge)
            for side in near:
                grown[:n] |= edge[side]
            edge = grown & fresh
            if not edge.any():
                break
            fresh &= ~edge
            self.steps[:, :n][edge] = d


def approach(ways, mx, my, px, py, squares, rng):
    """Monsters that nobody sees: `squares` steps closer to the player on the shortest known way.
    Returns their new places; without a known way they stay."""
    n = np.arange(len(mx))
    qx, qy = np.clip(mx[:, None] + PATCH[:, 0], 0, W - 1), np.clip(my[:, None] + PATCH[:, 1], 0, H - 1)
    start, square, goal = ways.index[my, mx], ways.index[qy, qx], ways.index[py, px]
    left = ways.steps[square, goal[:, None]] + 0.5 * rng.random(square.shape)   # equally good squares: any of them
    left[(ways.steps[start[:, None], square] > squares[:, None]) | (square == goal[:, None])] = np.inf
    best = left.argmin(1)
    ok = left[n, best] < NO_WAY
    return np.where(ok, qx[n, best], mx), np.where(ok, qy[n, best], my)


# --- the wand and the stairs that have not been found --------------------------------------

WAND, STAIRS = 0, 1
DARK_STEPS = 4     # they are imagined at most so many steps behind the edge of what has been seen
PLACE_WINDOW = 4   # the network sees the map 4 squares around a place
ENTRIES = 8        # so many ways into the unknown are put in the best order, see Guesses
PATIENCE = 0.95    # a thing found one turn later is worth so much less
MISS = 0.6         # what a missed zap is still worth to somebody who can zap again: the wand holds only a few charges


BACK = (2, 3, 0, 1, 6, 7, 4, 5)   # the opposite of every one of MOVES


def door_moves(doors, refused=()):
    """[21, 79, 8] moves that the game refuses, None if there are none: diagonal ones into and out of doors [21, 79], and those
    that it has refused before: (x, y, which of MOVES)."""
    if not refused and not doors.any():
        return None
    shut = np.zeros((H + 2, W + 2, 8), bool)               # with a border: the neighbours of a door are always inside
    y, x = np.nonzero(doors)
    for k in range(4, 8):
        shut[y + 1, x + 1, k] = shut[y + 1 - MOVES[k][1], x + 1 - MOVES[k][0], k] = True
    shut = shut[1:-1, 1:-1]
    for x, y, k in refused:
        shut[y, x, k] = True
    return shut


def steps_to(terrain, target, shut=None):
    """[21, 79] steps from every seen square to the target, 8 directions, floor only (FAR: no way). shut: see door_moves."""
    wide = W + 2
    ground = np.full((H + 2, wide), False)
    ground[1:-1, 1:-1] = terrain == FLOOR
    open_, distance = ground.ravel().tolist(), [FAR] * ((H + 2) * wide)
    start = (target[1] + 1) * wide + target[0] + 1
    distance[start] = 0
    queue = [start]
    around = (-wide, 1, wide, -1, 1 - wide, 1 + wide, wide - 1, -1 - wide)      # MOVES
    if shut is not None:
        closed = np.pad(shut, ((1, 1), (1, 1), (0, 0))).reshape(-1, 8)[:, list(BACK)].tolist()   # [other][k]: is the move back from it refused?
    for square in queue:
        d = distance[square] + 1
        for k, step in enumerate(around):
            other = square + step
            if open_[other] and distance[other] == FAR and (shut is None or not closed[other][k]):
                distance[other] = d
                queue.append(other)
    return np.array(distance, np.int32).reshape(H + 2, wide)[1:-1, 1:-1]


def follow(s, rows, field, which=None, shut=None):
    """Walking in the scenes `rows` down the distance fields field[which] [n, H, W] -> (input, arrived, no way on).
    shut: door_moves of every row, or None."""
    x, y, k = s.x[rows], s.y[rows], np.arange(len(rows)) if which is None else which
    nx, ny = np.clip(x[:, None] + MOVES[:, 0], 0, W - 1), np.clip(y[:, None] + MOVES[:, 1], 0, H - 1)
    ahead = field[k[:, None], ny, nx]
    taken = (s.alive[rows][:, None] & (s.mx[rows][:, None] == nx[..., None]) & (s.my[rows][:, None] == ny[..., None])).any(-1)
    ahead = np.where(taken if shut is None else taken | shut[np.arange(len(rows)), y, x], FAR, ahead)
    return ahead.argmin(1), field[k, y, x] == 0, ahead.min(1) >= FAR


def is_dark(glyphs, x, y):
    """Is there no light around the player? The floor two steps away in a straight line, with nothing in between, is in view
    wherever there is light; is one of these squares only remembered?"""
    wide = np.pad(glyphs, 2, constant_values=nethack.GLYPH_CMAP_OFF)
    there, between = (wide[y + 2 + k * MOVES[:, 1], x + 2 + k * MOVES[:, 0]] for k in (2, 1))
    return bool((DIM_FLOOR[there] & np.isin(GROUND[between], (FLOOR, WATER))).any())


def look_around(looked, s, glyphs=None):
    """Mark in looked [H, W] every square that the player of scene s sees for sure. What is unknown there although
    the player looked is rock. That holds where there is light. glyphs: the screen of a level that has dark places; there only the
    squares next to the player and those that lie beside lit ones have been looked at."""
    x0, y0 = int(s.x[0]), int(s.y[0])
    y, x = np.mgrid[0:H, max(0, x0 - 15):min(W, x0 + 16)]
    y, x = y.ravel(), x.ravel()
    seen = in_sight(s, np.zeros(len(x), int), x, y, sure=True)
    if glyphs is not None:
        lit = np.pad(LIGHT[glyphs], 1)
        lit[max(0, y0):y0 + 3, max(0, x0):x0 + 3] = False  # squares next to the player are in view without light, too
        beside = np.any([lit[1 + dy:H + 1 + dy, 1 + dx:W + 1 + dx] for dx, dy in MOVES], 0)
        seen &= beside[y, x] | (np.maximum(np.abs(x - x0), np.abs(y - y0)) <= 1)
    looked[y[seen], x[seen]] = True


class Places:
    """Where can an unseen thing be? Unknown squares, not looked at, up to DARK_STEPS steps behind known floor.

    x, y, steps: the places; entry: the known floor square [n, 2] where the way there leaves the known map;
    carve(numbers): the map with the ways to these places as floor."""

    def __init__(self, terrain, looked):
        self.terrain, self.looked, wide = terrain, looked, W + 2
        ground = np.full((H + 2, wide), WALL, np.int8)
        ground[1:-1, 1:-1] = np.where(looked & (terrain == UNKNOWN), WALL, terrain)
        ground = ground.ravel()
        steps, self.parent = np.where(ground == FLOOR, 0, 99), np.arange(len(ground))
        edge = ground == FLOOR
        for d in range(1, DARK_STEPS + 1):
            fresh = np.zeros(len(ground), bool)
            for dx, dy in MOVES:
                offset = int(dy) * wide + int(dx)
                new = np.roll(edge, offset) & (ground == UNKNOWN) & (steps > d) & ~fresh
                self.parent[new] = np.nonzero(new)[0] - offset
                fresh |= new
            steps[fresh], edge = d, fresh
        self.index = np.nonzero((steps > 0) & (steps <= DARK_STEPS))[0]
        self.steps, entry = steps[self.index], self.index
        for _ in range(DARK_STEPS):
            entry = np.where(steps[entry] > 0, self.parent[entry], entry)
        self.x, self.y = self.index % wide - 1, self.index // wide - 1
        self.entry = np.stack([entry % wide - 1, entry // wide - 1], 1)

    def __len__(self):
        return len(self.index)

    def inputs(self, flip=(1, 1)):
        """What the network sees around every place; flip: -1 mirrors the picture left-right or up-down."""
        r = PLACE_WINDOW
        planes = np.zeros((3, H + 2 * r, W + 2 * r), np.float32)
        planes[:, r:-r, r:-r] = self.terrain == FLOOR, self.terrain == WALL, self.looked & (self.terrain == UNKNOWN)
        dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
        around = planes[:, self.y[:, None] + r + flip[1] * dy.ravel(), self.x[:, None] + r + flip[0] * dx.ravel()]
        return np.concatenate([np.moveaxis(around, 0, 1).reshape(len(self), 3 * (2 * r + 1) ** 2), one_hot(self.steps - 1, DARK_STEPS)], 1)

    def carve(self, numbers):
        out = self.terrain.copy()
        for square in self.index[numbers]:
            while self.parent[square] != square:
                out[square // (W + 2) - 1, square % (W + 2) - 1] = FLOOR
                square = self.parent[square]
        return out


PLACE_INPUTS = 3 * (2 * PLACE_WINDOW + 1) ** 2 + DARK_STEPS


class Guesses:
    """The wand or the stairs have not been found: `count` places where they may be, drawn with the chances of the
    model. terrain: the map with all these places and the ways there as floor; fields: steps to each place on it."""

    def __init__(self, what, places, chance, ways, count, rng, first=None, shut=None):
        """ways: Ways of the known map; shut: see door_moves. first: so many of the guesses come first, spread over the places as evenly as all of them."""
        self.what, self.places, self.chance = what, places, chance
        # Evenly spread draws: a place with chance 0.25 gets one or two of 6 guesses, never none by bad luck.
        pick = np.searchsorted(np.cumsum(chance), (rng.random() + np.arange(count)) / count * (1 - 1e-9) * chance.sum())
        pick = np.minimum(pick, len(chance) - 1)
        early = np.zeros(count, bool)
        early[((np.arange(first or count) + 0.5) * count / (first or count)).astype(int)] = True
        pick = np.concatenate([rng.permutation(pick[early]), rng.permutation(pick[~early])])
        self.x, self.y, self.entry = places.x[pick], places.y[pick], places.entry[pick]
        self.terrain = places.carve(np.unique(pick))
        fields = {i: steps_to(self.terrain, (int(places.x[i]), int(places.y[i])), shut) for i in np.unique(pick)}
        self.fields = np.stack([fields[i] for i in pick])
        self.behind = self.fields[np.arange(count), self.entry[:, 1], self.entry[:, 0]]   # steps from the entry to the place
        self.order(places, chance, ways)
        same = (self.entry[:, None] == self.doors[None]).all(-1)
        self.door = np.where(same.any(1), same.argmax(1), -1)                                # the entry of every guess as a number, or -1

    def entries(self):
        return list(dict.fromkeys((int(x), int(y)) for x, y in self.entry))

    def order(self, places, chance, ways):
        """In which order should the entries be looked into? worth[S, i]: what the entries of the set S (bits) are worth to
        a player at entry i who takes them in the best order, when a find is worth PATIENCE ** (turns from now).
        A small travelling salesman, solved exactly from small sets to large ones (Held and Karp)."""
        doors, which = np.unique(places.entry, axis=0, return_inverse=True)
        mass = np.bincount(which.ravel(), chance) / chance.sum()
        best = np.argsort(-mass, kind='stable')[:ENTRIES]
        self.doors, self.mass, m = doors[best], np.zeros(ENTRIES), len(best)
        self.mass[:m] = mass[best]
        self.at = ways.index[self.doors[:, 1], self.doors[:, 0]]
        discount = PATIENCE ** (ways.steps[np.ix_(self.at, self.at)] + 2.)        # one step to look inside, one back
        self.worth = np.zeros((1 << ENTRIES, ENTRIES))
        sets = np.arange(1 << m)
        size = sum((sets >> j) & 1 for j in range(m))
        for k in range(1, m + 1):
            for j in range(m):
                s = sets[(size == k) & ((sets >> j) & 1 == 1)]
                self.worth[s, :m] = np.maximum(self.worth[s, :m], (self.mass[j] + self.worth[s ^ (1 << j), j])[:, None] * discount[None, :, j])

    def first(self, x, y, ways):
        """The entry that a player on the square (x, y) looks into first."""
        m = len(self.doors)
        rest = self.worth[((1 << m) - 1) ^ (1 << np.arange(m)), np.arange(m)]
        value = PATIENCE ** (ways.steps[ways.index[y, x], self.at] + 1.) * (self.mass[:m] + rest)
        return tuple(int(v) for v in self.doors[value.argmax()])


# --- inputs of the networks ---------------------------------------------------------------

def player_inputs(s, action):
    """What decides whether an input works: the question on screen and the square it points at."""
    is_move = action < 8
    step = np.where(is_move[:, None], MOVES[np.minimum(action, 7)], 0)
    tx, ty = s.x + step[:, 0], s.y + step[:, 1]
    square = tx[:, None], ty[:, None]
    here = s.x[:, None], s.y[:, None]
    diagonal = (step != 0).all(-1)
    corners = ((s.ground(tx, s.y) != FLOOR).astype(int) + (s.ground(s.x, ty) != FLOOR)) * diagonal
    kind = np.where(is_move, 0, action - 7)
    return np.concatenate([
        one_hot(s.mode, 5), one_hot(s.command, 3), one_hot(kind, 4), one_hot(s.ground(tx, ty), 4), one_hot(corners, 3),
        one_hot(s.zaps, MAX_ZAPS + 1), s.empty[:, None],
        np.stack([s.wand, s.object_at(*here)[:, 0], s.exit_at(*here)[:, 0], diagonal, s.monster_at(*square)[:, 0] & is_move,
                  s.object_at(*square)[:, 0] & is_move, s.exit_at(*square)[:, 0] & is_move], 1),
    ], 1).astype(np.float32)


PLAYER_INPUTS = 5 + 3 + 4 + 4 + 3 + MAX_ZAPS + 2 + 7
PLAYER_OUTPUTS = dict(moved=1, time=1, picked=1, success=1, mode=5)


def turn(dx, dy, points):
    """Turn and mirror points [P, 2] so that the direction (dx, dy) [N] points right and slightly down."""
    signs = np.stack([np.where(dx < 0, -1, 1), np.where(dy < 0, -1, 1)], -1)   # [N, 2]
    swap = np.abs(dy) > np.abs(dx)
    out = np.where(swap[:, None, None], points[None, :, ::-1], points[None])
    return out * signs[:, None]


def monster_inputs(s, px, py):
    """Rows of all living monsters: (which [n, 2], inputs, offsets [n, 25, 2] of the possible squares).

    px, py: where the player stands after their own move.
    """
    row, m = np.nonzero(s.alive)
    mx, my = s.mx[row, m], s.my[row, m]
    dx, dy = px[row] - mx, py[row] - my
    offsets = turn(dx, dy, PATCH)
    qx, qy = mx[:, None] + offsets[..., 0], my[:, None] + offsets[..., 1]
    inside = (qx >= 0) & (qx < W) & (qy >= 0) & (qy < H)
    ground = np.where(inside, s.terrain[s.map[row][:, None], np.clip(qy, 0, H - 1), np.clip(qx, 0, W - 1)], UNKNOWN)
    others = (s.alive[row][:, None] & (s.mx[row][:, None] == qx[..., None]) & (s.my[row][:, None] == qy[..., None])).any(-1)
    far, near = np.maximum(np.abs(dx), np.abs(dy)), np.minimum(np.abs(dx), np.abs(dy))
    inputs = np.concatenate([ground == UNKNOWN, ground == WALL, ground == WATER, others, at_least(far, 13),
                             at_least(near, 13), at_least(far - near, 6), one_hot(s.still[row, m], STILL)], 1)
    return np.stack([row, m], 1), inputs.astype(np.float32), offsets


MONSTER_INPUTS = 4 * 25 + 13 + 13 + 6 + STILL


def ground_of(inputs):
    """[n, 25] what the squares are that the monsters can reach (FLOOR, UNKNOWN, WALL, WATER), read from monster_inputs."""
    kinds = inputs[:, :75].reshape(-1, 3, 25)
    return np.where(kinds.any(1), 1 + kinds.argmax(1), FLOOR)


def free_way(s, action):
    """Squares a ray can fly before the first wall or unknown square, at most REACH."""
    step = MOVES[np.minimum(action, 7)]
    k = np.arange(1, REACH + 1)
    ground = s.ground(s.x[:, None] + step[:, :1] * k, s.y[:, None] + step[:, 1:] * k)
    blocked = (ground == WALL) | (ground == UNKNOWN)
    return np.where(blocked.any(1), blocked.argmax(1), REACH), step


def ray_inputs(s, action):
    """Rows of all living monsters for a zap in direction `action`: (which [n, 2], inputs)."""
    way, step = free_way(s, action)
    row, m = np.nonzero(s.alive)
    dx, dy = s.mx[row, m] - s.x[row], s.my[row, m] - s.y[row]
    sx, sy = step[row, 0], step[row, 1]
    along = np.maximum(dx * sx, dy * sy)                                   # squares forward in the ray's direction
    side = np.maximum(np.abs(dx - along * sx), np.abs(dy - along * sy))    # squares off its line
    diagonal = (sx != 0) & (sy != 0)
    return np.stack([row, m], 1), ray_input(along, side, way[row], diagonal)


def ray_input(along, side, way, diagonal):
    """along: squares from the player to the monster in the direction of the ray; side: squares off its line; way: free_way."""
    on = (side == 0) & (along > 0)
    return np.concatenate([
        at_least(np.where(on & (along <= REACH), along, 0), REACH + 1), at_least(way, REACH + 1), one_hot(side, 3),
        np.stack([on, along > way, diagonal], 1)], 1).astype(np.float32)


RAY_INPUTS = 2 * (REACH + 1) + 3 + 3
BEYOND = RAY_INPUTS - 2   # the input "the wall is closer than the monster"


def first_in_line(which, x, n):
    """[n] squares to the nearest monster in the line of the ray, 0: nobody within reach. (which, x): ray_inputs."""
    far, along = np.full(n, REACH + 1), x[:, :REACH + 1].sum(1).astype(int) - 1
    np.minimum.at(far, which[along > 0, 0], along[along > 0])
    return far % (REACH + 1)


def bounce_inputs(s, action, far):
    """Does the ray come back and kill the player? far: squares to the first monster in line (a hit costs the ray two squares)."""
    way, step = free_way(s, action)
    return np.concatenate([at_least(way, REACH + 1), np.stack([(step != 0).all(-1), (far > 0) & (far <= way)], 1)], 1).astype(np.float32)


BOUNCE_INPUTS = REACH + 1 + 2


def kill_inputs(s, others, far, way):
    """Does the kill itself win the game? It does in some levels (Easy); in the others the stairs do. Even in Easy not every
    kill counts: MiniHack reads only the last message of a turn, and "The death ray bounces!" replaces "You kill the
    minotaur!" when the ray flies on to the wall. So it matters how far the monster is and how far the wall.
    others: [B] are more monsters alive; far: squares to the first monster in line; way: free_way."""
    floor = (s.terrain == FLOOR).sum((1, 2))[s.map]
    return np.concatenate([one_hot(floor // 8, 16), np.stack([s.exits.any(1), others], 1),
                           at_least(far, REACH + 1), at_least(way, REACH + 1)], 1).astype(np.float32)


KILL_INPUTS = 16 + 2 + 2 * (REACH + 1)


def nearness(s, x, y):
    """[B, 3] living monsters 1, 2 and 3 squares from the square: one that is next to it can hit at once, one 2 squares away
    can step closer and hit. Behind a wall it cannot: 2 counts only with a free square between them, else it is a 3."""
    distance = np.where(s.alive, np.maximum(np.abs(s.mx - x[:, None]), np.abs(s.my - y[:, None])), FAR)
    row, m = np.nonzero(distance == 2)
    if len(row):
        qx, qy = x[row][:, None] + MOVES[:, 0], y[row][:, None] + MOVES[:, 1]                 # next to the player ...
        close = np.maximum(np.abs(s.mx[row, m][:, None] - qx), np.abs(s.my[row, m][:, None] - qy)) == 1   # ... and to the monster
        inside = (qx >= 0) & (qx < W) & (qy >= 0) & (qy < H)
        floor = s.terrain[s.map[row][:, None], np.clip(qy, 0, H - 1), np.clip(qx, 0, W - 1)] == FLOOR
        blocked = ~(close & inside & floor).any(1)
        distance[row[blocked], m[blocked]] = 3
    return np.stack([(distance <= 1).sum(1), (distance == 2).sum(1), (distance == 3).sum(1)], 1)


def harm_inputs(hp, near, time):
    """near: nearness() of the player after their own step, before the monsters move and hit."""
    return np.concatenate([at_least(hp_bin(hp), HP_BINS + 1), at_least(near[:, 0], 4), at_least(near[:, 1], 3),
                           at_least(near[:, 2], 2), time[:, None]], 1).astype(np.float32)


HARM_INPUTS = HP_BINS + 1 + 4 + 3 + 2 + 1


def message_inputs(player, moved, time, picked, mode, zapped, killed, hurt, adjacent, on_object, on_exit):
    """player: player_inputs of the step; the rest: what happened in it."""
    return np.concatenate([player, one_hot(mode, 5), one_hot(adjacent, 3),
                           np.stack([moved, time, picked, zapped, killed, hurt, on_object, on_exit], 1)],
                          1).astype(np.float32)


MESSAGE_INPUTS = PLAYER_INPUTS + 5 + 3 + 8


# --- the model ----------------------------------------------------------------------------

def net(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, outputs))


class MonsterNet(nn.Module):
    """Where does a monster go? One network gives a score to each of the 25 squares that it can reach: how much closer to the
    player is the square, is it free, are there better ones? The inputs are those of monster_inputs, which show the whole
    neighbourhood. A network that gets them as they are knows only the surroundings it has met: until 25.12 that was the case,
    and on new kinds of maps, with water or pillars in the way, it was no better than guessing."""

    def __init__(self, hidden):
        super().__init__()
        self.score = net(SQUARE_INPUTS, hidden, 1)
        self.register_buffer('enters', torch.tensor([1., 1., 0., 0.]))   # what monsters step on: share of FLOOR, UNKNOWN, WALL, WATER
        self.length = np.abs(PATCH).max(1)                               # steps to each square
        self.one, self.two = (np.nonzero(self.length == k)[0] for k in (1, 2))
        self.beside = np.abs(PATCH[self.one][:, None] - PATCH[self.two][None]).max(-1) == 1   # [8, 16] does the first step lead there?

    def squares(self, x):
        """[n, MONSTER_INPUTS] -> [n, 25] can the monster be on this square next, and the inputs of those squares"""
        x, n, one, two = np.asarray(x) > 0, len(x), self.one, self.two
        blocks = x[:, :75].reshape(n, 3, 25)
        kinds = np.concatenate([~blocks.any(1, keepdims=True), blocks], 1)   # FLOOR, UNKNOWN, WALL, WATER
        way = np.stack([x[:, 100:113].sum(1), x[:, 113:126].sum(1)], 1)[:, None] - 1 - PATCH   # from every square to the player
        distance, steps = (way ** 2).sum(-1), np.abs(way).max(-1)
        free = kinds[:, self.enters.numpy() > 0.001].any(1) & ~x[:, 75:100] & (distance > 0)
        near = np.where(free[:, one], distance[:, one], 10 ** 6)
        rank = (near[:, None] < near[:, :, None]).sum(-1)                    # how many squares one step away are better
        first = free[:, one] & (rank == 0)                                   # the best first steps, and what can be reached from them
        after = np.where(free[:, two] & (first @ self.beside), distance[:, two], 10 ** 6)
        out = np.zeros((n, 25, SQUARE_INPUTS), np.float32)
        out[:, :, :4] = kinds.transpose(0, 2, 1)
        out[:, np.arange(25), 4 + self.length] = 1
        out[:, :, 7] = free
        out[:, two, 8] = free[:, two] & (free[:, one] @ self.beside)         # two steps away: is there a way?
        out[:, one, 9:13] = (rank[..., None] >= np.arange(1, 5)) & free[:, one, None]
        out[:, one, 13] = free[:, one] & ((near[:, None] == near[:, :, None]).sum(-1) > 1)
        out[:, two, 14] = (after < 10 ** 6) & (after == after.min(1, keepdims=True))
        out[:, :, 15:19] = steps[..., None] >= np.arange(1, 5)
        out[:, :, 19:23] = (steps - steps[:, 12:13])[..., None] >= np.arange(-1, 3)
        out[:, :, 23:36], out[:, :, 36:] = x[:, None, 100:113], x[:, None, -STILL:]
        free[:, 12] = True                                                   # it can always stay
        return torch.from_numpy(free), torch.from_numpy(out[free])

    def forward(self, x):
        free, squares = self.squares(x)
        out = torch.full(free.shape, -15.)                                   # it has happened, but do not count on it
        out[free] = self.score(squares)[:, 0]
        return out


SQUARE_INPUTS = 36 + STILL


class ScreenModel(nn.Module):
    def __init__(self, messages=(), hidden=64):
        super().__init__()
        self.messages = list(messages)   # class k of the message network is messages[k]; class 0 = no message
        self.hidden = hidden
        self.player = net(PLAYER_INPUTS, hidden, sum(PLAYER_OUTPUTS.values()))
        self.monster = MonsterNet(hidden // 2)
        self.ray = net(RAY_INPUTS, hidden, 1)
        self.bounce = net(BOUNCE_INPUTS, hidden // 2, 1)
        self.goal = net(KILL_INPUTS, hidden // 4, 1)
        self.harm = net(HARM_INPUTS, hidden, HP_BINS + 1)
        self.message = net(MESSAGE_INPUTS, hidden, N_MESSAGES)
        self.place = net(PLACE_INPUTS, hidden, 1)
        self.register_buffer('worth', torch.zeros(len(EVENTS)))
        self.register_buffer('pace', torch.tensor([0., 1., 0.]).repeat(STILL, 1))   # chance to move 0, 1, 2 squares, by `still`

    @torch.inference_mode()
    def place_chance(self, places):
        """Chance of every unseen place to hold the wand (or the stairs). They can be on any floor square, so what has to
        be learned is which unseen squares are floor. That holds on a new map too: until 25.12 the network learned where
        the wand lies, and on a kind of map it did not know it gave a whole unseen room less than one hidden corner."""
        floor = self.floor_chance(places)
        return floor / floor.sum()

    @torch.inference_mode()
    def floor_chance(self, places):
        """The chance of every unseen place to be floor."""
        return self.place(torch.from_numpy(places.inputs()))[:, 0].sigmoid().numpy().astype(float)

    def message_codes(self):
        """[N_MESSAGES, 64] text inputs of the agent for every known message."""
        return np.stack([encode_message(m) for m in self.messages + [''] * (N_MESSAGES - len(self.messages))])

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, kind=np.array('screen-model'),
                                meta=np.array(json.dumps(dict(messages=self.messages, hidden=self.hidden))),
                                **{f'w/{k}': v.numpy() for k, v in self.state_dict().items()})
        temporary.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if str(data['kind']) != 'screen-model':
                raise ValueError(f'{path} is not a screen model')
            model = cls(**json.loads(str(data['meta'])))
            model.load_state_dict({k[2:]: torch.from_numpy(data[k].copy()) for k in data.files if k.startswith('w/')})
        return model.eval()


# --- imagined games -----------------------------------------------------------------------

class Root:
    """What the planner knows about one real game right now; imagined games start here."""

    def __init__(self, scene, raw, memory, elapsed, state, logits, values, hidden=(), guesses=None, killed=False, walk=None, shut=None):
        """state, logits, values: the agent's network after it saw this screen (state: None without memory).
        hidden: monsters out of sight, each with .places [guesses, 2] and .still; guesses: where the wand may be;
        killed: the player has killed a monster in this game (training pays only for the first one);
        walk, shut: the map for walking and the moves that are refused, see Player.map (default: the scene's map, none)."""
        self.scene, self.elapsed, self.state, self.logits, self.values = scene, elapsed, state, logits, values
        self.killed = killed
        self.hidden, self.guesses = hidden, guesses
        self.walk, self.shut = scene.terrain[0] if walk is None else walk, shut
        self.wand_way = self._way(scene.ox, scene.oy, scene.present & scene.is_wand & ~scene.wand[:, None])
        self.exit_way = self._way(scene.ex, scene.ey, scene.exits)
        self.visits, self.on_item, self.text = memory.visits, memory.on_item, memory.text
        items = set(map(int, raw['inv_letters'][raw['inv_letters'] != 0]))
        self.items, self.inventory = len(items), np.array([ord(k) in items for k in KEYS], np.float32)
        self.message = encode_message(text(raw['message']))

    def _way(self, x, y, there):
        """Steps from every square to the closest of the things that are there."""
        ways = [steps_to(self.walk, (int(a), int(b)), self.shut) for a, b in zip(x[0, there[0]], y[0, there[0]])]
        return np.min(ways, 0) if ways else np.full((H, W), FAR, np.int32)


def choose(logits, visits, rng):
    """The agent's own input: its first choice, or a draw from its policy on a square it keeps coming back to."""
    best = logits.argmax(1)
    looping = visits >= 3
    if looping.any():
        best[looping] = (logits[looping] + rng.gumbel(size=(int(looping.sum()), logits.shape[1]))).argmax(1)
    return best


class Dream:
    """Many imagined games. Row i starts from roots[start[i]]."""

    def __init__(self, model, policy, roots, start, rng, dice=None, first=0):
        """policy: the agent's network (ppo.ActorCritic). dice: rows with the same number see the same dice, so
        that plans are compared under the same luck (default: every row has its own). first: the first of the
        root's guesses to use, one per number.

        A death is not drawn: `weight` holds the chance that the player of each game is still alive, and
        step() returns expected rewards. The score is the same on average and much less noisy.

        While the wand (or later the stairs) has not been found, every imagined game hides it in one of the places
        of root.guesses. Once a plan is carried out, or when the hidden thing comes into view, the player follows guide()."""
        self.model, self.policy, self.rng, self.n = model, policy, rng, len(start)
        self.codes, self.worth = model.message_codes(), model.worth.numpy()
        self.s = Scenes.join([r.scene for r in roots]).take(start)
        pick = lambda name, kind=None: np.array([getattr(r, name) for r in roots], kind)[start]
        self.visits, self.inventory, self.items = pick('visits', np.int32), pick('inventory'), pick('items')
        self.elapsed, self.last_message = pick('elapsed'), pick('message')
        self.logits, self.values = pick('logits'), pick('values')
        self.on_item, self.text = roots[0].on_item, roots[0].text
        self.state = None
        if roots[0].state is not None:
            index = torch.from_numpy(np.asarray(start))
            self.state = tuple(torch.cat([r.state[k] for r in roots], 1)[:, index] for k in (0, 1))
        self.killed, self.over, self.won = pick('killed', bool), np.zeros(self.n, bool), np.zeros(self.n, bool)
        self.weight = np.ones(self.n)
        self.rows = np.arange(self.n)
        self.dice = self.rows if dice is None else np.asarray(dice)
        self.sets = int(self.dice.max(initial=0)) + 1
        self.pace, self.ways, self.closed = np.cumsum(model.pace.numpy(), 1), {}, model.monster.enters.numpy() < 0.001
        self.searching, self.fetching, self.stairs, self.aiming = (np.zeros(self.n, bool) for _ in range(4))
        self.root = np.asarray(start).copy()
        nothing = np.zeros((H, W, 8), bool)                                   # moves that are refused, by root
        self.shut = np.stack([nothing if r.shut is None else r.shut for r in roots]) if any(r.shut is not None for r in roots) else None
        # The guessed places of all roots in one list. guess: the first one of the row's root; mine: the one where the
        # hidden thing is in this game; the map of the game has all guesses of the root as floor.
        self.guess, self.mine, guessed = np.zeros(self.n, int), np.zeros(self.n, int), [r.guesses for r in roots if r.guesses is not None]
        count = len(guessed[0].x) if guessed else 0
        for i, root in enumerate(roots):
            rows, g = np.nonzero(self.root == i)[0], root.guesses
            if g is not None and len(rows):
                self.searching[rows], self.stairs[rows], self.guess[rows] = True, g.what == STAIRS, guessed.index(g) * count
                self.mine[rows] = self.guess[rows] + (first + self.dice[rows] - self.dice[rows].min()) % count
                self.s.map[rows], self.s.terrain = len(self.s.terrain), np.concatenate([self.s.terrain, g.terrain[None]])
        self.checked, self.sought = np.zeros((2, self.n, count), bool)   # places that this player has seen; that the plan wants to see
        # All ways that guide() may follow: to the wand and to the stairs of every root, and to every guessed place.
        self.ways_to = np.stack([r.wand_way for r in roots] + [r.exit_way for r in roots])
        self.first = len(self.ways_to)
        if guessed:
            self.fields, self.behind, self.gx, self.gy, self.entry, self.door = (
                np.concatenate([getattr(g, name) for g in guessed]) for name in ('fields', 'behind', 'x', 'y', 'entry', 'door'))
            self.ways_to = np.concatenate([self.ways_to, self.fields])
            # By root: the chance of every entry and the worth of every set of entries, see Guesses.order.
            self.mass, self.worths = (np.stack([getattr(r.guesses or guessed[0], name) for r in roots]) for name in ('mass', 'worth'))
        self.seen = self.s.alive.copy()
        for i, root in enumerate(roots):   # every imagined game takes one guess for each monster out of sight
            rows = np.nonzero(np.asarray(start) == i)[0]
            for monster in root.hidden:
                free = np.nonzero(~self.s.alive[rows].any(0))[0]
                if len(rows) and len(free):
                    self.s.mx[rows, free[0]], self.s.my[rows, free[0]] = monster.places[rng.integers(len(monster.places), size=self.sets)[self.dice[rows]]].T
                    self.s.alive[rows, free[0]], self.s.still[rows, free[0]] = True, monster.still

    def keep(self, rows):
        """Go on with these games only: imagined games end at different times."""
        self.s = self.s.take(rows)
        for name in ('visits', 'inventory', 'items', 'elapsed', 'last_message', 'killed', 'over', 'won', 'weight', 'logits', 'values', 'seen', 'dice',
                     'searching', 'fetching', 'stairs', 'guess', 'mine', 'checked', 'sought', 'root', 'aiming'):
            setattr(self, name, getattr(self, name)[rows])
        if self.state is not None:
            index = torch.from_numpy(rows)
            self.state = tuple(v[:, index] for v in self.state)
        self.n = len(rows)
        self.rows = np.arange(self.n)

    def _sample(self, logits, row=None, monster=None):
        """One class per line, drawn from the predicted probabilities. Lines are rows, or monsters of rows."""
        if row is None:
            return (logits + self.rng.gumbel(size=(self.sets, logits.shape[1]))[self.dice]).argmax(-1)
        return (logits + self.rng.gumbel(size=(self.sets, MAX_MONSTERS, logits.shape[1]))[self.dice[row], monster]).argmax(-1)

    def _yes(self, logits, row=None, monster=None):
        chance = self.rng.random(self.sets)[self.dice] if row is None else self.rng.random((self.sets, MAX_MONSTERS))[self.dice[row], monster]
        return chance * (1 + np.exp(-logits)) < 1

    @torch.inference_mode()
    def step(self, action):
        """Imagine one input in every game. Returns expected rewards; finished games get 0."""
        s, live = self.s, ~self.over
        run = lambda network, x: network(torch.from_numpy(x)).numpy()
        inputs = player_inputs(s, action)
        out = run(self.model.player, inputs)
        moved, time = self._yes(out[:, 0]) & live & (action < 8), self._yes(out[:, 1]) & live
        picked, success = self._yes(out[:, 2]) & live, self._yes(out[:, 3]) & live
        mode = self._sample(out[:, 4:9])
        # The zap: only once the game has asked for a direction.
        zapped = live & s.wand & (s.mode == DIRECTION) & (s.command == 1) & (action < 8) & time
        killed, death = np.zeros(self.n, bool), np.zeros(self.n)
        if zapped.any():
            which, x = ray_inputs(s, action)
            far, use = first_in_line(which, x, self.n), zapped[which[:, 0]]
            death = np.where(zapped, 1 / (1 + np.exp(-run(self.model.bounce, bounce_inputs(s, action, far))[:, 0])), 0)
            if use.any():
                r, m = which[use].T
                # Never behind a wall: nobody aims at a monster that is not in view, so there are no lessons about that.
                hit = self._yes(run(self.model.ray, x[use])[:, 0], r, m) & (x[use, BEYOND] == 0)
                r, m = r[hit], m[hit]
                s.alive[r, m] = False
                killed[r] = True
                if killed.any():
                    won = run(self.model.goal, kill_inputs(s, s.alive.any(1), far, free_way(s, action)[0]))[:, 0]
                    success |= killed & self._yes(won)
        # The player's step.
        step = MOVES[np.minimum(action, 7)] * moved[:, None]
        s.x, s.y = np.clip(s.x + step[:, 0], 0, W - 1), np.clip(s.y + step[:, 1], 0, H - 1)
        wand = np.zeros(self.n, bool)
        if picked.any():
            under = s.present & (s.ox == s.x[:, None]) & (s.oy == s.y[:, None]) & picked[:, None]
            wand = (under & s.is_wand).any(1) & ~s.wand
            s.present = s.present & ~under
            s.wand = s.wand | wand
            self.items = self.items + under.any(1)
            self.inventory[wand, FIRE] = 1.   # the wand gets the letter f
        if self.searching.any():
            self._look()
        near = nearness(s, s.x, s.y)
        # The monsters' step.
        if (s.alive & time[:, None]).any():
            which, x, offsets = monster_inputs(s, s.x, s.y)
            use = time[which[:, 0]]
            which, offsets = which[use], offsets[use]
            r, m = which.T
            logits = run(self.model.monster, x[use])
            nx, ny = s.mx[r, m][:, None] + offsets[..., 0], s.my[r, m][:, None] + offsets[..., 1]
            closed = self.closed[ground_of(x[use])]                      # no monster was ever seen to enter such a square
            closed[:, len(PATCH) // 2] = False                           # it can always stay
            taken = closed | (nx == s.x[r][:, None]) & (ny == s.y[r][:, None])   # two things cannot stand on one square
            pick = self._sample(np.where(taken, -1e9, logits), r, m)
            k = np.arange(len(r))
            nx, ny = np.clip(nx[k, pick], 0, W - 1), np.clip(ny[k, pick], 0, H - 1)
            lost = np.nonzero(~in_sight(s, r, s.mx[r, m], s.my[r, m]))[0]
            if len(lost):
                nx[lost], ny[lost] = self._come_closer(r[lost], m[lost], nx[lost], ny[lost])
            stays = (nx == s.mx[r, m]) & (ny == s.my[r, m])
            s.mx[r, m], s.my[r, m] = nx, ny
            s.still[r, m] = np.where(stays, np.minimum(np.maximum(s.still[r, m], 1) + 1, STILL - 1), 1)
        harm = run(self.model.harm, harm_inputs(s.hp, near, time))
        chance = np.exp(harm - harm.max(1, keepdims=True))
        fatal = np.where(live & time, chance[:, 0] / chance.sum(1), 0)   # on the stairs too: monsters move before the game looks who won
        death = 1 - (1 - death) * (1 - fatal)
        harm[:, 0] = -1e9                                       # hit points if the player lives on
        hp = self._sample(harm)
        hurt = live & time & (hp < hp_bin(s.hp))
        s.hp = np.where(hurt, (hp - 0.5) / HP_BINS, s.hp)
        # What the step was worth.
        new = moved & (self.visits[self.rows, s.y, s.x] == 0) & ~success
        none = np.zeros(self.n, bool)
        worth = self.worth
        alive = np.stack([time, live & ~time, success, none, wand, killed & ~self.killed & ~success, new, none], 1) @ worth
        reward = self.weight * ((1 - death) * alive + death * worth[EVENTS.index('death')])
        self.weight = self.weight * (1 - death)
        self.killed |= killed
        # The next screen.
        s.zaps = s.zaps + zapped
        s.empty = s.empty | (live & s.wand & (s.mode == WHICH_WAND) & (s.command == 1) & (action == FIRE) & (mode == NO_PROMPT))
        previous_mode, s.command = s.mode, np.where((s.mode == NO_PROMPT) | (s.mode == 4),
                                                    np.where(action == ZAP, 1, np.where(action == FIRE, 2, 0)), s.command)
        s.mode = np.where(live, mode, s.mode)
        here = s.x[:, None], s.y[:, None]
        message = run(self.model.message, message_inputs(
            inputs, moved, time, picked, s.mode, zapped, killed, hurt, nearness(s, s.x, s.y)[:, 0],
            s.object_at(*here)[:, 0], s.exit_at(*here)[:, 0]))
        self.elapsed = self.elapsed + 1
        self.won |= success
        self.over |= success | (self.weight < 0.01)
        self._observe(action, previous_mode, self.codes[self._sample(message)])
        return np.where(live, reward, 0.0)

    def _look(self):
        """Which places does the player see now? Those in a straight line, with no known wall in between."""
        s, r = self.s, np.nonzero(self.searching)[0]
        every = self.guess[r][:, None] + np.arange(self.checked.shape[1])
        x, y = self.gx[every], self.gy[every]
        near = np.maximum(np.abs(x - s.x[r][:, None]), np.abs(y - s.y[r][:, None])) <= 8
        i, k = np.nonzero(near & ~self.checked[r])
        self.checked[r[i], k] = in_sight(s, r[i], x[i, k], y[i, k], dark=True)
        r = r[self.checked[r, self.mine[r] - self.guess[r]]]     # there it is
        stairs = self.stairs[r]
        for k, there, places in ((r[~stairs], s.present, (s.ox, s.oy)), (r[stairs], s.exits, (s.ex, s.ey))):
            free = ~there[k]
            slot = np.where(free.any(1), free.argmax(1), there.shape[1] - 1)
            there[k, slot] = True
            places[0][k, slot], places[1][k, slot] = self.gx[self.mine[k]], self.gy[self.mine[k]]
            if there is s.present:
                s.is_wand[k, slot] = True
        self.searching[r], self.fetching[r] = False, True

    def aim(self, targets):
        """targets [n, 2]: where the plans walk to. A walk to a square from which hidden places can be seen has done
        its work when they have been seen, see `looked`."""
        r = np.nonzero(self.searching)[0]
        if len(r):
            self.sought[r] = (self.entry[self.guess[r][:, None] + np.arange(self.checked.shape[1])] == targets[r][:, None]).all(-1)

    @property
    def looked(self):
        return self.sought.any(1) & (self.checked | ~self.sought).all(1)

    @property
    def taken(self):
        """Games in which the hidden wand has just been found and picked up."""
        return self.fetching & self.s.wand & ~self.stairs

    def guide(self, own, free):
        """What a player does who follows simple rules (free: the rows where the plan is carried out), else `own`:
            the wand (or the stairs) is in view    go there on the shortest way and pick it up
            it is not                              look into the next place where it may be, in the best order
            the wand is in hand                    zap, or make one step to a better place first, whatever promises more;
                                                   when neither does, go to the stairs, where the monster is that guards them
            nothing of this                        what the agent does, but it does not zap at nothing
        Everything uncertain comes from the learned model: what a zap does and from where, which squares are dangerous, where
        a room may be. This player looks one turn ahead; the planner tries other first moves and lets it play on."""
        s, asked, roots = self.s, self.s.mode != NO_PROMPT, self.first // 2
        found = self.fetching & (~s.wand | self.stairs)
        r = np.nonzero(self.aiming & asked & (s.command == 1))[0]            # the shot goes on
        if len(r):
            own[r] = np.where(s.mode[r] == DIRECTION, self._fight(r)[1], FIRE)
        self.aiming &= asked
        armed = free & s.wand & ~asked & ~found
        r = np.nonzero(armed & (s.alive & self.seen).any(1))[0]
        if len(r):
            now, _, later, step = self._fight(r)
            shoot, wait = r[(now >= later) & (now > 0.05)], now < later
            own[shoot], self.aiming[shoot], own[r[wait]] = ZAP, True, step[wait]
            armed[shoot] = armed[r[wait]] = False
        # Walks: which of ways_to is followed (-1: none), the first of these reasons that holds.
        way = self._next_place(free & self.searching & ~asked)
        way[found] = self.first + self.mine[found]
        way = np.where(free & ~s.wand & ~self.searching & ~found, self.root, way)
        way = np.where(armed & ~self.searching & ~self.fetching, roots + self.root, way)
        r = np.nonzero((way >= 0) & ~asked)[0]
        if len(r):
            r = r[self.ways_to[way[r], s.y[r], s.x[r]] < FAR]
            step, there, stuck = follow(s, r, self.ways_to, way[r], None if self.shut is None else self.shut[self.root[r]])
            item = s.object_at(s.x[:, None], s.y[:, None])[r, 0]
            own[r] = np.where(there & item, PICKUP, np.where(there | stuck, own[r], step))
            armed[r[~there & ~stuck]] = False
        r = np.nonzero(armed & (own == ZAP))[0]
        if len(r):
            keys = np.arange(self.logits.shape[1])   # nor does it throw the wand away
            own[r] = choose(np.where((keys == ZAP) | (keys == FIRE), -np.inf, self.logits[r]), self.visits[r, s.y[r], s.x[r]], self.rng)
        return own

    @torch.inference_mode()
    def _fight(self, r):
        """Armed players r with a monster in view: zap from here, or make one step to a better square first? Returns how good
        the best zap from here is, its direction, how good the best zap after one step is, and that step. One turn is looked
        ahead: every monster comes one square closer meanwhile; what a zap does and how dangerous a square is, the model says."""
        s, n, places = self.s, len(r), np.concatenate([[(0, 0)], MOVES])
        chance = lambda network, x: torch.sigmoid(network(torch.from_numpy(x))[:, 0]).numpy()
        around = s.take(np.repeat(r, 9))                                      # the player on each of the nine squares
        around.x, around.y = around.x + np.tile(places[:, 0], n), around.y + np.tile(places[:, 1], n)
        here = around.x[:, None], around.y[:, None]
        stays = np.tile(np.arange(9) == 0, n)
        possible = stays | (around.ground(*here)[:, 0] == FLOOR) & ~around.monster_at(*here)[:, 0]
        near = nearness(around, around.x, around.y)
        harm = self.model.harm(torch.from_numpy(harm_inputs(around.hp, near, np.ones(9 * n, bool)))).softmax(1)[:, 0].numpy()
        x, y = around.mx + np.sign(here[0] - around.mx), around.my + np.sign(here[1] - around.my)
        stands = stays[:, None] | (around.ground(x, y) != FLOOR) | (x == here[0]) & (y == here[1])
        x, y = np.where(stands, around.mx, x), np.where(stands, around.my, y)
        dx, dy = x - here[0], y - here[1]
        far = np.maximum(np.abs(dx), np.abs(dy))
        line = (dx == 0) | (dy == 0) | (np.abs(dx) == np.abs(dy))
        i, m = np.nonzero(around.alive & np.repeat(self.seen[r], 9, 0) & line & (far > 0) & (far <= REACH) & possible[:, None])
        value, best = np.zeros(9 * n), np.zeros(9 * n, int)
        if len(i):
            shot = around.take(i)
            direction = (MOVES[None] == np.sign(np.stack([dx[i, m], dy[i, m]], 1))[:, None]).all(-1).argmax(1)
            way, step = free_way(shot, direction)
            diagonal = (step != 0).all(-1)
            kill = chance(self.model.ray, ray_input(far[i, m], np.zeros(len(i), int), way, diagonal))
            survive = 1 - chance(self.model.bounce, bounce_inputs(shot, direction, far[i, m]))
            # Where a kill can win the game, one that is less likely to count is worth less; elsewhere all kills are the same.
            wins, top = chance(self.model.goal, kill_inputs(shot, shot.alive.sum(1) > 1, far[i, m], way)), np.zeros(n)
            np.maximum.at(top, i // 9, wins)
            prize = np.where(top[i // 9] > 0.3, wins / np.maximum(top[i // 9], 1e-9), 1)
            # Somebody who is still far away after a miss can be shot at again, but the wand holds only a few charges.
            worth = ~shot.empty * survive * (kill * prize + (1 - kill) * MISS * (far[i, m] > 2))
            order = np.argsort(worth, kind='stable')                          # the best one is written last
            value[i[order]], best[i[order]] = worth[order], direction[order]
        value = (value * np.where(stays, 1, 1 - harm)).reshape(n, 9)
        return value[:, 0], best[::9], value[:, 1:].max(1), value[:, 1:].argmax(1)

    def _next_place(self, which):
        """[n] the way (of ways_to) to the next place where the hidden thing may be, in the best order (Guesses.order); or -1."""
        s, r, out = self.s, np.nonzero(which)[0], np.full(self.n, -1)
        if not len(r):
            return out
        k, every = np.arange(len(r)), self.guess[r][:, None] + np.arange(self.checked.shape[1])
        way, door, root = self.fields[every, s.y[r][:, None], s.x[r][:, None]], self.door[every], self.root[r][:, None]
        left = ~self.checked[r] & (way < FAR)
        behind = door[:, :, None] == np.arange(ENTRIES)                                       # [rows, guesses, entries]
        count = (behind & left[:, :, None]).sum(1)
        bits = 1 << np.arange(ENTRIES)
        rest = self.worths[root, (((count > 0) @ bits)[:, None]) & ~bits, np.arange(ENTRIES)]
        worth = self.mass[root[:, 0]] * count / np.maximum(1, behind.sum(1)) + rest           # look behind entry j first
        worth = np.where(door >= 0, worth[k[:, None], door], 1e-3)
        value = np.where(left, PATIENCE ** (np.maximum(way - self.behind[every], 0) + 1.) * worth, 0.)
        goal = value.argmax(1)
        some = left.any(1)
        out[r[some]] = self.first + every[k, goal][some]
        return out

    def _come_closer(self, r, m, nx, ny):
        """Moves of monsters that the player does not see; nx, ny: what the monster network says, used without a known way."""
        s = self.s
        squares = (self.rng.random((self.sets, MAX_MONSTERS))[self.dice[r], m][:, None] > self.pace[s.still[r, m]]).sum(1)
        for i in np.unique(s.map[r]):
            if i not in self.ways:
                self.ways[i] = Ways(s.terrain[i])
            ways, k = self.ways[i], np.nonzero(s.map[r] == i)[0]
            known = ways.steps[ways.index[s.my[r[k], m[k]], s.mx[r[k], m[k]]], ways.index[s.y[r[k]], s.x[r[k]]]] < NO_WAY
            k = k[known]
            nx[k], ny[k] = approach(ways, s.mx[r[k], m[k]], s.my[r[k], m[k]], s.x[r[k]], s.y[r[k]], squares[k], self.rng)
        return nx, ny

    def _observe(self, action, previous_mode, code):
        """The agent sees the imagined screen: new policy and value of every game."""
        r, m = np.nonzero(self.s.alive)
        self.seen = self.s.alive.copy()
        self.seen[r, m] = in_sight(self.s, r, self.s.mx[r, m], self.s.my[r, m])
        obs = self.encode(action, previous_mode, code)
        self.last_message = code
        logits, values, self.state = self.policy.step(torch.from_numpy(obs), self.state)
        self.logits, self.values = logits.numpy(), values[:, 0].numpy()

    def encode(self, action, previous_mode, code):
        """PublicMemory.encode for all games at once (tests/test_screen_model.py compares them on real games)."""
        s, n = self.s, self.n
        self.visits[self.rows, s.y, s.x] += 1
        qx, qy = s.x[:, None] + WINDOW[:, 0], s.y[:, None] + WINDOW[:, 1]
        ground = s.ground(qx, qy)
        monsters = s.in_window(s.mx, s.my, self.seen)
        shown = monsters.copy()
        shown[:, len(WINDOW) // 2] = True                     # the player's own square
        objects = s.in_window(s.ox, s.oy, s.present) & ~shown
        shown |= objects
        ok = (qx >= 0) & (qx < W) & (qy >= 0) & (qy < H)
        visits = np.where(ok, self.visits[self.rows[:, None], np.clip(qy, 0, H - 1), np.clip(qx, 0, W - 1)], 0)
        local = np.concatenate([(ground != FLOOR) & ~shown, (ground != UNKNOWN) | shown, monsters, objects,
                                np.minimum(visits, 8) / 8.], 1).astype(np.float32)

        def relative(px, py, there, count):
            dx, dy = px - s.x[:, None], py - s.y[:, None]
            key = np.where(there, (dx * dx + dy * dy) * 40000 + (dy + 30) * 200 + dx + 100, 1 << 40)
            order = np.argsort(key, 1)[:, :count]
            pick = lambda v: np.take_along_axis(v, order, 1)
            on = pick(there)
            columns = np.stack([on, np.where(on, np.clip(pick(dx), -20, 20) / 20., 0),
                                np.where(on, np.clip(pick(dy), -20, 20) / 20., 0)], -1).astype(np.float32)
            return columns.reshape(n, -1)
        parts = [local, relative(s.mx, s.my, self.seen, 2), relative(s.ox, s.oy, s.present, 3), self.inventory,
                 one_hot(s.mode, 5), one_hot(action, len(KEYS)),
                 np.stack([s.hp, np.minimum(self.elapsed / 1000., 1.), np.minimum(self.items / 10., 1.),
                           s.command == 1, s.command == 2], 1).astype(np.float32),
                 relative(s.ex, s.ey, s.exits, 2), one_hot(previous_mode, 5)]
        if self.on_item:
            parts.append(s.object_at(s.x[:, None], s.y[:, None]).astype(np.float32))
        if self.text:
            parts += [code, self.last_message]
        obs = np.concatenate(parts, 1)
        assert obs.shape == (n, DIM + int(self.on_item) + 2 * MESSAGE_BUCKETS * int(self.text))
        return obs


# --- learning from real games --------------------------------------------------------------

NETWORKS = ('player', 'monster', 'ray', 'bounce', 'goal', 'harm', 'message', 'worth', 'place')


class GameRecord:
    """One real game, step by step; lessons() turns it into inputs and answers for every network."""

    def __init__(self, env):
        self.tracker = Tracker()
        self.tracker.update(monsters_in_view(env.raw), True)
        self.scenes = [Scenes.of_screen(env.raw, env.memory, self.tracker)]
        self.steps = []
        self.before = self._numbers(env)
        self.dark, self.looked = [], np.zeros((H, W), bool)
        self._note_dark()

    @staticmethod
    def _numbers(env):
        from .env import inventory_count
        return dict(time=int(env.raw['blstats'][20]), items=inventory_count(env.raw), killed=env.killed, kills=env.kills,
                    visited=len(env.visited))

    def _note_dark(self):
        """Keep what was known of the map whenever it grows, and which squares have been looked at."""
        s = self.scenes[-1]
        look_around(self.looked, s)
        if not self.dark or not np.array_equal(self.dark[-1][0], s.terrain[0]):
            self.dark.append((s.terrain[0], self.looked.copy()))

    def _places(self, moments=4, most=150):
        """Unseen squares at a few moments of the game: (inputs, did they turn out to be floor?). Those never seen are left out."""
        rng, last = np.random.default_rng(len(self.steps)), self.scenes[-1].terrain[0]
        inputs, answers = [np.zeros((0, PLACE_INPUTS), np.float32)], [np.zeros(0, bool)]
        for i in rng.permutation(len(self.dark) - 1)[:moments]:
            places = Places(*self.dark[i])
            now, looked = last[places.y, places.x], self.looked[places.y, places.x]
            known = (now != UNKNOWN) | looked
            inputs.append(places.inputs(rng.choice([-1, 1], 2))[known])
            answers.append(now[known] == FLOOR)
        inputs, answers = np.concatenate(inputs), np.concatenate(answers)
        some = rng.permutation(len(answers))[:most]
        return inputs[some], answers[some]

    def add(self, env, action, reward, done, info):
        """The step the environment has just made."""
        ending = info['end_status']
        cleared = done and ending in ('DEATH', 'TASK_SUCCESSFUL')   # the game wipes the last screen
        row = dict(action=action, reward=reward, ending=ending if cleared else '')
        if not cleared:
            now = self._numbers(env)
            row.update(time=now['time'] > self.before['time'], picked=now['items'] > self.before['items'],
                       lost=now['items'] < self.before['items'],
                       killed=now['killed'] and not self.before['killed'], new=now['visited'] > self.before['visited'],
                       kill=now['kills'] > self.before['kills'], message=text(env.raw['message']))
            self.tracker.use(env.memory, PublicMemory.mode(env.raw), row['time'])
            row['match'] = self.tracker.update(monsters_in_view(env.raw), row['time'])
            self.scenes.append(Scenes.of_screen(env.raw, env.memory, self.tracker))
            self._note_dark()
            self.before = now
        self.steps.append(row)

    def lessons(self):
        """{network: (inputs, answers)}; answers of 'message' are texts."""
        n = len(self.steps)
        s = Scenes.join(self.scenes[:n])
        action = np.array([r['action'] for r in self.steps])
        kept = np.array([not r['ending'] for r in self.steps])          # steps with a screen after them
        won = np.array([r['ending'] == 'TASK_SUCCESSFUL' for r in self.steps])
        died = np.array([r['ending'] == 'DEATH' for r in self.steps])
        get = lambda key: np.array([bool(r.get(key, False)) for r in self.steps])
        time, picked, kills = get('time') | won | died, get('picked'), get('kill')
        zapped = s.wand & (s.mode == DIRECTION) & (s.command == 1) & (action < 8) & time
        slain, arrived = won & zapped, won & ~zapped                    # won by the kill itself, or on the stairs
        step = np.where((action < 8)[:, None], MOVES[np.minimum(action, 7)], 0)
        tx, ty = s.x + step[:, 0], s.y + step[:, 1]
        # After a death the screen is gone: the last step is taken to succeed when nothing is in its way.
        free = (s.ground(tx, ty) == FLOOR) & ~s.monster_at(tx[:, None], ty[:, None])[:, 0] & (s.mode == NO_PROMPT)
        x2, y2 = np.where(free | arrived, tx, s.x), np.where(free | arrived, ty, s.y)
        later = self.scenes[1:]
        x2[kept], y2[kept] = [q.x[0] for q in later], [q.y[0] for q in later]
        mode, hp = np.zeros(n, int), np.zeros(n)
        mode[kept], hp[kept] = [q.mode[0] for q in later], [q.hp[0] for q in later]
        moved = (action < 8) & (x2 == tx) & (y2 == ty) & (step != 0).any(1)
        inputs = player_inputs(s, action)
        out = dict(player=(inputs[~died], np.stack([moved, time, picked, arrived, mode], 1)[~died]))
        near = nearness(s, x2, y2)
        out['harm'] = (harm_inputs(s.hp, near, time)[~zapped & ~won], hp_bin(hp)[~zapped & ~won])
        # Zaps: who was hit, and did the ray come back? Not asked when a monster next to us may be the killer.
        clear = zapped & (near[:, :2].sum(1) == 0)
        which, x = ray_inputs(s, action)
        far = first_in_line(which, x, n)
        out['bounce'] = (bounce_inputs(s, action, far)[clear], died[clear])
        others = s.alive.sum(1) > 1
        use = (zapped & kept | slain & ~others)[which[:, 0]]
        gone = np.array([slain[r] or kills[r] and (int(s.mx[r, m]), int(s.my[r, m])) not in self.steps[r]['match']
                         for r, m in which[use]], bool)
        out['ray'] = (x[use], gone)
        kill = zapped & (kept & kills | slain)
        out['goal'] = (kill_inputs(s, others, far, free_way(s, action)[0])[kill], slain[kill])
        # Where every monster went that was in view before and after.
        which, x, offsets = monster_inputs(s, x2, y2)
        rows, squares = [], []
        for i, (r, m) in enumerate(which):
            old = int(s.mx[r, m]), int(s.my[r, m])
            new = self.steps[r]['match'].get(old) if kept[r] and time[r] else None
            if new is not None:
                rows.append(i)
                squares.append(int(np.nonzero((offsets[i] == (new[0] - old[0], new[1] - old[1])).all(1))[0][0]))
        out['monster'] = (x[rows], np.array(squares, int))
        if kept.any():
            after = Scenes.join(later)
            here = after.x[:, None], after.y[:, None]
            out['message'] = (message_inputs(
                inputs[kept], moved[kept], time[kept], picked[kept], mode[kept], zapped[kept], kills[kept],
                (hp_bin(hp) < hp_bin(s.hp))[kept], nearness(after, after.x, after.y)[:, 0],
                after.object_at(*here)[:, 0], after.exit_at(*here)[:, 0]), [r['message'] for r in self.steps if not r['ending']])
        wand = np.zeros(n, bool)
        wand[kept] = [bool(q.wand[0]) for q in later]
        events = np.stack([time, ~time, won, died, wand & ~s.wand & kept, get('killed'), get('new'), get('lost')], 1).astype(np.float32)
        out['worth'] = (events, np.array([r['reward'] for r in self.steps], np.float32))
        out['place'] = self._places()
        for name, (x, y) in out.items():   # all inputs are 0 or 1
            out[name] = x.astype(np.uint8), y
        return out


def message_key(message):
    return encode_message(message).tobytes()   # messages with the same words are one class


def fit(network, inputs, answers, loss, steps, rng, batch=1024, lr=2e-3):
    """Plain supervised learning; returns the loss on the last batches."""
    optimizer = torch.optim.AdamW(network.parameters(), lr=lr, weight_decay=1e-4)
    x, y, recent = torch.from_numpy(inputs), torch.from_numpy(answers), []
    for step in range(steps):
        for group in optimizer.param_groups:
            group['lr'] = lr * max(0.02, 1 - step / steps)
        index = torch.from_numpy(rng.integers(0, len(x), batch))
        value = loss(network(x[index].float()), y[index])
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
        recent = (recent + [float(value.detach())])[-50:]
    with torch.no_grad():   # nothing is known about inputs that never occurred: they must not count, by chance they would
        first, x = (network[0], x) if isinstance(network, nn.Sequential) else (network.score[0], network.squares(x[:20000])[1])
        first.weight[:, ~(x != 0).any(0)] = 0
    return float(np.mean(recent))


def player_loss(out, y):
    """y: moved, time, picked, success (0/1) and the next mode."""
    return 4 * F.binary_cross_entropy_with_logits(out[:, :4], y[:, :4].float()) + F.cross_entropy(out[:, 4:], y[:, 4].long())


def class_loss(out, y):
    return F.cross_entropy(out, y.long())


def yes_no_loss(out, y):
    return F.binary_cross_entropy_with_logits(out[:, 0], y.float())


LOSSES = dict(player=player_loss, monster=class_loss, ray=yes_no_loss, bounce=yes_no_loss, goal=yes_no_loss, harm=class_loss,
              message=class_loss, place=yes_no_loss)


def learn(lessons, seed=0, steps=6000, hidden=64):
    """A model from {network: (inputs, answers)}; answers of 'message' are texts."""
    from collections import Counter
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    keys = [message_key(m) for m in lessons['message'][1]]
    example = dict(zip(keys, lessons['message'][1]))
    empty = message_key('')
    common = [empty] + [k for k, _ in Counter(k for k in keys if k != empty).most_common(N_MESSAGES - 1)]
    model = ScreenModel([example.get(k, '') for k in common], hidden)
    index = {k: i for i, k in enumerate(common)}
    data = {**lessons, 'message': (lessons['message'][0], np.array([index.get(k, 0) for k in keys]))}
    still, squares = data['monster'][0][:, -STILL:].argmax(1), np.abs(PATCH[data['monster'][1]]).max(1)
    pace = np.ones((STILL, 3))
    np.add.at(pace, (still, squares), 1)
    model.pace.copy_(torch.from_numpy(pace / pace.sum(1, keepdims=True)))
    entered = ground_of(data['monster'][0])[np.arange(len(squares)), data['monster'][1]][squares > 0]
    model.monster.enters.copy_(torch.from_numpy(np.bincount(entered, minlength=4) / max(1, len(entered))))
    losses = {}
    for name, loss in LOSSES.items():
        x, y = data[name]
        if len(x):   # e.g. no zap was ever seen
            # The monster network sees up to 25 squares per example: slower, but there is less to learn.
            short = dict(steps=min(steps, 3000), batch=512) if name == 'monster' else dict(steps=steps)
            losses[name] = round(fit(getattr(model, name), x, y, loss, rng=rng, **short), 4)
    events, reward = data['worth'][0].astype(np.float32), data['worth'][1]
    model.worth.copy_(torch.from_numpy(np.linalg.lstsq(events, reward, rcond=None)[0].astype(np.float32)))
    return model.eval(), losses


@torch.no_grad()
def check(model, lessons):
    """How good the model is on games it has not learned from."""
    index = {message_key(m): i for i, m in reversed(list(enumerate(model.messages)))}
    run = lambda name: getattr(model, name)(torch.from_numpy(lessons[name][0]).float()).numpy()
    out = {}
    if len(lessons['player'][0]):
        z, y = run('player'), lessons['player'][1]
        for i, name in enumerate(('moved', 'time', 'picked', 'success')):
            out[name] = float(np.mean((z[:, i] > 0) == y[:, i]))
        out['mode'] = float(np.mean(z[:, 4:].argmax(1) == y[:, 4]))
    if len(lessons['monster'][0]):
        z, y = torch.from_numpy(run('monster')), lessons['monster'][1]
        out['monster_right_square'] = float(np.mean(z.argmax(1).numpy() == y))
        out['monster_chance_of_true_square'] = float(z.softmax(1)[torch.arange(len(y)), torch.from_numpy(y)].mean())
        out['monster_stays'] = float(np.mean(y == len(PATCH) // 2))
    for name in ('ray', 'bounce', 'goal', 'place'):
        if len(lessons[name][0]):
            z, y = run(name)[:, 0], np.asarray(lessons[name][1])
            out[name] = float(np.mean((z > 0) == y))
            out[f'{name}_yes'] = float(y.mean())
    if len(lessons['harm'][0]):
        z, y = torch.from_numpy(run('harm')).softmax(1).numpy(), lessons['harm'][1]
        out.update(death_real=float((y == 0).mean()), death_model=float(z[:, 0].mean()),
                   hit_points=float(np.mean(z.argmax(1) == y)))
    if len(lessons['message'][0]):
        out['message'] = float(np.mean(run('message').argmax(1) == [index.get(message_key(m), 0) for m in lessons['message'][1]]))
    events, reward = lessons['worth']
    out['reward_error'] = float(np.abs(events @ model.worth.numpy() - reward).mean())
    return {k: round(v, 4) for k, v in out.items()} | dict(steps=len(events))


def merge(parts):
    """Join lessons of many games."""
    out = {}
    for name in NETWORKS:
        pairs = [p[name] for p in parts if name in p and len(p[name][0])]
        if name == 'message':
            out[name] = (np.concatenate([x for x, _ in pairs]), [m for _, y in pairs for m in y])
        elif pairs:
            out[name] = tuple(np.concatenate(column) for column in zip(*pairs))
        else:
            size = dict(ray=RAY_INPUTS, bounce=BOUNCE_INPUTS, monster=MONSTER_INPUTS, goal=KILL_INPUTS, place=PLACE_INPUTS).get(name, 1)
            out[name] = (np.zeros((0, size), np.float32), np.zeros(0, int))
    return out


def some_direction(s, rng):
    """Of the only situation in s: mostly a direction in which there is a monster, sometimes any."""
    step = np.stack([s.mx[0] - s.x[0], s.my[0] - s.y[0]], 1)[s.alive[0]]
    step = step[(step == 0).any(1) | (np.abs(step[:, 0]) == np.abs(step[:, 1]))]
    if len(step) and rng.random() < 0.8:
        return int((MOVES == np.sign(step[rng.integers(len(step))])).all(1).argmax())
    return int(rng.integers(8))


def collect(job):
    """Lessons from games of trained agents: (to learn from, to check on) and the number of won games per level."""
    from .env import AgentEnv
    from .ppo import env_options, load_model
    torch.set_num_threads(1)
    paths, config, levels, steps, seed = job
    rng = np.random.default_rng(seed)
    policies = [load_model(p) for p in paths]
    options, envs = env_options(config), {}
    kept, held_out, seen, played, texts = [], [], dict.fromkeys(levels, 0), {}, {}
    while sum(seen.values()) < steps:
        # The level with the fewest moves so far: long walks on one level must not crowd out the rest.
        level = min(levels, key=lambda name: (seen[name], rng.random()))
        if level not in envs:
            envs[level] = AgentEnv(level, **options)
        env, policy = envs[level], policies[int(rng.integers(len(policies)))]
        noise = rng.choice([0, 0.05, 0.3])   # some games with random inputs: the model must know what mistakes do
        shooting, zap = rng.choice([0, 0, 0.3]), []   # some with zaps from anywhere, not only from where the agent likes to shoot
        obs, done = env.reset(int(rng.integers(100_000_000))), False
        state, record = policy.initial_state(1), GameRecord(env)
        while not done:
            with torch.inference_mode():
                logits, _, state = policy.step(torch.from_numpy(obs)[None], state)
            chance = logits[0].double().softmax(0).numpy()
            action = int(rng.integers(len(chance)) if rng.random() < noise else rng.choice(len(chance), p=chance / chance.sum()))
            s = record.scenes[-1]
            if s.mode[0] == NO_PROMPT:
                zap = [ZAP, FIRE, some_direction(s, rng)] if s.wand[0] and rng.random() < shooting else []
            if zap:
                action = zap.pop(0)
            obs, reward, done, info = env.step(action)
            record.add(env, action, reward, done, info)
        lessons = record.lessons()
        if 'message' in lessons:
            lessons['message'] = lessons['message'][0], [texts.setdefault(m, m) for m in lessons['message'][1]]
        (held_out if rng.random() < 0.1 else kept).append(lessons)
        seen[level] += len(record.steps)
        wins, games = played.get(level, (0, 0))
        played[level] = wins + info['success'], games + 1
    for env in envs.values():
        env.close()
    return merge(kept), merge(held_out), played


def main():
    import argparse
    import multiprocessing as mp
    import time
    p = argparse.ArgumentParser(description='Learn a model of the screen from games of trained agents')
    p.add_argument('--agent', nargs='+', type=Path, required=True, help='Checkpoints of one run; config.json must be next to them')
    p.add_argument('--levels', nargs='+', help='Default: the levels the agent was trained on')
    p.add_argument('--steps', type=int, default=1_000_000, help='Moves to learn from; 0: save a model that has learned nothing')
    p.add_argument('--updates', type=int, default=20000, help='Gradient steps per network')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error('Output already exists; choose a new --out')
    from .ppo import DEFAULTS
    config = {**DEFAULTS, **json.loads((a.agent[0].parent / 'config.json').read_text())}
    levels = a.levels or list(dict.fromkeys(config['games']))
    start = time.monotonic()
    if not a.steps:   # what do the structure of the model and the rules of the planner achieve without any learning?
        torch.manual_seed(a.seed)
        ScreenModel(['']).save(a.out)
        a.out.with_suffix('.json').write_text(json.dumps(dict(agent=[str(x) for x in a.agent], levels=levels, steps=0), indent=2) + '\n')
        return
    jobs = [([str(x) for x in a.agent], config, levels, a.steps // a.workers, [a.seed, 7, i]) for i in range(a.workers)]
    with mp.get_context('spawn').Pool(a.workers) as pool:
        parts = pool.map(collect, jobs)
    lessons, held_out = merge([x[0] for x in parts]), merge([x[1] for x in parts])
    played = {l: [sum(x[2].get(l, (0, 0))[k] for x in parts) for k in (0, 1)] for l in levels}
    print(json.dumps(dict(seconds=round(time.monotonic() - start), won_and_played=played,
                          lessons={k: len(v[0]) for k, v in lessons.items()})), flush=True)
    torch.set_num_threads(1)   # on a busy computer two threads mostly wait for each other: 36 times slower
    model, losses = learn(lessons, a.seed, a.updates)
    report = dict(agent=[str(x) for x in a.agent], levels=levels, steps=a.steps, losses=losses, held_out=check(model, held_out),
                  seconds=round(time.monotonic() - start))
    model.save(a.out)
    a.out.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
# // END GENAI
