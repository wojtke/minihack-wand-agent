"""A learned model of the screen: what will the player see after this input?

Used to look ahead before a move (planning.py). The model is learned only from the agent's own
training games and knows only what the player has seen: it has no rules of NetHack in it.

It does not predict 21 x 79 characters. One input changes only a few things, and each of them has
its own small network that looks only at what is near it, so that what was learned on one map can
hold on another:
    player   does the step succeed, does game time pass, which question does the game ask next,
             is the object picked up, is the level finished
    monster  the square a monster goes to, from the terrain around it and the way to the player
    ray      is a monster killed by a zap
    bounce   does the ray come back and kill the player
    goal     does a kill win the level
    harm     the player's hit points once the monsters have moved (0: dead)
    message  which of the known game messages is shown
    reward   what the change is worth (linear in the events above)
    place    behind which part of the edge of the known map the wand (the stairs) can be, while it has not been seen
Directions are turned and mirrored so that all eight look the same to the networks.

Scenes holds many situations as arrays, real or imagined; Dream plays many imagined games at once,
with the agent's own network choosing the inputs.

A monster behind a corner is not on the screen, but it is still there. Two things about it are assumed, not
learned, because the games never show them: a monster is in view when the straight line to it is free
(in_sight), and out of view it comes after the player on the shortest known way, at its learned speed (approach).
"""
# // START GENAI — Claude, 24.12.2026
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .features import DIM, MESSAGE_BUCKETS, MONSTER, OBJECT, PublicMemory, encode_message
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


def hp_bin(fraction):
    return np.ceil(np.clip(fraction, 0, 1) * HP_BINS - 1e-6).astype(int)


def terrain_of(chars, entities):
    """Class of every square; under the player, a monster or an object we assume floor."""
    out = np.full((H, W), FLOOR, np.int8)
    out[chars == ord(' ')] = UNKNOWN
    out[(chars == ord('|')) | (chars == ord('-'))] = WALL
    out[chars == ord('}')] = WATER
    out[entities] = FLOOR
    return out


class Tracker:
    """What the screen alone does not tell: how long each monster in view has stood still, and how often the
    wand was used (it holds only a few charges)."""

    def __init__(self):
        self.monsters = {}   # (x, y) -> turns without moving, None when it has just appeared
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
        still = {}
        for new in places:
            old = next((o for o, n in match.items() if n == new), None)
            if old is None:
                still[new] = None
            elif old != new:
                still[new] = 0
            else:
                still[new] = self.monsters[old] if not time_passed else (self.monsters[old] or 0) + 1
        self.monsters = still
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
        chars, glyphs = raw['chars'], raw['glyphs']
        x, y = map(int, raw['blstats'][:2])
        entities = MONSTER[glyphs] | OBJECT[glyphs]
        entities[y, x] = True
        near = lambda points: sorted(points, key=lambda p: ((p[0] - x) ** 2 + (p[1] - y) ** 2, p[1] - y, p[0] - x))
        monsters = near(monsters_in_view(raw))[:MAX_MONSTERS]
        objects, exits = near(memory.objects)[:MAX_OBJECTS], near(memory.exits)[:MAX_EXITS]
        hp, maximum = map(float, raw['blstats'][[10, 11]])

        def column(points, k, size):
            return np.array([[p[k] for p in points] + [-99] * (size - len(points))])

        def filled(values, size, kind=bool):
            return np.array([list(values) + [0] * (size - len(values))], kind)
        return cls(terrain_of(chars, entities)[None], map=np.zeros(1, int), x=np.array([x]), y=np.array([y]),
                   hp=np.array([hp / max(1., maximum)]), mode=np.array([PublicMemory.mode(raw)]),
                   command=np.array([{None: 0, 'z': 1, 'f': 2}[memory.command]]),
                   wand=np.array([has_wand(raw)]), zaps=np.array([tracker.zaps]), empty=np.array([tracker.empty]),
                   mx=column(monsters, 0, MAX_MONSTERS), my=column(monsters, 1, MAX_MONSTERS),
                   alive=filled([1] * len(monsters), MAX_MONSTERS),
                   still=filled(tracker.codes(monsters), MAX_MONSTERS, int),
                   ox=column(objects, 0, MAX_OBJECTS), oy=column(objects, 1, MAX_OBJECTS),
                   present=filled([1] * len(objects), MAX_OBJECTS),
                   is_wand=filled([wand_seen(raw, p, memory) for p in objects], MAX_OBJECTS),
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
    """Walking distances between all known floor squares of one map, in 8 directions."""

    def __init__(self, terrain):
        self.y, self.x = np.nonzero(terrain == FLOOR)
        n = len(self.y)
        self.index = np.full((H, W), n)                        # n: not a floor square
        self.index[self.y, self.x] = np.arange(n)
        wide = np.full((H + 2, W + 2), n)
        wide[1:-1, 1:-1] = self.index
        near = np.stack([wide[self.y + 1 + dy, self.x + 1 + dx] for dx, dy in MOVES])   # [8, n] neighbours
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

THINGS = WAND, STAIRS = 0, 1
DARK_STEPS = 4     # they are imagined at most so many steps behind the edge of what has been seen
PLACE_WINDOW = 4   # the network sees the map 4 squares around a place


def steps_to(terrain, target):
    """[21, 79] steps from every seen square to the target, 8 directions, floor only (FAR: no way)."""
    wide = W + 2
    ground = np.full((H + 2, wide), False)
    ground[1:-1, 1:-1] = terrain == FLOOR
    open_, distance = ground.ravel().tolist(), [FAR] * ((H + 2) * wide)
    start = (target[1] + 1) * wide + target[0] + 1
    distance[start] = 0
    queue = [start]
    around = (-wide, 1, wide, -1, 1 - wide, 1 + wide, wide - 1, -1 - wide)
    for square in queue:
        d = distance[square] + 1
        for step in around:
            other = square + step
            if open_[other] and distance[other] == FAR:
                distance[other] = d
                queue.append(other)
    return np.array(distance, np.int32).reshape(H + 2, wide)[1:-1, 1:-1]


def follow(s, rows, field):
    """Walking in the scenes `rows` down their distance fields [n, H, W] -> (input, arrived, no way on)."""
    x, y, k = s.x[rows], s.y[rows], np.arange(len(rows))
    nx, ny = np.clip(x[:, None] + MOVES[:, 0], 0, W - 1), np.clip(y[:, None] + MOVES[:, 1], 0, H - 1)
    ahead = field[k[:, None], ny, nx]
    taken = (s.alive[rows][:, None] & (s.mx[rows][:, None] == nx[..., None]) & (s.my[rows][:, None] == ny[..., None])).any(-1)
    ahead = np.where(taken, FAR, ahead)
    return ahead.argmin(1), field[k, y, x] == 0, ahead.min(1) >= FAR


def look_around(looked, s):
    """Mark in looked [H, W] every square that the player of scene s sees for sure. What is unknown there although
    the player looked is rock: these levels are lit."""
    x0, y0 = int(s.x[0]), int(s.y[0])
    y, x = np.mgrid[0:H, max(0, x0 - 15):min(W, x0 + 16)]
    y, x = y.ravel(), x.ravel()
    seen = in_sight(s, np.zeros(len(x), int), x, y, dark=True, sure=True)
    looked[y[seen], x[seen]] = True


class Places:
    """Where can an unseen thing be? Unknown squares, not looked at, up to DARK_STEPS steps behind known floor.

    x, y, steps: the places; entry: the known floor square [n, 2] where the way there leaves the known map;
    carve(i): the map with this way as floor."""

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

    def inputs(self, what, flip=(1, 1)):
        """What the network sees around every place when it looks for the thing `what`; flip: -1 mirrors the
        picture left-right or up-down."""
        r = PLACE_WINDOW
        planes = np.zeros((3, H + 2 * r, W + 2 * r), np.float32)
        planes[:, r:-r, r:-r] = self.terrain == FLOOR, self.terrain == WALL, self.looked & (self.terrain == UNKNOWN)
        dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
        around = planes[:, self.y[:, None] + r + flip[1] * dy.ravel(), self.x[:, None] + r + flip[0] * dx.ravel()]
        return np.concatenate([np.moveaxis(around, 0, 1).reshape(len(self), -1), one_hot(self.steps - 1, DARK_STEPS),
                               np.full((len(self), 1), what, np.float32)], 1)

    def carve(self, i):
        out, square = self.terrain.copy(), self.index[i]
        while self.parent[square] != square:
            out[square // (W + 2) - 1, square % (W + 2) - 1] = FLOOR
            square = self.parent[square]
        return out


PLACE_INPUTS = 3 * (2 * PLACE_WINDOW + 1) ** 2 + DARK_STEPS + 1


class Guesses:
    """The wand or the stairs have not been found: `count` places where they may be, drawn with the chances of the
    model. terrain: the map with the way to the place; fields: steps to it from every square."""

    def __init__(self, what, places, chance, count, rng):
        self.what = what
        # Evenly spread draws: a place with chance 0.25 gets one or two of 6 guesses, never none by bad luck.
        pick = np.searchsorted(np.cumsum(chance), (rng.random() + np.arange(count)) / count * (1 - 1e-9) * chance.sum())
        pick = rng.permutation(np.minimum(pick, len(chance) - 1))
        self.x, self.y, self.entry = places.x[pick], places.y[pick], places.entry[pick]
        self.terrain = np.stack([places.carve(i) for i in pick])
        self.fields = np.stack([steps_to(m, (x, y)) for m, x, y in zip(self.terrain, self.x, self.y)])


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
    inputs = np.concatenate([ground == UNKNOWN, ground == WALL, ground == WATER, others, one_hot(far, 13),
                             one_hot(near, 13), one_hot(far - near, 6), one_hot(s.still[row, m], STILL)], 1)
    return np.stack([row, m], 1), inputs.astype(np.float32), offsets


MONSTER_INPUTS = 4 * 25 + 13 + 13 + 6 + STILL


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
    on = (side == 0) & (along > 0)
    return np.stack([row, m], 1), np.concatenate([
        one_hot(np.where(on & (along <= REACH), along, 0), REACH + 1), one_hot(way[row], REACH + 1), one_hot(side, 3),
        np.stack([on, along > way[row], diagonal], 1)], 1).astype(np.float32)


RAY_INPUTS = 2 * (REACH + 1) + 3 + 3


def bounce_inputs(s, action):
    way, step = free_way(s, action)
    return np.concatenate([one_hot(way, REACH + 1), (step != 0).all(-1)[:, None]], 1).astype(np.float32)


BOUNCE_INPUTS = REACH + 2


def kill_inputs(s, others):
    """Does the kill itself win the game? It does in some levels (Easy); in the others the stairs do.
    others: [B] are more monsters alive."""
    floor = (s.terrain == FLOOR).sum((1, 2))[s.map]
    return np.concatenate([one_hot(floor // 8, 16), np.stack([s.exits.any(1), others], 1)], 1).astype(np.float32)


KILL_INPUTS = 16 + 2


def nearness(s, x, y):
    """[B, 3] living monsters 1, 2 and 3 squares from the square (one that is next to it can hit at once)."""
    distance = np.maximum(np.abs(s.mx - x[:, None]), np.abs(s.my - y[:, None]))
    return np.stack([((distance <= 1) & s.alive).sum(1), ((distance == 2) & s.alive).sum(1),
                     ((distance == 3) & s.alive).sum(1)], 1)


def harm_inputs(hp, near, time):
    """near: nearness() of the player after their own step, before the monsters move and hit."""
    return np.concatenate([one_hot(hp_bin(hp), HP_BINS + 1), one_hot(near[:, 0], 4), one_hot(near[:, 1], 3),
                           one_hot(near[:, 2], 2), time[:, None]], 1).astype(np.float32)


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


class ScreenModel(nn.Module):
    def __init__(self, messages=(), hidden=64):
        super().__init__()
        self.messages = list(messages)   # class k of the message network is messages[k]; class 0 = no message
        self.hidden = hidden
        self.player = net(PLAYER_INPUTS, hidden, sum(PLAYER_OUTPUTS.values()))
        self.monster = net(MONSTER_INPUTS, 2 * hidden, len(PATCH))
        self.ray = net(RAY_INPUTS, hidden, 1)
        self.bounce = net(BOUNCE_INPUTS, hidden // 2, 1)
        self.goal = net(KILL_INPUTS, hidden // 4, 1)
        self.harm = net(HARM_INPUTS, hidden, HP_BINS + 1)
        self.message = net(MESSAGE_INPUTS, hidden, N_MESSAGES)
        self.place = net(PLACE_INPUTS, hidden, 1)
        self.register_buffer('worth', torch.zeros(len(EVENTS)))
        self.register_buffer('pace', torch.tensor([0., 1., 0.]).repeat(STILL, 1))   # chance to move 0, 1, 2 squares, by `still`

    @torch.inference_mode()
    def place_chance(self, places, what):
        """Chance of every unseen place to hold the wand (or the stairs), or to be on the way there."""
        return self.place(torch.from_numpy(places.inputs(what)))[:, 0].softmax(0).numpy().astype(float)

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

    def __init__(self, scene, raw, memory, elapsed, state, logits, values, hidden=(), guesses=None, killed=False):
        """state, logits, values: the agent's network after it saw this screen (state: None without memory).
        hidden: monsters out of sight, each with .places [guesses, 2] and .still; guesses: where the wand may be;
        killed: the player has killed a monster in this game (training pays only for the first one)."""
        self.scene, self.elapsed, self.state, self.logits, self.values = scene, elapsed, state, logits, values
        self.killed = killed
        self.hidden, self.guesses = hidden, guesses
        self.visits, self.on_item, self.text = memory.visits, memory.on_item, memory.text
        items = set(map(int, raw['inv_letters'][raw['inv_letters'] != 0]))
        self.items, self.inventory = len(items), np.array([ord(k) in items for k in KEYS], np.float32)
        self.message = encode_message(text(raw['message']))


class Dream:
    """Many imagined games. Row i starts from roots[start[i]]."""

    def __init__(self, model, policy, roots, start, rng, dice=None):
        """policy: the agent's network (ppo.ActorCritic). dice: rows with the same number see the same dice, so
        that plans are compared under the same luck (default: every row has its own).

        A death is not drawn: `weight` holds the chance that the player of each game is still alive, and
        step() returns expected rewards. The score is the same on average and much less noisy.

        While the wand (or later the stairs) has not been found, every imagined game hides it in one of the places
        of root.guesses. When the way there comes into view the player walks there and takes it, whatever the plan
        was: in the real game the planner would decide anew at that moment, and the agent alone may not see the chance."""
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
        self.pace, self.ways = np.cumsum(model.pace.numpy(), 1), {}
        self.known_map = self.s.map.copy()
        self.searching, self.fetching, self.stairs = (np.zeros(self.n, bool) for _ in range(3))
        self.place_map, self.place, self.entry = np.zeros(self.n, int), np.zeros((self.n, 2), int), np.zeros((self.n, 2), int)
        self.fields, plain = {}, len(self.s.terrain)
        for i, root in enumerate(roots):
            rows = np.nonzero(np.asarray(start) == i)[0]
            if root.guesses is not None and len(rows):
                g, k = root.guesses, (self.dice[rows] - self.dice[rows].min()) % len(root.guesses.x)
                self.searching[rows], self.stairs[rows], self.place_map[rows] = True, g.what == STAIRS, len(self.s.terrain) + k
                self.place[rows], self.entry[rows] = np.stack([g.x[k], g.y[k]], 1), g.entry[k]
                self.s.terrain = np.concatenate([self.s.terrain, g.terrain])
                self.fields[i] = g.fields
        self.fields, self.plain = np.concatenate(list(self.fields.values())) if self.fields else None, plain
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
                     'known_map', 'searching', 'fetching', 'stairs', 'place_map', 'place', 'entry'):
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
            use = zapped[which[:, 0]]
            if use.any():
                r, m = which[use].T
                hit = self._yes(run(self.model.ray, x[use])[:, 0], r, m)
                r, m = r[hit], m[hit]
                s.alive[r, m] = False
                killed[r] = True
                if killed.any():
                    success |= killed & self._yes(run(self.model.goal, kill_inputs(s, s.alive.any(1)))[:, 0])
            death = np.where(zapped, 1 / (1 + np.exp(-run(self.model.bounce, bounce_inputs(s, action))[:, 0])), 0)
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
            taken = (nx == s.x[r][:, None]) & (ny == s.y[r][:, None])   # two things cannot stand on one square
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
        fatal = np.where(live & time & ~success, chance[:, 0] / chance.sum(1), 0)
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
        """The hidden thing comes into view: from the square where the way to it starts, or in a straight line."""
        s, r = self.s, np.nonzero(self.searching)[0]
        x, y = self.place[r].T
        sees = (np.maximum(np.abs(x - s.x[r]), np.abs(y - s.y[r])) <= 8) & in_sight(s, r, x, y, dark=True)
        sees |= (self.entry[r, 0] == s.x[r]) & (self.entry[r, 1] == s.y[r])
        r, x, y, stairs = r[sees], x[sees], y[sees], self.stairs[r[sees]]
        for k, there, places in ((r[~stairs], s.present, (s.ox, s.oy)), (r[stairs], s.exits, (s.ex, s.ey))):
            free = ~there[k]
            slot = np.where(free.any(1), free.argmax(1), there.shape[1] - 1)
            there[k, slot] = True
            places[0][k, slot], places[1][k, slot] = self.place[k].T
            if there is s.present:
                s.is_wand[k, slot] = True
        s.map[r], self.searching[r], self.fetching[r] = self.place_map[r], False, True

    @property
    def taken(self):
        """Games in which the hidden wand has just been found and picked up."""
        return self.fetching & self.s.wand & ~self.stairs

    def fetch(self, own):
        """The agent's own inputs, but where the hidden thing has come into view: the way to it, then pick it up."""
        self.fetching &= ~self.s.wand | self.stairs
        r = np.nonzero(self.fetching & (self.s.mode == NO_PROMPT))[0]
        if len(r):
            step, there, stuck = follow(self.s, r, self.fields[self.place_map[r] - self.plain])
            own[r] = np.where(there, PICKUP, np.where(stuck, own[r], step))
        return own

    def _come_closer(self, r, m, nx, ny):
        """Moves of monsters that the player does not see; nx, ny: what the monster network says, used without a known way."""
        s = self.s
        squares = (self.rng.random((self.sets, MAX_MONSTERS))[self.dice[r], m][:, None] > self.pace[s.still[r, m]]).sum(1)
        for i in np.unique(self.known_map[r]):
            if i not in self.ways:
                self.ways[i] = Ways(s.terrain[i])
            ways, k = self.ways[i], np.nonzero(self.known_map[r] == i)[0]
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
        self.dark, self.looked, self.found = ([], []), np.zeros((H, W), bool), [None, None]   # by THINGS
        self._note_dark()

    @staticmethod
    def _numbers(env):
        from .env import inventory_count
        return dict(time=int(env.raw['blstats'][20]), items=inventory_count(env.raw), killed=env.killed, kills=env.kills,
                    visited=len(env.visited))

    def _note_dark(self):
        """Until the wand (the stairs) comes into view: keep what was known of the map whenever that changes."""
        s = self.scenes[-1]
        looking = [not s.wand[0], True]
        for what, there, xs, ys in ((WAND, s.present & s.is_wand, s.ox, s.oy), (STAIRS, s.exits, s.ex, s.ey)):
            places = np.nonzero(there[0])[0]
            if self.found[what] is None and len(places):
                self.found[what] = int(xs[0, places[0]]), int(ys[0, places[0]]), s.terrain[0]
            looking[what] &= self.found[what] is None
        if any(looking):
            look_around(self.looked, s)
        for what in THINGS:
            dark = self.dark[what]
            if looking[what] and (not dark or not np.array_equal(dark[-1][0], s.terrain[0])):
                dark.append((s.terrain[0], self.looked.copy()))

    def _places(self):
        """What was known ([n, 2, 21, 79]: map, squares looked at) and the unseen place closest to the thing: [n, 3] x, y, what."""
        known, answers = [], []
        for what in THINGS:
            if self.found[what] is not None:
                way = steps_to(self.found[what][2], self.found[what][:2])
                for terrain, looked in self.dark[what]:
                    places = Places(terrain, looked)
                    steps = way[places.y, places.x]
                    if len(places) and steps.min() < FAR:
                        known.append(np.stack([terrain, looked]))
                        answers.append((places.x[steps.argmin()], places.y[steps.argmin()], what))
        return np.array(known, np.int8).reshape(-1, 2, H, W), np.array(answers, int).reshape(-1, 3)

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
        out['bounce'] = (bounce_inputs(s, action)[clear], died[clear])
        which, x = ray_inputs(s, action)
        others = s.alive.sum(1) > 1
        use = (zapped & kept | slain & ~others)[which[:, 0]]
        gone = np.array([slain[r] or kills[r] and (int(s.mx[r, m]), int(s.my[r, m])) not in self.steps[r]['match']
                         for r, m in which[use]], bool)
        out['ray'] = (x[use], gone)
        kill = zapped & (kept & kills | slain)
        out['goal'] = (kill_inputs(s, others)[kill], slain[kill])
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
    return float(np.mean(recent))


def player_loss(out, y):
    """y: moved, time, picked, success (0/1) and the next mode."""
    return 4 * F.binary_cross_entropy_with_logits(out[:, :4], y[:, :4].float()) + F.cross_entropy(out[:, 4:], y[:, 4].long())


def class_loss(out, y):
    return F.cross_entropy(out, y.long())


def yes_no_loss(out, y):
    return F.binary_cross_entropy_with_logits(out[:, 0], y.float())


LOSSES = dict(player=player_loss, monster=class_loss, ray=yes_no_loss, bounce=yes_no_loss, goal=yes_no_loss, harm=class_loss,
              message=class_loss)


def learn_places(network, known, answers, steps, rng, batch=16, lr=2e-3):
    """Which of the unseen places of a map leads to the wand (the stairs): a choice between the places of that map."""
    pick = rng.permutation(len(known))[:4000]
    places = [Places(m[0], m[1] > 0) for m in known[pick]]
    right = [int(np.nonzero((p.x == x) & (p.y == y))[0][0]) for p, (x, y, _) in zip(places, answers[pick])]
    what = answers[pick, 2]
    optimizer = torch.optim.AdamW(network.parameters(), lr=lr, weight_decay=1e-2)
    recent = []
    for step in range(steps):
        for group in optimizer.param_groups:
            group['lr'] = lr * max(0.02, 1 - step / steps)
        chosen = rng.integers(len(places), size=batch)
        x = np.concatenate([places[i].inputs(what[i], rng.choice([-1, 1], 2)) for i in chosen])
        parts = network(torch.from_numpy(x))[:, 0].split([len(places[i]) for i in chosen])
        loss = sum(part.logsumexp(0) - part[right[i]] for i, part in zip(chosen, parts)) / batch
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        recent = (recent + [float(loss.detach())])[-50:]
    return float(np.mean(recent))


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
    losses = {}
    for name, loss in LOSSES.items():
        x, y = data[name]
        if len(x):   # e.g. no zap was ever seen
            losses[name] = round(fit(getattr(model, name), x, y, loss, steps, rng), 4)
    if len(data['place'][0]):
        losses['place'] = round(learn_places(model.place, *data['place'], steps // 4, rng), 4)
    still, squares = data['monster'][0][:, -STILL:].argmax(1), np.abs(PATCH[data['monster'][1]]).max(1)
    pace = np.ones((STILL, 3))
    np.add.at(pace, (still, squares), 1)
    model.pace.copy_(torch.from_numpy(pace / pace.sum(1, keepdims=True)))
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
    for name in ('ray', 'bounce', 'goal'):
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
    rows = []
    for (terrain, looked), answer in zip(*lessons['place']):
        places = Places(terrain, looked > 0)
        right = (places.x == answer[0]) & (places.y == answer[1])
        rows.append((model.place_chance(places, answer[2])[right][0], 1 / len(places)))
    if rows:   # the chance given to the right place, and what it would be with even chances
        out['place'], out['place_even'] = map(float, np.mean(rows, 0))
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
            size = dict(ray=RAY_INPUTS, bounce=BOUNCE_INPUTS, monster=MONSTER_INPUTS, goal=KILL_INPUTS).get(name, 1)
            out[name] = (np.zeros((0, size), np.float32), np.zeros(0, int))
    if not len(out['place'][0]):
        out['place'] = np.zeros((0, 2, H, W), np.uint8), np.zeros((0, 3), int)
    return out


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
        obs, done = env.reset(int(rng.integers(100_000_000))), False
        state, record = policy.initial_state(1), GameRecord(env)
        while not done:
            with torch.inference_mode():
                logits, _, state = policy.step(torch.from_numpy(obs)[None], state)
            chance = logits[0].double().softmax(0).numpy()
            action = int(rng.integers(len(chance)) if rng.random() < noise else rng.choice(len(chance), p=chance / chance.sum()))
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
    p.add_argument('--steps', type=int, default=1_000_000)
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
