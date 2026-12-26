"""Procedural Wand of Death maps with adjustable knobs (prototype).

Every family builds a map from a map seed and its knobs and returns a MapSpec: the
terrain grid, the start, the wand, the monsters and the stairs. to_des() turns it into a
MiniHack des-file; make_env() into an environment with the same 11 native inputs and the
same observations as the original levels. The rules of the game are unchanged: pick up
the wand of death, kill the monster with it, reach the stairs down.

Terrain characters: ' ' solid stone (WALLIFY draws walls next to floor), '.' floor,
'}' water (the minotaur cannot cross it; the player can, but falls in).
"""
from collections import deque
from contextlib import chdir
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from nle import nethack

from .native import LEVEL_NAME, OBSERVATIONS, MiniHackEnv

FLOOR, STONE, WATER = '.', ' ', '}'
ACTIONS = tuple(nethack.CompassDirection) + (nethack.Command.PICKUP, nethack.Command.ZAP,
                                             nethack.Command.FIRE)


@dataclass
class MapSpec:
    family: str
    knobs: dict
    grid: np.ndarray                  # [y, x] characters
    start: tuple
    wand: tuple
    stairs: tuple
    monsters: list = field(default_factory=list)   # [(name, (x, y))]
    lit: bool = True
    horizon: int = 400
    seed: int = 0
    asleep: bool = False          # monsters start asleep and wake when the player comes near
    race: float = None            # head start in the race for the wand (race_of), set by the families
    mirror: str = ''              # '', 'x', 'y' or 'xy': how the family's map was flipped (see mirrored)

    @property
    def name(self):
        return f'{self.family}-{self.seed}'

    def to_des(self):
        rows = [''.join(r) for r in self.grid]
        des = (f'MAZE: "mylevel", \' \'\nFLAGS:hardfloor\nINIT_MAP: solidfill,\' \'\n'
               f'GEOMETRY:center,center\nMAP\n' + '\n'.join(rows) + '\nENDMAP\n')
        h, w = self.grid.shape
        des += f'REGION:(0,0,{w - 1},{h - 1}),{"lit" if self.lit else "unlit"},"ordinary"\n'
        x, y = self.start
        # MiniHack's start: a branch region of one square (the player arrives there).
        des += f'BRANCH:({x},{y},{x},{y}),({abs(x - 1)},{abs(y - 1)},{abs(x - 1)},{abs(y - 1)})\n'
        des += f'STAIR:{self.stairs},down\n'
        des += f'OBJECT:(\'/\',"death"),{self.wand},blessed\n'
        for name, place in self.monsters:
            des += f'MONSTER:(\'{monster_symbol(name)}\',"{name}"),{place}{",asleep" if self.asleep else ""}\n'
        return des + 'WALLIFY\n'


@dataclass
class LevelFile:
    """A level written by somebody else, as a MiniHack des-file.

    The file fixes the map; the game seed decides everything the file leaves to chance and the dice."""
    path: str
    horizon: int = 1000
    autopickup: bool = False   # MiniHack's default for own levels; the built-in Easy level uses True

    @property
    def name(self):
        return Path(self.path).stem

    def to_des(self):
        """The text of the file; whatever the level is called, MiniHack only loads one called "mylevel"."""
        text, found = LEVEL_NAME.subn(r'\1"mylevel"', Path(self.path).read_text(), count=1)
        if not found:
            raise ValueError(f'{self.path}: no level in this file (a line like MAZE: "mylevel", \' \' or LEVEL: "mylevel")')
        return text


def monster_symbol(name):
    return {'minotaur': 'H', 'ogre': 'O', 'soldier ant': 'a', 'owlbear': 'Y'}[name]


def make_env(spec, pixels=False):
    keys = OBSERVATIONS + (('pixel',) if pixels else ())
    level = spec.to_des()   # before the change of folder: the path of a level file may be a relative one
    if isinstance(spec, LevelFile):   # MiniHack ignores errors of the level compiler and plays some other level instead
        from .map_pool import compile_levels
        compile_levels([level], spec.path)
    with TemporaryDirectory(prefix='wand-level-') as directory, chdir(directory):
        # Built directly: gym.make would take max_episode_steps for its own TimeLimit and
        # leave NLE's internal limit at MiniHack's default of 250.
        from minihack import MiniHackSkill
        return MiniHackEnv(MiniHackSkill(des_file=level, actions=ACTIONS, observation_keys=keys,
                                         max_episode_steps=spec.horizon, autopickup=getattr(spec, 'autopickup', False)))


# --- helpers -----------------------------------------------------------------------------

def distances(grid, source, passable=(FLOOR,)):
    """4-connected walking distance from source over passable squares (-1: unreachable)."""
    h, w = grid.shape
    dist = np.full((h, w), -1, np.int32)
    x, y = source
    dist[y, x] = 0
    queue = deque([source])
    while queue:
        x, y = queue.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and dist[ny, nx] < 0 and grid[ny, nx] in passable:
                dist[ny, nx] = dist[y, x] + 1
                queue.append((nx, ny))
    return dist


def floor_cells(grid, box=None):
    ys, xs = np.nonzero(grid == FLOOR)
    cells = [(int(x), int(y)) for y, x in zip(ys, xs)]
    if box:
        x0, y0, x1, y1 = box
        cells = [(x, y) for x, y in cells if x0 <= x <= x1 and y0 <= y <= y1]
    return cells


def pick(rng, cells, avoid=(), min_gap=0):
    cells = [c for c in cells if all(max(abs(c[0] - a[0]), abs(c[1] - a[1])) > min_gap for a in avoid)]
    return cells[int(rng.integers(len(cells)))]


def squeezes(grid):
    """True if two blocks touch only at a corner: NetHack forbids the diagonal step between
    them when the player carries much ("You are carrying too much to get through")."""
    solid = grid != FLOOR
    a, b, c, d = solid[:-1, :-1], solid[:-1, 1:], solid[1:, :-1], solid[1:, 1:]
    return bool(np.any((a & d & ~b & ~c) | (b & c & ~a & ~d)))


def empty(w, h):
    grid = np.full((h, w), STONE)
    grid[1:-1, 1:-1] = FLOOR
    return grid


def check(spec):
    """Everything that matters must be reachable on foot from the start."""
    dist = distances(spec.grid, spec.start)
    for name, point in [('wand', spec.wand), ('stairs', spec.stairs)] + spec.monsters:
        if dist[point[1], point[0]] < 0:
            raise ValueError(f'{spec.family}: {name} unreachable')
    return spec


# --- race --------------------------------------------------------------------------------

SPEED = 12 / 15   # player / minotaur speed: the minotaur covers 1.25 squares per player step
STEPS8 = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]


def walking(grid, source):
    """{square: steps} in 8 directions over floor, as the player and the minotaur walk."""
    h, w = grid.shape
    dist = {source: 0}
    queue = deque([source])
    while queue:
        x, y = queue.popleft()
        for dx, dy in STEPS8:
            p = (x + dx, y + dy)
            if 0 <= p[0] < w and 0 <= p[1] < h and p not in dist and grid[p[1], p[0]] == FLOOR:
                dist[p] = dist[x, y] + 1
                queue.append(p)
    return dist


WAND_TURNS = 2     # pick the wand up (1 turn) and zap (z, f take no time, the direction 1 turn)
RACE = 3.5         # default head start: 3-4 spare player turns


def spare(ours, its):
    """Spare player turns: the minotaur needs its - 1 steps to stand next to the wand
    (at SPEED of ours), we need ours steps plus WAND_TURNS to pick it up and zap."""
    return SPEED * (its - 1) - (ours + WAND_TURNS)


def race_of(grid, start, monster, wand):
    """Head start in the race for the wand, in spare player turns (spare): > 0 we can pick
    the wand up and zap before the minotaur stands next to us.

    The minotaur always knows where the player is and comes straight at them, so with an
    awake minotaur this decides most open maps (the scripted oracle won exactly the
    arena maps where we reach the wand first).
    """
    return spare(walking(grid, start).get(wand, 999), walking(grid, monster).get(wand, 999))


def place_by_race(rng, grid, start, monster, race, cells, tol=0.5):
    """A wand square from cells whose race is within tol of the target (else the nearest)."""
    me, it = walking(grid, start), walking(grid, monster)
    scored = [(spare(me[c], it[c]), c) for c in cells if c in me and c in it]
    if not scored:
        raise ValueError('no square for the wand')
    close = [c for r, c in scored if abs(r - race) <= tol]
    if close:
        return close[int(rng.integers(len(close)))]
    return min(scored, key=lambda rc: abs(rc[0] - race))[1]


def spec(family, knobs, grid, start, wand, stairs, monsters, seed, **kw):
    out = check(MapSpec(family, knobs, grid, start, wand, stairs, monsters, seed=seed, **kw))
    out.race = round(race_of(grid, start, monsters[0][1], wand), 1)
    return out


# --- families ----------------------------------------------------------------------------

def arena(seed, width=30, height=13, pillars=0.10, race=RACE, monster_gap=6, monster='minotaur', asleep=False):
    """Open lit hall with pillars (cover and blocked lines of fire).

    Start on the left, stairs on the right, the monster guards the stairs. The wand is
    placed so that the race for it (race_of) is close to `race`.
    """
    rng = np.random.default_rng(seed)
    for _ in range(100):
        grid = empty(width, height)
        start = (1, int(rng.integers(1, height - 1)))
        stairs = (width - 2, int(rng.integers(1, height - 1)))
        keep = {start, stairs}
        target = int(pillars * (width - 2) * (height - 2))
        while (grid == STONE).sum() - (2 * width + 2 * height - 4) < target:
            x, y = int(rng.integers(3, width - 4)), int(rng.integers(2, height - 3))
            s = int(rng.integers(1, 3))
            block = [(x + i, y + j) for i in range(s) for j in range(s)]
            if not keep.intersection(block):
                for bx, by in block:
                    grid[by, bx] = STONE
        if distances(grid, start)[stairs[1], stairs[0]] < 0 or squeezes(grid):
            continue
        near = [c for c in floor_cells(grid, (width - 1 - monster_gap, 1, width - 3, height - 2)) if c != stairs]
        mon = pick(rng, near)
        cells = [c for c in floor_cells(grid) if max(abs(c[0] - start[0]), abs(c[1] - start[1])) > 2
                 and max(abs(c[0] - mon[0]), abs(c[1] - mon[1])) > 2 and c != stairs]
        try:
            wand = place_by_race(rng, grid, start, mon, race, cells)
            return spec('arena', dict(pillars=pillars, race=race), grid, start, wand, stairs, [(monster, mon)],
                        seed, horizon=400, asleep=asleep)
        except ValueError:
            continue
    raise RuntimeError('arena: no valid map')


def ring(seed, loops=1, corridor=2, block=WATER, race=RACE, monster='minotaur', asleep=False):
    """Hall with `loops` lakes (or stone blocks) in a row: every one is a loop to run around.

    block: WATER (default: the player sees and fires across the lake, the minotaur must
    go round it and gets stuck on the shore) or STONE (the oracle won 0/20 such maps:
    the faster minotaur simply walks round a block). The minotaur starts at the far end;
    the wand is placed so that the race for it is close to `race`.
    """
    rng = np.random.default_rng(seed)
    # Every lake has its own size and height above the floor, so maps differ in layout and
    # not only in where things stand (with one shared size there were 3 layouts of Ring).
    widths, heights = rng.integers(4, 7, size=loops), rng.integers(3, 6, size=loops)
    # At least 20 squares wide: on a shorter map the minotaur is too close for any head start.
    while widths.sum() + loops * corridor < 20 - 2 - corridor:
        widths[rng.integers(loops)] += 1
    for _ in range(int(rng.integers(0, 7))):   # up to 6 more columns, also for one lake
        widths[rng.integers(loops)] += 1
    band = int(heights.max()) + int(rng.integers(0, 3))   # rows between the top and bottom corridors
    width = 2 + corridor + int(widths.sum()) + loops * corridor
    height = 2 + 2 * corridor + band
    grid = empty(width, height)
    x0 = 1 + corridor
    for w, h in zip(widths, heights):
        y0 = 1 + corridor + int(rng.integers(0, band - h + 1))
        grid[y0:y0 + h, x0:x0 + w] = block
        x0 += int(w) + corridor
    start = (1, int(rng.integers(1, height - 1)))
    stairs = (width - 2, int(rng.integers(1, height - 1)))
    mon = pick(rng, [c for c in floor_cells(grid, (width - 1 - corridor - 2, 1, width - 2, height - 2))
                     if c != stairs])
    cells = [c for c in floor_cells(grid) if c[0] > 2 and max(abs(c[0] - mon[0]), abs(c[1] - mon[1])) > 1
             and c != stairs]
    wand = place_by_race(rng, grid, start, mon, race, cells)
    return spec('ring', dict(loops=loops, corridor=corridor, block=block, race=race), grid, start, wand, stairs,
                [(monster, mon)], seed, horizon=400, asleep=asleep)


def river(seed, width=32, height=13, river_width=2, bridges=2, race=RACE, monster='minotaur', asleep=False):
    """A vertical river splits the hall; the monster cannot swim, so it must use a bridge.

    Bridges are choke points: a ray can be fired across the water at a monster that
    is walking to the bridge. The monster starts on the far side; the wand is placed
    so that the race for it is close to `race` (a negative race puts it across the river).
    """
    rng = np.random.default_rng(seed)
    grid = empty(width, height)
    x0 = width // 2 - river_width // 2 + int(rng.integers(-3, 4))
    grid[1:-1, x0:x0 + river_width] = WATER
    rows = rng.choice(np.arange(1, height - 1), size=bridges, replace=False)
    for r in rows:
        grid[r, x0:x0 + river_width] = FLOOR
    start = (1, int(rng.integers(1, height - 1)))
    stairs = (width - 2, int(rng.integers(1, height - 1)))
    right = (x0 + river_width + 1, 1, width - 3, height - 2)
    mon = pick(rng, floor_cells(grid, right), avoid=[stairs], min_gap=1)
    cells = [c for c in floor_cells(grid) if c[0] > 2 and max(abs(c[0] - mon[0]), abs(c[1] - mon[1])) > 2
             and c != stairs]
    wand = place_by_race(rng, grid, start, mon, race, cells)
    return spec('river', dict(river_width=river_width, bridges=bridges, race=race), grid, start, wand, stairs,
                [(monster, mon)], seed, horizon=400, asleep=asleep)


def peek(seed, rooms=5, race=RACE, monster='minotaur', asleep=False):
    """Exploration: a corridor with `rooms` small lit rooms on both sides; the wand is in one.

    Stepping into a doorway shows the whole room, so a room is checked in a few steps
    and need not be entered. The minotaur starts at the far end of the straight corridor
    and comes at once; the stairs are behind it, so it has to be killed. The corridor is
    as long as it takes for a player who checks the doorways from left to right, then
    walks to the wand, to keep about `race` spare turns (spare). knobs['distance'] is the
    resulting distance from the last room to the minotaur.
    """
    rng = np.random.default_rng(seed)
    above = (rooms + 1) // 2
    widths = [int(rng.integers(3, 6)) for _ in range(rooms)]
    heights = [int(rng.integers(2, 4)) for _ in range(rooms)]
    hmax = 3
    corridor_y = 1 + hmax + 1
    height = 2 * hmax + 5
    slots = [0, 0]                    # next free x above and below
    x_start = 3
    placed = []
    for i in range(rooms):
        side = 0 if i < above else 1
        x = x_start + slots[side] if slots[side] else x_start + (2 if side else 0)
        placed.append((side, x, widths[i], heights[i]))
        slots[side] = x - x_start + widths[i] + 2
    end_rooms = x_start + max(slots) + 1
    width = 79                        # the widest NetHack map; cut down below
    grid = np.full((height, width), STONE)
    grid[corridor_y, 1:width - 1] = FLOOR
    doors = []
    for side, x, w, h in placed:
        if side == 0:
            y1 = corridor_y - 2
            grid[y1 - h + 1:y1 + 1, x:x + w] = FLOOR
        else:
            y0 = corridor_y + 2
            grid[y0:y0 + h, x:x + w] = FLOOR
        door = (x + int(rng.integers(w)), corridor_y - 1 if side == 0 else corridor_y + 1)
        grid[door[1], door[0]] = FLOOR
        doors.append(door)
    start = (1, corridor_y)
    k = int(rng.integers(rooms))
    side, x, w, h = placed[k]
    ys = range(corridor_y - 1 - h, corridor_y - 1) if side == 0 else range(corridor_y + 2, corridor_y + 2 + h)
    wand = (x + int(rng.integers(w)), int(rng.choice(list(ys))))
    # Left-to-right check of the doorways up to the wand's room, then to the wand.
    route = [start] + [d for d in sorted(doors) if d[0] <= doors[k][0] and d != doors[k]] + [doors[k], wand]
    tour = sum(walking(grid, a)[b] for a, b in zip(route, route[1:]))
    to_wand = walking(grid, wand)
    mx = next(x for x in range(end_rooms + 1, width - 3)
              if spare(tour, to_wand[x, corridor_y]) >= race - 0.5)
    grid[:, mx + 2:] = STONE
    stairs, mon = (mx + 1, corridor_y), (mx, corridor_y)
    out = spec('peek', dict(rooms=rooms, race=race, distance=mx - end_rooms), grid[:, :mx + 3], start, wand,
               stairs, [(monster, mon)], seed, horizon=400, asleep=asleep)
    out.race = round(spare(tour, to_wand[mon]), 1)   # with the doorway check, not the direct walk
    return out


def horde(seed, count=2, spread=4, width=36, height=11, pillars=0.04, monster='minotaur'):
    """Several minotaurs; the wand lies close to the start in plain sight.

    The task is the fight, not the search: the minotaurs start on the far side, each
    `spread` squares farther than the one before, so they arrive one after another
    (spread 0: together). A ray goes on after a hit, so two in a line can die to one zap.
    """
    rng = np.random.default_rng(seed)
    for _ in range(100):
        grid = empty(width, height)
        start = (1, height // 2)
        stairs = (width - 2, int(rng.integers(1, height - 1)))
        target = int(pillars * (width - 2) * (height - 2))
        while (grid == STONE).sum() - (2 * width + 2 * height - 4) < target:
            x, y = int(rng.integers(8, width - 4)), int(rng.integers(2, height - 3))
            grid[y, x] = STONE
        if squeezes(grid) or distances(grid, start)[stairs[1], stairs[0]] < 0:
            continue
        wand = pick(rng, floor_cells(grid, (3, 1, 5, height - 2)))
        mons = []
        for i in range(count):
            x = width - 3 - i * spread if spread else width - 3
            x = max(x, 12)
            cells = [c for c in floor_cells(grid, (x - 1, 1, x, height - 2)) if c != stairs and c not in mons]
            mons.append(pick(rng, cells))
        try:
            return spec('horde', dict(count=count, spread=spread), grid, start, wand, stairs,
                        [(monster, m) for m in mons], seed, horizon=400)
        except ValueError:
            continue
    raise RuntimeError('horde: no valid map')


FAMILIES = dict(arena=arena, ring=ring, river=river, peek=peek, horde=horde)


# --- oracle for open maps -----------------------------------------------------------------

def open_oracle_class():
    """Oracle with a general lure for open maps (the original one assumes Pro's single corridor).

    The race for the wand is lost when the minotaur would be on the wand before us:
    SPEED * its walk to the wand < our walk + margin. Then wait at the square whose
    greedy end point for the minotaur (solvability.settle: it steps to the square
    closest to us in a straight line and gets stuck behind walls and water) leaves it
    the farthest behind in that race, and run once the race is won.
    """
    from .solvability import Oracle, bfs, settle, step_towards
    from .truth import read_level

    class OpenOracle(Oracle):
        def key(self):
            self.walk = read_level(self.env.native).walkable()
            return super().key()

        def _race(self, here, minotaur, wand):
            mine, its = bfs(self.walk, here), bfs(self.walk, minotaur)
            if wand not in mine:
                return -999
            return SPEED * its.get(wand, 999) - mine[wand]

        def _between(self, here, minotaur, wand):
            return self._race(here, minotaur, wand) < self.margin

        def _lure(self, walk, here, minotaur, wand, blocked):
            mine = bfs(walk, here, blocked)
            to_wand = bfs(walk, wand)
            if self.spot is None or self.spot not in mine:
                options = []
                for c in mine:
                    if max(abs(c[0] - minotaur[0]), abs(c[1] - minotaur[1])) <= 3:
                        continue
                    end = settle(walk, minotaur, c)
                    gain = SPEED * to_wand.get(end, 0) - to_wand.get(c, 999)
                    options.append((gain - 0.2 * mine[c], c))
                options.sort(reverse=True)
                pick = options[:max(1, self.lure_pick)]
                self.spot = pick[int(self.rng.integers(len(pick)))][1] if pick else here
            if max(abs(here[0] - minotaur[0]), abs(here[1] - minotaur[1])) <= 2:
                return self._away(walk, here, minotaur, blocked) or self._any(walk, here, blocked)
            if here != self.spot:
                step = step_towards(walk, here, self.spot, blocked)
                if step:
                    return step
            return self._any(walk, here, blocked)   # wait near the spot (there is no "wait" input)

    return OpenOracle


# --- named map levels for training and evaluation -----------------------------------------

# Level name -> (family, knobs). Every game draws a new map from its seed. Training seeds
# (< 100,000,000) and evaluation seeds (>= 100,000,000) are different, but a family with few
# layouts can still give the same map to both (tests/test_maps.py checks how often).
MAP_LEVELS = {
    'Arena': ('arena', dict(pillars=0.05)),
    'ArenaPillars': ('arena', dict(pillars=0.15)),
    'Ring': ('ring', dict(loops=1)),
    'Ring3': ('ring', dict(loops=3)),
    'River': ('river', dict(bridges=1)),
    'River3': ('river', dict(bridges=3)),
    'Peek4': ('peek', dict(rooms=4)),
    'Peek6': ('peek', dict(rooms=6)),
    'Horde2': ('horde', dict(count=2, spread=6)),
    'Horde3': ('horde', dict(count=3, spread=0)),
}
MAP_HORIZON = 400


def level_knobs(level):
    """(family, knobs) of a level name; knobs can be changed after a colon: 'Arena:race=0,pillars=0.1'."""
    name, _, changes = level.partition(':')
    family, knobs = MAP_LEVELS[name]
    return family, {**knobs, **{k: float(v) if '.' in v or k == 'race' else int(v)
                                for k, v in (item.split('=') for item in changes.split(',') if item)}}


def map_for(level, seed, mirror=True):
    """The map of a level for a game seed. A seed for which the generator finds no valid map
    (rare) falls back to derived seeds, so every game seed still gives one fixed map.
    mirror=False: the same map as built, never flipped (see generate)."""
    family, knobs = level_knobs(level)
    return generate(family, seed, mirror, **knobs)


def generate(family, seed, mirror=True, **knobs):
    """A map of a family for a game seed, with the fallback of map_for (tools use it with knobs
    that are no named level).

    The families always build the start on the left and the stairs on the right, as in the
    original Easy-Hard. With mirror=True the seed also picks one of four flips (none, left-right,
    up-down, both), so that "walk right" is no rule of the maps.
    """
    for attempt in range(20):
        try:
            out = FAMILIES[family](seed + attempt * 1_000_000_007, **knobs)
            break
        except (ValueError, RuntimeError, StopIteration):
            continue
    else:
        raise RuntimeError(f'{family} {knobs}: no valid map for seed {seed}')
    if not mirror:
        return out
    flip = int(np.random.default_rng([seed, 1]).integers(4))   # its own stream: the maps stay as before
    return mirrored(out, flip_x=bool(flip & 1), flip_y=bool(flip & 2))


def mirrored(spec, flip_x=False, flip_y=False):
    """The same map flipped left-right and/or up-down; distances and the race for the wand are unchanged."""
    h, w = spec.grid.shape

    def place(p):
        return (w - 1 - p[0] if flip_x else p[0], h - 1 - p[1] if flip_y else p[1])
    grid = spec.grid[::-1 if flip_y else 1, ::-1 if flip_x else 1].copy()
    return MapSpec(spec.family, spec.knobs, grid, place(spec.start), place(spec.wand), place(spec.stairs),
                   [(name, place(p)) for name, p in spec.monsters], spec.lit, spec.horizon, spec.seed,
                   spec.asleep, spec.race, 'x' * flip_x + 'y' * flip_y)
