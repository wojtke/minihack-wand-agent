"""The true state of the current level, read from NetHack's memory (analysis only).

The policy never sees this. It is used to check whether a game can be won at all
and to draw the full map in the HTML viewers. Reading has no side effects: the game,
its RNG and its observations are unchanged.

NLE loads its own copy of libnethack per environment; NetHack keeps the level in the
global `level` (struct dlevel: locations[COLNO][ROWNO], then objects and monsters,
one pointer per square). This reads those arrays with ctypes using the NLE 1.1
struct layouts (include/rm.h, obj.h, monst.h). read_level checks the result against
the public screen and raises if the layout does not match.

Coordinates in the result are screen coordinates (NLE's glyphs[y, x], blstats x),
i.e. NetHack's x minus 1.
"""
import _ctypes
import ctypes
import os

import numpy as np
from nle import nethack

COLNO, ROWNO = 80, 21
RM_SIZE = 8                      # struct rm: int glyph; schar typ; uchar seenv; 16 bits of flags
TYP_OFFSET, FLAGS_OFFSET = 4, 6
ROOM, STAIRS, DOOR = 24, 25, 22  # enum levl_typ_types
LA_UP, LA_DOWN = 1, 2            # rm.flags for stairs
MONST_DATA, MONST_MNUM, MONST_XY = 8, 20, 28   # struct monst: nmon, data, m_id, mnum ... mx, my
MONST_TRACK, MTSZ = 32, 4      # coord mtrack[MTSZ] after mux, muy: the monster's last squares, newest first
OBJ_XY, OBJ_OTYP = 28, 30        # struct obj: nobj, v, cobj, o_id, ox, oy, otyp

# Terrain type -> NetHack screen symbol (S_*) index, for the full-map view.
_CMAP = {typ: typ for typ in range(1, 12)}   # VWALL..TRWALL share their order with S_vwall..S_trwall
_CMAP.update({0: 0, ROOM: 19, 23: 22, DOOR: 12})
_S_UPSTAIR, _S_DNSTAIR = 23, 24
# ASCII (char, colour) for those symbols, for the text view.
CMAP_ASCII = {0: (32, 0), 1: (ord('|'), 7), 2: (ord('-'), 7), 12: (ord('.'), 7), 19: (ord('.'), 7),
              22: (ord('#'), 7), _S_UPSTAIR: (ord('<'), 7), _S_DNSTAIR: (ord('>'), 7)}
CMAP_ASCII.update({s: (ord('-'), 7) for s in range(3, 12)})


def is_wall(typ):
    return 0 < typ <= 12


def walkable(typ):
    return typ >= DOOR


class Level:
    """One snapshot: terrain types, objects and monsters, all in screen coordinates."""

    def __init__(self, typ, flags, objects, monsters, tracks=None):
        self.typ, self.flags = typ, flags      # [y, x] arrays, width COLNO - 1
        self.objects = objects                 # [(x, y, otyp)]
        self.monsters = monsters               # [(x, y, mnum, name)]
        self.tracks = tracks or {}             # {(x, y): [(x, y), ...]} per monster square: its last squares, newest first

    @property
    def height(self):
        return self.typ.shape[0]

    @property
    def width(self):
        return self.typ.shape[1]

    def walkable(self):
        return self.typ >= DOOR

    def stairs(self, down=True):
        ys, xs = np.nonzero((self.typ == STAIRS) & (self.flags == (LA_DOWN if down else LA_UP)))
        return [(int(x), int(y)) for y, x in zip(ys, xs)]

    def track(self, name, near=None):
        """The last squares before its current one of the monster monster(name, near), newest first."""
        return self.tracks.get(self.monster(name, near), [])

    def monster(self, name, near=None):
        """Square of a monster with this name: the closest one to near (x, y) when there are several
        (horde maps), else the first in memory order, which is the leftmost one."""
        squares = [(x, y) for x, y, _, n in self.monsters if n == name]
        if near is None or not squares:
            return squares[0] if squares else None
        return min(squares, key=lambda p: (max(abs(p[0] - near[0]), abs(p[1] - near[1])),
                                           abs(p[0] - near[0]) + abs(p[1] - near[1])))

    def wands(self):
        return [(x, y) for x, y, otyp in self.objects if is_wand(otyp)]

    def terrain_glyphs(self):
        """Screen glyphs of the bare terrain (no objects or monsters)."""
        symbols = np.vectorize(lambda t: _CMAP.get(int(t), 0))(self.typ)
        symbols[(self.typ == STAIRS) & (self.flags == LA_UP)] = _S_UPSTAIR
        symbols[(self.typ == STAIRS) & (self.flags == LA_DOWN)] = _S_DNSTAIR
        return nethack.GLYPH_CMAP_OFF + symbols

    def glyphs(self, screen, player, appearance=None):
        """Full-map glyphs: terrain (as drawn on screen where seen), true objects and
        monsters, and the player's glyph from the screen.

        screen: NLE glyphs [y, x]; player: (x, y) from blstats. The screen draws an object
        by its (randomised) appearance, not its type: appearance maps otyp to the glyph
        the screen used for it, is updated from objects visible now, and is used for
        objects out of sight. Pass the same dict for every frame of one game.
        """
        appearance = {} if appearance is None else appearance
        for x, y, otyp in self.objects:
            if _is_object(screen[y, x]):
                appearance[otyp] = int(screen[y, x])
        full = self.terrain_glyphs()
        seen = (screen != _STONE) & _is_cmap(screen)
        full[seen] = screen[seen]   # walls drawn the way the game draws them
        for x, y, otyp in self.objects:
            full[y, x] = appearance.get(otyp, nethack.GLYPH_OBJ_OFF + otyp)
        for x, y, mnum, _ in self.monsters:
            full[y, x] = nethack.GLYPH_MON_OFF + mnum
        x, y = player
        full[y, x] = screen[y, x]
        return full


def _is_object(glyph):
    return nethack.GLYPH_OBJ_OFF <= glyph < nethack.GLYPH_CMAP_OFF


def _is_cmap(glyphs):
    return (glyphs >= nethack.GLYPH_CMAP_OFF) & (glyphs < nethack.GLYPH_CMAP_OFF + nethack.MAXPCHARS)


_STONE = nethack.GLYPH_CMAP_OFF
_WAND_CLASS = None


def is_wand(otyp):
    global _WAND_CLASS
    if _WAND_CLASS is None:
        _WAND_CLASS = {i for i in range(nethack.NUM_OBJECTS)
                       if ord(nethack.objclass(i).oc_class) == nethack.WAND_CLASS}
    return otyp in _WAND_CLASS


def _cstring(address):
    return ctypes.string_at(address).decode('ascii', errors='replace') if address else ''


def _read(base):
    cells = COLNO * ROWNO
    raw = np.frombuffer(ctypes.string_at(base, cells * RM_SIZE), np.uint8).reshape(COLNO, ROWNO, RM_SIZE)
    typ = raw[:, :, TYP_OFFSET].astype(np.int8).T[:, 1:].copy()
    flags = (raw[:, :, FLAGS_OFFSET] & 0x1F).T[:, 1:].copy()
    pointers = np.frombuffer(ctypes.string_at(base + cells * RM_SIZE, 2 * cells * 8), np.uint64)
    objects_at, monsters_at = pointers.reshape(2, COLNO, ROWNO)
    objects = []
    for x, y in zip(*np.nonzero(objects_at)):
        obj = int(objects_at[x, y])
        while obj:   # the pile on this square (nexthere)
            ox, oy = ctypes.string_at(obj + OBJ_XY, 2)
            otyp = ctypes.c_short.from_address(obj + OBJ_OTYP).value
            if (ox, oy) != (x, y):
                raise RuntimeError('truth: object layout does not match this NLE build')
            objects.append((int(x) - 1, int(y), int(otyp)))
            obj = ctypes.c_void_p.from_address(obj + 8).value or 0
    monsters, tracks = [], {}
    for x, y in zip(*np.nonzero(monsters_at)):
        mon = int(monsters_at[x, y])
        mx, my = ctypes.string_at(mon + MONST_XY, 2)
        data = ctypes.c_void_p.from_address(mon + MONST_DATA).value
        mnum = ctypes.c_short.from_address(mon + MONST_MNUM).value
        if (mx, my) != (x, y) or not data:
            raise RuntimeError('truth: monster layout does not match this NLE build')
        name = _cstring(ctypes.c_void_p.from_address(data).value)
        monsters.append((int(x) - 1, int(y), int(mnum), name))
        raw_track = ctypes.string_at(mon + MONST_TRACK, 2 * MTSZ)
        tracks[(int(x) - 1, int(y))] = [(raw_track[2 * i] - 1, raw_track[2 * i + 1]) for i in range(MTSZ) if raw_track[2 * i]]
    return Level(typ, flags, objects, monsters, tracks)


def read_level(env, raw=None):
    """Level snapshot of a gym MiniHack/NLE environment (any wrapper around it).

    raw: the last observation; when given, walls and floor on screen must match the
    level read from memory, otherwise RuntimeError.
    """
    path = env.unwrapped.nethack.dlpath
    # RTLD_NOLOAD: only find the copy NLE already loaded. Release it at once, because NLE
    # unloads and reloads that copy on reset and refuses if someone else still holds it.
    lib = ctypes.CDLL(path, mode=os.RTLD_NOLOAD | ctypes.RTLD_GLOBAL)
    try:
        level = _read(ctypes.addressof(ctypes.c_char.in_dll(lib, 'level')))
    finally:
        _ctypes.dlclose(lib._handle)
    if raw is not None:
        check(level, raw)
    return level


def player_position(env):
    """The player's square from NetHack's `u` (struct you starts with xchar ux, uy).

    Unlike the level, `u` still holds the last position after the player has died,
    when the screen and the monsters are already gone.
    """
    lib = ctypes.CDLL(env.unwrapped.nethack.dlpath, mode=os.RTLD_NOLOAD | ctypes.RTLD_GLOBAL)
    try:
        ux, uy = ctypes.string_at(ctypes.addressof(ctypes.c_char.in_dll(lib, 'u')), 2)
    finally:
        _ctypes.dlclose(lib._handle)
    return ux - 1, uy


def killer(env):
    """What killed the player, in the words of NetHack: 'minotaur', 'death ray' (struct kinfo killer: next, id, format, name)."""
    lib = ctypes.CDLL(env.unwrapped.nethack.dlpath, mode=os.RTLD_NOLOAD | ctypes.RTLD_GLOBAL)
    try:
        return ctypes.string_at(ctypes.addressof(ctypes.c_char.in_dll(lib, 'killer')) + 16, 80).split(b'\0')[0].decode('latin1')
    finally:
        _ctypes.dlclose(lib._handle)


def check(level, raw):
    chars = raw['chars']
    walls = np.isin(chars, (ord('|'), ord('-')))
    floor = chars == ord('.')
    typ = level.typ[:chars.shape[0], :chars.shape[1]]
    if not (np.all((typ[walls] > 0) & (typ[walls] <= 12)) and np.all(typ[floor] >= DOOR)):
        raise RuntimeError('truth: terrain read from memory does not match the screen')
