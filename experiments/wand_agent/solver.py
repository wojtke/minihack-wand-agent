"""The best play against a monster on a known map: value iteration in the learned model.

Where the player stands, where the monster stands, and is the wand in hand? On our maps that are at most some 200,000
situations, few enough to work out the value of every one: the chance to win from there, a later win counting a little less.
Value iteration (Sutton and Barto, chapter 4.4) starts from 0 and looks one turn further ahead in every sweep. Nothing is
tried out by luck, so no plan looks good by luck; that is the difference to the imagined games of planning.py. And nobody
says how to fight: when to zap, when to step back and where to wait for the monster follows from what the networks of
screen_model.py have learned from the agent's own games: where the monster goes, whether a zap from this distance hits,
whether the ray comes back, how dangerous it is close to the monster, and whether the kill itself wins.

What is left out: with several monsters the chances against each of them are multiplied; a monster out of sight is
averaged over the squares where it may be; squares that nobody has seen are walls, also for the monster; the wand never
gets empty.
"""
# // START GENAI — Claude, 25.12.2026
from types import SimpleNamespace

import numpy as np
import torch

from .screen_model import (FLOOR, MOVES, PATCH, REACH, STILL, UNKNOWN, WALL, H, W, at_least, harm_inputs, kill_inputs,
                           monster_inputs, ray_input, turn)

GAMMA = 0.998       # a win one turn later is worth so much less
SWEEPS = 100        # at most so many turns are looked ahead (more change nothing on our maps) ...
CLOSE = 1e-3        # ... or until nothing changes by more than this
SOME = 6            # a monster goes to one of its so many likeliest squares
UNSEEN = 0.9        # the monster is dead, but the stairs have not been found: worth so much
PRICE = 0.01        # a zap costs one of the few charges of the wand
LITTLE = 0.05       # a zap that hits less often is a zap at nobody: not allowed, not even to let a turn pass
MANY = 800          # squares: on a larger map the tables take too long, and only the part around the player counts

TURNED = np.stack([turn(np.array([dx]), np.array([dy]), PATCH)[0] for swap in (0, 1) for dx, dy in
                   ([(2, 1), (2, -1), (-2, 1), (-2, -1)] if not swap else [(1, 2), (1, -2), (-1, 2), (-1, -2)])])   # [8, 25, 2]


class Habits:
    """Where does the monster go? The network is asked once for every kind of surroundings and way to the player; the answers
    are kept, so a map that has grown by a few squares is quick."""
    SHAPE = 8, 13, 13, 6    # how the way to the player is turned, its longer and shorter side, their difference: see monster_inputs

    def __init__(self, network):
        self.network, self.kinds = network, {}
        self.known = np.full((64, *self.SHAPE), -1, np.int32)
        self.chance, self.square = np.zeros((0, SOME), np.float32), np.zeros((0, SOME), np.int64)

    def moves(self, terrain, ways):
        """(chance, next) [player, monster, SOME] for all pairs of floor squares; next: numbers of squares as in `ways`."""
        x, y, n = ways.x, ways.y, len(ways.x)
        wide = np.pad(terrain, 2, constant_values=UNKNOWN).astype(np.int8)
        around = np.stack([wide[y + 2 + dy, x + 2 + dx] for dx, dy in PATCH], 1)
        kind = np.array([self.kinds.setdefault(row.tobytes(), len(self.kinds)) for row in around])
        while len(self.kinds) > len(self.known):
            self.known = np.concatenate([self.known, np.full_like(self.known, -1)])
        dx, dy = x[:, None] - x, y[:, None] - y                              # [player, monster] from the monster to the player
        far, near = np.maximum(np.abs(dx), np.abs(dy)), np.minimum(np.abs(dx), np.abs(dy))
        side = 4 * (np.abs(dy) > np.abs(dx)) + 2 * (dx < 0) + (dy < 0)
        key = np.ravel_multi_index((np.broadcast_to(kind, far.shape), side, np.minimum(far, 12), np.minimum(near, 12),
                                    np.minimum(far - near, 5)), self.known.shape)
        fresh, where = np.unique(key[self.known.ravel()[key] < 0], return_index=True)
        if len(fresh):
            player, monster = (i[where] for i in np.nonzero(self.known.ravel()[key] < 0))
            for first in range(0, len(fresh), 4096):
                part = slice(first, first + 4096)
                self._ask(terrain, x[player[part]], y[player[part]], x[monster[part]], y[monster[part]], fresh[part])
        slot = self.known.ravel()[key]
        offset = TURNED[side[..., None], self.square[slot]]
        return self.chance[slot], ways.index[np.clip(y[None, :, None] + offset[..., 1], 0, H - 1), np.clip(x[None, :, None] + offset[..., 0], 0, W - 1)]

    @torch.inference_mode()
    def _ask(self, terrain, px, py, mx, my, keys):
        one = np.ones((len(px), 1), int)
        s = SimpleNamespace(alive=one > 0, mx=mx[:, None], my=my[:, None], map=np.zeros(len(px), int), terrain=terrain[None], still=one)
        chance = self.network(torch.from_numpy(monster_inputs(s, px, py)[1])).softmax(1).numpy()
        best = np.argsort(-chance, 1, kind='stable')[:, :SOME]
        chance = np.take_along_axis(chance, best, 1)
        self.known.ravel()[keys] = len(self.chance) + np.arange(len(keys))
        self.chance = np.concatenate([self.chance, chance / chance.sum(1, keepdims=True)])
        self.square = np.concatenate([self.square, best])


class Physics:
    """Tables of what the networks say about zaps and about standing close to a monster."""

    @torch.inference_mode()
    def __init__(self, model):
        self.model, self.habits = model, Habits(model.monster)
        run = lambda network, x: network(torch.from_numpy(np.asarray(x, np.float32)))
        size = REACH + 1
        far, way, diagonal = (v.ravel() for v in np.meshgrid(np.arange(size), np.arange(size), [False, True], indexing='ij'))
        hit = run(model.ray, ray_input(far, np.zeros(len(far), int), way, diagonal))[:, 0].sigmoid().numpy()
        self.hit = np.where((far > 0) & (far <= way), hit, 0).reshape(size, size, 2)            # [squares to the monster, to the wall, diagonal]
        way, diagonal = (v.ravel() for v in np.meshgrid(np.arange(size), [0, 1], indexing='ij'))
        self.back = run(model.bounce, np.concatenate([at_least(way, size), np.stack([diagonal, np.ones(len(way))], 1)], 1))[:, 0].sigmoid().numpy().reshape(size, 2)
        near = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]])                            # next to the player, two squares away, three, farther
        self.death = run(model.harm, harm_inputs(np.ones(4), near, np.ones(4, bool))).softmax(1)[:, 0].numpy()
        stays = model.pace.numpy()[:, 0]
        self.wakes = float(1 - stays.max())                                                      # in one turn
        self.asleep = np.clip((stays - stays[1]) / max(1e-6, stays.max() - stays[1]), 0, 1)      # by how long it has not moved (`still`)

    @torch.inference_mode()
    def wins(self, terrain, exits):
        """[squares to the monster, to the wall] the chance that the kill itself wins the game"""
        far, way = (v.ravel() for v in np.meshgrid(np.arange(REACH + 1), np.arange(REACH + 1), indexing='ij'))
        s = SimpleNamespace(terrain=terrain[None], map=np.zeros(len(far), int), exits=np.full((len(far), 1), exits))
        chance = self.model.goal(torch.from_numpy(kill_inputs(s, np.zeros(len(far), bool), far, way)))[:, 0].sigmoid().numpy()
        return chance.reshape(REACH + 1, REACH + 1)


class Duel:
    """Values of all situations on one map. exits, wand: (x, y) of what has been seen; wand: None when it is in hand already.
    more: is there anything left to look at? The stairs may be there. sweeps: turns looked ahead. dark: without light, squares that
    have not been seen are no obstacle for a ray; elsewhere they would be in view if they were free."""

    def __init__(self, physics, terrain, ways, exits=(), wand=None, more=True, sweeps=SWEEPS, dark=False):
        self.physics, self.ways, self.sweeps, n = physics, ways, sweeps, len(ways.x)
        self.n, x, y = n, ways.x, ways.y
        self.next = ways.next                                                                    # [n, 8], n: blocked
        self.exits = np.array([i for i in (int(ways.index[b, a]) for a, b in exits) if i < n], int)
        self.wand = None if wand is None or ways.index[wand[1], wand[0]] == n else int(ways.index[wand[1], wand[0]])
        self.chance, goes = physics.habits.moves(terrain, ways)
        goes = np.where(goes < n, goes, np.arange(n)[:, None])                                   # not off the known map: it stays
        self.goes = goes + n * np.arange(n)[:, None, None]                                       # into a flat table [player, monster]
        dx, dy = x - x[:, None], y - y[:, None]                                                  # [player, monster] from the player to the monster
        far = np.maximum(np.abs(dx), np.abs(dy))
        close = np.where(far <= 1, 0, np.where(far == 2, np.where(ways.steps[:n, :n] == 2, 1, 2), np.where(far == 3, 2, 3)))
        self.alive = (1 - physics.death[close]).astype(np.float32)
        self.alive[np.arange(n), np.arange(n)] = 0
        # Zaps: only the direction of the monster is worth it, and only when it is in line.
        k = np.arange(1, REACH + 1)
        gx, gy = x[:, None, None] + MOVES[:, :1] * k, y[:, None, None] + MOVES[:, 1:] * k
        inside = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H)
        ground = np.where(inside, terrain[np.clip(gy, 0, H - 1), np.clip(gx, 0, W - 1)], UNKNOWN)
        blocked = (ground == WALL) | (ground == UNKNOWN) & (not dark)
        self.way = np.where(blocked.any(2), blocked.argmax(2), REACH)                            # [n, 8] free squares before the wall
        code = np.full((3, 3), 0)
        code[MOVES[:, 1] + 1, MOVES[:, 0] + 1] = np.arange(8)
        self.toward = code[np.sign(dy) + 1, np.sign(dx) + 1]                                     # [player, monster]
        line = ((dx == 0) | (dy == 0) | (np.abs(dx) == np.abs(dy))) & (far > 0) & (far <= REACH)
        way, diagonal = np.take_along_axis(self.way, self.toward, 1), (self.toward >= 4).astype(int)
        far = np.minimum(far, REACH)
        self.hit = np.where(line, physics.hit[far, way, diagonal], 0).astype(np.float32)
        self.safe = ((1 - physics.back[way, diagonal]) * (1 - PRICE) * (self.hit > LITTLE)).astype(np.float32)   # 0: not allowed
        wins = physics.wins(terrain, len(exits) > 0)
        ends = wins[far, way] if wins.max() > 0.3 else 0.
        if len(self.exits):
            steps = ways.steps[:n, :][:, self.exits].min(1).astype(float)
            rest = np.where(steps < 255, GAMMA ** steps, UNSEEN * 0.5)
        else:   # a level without stairs, where only the kill can win, or have they not been found?
            rest = np.full(n, UNSEEN if more or wins.max() <= 0.3 else 0.)
        self.rest = rest.astype(np.float32)                                                      # after the kill
        self.killed = (self.hit * (ends + (1 - ends) * rest[:, None])).astype(np.float32)        # [player, monster] a zap kills and the game is won later
        self.armed = self._solve()
        self.after_armed = self._after(self.armed)
        self.unarmed = self.after_unarmed = None

    def _after(self, value):
        """[n + 1, n] what it is worth to stand on a square when the monster's turn begins; row n: a wall. The stairs win only
        for somebody who survives that turn: the game looks at the screen after the monsters have moved."""
        out = np.zeros((self.n + 1, self.n), np.float32)
        out[:-1] = self.alive * np.einsum('pmk,pmk->pm', self.chance, value.ravel()[self.goes])
        return out

    def _solve(self, take=None):
        """[player, monster] values with the wand in hand (take=None), or without it (take: the value of picking it up)."""
        value = np.zeros((self.n, self.n), np.float32)
        value[self.exits] = 1
        for _ in range(self.sweeps):
            after = self._after(value)
            new = after[self.next].max(1)
            if take is None:
                new = np.maximum(new, self.safe * (self.killed + (1 - self.hit) * after[:-1]))
            elif self.wand is not None:
                new[self.wand] = np.maximum(new[self.wand], take)
            new *= GAMMA
            new[self.exits] = 1
            change = np.abs(new - value).max()
            value = new
            if change < CLOSE:
                break
        return value

    def without_wand(self):
        if self.unarmed is None:
            self.unarmed = self._solve(self.after_armed[self.wand] if self.wand is not None else 0.)
            self.after_unarmed = self._after(self.unarmed)
        return self.after_unarmed

    def sleeping(self, monster, armed):
        """[n + 1] what it is worth to stand on a square when the turn of a sleeping monster begins."""
        awake = self.after_armed[:, monster] if armed else self.without_wand()[:, monster]
        take = None if armed or self.wand is None else self.sleeping(monster, True)[self.wand]
        wakes, value, m = self.physics.wakes, np.zeros(self.n + 1, np.float32), monster
        value[self.exits] = 1
        for _ in range(2 * self.sweeps):
            after = (1 - wakes) * value + wakes * awake
            after[monster] = after[self.n] = 0
            new = np.append(after[self.next].max(1), 0)
            if armed:
                new[:-1] = np.maximum(new[:-1], self.safe[:, m] * (self.killed[:, m] + (1 - self.hit[:, m]) * after[:-1]))
            elif take is not None:
                new[self.wand] = max(new[self.wand], take)
            new *= GAMMA
            new[self.exits] = 1
            if np.abs(new - value).max() < CLOSE:
                break
            value = new
        return after

    def moves(self, player, monster, asleep, armed):
        """What every move is worth against one monster that sleeps with the chance `asleep`: [17] 8 steps, 8 zaps, picking up;
        and [8] the chance that a zap hits it. The danger of the ray for the player is not in it: see shots()."""
        after = self.after_armed[:, monster] if armed else self.without_wand()[:, monster]
        if asleep > 0.02:
            after = (1 - asleep) * after + asleep * self.sleeping(monster, armed)
        out, hit = np.zeros(17), np.zeros(8)
        out[:8] = after[self.next[player]]
        if armed:
            out[8:16] = after[player]                     # zaps at somebody else; this one comes closer
            toward, hit[self.toward[player, monster]] = self.toward[player, monster], self.hit[player, monster]
            out[8 + toward] = self.killed[player, monster] + (1 - hit[toward]) * after[player]
        elif player == self.wand:
            armed_after = self.after_armed[player, monster]
            if asleep > 0.02:
                armed_after = (1 - asleep) * armed_after + asleep * self.sleeping(monster, True)[player]
            out[16] = armed_after
        return out, hit

    def alone(self, player, armed):
        """[17] what the same moves are worth when there is no monster"""
        rest, square = np.append(self.rest, 0), np.append(self.next[player], [player] * 9)
        if armed or self.wand is None:
            return rest[square]
        steps = np.append(self.ways.steps[:self.n, self.wand], 255).astype(float)
        out = np.where(steps < 255, GAMMA ** steps, 0)[square] * rest[self.wand]
        out[16] = rest[player]
        return out

    def shots(self, player):
        """[8] the chance to survive one's own ray when it is fired at a monster, less the price of a zap"""
        return (1 - self.physics.back[self.way[player], np.arange(8) // 4]) * (1 - PRICE)
# // END GENAI
