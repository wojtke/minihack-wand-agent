"""The best play against a monster in the learned model: value iteration on a known map, and whole walks where not all is known.

Duel. Where the player stands, where the monster stands, and is the wand in hand? On our maps that are at most some 200,000
situations, few enough to work out the value of every one: the chance to win from there, a later win counting a little less.
Value iteration (Sutton and Barto, chapter 4.4) starts from 0 and looks one turn further ahead in every sweep. Nothing is
tried out by luck, so no plan looks good by luck; that is the difference to the imagined games of planning.py. And nobody
says how to fight: when to zap, when to step back and where to wait for the monster follows from what the networks of
screen_model.py have learned from the agent's own games: where the monster goes, whether a zap from this distance hits,
whether the ray comes back, how dangerous it is close to the monster, and whether the kill itself wins.

Lookout, Search. When a monster is out of sight or the wand has not been found, there are far too many situations: the
player's knowledge is part of them. Then whole walks are compared. The chances that a monster is on this or that square move
on turn by turn, as the network says, and as soon as something comes into view, Duel knows what that is worth. After every
real move everything is worked out again with what has been seen (this is called open-loop feedback control).

What is left out: with several monsters the chances against each of them are multiplied; squares that nobody has seen are
walls, also for the monster, except on the ways to places where the wand may be; the wand never gets empty.
"""
# // START GENAI — Claude, 25.12.2026
from types import SimpleNamespace

import numpy as np
import torch

from .screen_model import (MOVES, PATCH, REACH, UNKNOWN, WALL, H, W, at_least, harm_inputs, kill_inputs,
                           monster_inputs, ray_input, turn)

GAMMA = 0.998       # a win one turn later is worth so much less
SWEEPS = 100        # at most so many turns are looked ahead (more change nothing on our maps) ...
CLOSE = 1e-3        # ... or until nothing changes by more than this
SOME = 6            # a monster goes to one of its so many likeliest squares
UNSEEN = 0.9        # the monster is dead, but the stairs have not been found: worth so much
PRICE = 0.01        # a zap costs one of the few charges of the wand
LITTLE = 0.05       # a zap that hits less often is a zap at nobody: not allowed, not even to let a turn pass
MANY = 800          # squares: on a larger map the tables take too long, and only the part around the player counts


def way_code(far, near):
    """The way to the player as the network sees it (monster_inputs): the longer side, the shorter one and their difference."""
    return (np.minimum(far, 12) * 13 + np.minimum(near, 12)) * 6 + np.minimum(far - near, 5)


WAY = np.zeros(13 * 13 * 6, np.int64)               # most of these codes cannot occur; the others are numbered
WAYS = len(np.unique(way_code(*np.tril_indices(40))))
WAY[np.unique(way_code(*np.tril_indices(40)))] = np.arange(WAYS)
TURNED = np.stack([turn(np.array([dx]), np.array([dy]), PATCH)[0] for swap in (0, 1) for dx, dy in
                   ([(2, 1), (2, -1), (-2, 1), (-2, -1)] if not swap else [(1, 2), (1, -2), (-1, 2), (-1, -2)])])   # [8, 25, 2]


class Habits:
    """Where does the monster go? The network is asked once for every kind of surroundings and way to the player; the answers
    are kept, so a map that has grown by a few squares is quick."""
    KINDS, ANSWERS = 16384, 2_000_000     # with more surroundings or answers than this everything is forgotten: about 150 MB

    def __init__(self, network):
        self.network = network
        self.forget()

    def forget(self):
        self.kinds, self.count = {}, 0
        self.known = np.full((64, 8 * WAYS), -1, np.int32)       # [surroundings, way to the player] -> number of the answer, -1: not asked yet
        self.chance, self.square = np.zeros((1024, SOME), np.float32), np.zeros((1024, SOME), np.int8)

    def moves(self, terrain, ways):
        """(chance, next) [player, monster, SOME] for all pairs of floor squares; next: numbers of squares as in `ways`."""
        chance, x, y = self.after(terrain, ways.x[:, None], ways.y[:, None], ways.x[None], ways.y[None])
        return chance, ways.index[y, x]

    def after(self, terrain, px, py, mx, my):
        """(chance, x, y) [..., SOME]: the likeliest next squares of monsters on (mx, my) when the player is on (px, py)."""
        if len(self.kinds) > self.KINDS or self.count > self.ANSWERS:
            self.forget()
        wide = np.pad(terrain, 2, constant_values=UNKNOWN).astype(np.int8)
        around = np.stack([wide[my + 2 + dy, mx + 2 + dx] for dx, dy in PATCH], -1)
        kind = np.array([self.kinds.setdefault(row.tobytes(), len(self.kinds)) for row in around.reshape(-1, len(PATCH))], int).reshape(mx.shape)
        while len(self.kinds) > len(self.known):
            self.known = np.concatenate([self.known, np.full_like(self.known, -1)])
        dx, dy = px - mx, py - my                                            # from the monster to the player
        far, near = np.maximum(np.abs(dx), np.abs(dy)), np.minimum(np.abs(dx), np.abs(dy))
        side = 4 * (np.abs(dy) > np.abs(dx)) + 2 * (dx < 0) + (dy < 0)
        key = (np.broadcast_to(kind, far.shape) * 8 + side) * WAYS + WAY[way_code(far, near)]
        missing = self.known.ravel()[key] < 0
        fresh, where = np.unique(key[missing], return_index=True)
        if len(fresh):
            pairs = [v[missing][where] for v in np.broadcast_arrays(px, py, mx, my)]
            for first in range(0, len(fresh), 4096):
                part = slice(first, first + 4096)
                self._ask(terrain, *(v[part] for v in pairs), fresh[part])
        slot = self.known.ravel()[key]
        offset = TURNED[side[..., None], self.square[slot]]
        return self.chance[slot], np.clip(mx[..., None] + offset[..., 0], 0, W - 1), np.clip(my[..., None] + offset[..., 1], 0, H - 1)

    @torch.inference_mode()
    def _ask(self, terrain, px, py, mx, my, keys):
        one = np.ones((len(px), 1), int)
        s = SimpleNamespace(alive=one > 0, mx=mx[:, None], my=my[:, None], map=np.zeros(len(px), int), terrain=terrain[None], still=one)
        chance = self.network(torch.from_numpy(monster_inputs(s, px, py)[1])).softmax(1).numpy()
        best = np.argsort(-chance, 1, kind='stable')[:, :SOME]
        chance = np.take_along_axis(chance, best, 1)
        new = self.count + np.arange(len(keys))
        while self.count + len(keys) > len(self.chance):
            self.chance, self.square = np.concatenate([self.chance] * 2), np.concatenate([self.square] * 2)
        self.known.ravel()[keys], self.count = new, self.count + len(keys)
        self.chance[new], self.square[new] = chance / chance.sum(1, keepdims=True), best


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
        self.views, self.fetches, self.dreams = {}, {}, {}                                       # what Lookout and Search have worked out on this map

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

class Unseen:
    """Plans of a player who does not know exactly where the monsters are. The player takes the shortest ways; where every monster may
    be is a chance for every square, and with every turn all these chances move on. Nothing is drawn by luck."""

    def __init__(self, duel, monsters):
        """duel: a Duel; monsters: for each one the chances [n] that it is on a square and awake, and that it sleeps there."""
        self.duel, self.ways, self.paths, self.dreams = duel, duel.ways, {}, {}
        self.start = np.stack([awake for awake, _ in monsters]), np.stack([asleep for _, asleep in monsters])
        self.normal = np.maximum(duel.rest, 1e-6) ** (len(monsters) - 1)

    def path(self, a, b):
        """The squares on a shortest way from a to b, without a itself; None: there is no way."""
        key = a, b
        if key not in self.paths:
            out, steps = [], self.ways.steps[:, b]
            if steps[a] >= 255:
                out = None
            else:
                while a != b:
                    near = self.duel.next[a]
                    a = int(near[steps[near].argmin()])
                    out.append(a)
            self.paths[key] = out
        return self.paths[key]

    def _step(self, state, player):
        """The player has gone to this square, now the monsters move: the chances that they are where they are and the player lives."""
        awake, asleep = state
        woken = asleep * self.duel.physics.wakes
        asleep = asleep - woken
        asleep[:, player] = 0
        moves = (awake + woken) * self.duel.alive[player]
        n, goes, chance = self.duel.n, self.duel.goes[player] - self.duel.n * player, self.duel.chance[player]
        return np.stack([np.bincount(goes.ravel(), (chance * m[:, None]).ravel(), n) for m in moves]), asleep

    def _dream(self, asleep, square, armed=True):
        """For every monster: the chance that it sleeps, times what this square is worth then."""
        value = np.zeros(len(asleep))
        for i, m in zip(*np.nonzero(asleep > 1e-3)):
            if (m, armed) not in self.dreams:
                self.dreams[m, armed] = self.duel.sleeping(int(m), armed)
            value[i] += asleep[i, m] * self.dreams[m, armed][square]
        return value


class Lookout(Unseen):
    """The monsters are out of sight: where to go, and where to wait for them?

    Duel knows the answer for a monster on a known square. The average of its answers over all the squares where one may be is wrong:
    it is the play of somebody who will see the monster after the next move, and who therefore waits right behind the door. Here the
    player walks to a square close by and then goes to and fro there. When a monster comes into view, Duel says what that is worth:
    from this square, at this distance. The stairs win, and with the wand in view one plan is to fetch it."""
    TURNS = 16      # the player looks so many turns ahead ...
    WAIT = 0.8      # ... and if nothing has come by then, this is worth so much
    REACH = 8       # how far away a place to wait may be ...
    PLACES = 60     # ... and how many of them are tried

    def __init__(self, duel, monsters, sight):
        """sight(square) -> [n] which squares are in view from there"""
        super().__init__(duel, monsters)
        self.sight, self.last = sight, np.isin(np.arange(duel.n), duel.exits)
        self.beds = [(i, int(m)) for i, m in zip(*np.nonzero(self.start[1] > 1e-3))]      # (monster, square where it may sleep)

    def _view(self, squares):
        for square in squares:
            if square not in self.duel.views:
                self.duel.views[square] = self.sight(square)
        return np.stack([self.duel.views[square] for square in squares])

    def _look(self, awake, asleep, squares, armed):
        """Several players side by side; each one steps to its square, then the monsters move.
        awake, asleep [player, monster, square] -> what the monsters that come into view are worth [player, monster], and the chances
        of those that are still out of sight."""
        duel, (many, kinds, n) = self.duel, awake.shape
        woken = asleep * duel.physics.wakes
        asleep, moves = asleep - woken, (awake + woken) * duel.alive[squares][:, None]
        asleep[np.arange(many), :, squares] = 0
        goes = duel.goes[squares] - n * squares[:, None, None]                                       # [player, monster's square, SOME]
        flat = goes[:, None] + n * np.arange(many * kinds).reshape(many, kinds, 1, 1)
        awake = np.bincount(flat.ravel(), (duel.chance[squares][:, None] * moves[..., None]).ravel(), many * kinds * n).reshape(many, kinds, n)
        seen = self._view(squares.tolist())
        gain = np.einsum('pmn,pn->pm', awake, seen * (duel.armed if armed else duel.unarmed)[squares])
        for i, m in self.beds:
            if (m, armed) not in self.dreams:
                self.dreams[m, armed] = duel.sleeping(m, armed)
            gain[:, i] += asleep[:, i, m] * seen[:, m] * self.dreams[m, armed][squares]
        out = self.last[squares]                                                                     # on the stairs: whoever lives has won
        gain[out] = (awake + asleep)[out].sum(2)
        hidden = ~(seen | out[:, None])[:, None]
        return gain, awake * hidden, asleep * hidden

    def _walk(self, state, way, armed):
        """One player follows the squares of `way`."""
        gain, awake, asleep = np.zeros((1, len(state[0]))), state[0][None], state[1][None]
        for square in way:
            more, awake, asleep = self._look(awake, asleep, np.array([square]), armed)
            gain = gain + more
        return gain[0], (awake[0], asleep[0])

    def _wait(self, here, state, armed):
        """[(worth, first square)] for all places to wait close by, and the stairs"""
        n, steps = self.duel.n, self.ways.steps[here].astype(int)
        near = np.argsort(steps[:n], kind='stable')[:self.PLACES]
        near = near[steps[near] <= self.REACH]
        far, number = steps[near], np.full(n + 1, -1)
        number[near] = np.arange(len(near))
        beside = self.duel.next[near]
        closer = np.where(number[beside] >= 0, np.append(steps[:n], 999)[beside], 999).argmin(1)
        before = number[beside[np.arange(len(near)), closer]]                                        # the square before, on the way there
        first = near.copy()
        gain, awake = np.zeros((len(near), len(state[0]))), np.zeros((len(near),) + state[0].shape)
        asleep = awake.copy()
        awake[0], asleep[0] = state
        for step in range(1, int(far.max(initial=0)) + 1):
            now = np.nonzero(far == step)[0]
            back = before[now]
            more, awake[now], asleep[now] = self._look(awake[back], asleep[back], near[now], armed)
            gain[now] = gain[back] + more
            if step > 1:
                first[now] = first[back]
        out = []
        if len(near) > 1:
            for turn in range(self.TURNS):
                now = np.nonzero((far > 0) & (far + turn < self.TURNS))[0]
                if not len(now):
                    break
                more, awake[now], asleep[now] = self._look(awake[now], asleep[now], near[before[now] if turn % 2 == 0 else now], armed)
                gain[now] += more
            left = (awake + asleep).sum(2)
            worth = ((gain + left * self.WAIT).prod(1) / self.normal[near])[1:]
            out = [(float(v), int(square)) for v, square in zip(worth, first[1:])]
        for square in self.duel.exits:
            way = self.path(here, int(square))
            if way and len(way) > self.REACH:
                gain, left = self._walk(state, way, armed)
                out.append((float((gain + left[0].sum(1) + left[1].sum(1)).prod()) * GAMMA ** len(way), way[0]))
        return out

    def best(self, here, armed):
        """(what it is worth, the next square; `here` itself: pick up the wand) or None"""
        if armed:
            return max(self._wait(here, self.start, True), default=None)
        self.duel.without_wand()
        out, wand = self._wait(here, self.start, False), self.duel.wand
        way = None if wand is None else self.path(here, wand)
        if way is not None:
            gain, state = self._walk(self.start, way, False)
            more, taken = self._walk(state, [wand], True)                      # the turn in which it is picked up
            gain, rest = gain + more, taken[0].sum(1) + taken[1].sum(1)
            if rest.max() > 1e-3:                                              # still nobody in view: wait for them with the wand in hand
                later = max(self._wait(wand, tuple(v / np.maximum(rest, 1e-9)[:, None] for v in taken), True), default=(0.,))[0]
                gain = gain + rest * later ** (1 / len(rest))
            out.append((float(gain.prod() / self.normal[wand]) * GAMMA ** (len(way) + 1), way[0] if way else here))
        return max(out, default=None)


class Search(Unseen):
    """The wand has not been found and a monster is about: in which order should the player look into the places where it may lie?

    Every plan is a whole walk: to the closest place of the first room until that place is in view, on to the next one, and so on until
    nothing is left to look at. All the monsters' chances move on with it, turn by turn, as the model says. When a place comes into
    view, the wand lies there with the chance that the model gives this place; then the player fetches it and plays on as well as
    Duel says. So the worth of a plan is the chance to win with it, and the first step of the best one is taken. In the next turn, when
    more is known, everything is worked out again."""
    TURNS = 70       # a walk is not followed any longer than this ...
    LEFT = 0.3       # ... and what has not been looked at by then is worth so much to somebody who is still alive
    ROOMS = 8        # so many rooms (groups of places) are tried first and second; the rest follow, always the closest one next
    WIDE = 6         # places that see each other and are not farther apart than this belong to one room
    HABIT = 0.02     # the room chosen a move ago is kept unless another one is better by this

    def __init__(self, duel, monsters, places, sight):
        """places: [(square, the chance that the wand lies there)]; sight(square, squares) -> which of the squares are in view from there"""
        super().__init__(duel, monsters)
        self.places, self.mass = np.array([k for k, _ in places], int), np.array([c for _, c in places], float)
        self.sight, self.views, self.every = sight, {}, (1 << len(places)) - 1
        self.beds = [(i, int(m)) for i, m in zip(*np.nonzero(self.start[1] > 1e-3))]      # (monster, square where it may sleep)
        self.rooms, free = [], self.every                       # bits: which places belong together
        for k in np.argsort(-self.mass, kind='stable'):
            if free >> int(k) & 1:
                near = np.maximum(np.abs(self.ways.x[self.places] - self.ways.x[self.places[k]]),
                                  np.abs(self.ways.y[self.places] - self.ways.y[self.places[k]])) <= self.WIDE
                room = (self.bits(near) & self.view(int(self.places[k])) | 1 << int(k)) & free
                self.rooms.append(room)
                free &= ~room
        self.rooms.sort(key=lambda room: -self.share(room))

    @staticmethod
    def bits(flags):
        return sum(1 << i for i in np.nonzero(flags)[0].tolist())

    def numbers(self, bits):
        return [i for i in range(len(self.places)) if bits >> i & 1]

    def share(self, bits):
        return float(self.mass[self.numbers(bits)].sum())

    def view(self, square):
        """bits: the places in view from this square"""
        if square not in self.views:
            self.views[square] = self.bits(self.sight(square, self.places))
        return self.views[square]

    def walk(self, here, rooms, leave=False):
        """The walk that looks into these rooms first and then into the others: (its squares, {number of steps: bits of the places that
        come into view then}, bits of what is never seen, does it end on the stairs). leave: after these rooms go to the stairs."""
        squares, found, left, at, rooms = [], {}, self.every & ~self.view(here), here, list(rooms)
        if left != self.every:
            found[0] = self.every & ~left
        away = 0                                                # places that cannot be reached
        while left & ~away and len(squares) < self.TURNS:
            steps = self.ways.steps[at]
            while rooms and not left & ~away & rooms[0]:
                rooms.pop(0)
            if not rooms and leave:
                break
            goals = self.numbers(left & ~away & (rooms[0] if rooms else self.every))
            goal = min(goals, key=lambda k: steps[self.places[k]])
            way = self.path(at, int(self.places[goal]))
            if way is None:
                away |= 1 << goal
                continue
            for at in way or [at]:
                squares.append(at)
                new = left & self.view(at)
                if at == self.places[goal]:
                    new |= left & 1 << goal
                if new:
                    found[len(squares)], left = new, left & ~new
                if new >> goal & 1:
                    break
        if leave:
            ways = [w for w in (self.path(at, int(e)) for e in self.duel.exits) if w]
            if not ways:
                return None
            squares += min(ways, key=len)
        return squares, found, left, leave

    def fetch(self, square, goal):
        """[monster's square] what it is worth to stand here when the monsters' turn begins and then to go on to the wand on the square
        `goal`; the turns that pass are not counted in it"""
        known = self.duel.fetches
        if (square, goal) not in known:
            if square == goal:
                known[square, goal] = self.duel.after_armed[goal]
            else:
                n, step = self.duel.n, self.path(square, goal)[0]
                value = self.fetch(step, goal)
                known[square, goal] = self.duel.alive[step] * (self.duel.chance[step] * value[self.duel.goes[step] - n * step]).sum(1)
        return known[square, goal]

    def found(self, awake, asleep, square, goal):
        """The wand is seen on the square `goal`: what is that worth?"""
        far = int(self.ways.steps[square, goal])
        if far >= 255:      # seen across the water
            return 0.
        value, still = self.fetch(square, goal), (1 - self.duel.physics.wakes) ** far
        worth = awake @ value
        for (i, m), chance in zip(self.beds, asleep):
            if m not in self.duel.dreams:
                self.duel.dreams[m] = self.duel.sleeping(m, True)
            worth[i] += chance * (still * self.duel.dreams[m][goal] + (1 - still) * value[m])
        return float(worth.prod() / self.normal[goal]) * GAMMA ** (far + 1)

    def worth(self, walks):
        """[walks] the chance to win with each of them. What several walks have in common is worked out once."""
        duel, n = self.duel, self.duel.n
        total, node = np.zeros(len(walks)), np.zeros(len(walks), int)
        rest = [1. if walk[1].get(0) is None else 1 - self.share(walk[1][0]) for walk in walks]
        awake, asleep = self.start[0][None], np.array([[self.start[1][i, m] for i, m in self.beds]]).reshape(1, -1)
        for turn in range(1, self.TURNS + 40):
            new, parents, squares, finds = {}, [], [], []
            for c, (way, found, _, _) in enumerate(walks):
                if turn > len(way):
                    continue
                key = node[c], way[turn - 1]
                if key not in new:
                    new[key] = len(new)
                    parents.append(key[0]), squares.append(key[1]), finds.append(found.get(turn, 0))
            if not new:
                break
            squares = np.array(squares)
            awake, asleep = awake[parents], asleep[parents]
            for b, (i, m) in enumerate(self.beds):
                awake[:, i, m] += duel.physics.wakes * asleep[:, b]
                asleep[:, b] *= (1 - duel.physics.wakes) * (squares != m)
            c, i, m = np.nonzero(awake > 1e-5)
            g = squares[c]
            mass = awake[c, i, m] * duel.alive[g, m]
            to = (c * awake.shape[1] + i)[:, None] * n + duel.goes[g, m] - n * g[:, None]
            awake = np.bincount(to.ravel(), (duel.chance[g, m] * mass[:, None]).ravel(), awake.size).reshape(awake.shape).astype(float)
            gain = [sum(self.mass[k] * self.found(awake[j], asleep[j], int(squares[j]), int(self.places[k])) for k in self.numbers(bits)) if bits else 0.
                    for j, bits in enumerate(finds)]
            alive = None
            for c, (way, found, left, leave) in enumerate(walks):
                if turn > len(way):
                    continue
                node[c] = new[node[c], way[turn - 1]]
                total[c] += gain[node[c]] * GAMMA ** turn
                if turn in found:
                    rest[c] -= self.share(found[turn])
                if turn == len(way) and rest[c] > 1e-3:
                    if alive is None:
                        alive = awake.sum(2)
                        for b, (i, _) in enumerate(self.beds):
                            alive[:, i] += asleep[:, b]
                        alive = alive.prod(1)
                    total[c] += rest[c] * alive[node[c]] * GAMMA ** turn * (1. if leave else self.LEFT)
        return total

    def best(self, here, before=None):
        """(chance to win, bits of the room to look into or None for the stairs, the next square) from the square `here`;
        before: bits of the places that the player was going to look into a move ago. None: nothing can be reached."""
        rooms, walks = self.rooms[:self.ROOMS], []
        for a in rooms:
            walks += [((a, b), self.walk(here, (a, b))) for b in rooms if b != a] or [((a,), self.walk(here, (a,)))]
        if len(self.duel.exits):
            walks += [((), self.walk(here, (), True))] + [((a,), self.walk(here, (a,), True)) for a in rooms]
        walks = [(what, walk) for what, walk in walks if walk and walk[0]]
        if not walks:
            return None
        worth = self.worth([walk for _, walk in walks])
        kept = [self.HABIT * bool(before and what and what[0] & before) for what, _ in walks]
        top = int((worth + kept).argmax())
        what, walk = walks[top]
        self.tried = sorted(((float(v), what[0] if what else None, walk[0]) for v, (what, walk) in zip(worth, walks)), key=lambda t: -t[0])
        return float(worth[top]), what[0] if what else None, walk[0][0]
# // END GENAI
