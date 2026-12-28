"""A player that looks ahead: a trained agent with a learned model of the screen (screen_model.py).

There are three ways to use the same model:
    exact play      (copies=0, solve=1) the best one, see solver.py: the race to the wand and the fight are solved exactly, by
                    value iteration in the learned model (Duel). While monsters are out of sight, the chance that one is on a
                    square is followed for every square (Hidden), and whole walks are compared: where to wait for them (Lookout)
                    and in which order to look for the wand (Search; hunt=0 leaves that to the rules). Without a monster about,
                    rules look for the wand on the quickest way
    rules           (copies=0) the wand, the minotaur, the stairs: the order is written down, the model judges what is
                    uncertain, one turn ahead (Dream.guide)
    imagined games  (copies=4, horizon=30) the first version, see below

With imagined games the planner lists at a decision the plans that make sense on the screen it sees, imagines each of them
several times, compares the average results and starts the best one:
    agent   whatever the agent's own network would do
    rules   simple rules that use the learned model one turn ahead (Dream.guide)
    walk    go to a square: an object, the stairs, the edge of what has been seen, a few random squares
    step    one step in each direction (with a monster in view)
    zap     the wand in each direction (with the wand in hand and a monster in view)
Every plan then goes on by the rules (the first one as the agent; all of them with rules=0). Its score is the
imagined reward plus the agent's own estimate (critic) of the last imagined screen. This is the rollout algorithm of Sutton
and Barto (chapter 8.10) with plans instead of single actions: it starts from a player that is already
good and leaves its move only when another one clearly promises more.

Where the imagined games come from:
    a learned model of the screen (screen_model.py): the planner proper. It remembers monsters that went
           out of sight (Hidden); without that it feels safe behind every corner. While the wand (later the
           stairs) has not been found, every imagined game hides it in another likely place (Guesses);
           without that no imagined game finds anything new and exploring looks useless;
    real:  copies of the real game with new dice. They know the hidden part of the map and the true
           rules, so they are the ceiling for any model, not a fair player;
    rule:  no imagination: walk to the wand, and to the stairs after the kill, else the agent;
    none:  the agent alone, with the same way of breaking loops (see choose).

As a player for evaluate and the tools:
    plan:agent=runs/x/latest.npz,model=runs/models/x.npz,copies=0,solve=1
"""
# // START GENAI — Claude, 24.12.2026
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .features import MONSTER, OBJECT, PublicMemory, layout
from .native import KEYS
from .screen_model import (AWKWARD, CLOSED, DIRECTION, DOOR, FAR, FIRE, FLOOR, MOVES, NO_PROMPT, PICKUP, REACH, STAIRS, UNKNOWN, WALL,
                           WAND, WHICH_WAND, ZAP, H, W, Dream, Guesses, Places, Root, Scenes, ScreenModel, Tracker, Ways,
                           choose, door_moves, edge_of_known, follow, in_sight, is_dark, look_around, monsters_in_view, steps_to)
from .solver import LITTLE, MANY, SWEEPS, Duel, Lookout, Physics, Search

# What training pays besides the game's own reward; the agent's critic counts in these units.
REWARDS = dict(visit_bonus=0.01, bonus_cap=4.0, wand_bonus=0.5, death_penalty=1.0, kill_bonus=0.5, frozen_penalty=0.01, drop_penalty=0.05)
AGENT, RULES, WALK, STEP, SHOT = range(5)
KINDS = ('agent', 'rules', 'walk', 'step', 'zap')
SEARCH_HORIZON = 100   # steps looked ahead at most while the wand or the stairs have not been found
ASKED = np.array([NO_PROMPT, WHICH_WAND, DIRECTION])   # what the game asks before the three inputs of a zap
HIDING = MONSTER | OBJECT   # symbols that hide what is under them


class Plan:
    """field, shut: for walks the steps to the target from every square and the moves that are refused (Player.read_map)."""

    def __init__(self, kind, target=None, field=None, key=0, shut=None):
        self.kind, self.target, self.field, self.key, self.shut = kind, target, field, key, shut

    def __repr__(self):
        return KINDS[self.kind] + (f' to {self.target}' if self.kind == WALK else f' {KEYS[self.key]}' if self.kind > WALK else '')


class Execution:
    """Carries out plans, one per row of a game (real or imagined): actions() gives the next input of every row."""

    def __init__(self, plans, rows):
        self.kind = np.array([p.kind for p in plans])[rows]
        self.key = np.array([p.key for p in plans])[rows]
        self.which = np.asarray(rows)
        blank = np.full((H, W), FAR, np.int32)
        self.fields = np.stack([blank if p.field is None else p.field for p in plans])
        free = np.zeros((H, W, 8), bool)
        self.shut = np.stack([free if p.shut is None else p.shut for p in plans]) if any(p.shut is not None for p in plans) else None
        self.busy = self.kind >= WALK   # rows whose plan is not finished
        self.t = 0

    def keep(self, rows):
        self.kind, self.key, self.which, self.busy = self.kind[rows], self.key[rows], self.which[rows], self.busy[rows]

    def actions(self, s, own):
        """s: Scenes now; own: what the agent would do in every row."""
        out = own.copy()
        shot = self.busy & (self.kind == SHOT)
        if shot.any():
            # The wand is empty when the game does not ask for a direction; the third input would be a step towards the monster.
            self.busy &= ~shot | (s.mode == ASKED[self.t])
            shot &= self.busy
            out[shot] = self.key[shot] if self.t == 2 else (ZAP, FIRE)[self.t]
            if self.t == 2:
                self.busy &= ~shot
        single = self.busy & (self.kind == STEP)
        out[single] = self.key[single]
        self.busy &= ~single
        r = np.nonzero(self.busy & (self.kind == WALK) & (s.mode == NO_PROMPT))[0]
        if len(r):
            step, there, stuck = follow(s, r, self.fields[self.which[r]], shut=None if self.shut is None else self.shut[self.which[r]])
            item = s.object_at(s.x[:, None], s.y[:, None])[r, 0]
            out[r] = np.where(there, np.where(item, PICKUP, out[r]), np.where(stuck, out[r], step))
            self.busy[r[there | stuck]] = False
        self.t += 1
        return out


def imagine(game, plans, rows, horizon, gamma, rng, trace=None, rules=True):
    """Play every row of `game` by its plan and then by the rules (Dream.guide), or as the agent if that is the plan; copies
    of the real game and games with rules=False always go on as the agent. Returns the score of every row.
    horizon: steps to look ahead, one number or one per row. When the hidden wand has been taken and no monster is known
    the game ends: where the wand was the imagined map ends too, and the agent's critic knows what usually follows.
    trace: a list that gets (rows still going, their Scenes, the chance to be alive) after every step."""
    execution, horizon = Execution(plans, rows), np.broadcast_to(horizon, len(rows))
    score, total, discount, going = np.zeros(len(rows)), np.zeros(len(rows)), 1.0, np.arange(len(rows))
    if isinstance(game, Dream):
        game.aim(np.array([plan.target or (-1, -1) for plan in plans])[rows])
    for t in range(1, int(horizon.max()) + 1):
        visits = game.visits[np.arange(len(going)), game.s.y, game.s.x]
        own = choose(game.logits, visits, rng)
        if isinstance(game, Dream):
            execution.busy &= ~(game.fetching | game.looked)
            own = game.guide(own, ~execution.busy & (execution.kind != AGENT) & rules)
        total += discount * game.step(execution.actions(game.s, own))
        discount *= gamma
        if trace is not None:
            trace.append((going.copy(), game.s.take(np.arange(len(going))), game.weight.copy()))
        last = horizon[going] == t   # looked far enough: the rest is the agent's own estimate
        if isinstance(game, Dream):
            last |= game.taken & ~game.s.alive.any(1)
        if last.any() or game.over.sum() >= max(1, len(going) // 4):   # drop finished games now and then
            done = last | game.over
            score[going[done]] = (total + discount * game.weight * np.where(game.over, 0, game.values))[done]
            left = np.nonzero(~done)[0]
            if not len(left):
                break
            game.keep(left)
            execution.keep(left)
            going, total = going[left], total[left]
    return score


class RealCopy:
    """One copy of the real game, in a child process, with new dice; the interface of Dream for one row."""

    def __init__(self, policy, player, seed, rewards=REWARDS):
        self.policy, self.env, self.tracker = policy, player.env, player.tracker
        self.env.pay(**rewards)
        rng = np.random.default_rng(seed)
        self.env.native.unwrapped.nethack.set_current_seeds(int(rng.integers(2**31)), int(rng.integers(2**31)), False)
        self.state, self.logits, self.values = player.root.state, player.root.logits[None], player.root.values[None]
        self.over, self.weight = np.zeros(1, bool), np.ones(1)
        self._look()

    def _look(self):
        self.s = Scenes.of_screen(self.env.raw, self.env.memory, self.tracker)
        self.visits = self.env.memory.visits[None]

    def step(self, action):
        before = int(self.env.raw['blstats'][20])
        obs, reward, done, _ = self.env.step(int(action[0]))
        if done:
            self.over[0], self.weight[0] = True, 0.
            return np.array([reward])
        passed = int(self.env.raw['blstats'][20]) > before
        self.tracker.use(self.env.memory, PublicMemory.mode(self.env.raw), passed)
        self.tracker.update(monsters_in_view(self.env.raw), passed)
        with torch.inference_mode():
            logits, values, self.state = self.policy.step(torch.from_numpy(obs)[None], self.state)
        self.logits, self.values = logits.numpy(), values[:, 0].numpy()
        self._look()
        return np.array([reward])


class Hidden:
    """A monster that went out of sight alive: how likely is it on every square?

    Every turn these chances move on as the learned network says that monsters move; it is the same network that is asked about
    monsters in view. Squares that the player sees and that are empty drop out. A monster can also have gone where the player has
    never looked, so unknown squares that the model takes for floor count as well."""
    MEMORY = 40          # turns until it is forgotten
    SURPRISE = 0.1       # it does so often something else than the network says: a step in any direction, or none
    GUESSES = 24         # draws for the imagined games

    def __init__(self, place, still, awake=False, asleep=0.):
        """asleep: the chance that it sleeps, and then it is still where it was seen last."""
        self.last, self.awake, self.still, self.turns = place, awake, 1 if awake else max(1, still), 0
        self.asleep, self.belief = asleep, np.zeros((H, W))
        self.belief[place[1], place[0]] = 1 - asleep
        self.places = np.array([place] * self.GUESSES)

    def turn(self, scene, ground, entry, physics, dark, rng):
        """A turn has passed and the monster is not on the screen. ground: the map with the unknown squares that are probably floor
        as floor; entry [H, W, 2]: for these squares the known one that they are reached from. False: it can be nowhere."""
        self.turns += 1
        px, py, woken = scene.x[0], scene.y[0], self.asleep * physics.wakes
        self.asleep -= woken
        self.belief[self.last[1], self.last[0]] += woken
        free, new = ground == FLOOR, np.zeros((H, W))
        y, x = np.nonzero(self.belief > 1e-4)
        if len(x):
            chance, nx, ny = physics.habits.after(ground, px, py, x, y)
            stays = ~free[ny, nx]
            np.add.at(new, (np.where(stays, y[:, None], ny), np.where(stays, x[:, None], nx)), chance * self.belief[y, x][:, None])
            wide = np.pad(self.belief, 1)
            around = sum(wide[1 + dy:H + 1 + dy, 1 + dx:W + 1 + dx] for dx, dy in [(0, 0), *MOVES]) * free
            new = (1 - self.SURPRISE) * new + self.SURPRISE * around / max(around.sum(), 1e-9) * self.belief.sum()
        y, x = np.nonzero(free & (scene.terrain[0] == FLOOR))
        near = np.maximum(np.abs(x - px), np.abs(y - py)) <= 1
        seen = near if dark else near | in_sight(scene, np.zeros(len(x), int), x, y)
        new[y[seen], x[seen]] = 0
        if seen[(x == self.last[0]) & (y == self.last[1])].any():
            self.asleep = 0.
        if new.sum() + self.asleep < 1e-3:   # not where it should be: then anywhere out of sight that it can have reached
            unseen = free.copy()
            unseen[y[seen], x[seen]] = False
            ys, xs = np.nonzero(unseen)
            far = np.maximum(np.abs(xs - self.last[0]), np.abs(ys - self.last[1]))
            close = far <= max(1.25 * self.turns + 1, far.min(initial=99))
            if not close.any():
                return False
            new[ys[close], xs[close]] = 1
        total = new.sum() + self.asleep
        self.belief, self.asleep = new / total, self.asleep / total
        all_ = self.belief.copy()
        all_[self.last[1], self.last[0]] += self.asleep
        ys, xs = np.nonzero(all_)
        chance = np.cumsum(all_[ys, xs])
        pick = np.minimum(np.searchsorted(chance, (np.arange(self.GUESSES) + rng.random()) / self.GUESSES * chance[-1]), len(xs) - 1)
        self.places = entry[ys[pick], xs[pick]]
        return self.turns <= self.MEMORY

    def distance(self, x, y):
        ys, xs = np.nonzero(self.belief > 0.02)
        far = np.maximum(np.abs(xs - x), np.abs(ys - y)).min(initial=99)
        return int(min(far, max(abs(self.last[0] - x), abs(self.last[1] - y))) if self.asleep > 0.02 else far)


class Player:
    """One real game and what the planner remembers about it."""

    def __init__(self, env, state, rng=None):
        self.env, self.state, self.tracker = env, state, Tracker()
        self.rng = rng or np.random.default_rng(0)   # its own dice, so that a game does not depend on those played beside it
        self.time = self.execution = self.known = self.goal = self.ways = self.terrain = None
        self.hidden, self.kills = [], env.kills
        self.looked = np.zeros((H, W), bool)   # squares that have been in plain sight, see Places
        self.dark = False      # has the level places without light?
        self.scene = self.walk = self.shut = self.center = None   # walk, shut: the map for walking, see read_map
        self.doors, self.refused = np.zeros((H, W), bool), set()  # where doors are; (x, y, direction) of steps that the game refused
        self.push = False      # walk over traps and boulders? Only when there is no way round them
        self.age = 0   # moves since the last decision
        self.luck = None     # seed of the guesses where the hidden thing is, the same for the whole game
        self.peeking = False # is the walk under way one to look into the unknown?
        self.ruled = False   # do we play by the rules now?
        self.duel = None     # the best play on the known map (solver.py), and what it was worked out for
        self.duel_of, self.met = None, {}   # met: how often the same situation came up
        self.hunt = self.hunt_of = self.door = None   # the same for the search of the wand, and the entry that it goes to
        self.entry = None    # [H, W, 2] see Hidden.turn
        self.awake = False   # has a monster moved in this game? One that comes back into view is not asleep then
        # At the last move: the agent's own input, the output of its network, and was a plan followed?
        self.own = self.logits = self.value = self.planned = None

    def look(self, physics=None, rng=None):
        """Read the screen. With what a model has learned (solver.Physics) also follow the monsters that are out of sight."""
        raw = self.env.raw
        now = int(raw['blstats'][20])
        passed = self.time is not None and now > self.time
        before, moved = dict(zip(self.tracker.monsters, self.tracker.codes(self.tracker.monsters))), self.tracker.awake
        places = monsters_in_view(raw)
        if self.time is not None:
            self.tracker.use(self.env.memory, PublicMemory.mode(raw), passed)
        match = self.tracker.update(places, passed)
        self.awake |= any(old != new for old, new in match.items())
        self.time, last = now, self.scene
        self.scene = Scenes.of_screen(raw, self.env.memory, self.tracker)
        self.read_map(raw, last, passed)
        if physics is not None and self.missing() is not None:
            if not self.dark and is_dark(raw['glyphs'], int(self.scene.x[0]), int(self.scene.y[0])):
                self.dark, been = True, np.pad(self.env.memory.visits > 0, 1)   # until now only what was next to us is sure
                self.looked = np.any([been[1 + dy:H + 1 + dy, 1 + dx:W + 1 + dx] for dx, dy in MOVES], 0)
            look_around(self.looked, self.scene, raw['glyphs'] if self.dark else None)
        if physics is None or not passed:
            return
        for place in set(places) - set(match.values()):   # a monster that comes into view is one that we had lost
            near = [h.distance(*place) for h in self.hidden]
            if near and min(near) <= 6 and self.hidden.pop(int(np.argmin(near))).awake:
                self.tracker.awake.add(place)
        gone = {place: still for place, still in before.items() if place not in match}
        if self.env.kills > self.kills:   # somebody is not out of sight but dead: those in the line of the zap if we can tell
            self.kills = self.env.kills
            hit = [place for place in gone if self._in_the_ray(*place)]
            for place in hit:
                del gone[place]
            if hit:
                pass
            elif gone:
                del gone[min(gone, key=lambda place: self._off_line(*place))]
            elif self.hidden:
                self.hidden.remove(min(self.hidden, key=lambda h: h.distance(int(self.scene.x[0]), int(self.scene.y[0]))))
        self.hidden += [Hidden(place, still, place in moved, self.sleeps(place in moved, still, physics)) for place, still in gone.items()]
        if self.hidden:
            ground, self.entry = self.scene.terrain[0].copy(), np.stack(np.meshgrid(np.arange(W), np.arange(H)), -1)
            places = Places(self.walk, self.looked)
            if len(places):   # they can also be where we have never looked
                floor = physics.model.floor_chance(places) > 0.5
                ground[places.y[floor], places.x[floor]] = FLOOR
                self.entry[places.y, places.x] = places.entry
            self.hidden = [h for h in self.hidden if h.turn(self.scene, ground, self.entry, physics, self.dark, rng)]

    def sleeps(self, moved, still, physics):
        """The chance that a monster sleeps that has not moved for `still` turns; moved: it has moved before."""
        return 0. if moved or self.awake and still == 0 else float(physics.asleep[still])

    def _in_the_ray(self, x, y):
        """Was the last input the direction of a zap, and is this square on the way of the ray?"""
        memory = self.env.memory
        if memory.previous_mode != DIRECTION or memory.previous_action is None or memory.previous_action > 7:
            return False
        dx, dy = x - int(self.scene.x[0]), y - int(self.scene.y[0])
        far = max(abs(dx), abs(dy))
        return 0 < far <= REACH and (dx, dy) == tuple(far * MOVES[memory.previous_action])

    def _off_line(self, x, y):
        """How well a ray from the player can have hit this square: first the squares in line, then the closest."""
        dx, dy = abs(x - int(self.scene.x[0])), abs(y - int(self.scene.y[0]))
        return min(dx, dy, abs(dx - dy)) > 0, max(dx, dy)

    def missing(self):
        """What has to be looked for next: the wand; with the wand in hand the stairs (a monster guards them, which
        the imagined way there does not show); or None."""
        s = self.scene
        if not s.wand[0]:
            return None if (s.present & s.is_wand)[0].any() else WAND
        return None if s.exits[0].any() else STAIRS

    def read_map(self, raw, last, passed):
        """The map for walking, which is not quite what the player sees (scene.terrain): a closed door opens when somebody walks
        into it; traps and boulders are in the way as long as there is a way round them; nobody goes through a door
        diagonally; and a step that the game has refused once it will refuse again, whatever the reason is.
        last: the scene before the last input, passed: has that input taken time?"""
        glyphs, s, memory = raw['glyphs'], self.scene, self.env.memory
        here, key = (int(s.x[0]), int(s.y[0])), memory.previous_action
        self.doors = np.where(HIDING[glyphs], self.doors, DOOR[glyphs]) if DOOR[glyphs].any() or self.doors.any() else self.doors
        if last is not None and not passed and key is not None and key < 8 and last.mode[0] == s.mode[0] == NO_PROMPT and here == (int(last.x[0]), int(last.y[0])):
            x, y = here + MOVES[key]
            if 0 <= x < W and 0 <= y < H and self.walk[y, x] == FLOOR and not any(((v.mx == x) & (v.my == y) & v.alive).any() for v in (last, s)):
                self.refused.add((*here, key))
        self.shut, awkward = door_moves(self.doors, self.refused), AWKWARD[glyphs]
        self.walk = s.terrain[0]
        if awkward.any() or CLOSED[glyphs].any():
            self.walk = np.where(CLOSED[glyphs] | awkward & self.push, FLOOR, np.where(awkward, WALL, s.terrain[0])).astype(np.int8)
            self.walk[here[1], here[0]] = FLOOR
            if awkward.any() and not self.push and self.no_way():
                self.push = True
                self.read_map(raw, None, passed)

    def reach(self):
        """Steps from here to every square."""
        return steps_to(self.walk, (int(self.scene.x[0]), int(self.scene.y[0])), self.shut)

    def no_way(self):
        """Is there no way to anything that we want: the wand, then the stairs, or a place where they may be?"""
        s, reach = self.scene, self.reach()
        there, x, y = (s.exits, s.ex, s.ey) if s.wand[0] else (s.present & s.is_wand, s.ox, s.oy)
        if (reach[y[there], x[there]] < FAR).any():
            return False
        places = Places(self.walk, self.looked) if self.missing() is not None else ()
        return not len(places) or not (reach[places.entry[:, 1], places.entry[:, 0]] < FAR).any()

    def known_ways(self):
        """Ways on the map for walking; on a large map only its part around the player."""
        walk = self.walk
        if np.count_nonzero(walk == FLOOR) > MANY:
            here = int(self.scene.x[0]), int(self.scene.y[0])
            if self.center is None or max(abs(here[0] - self.center[0]), abs(here[1] - self.center[1])) > 3:
                self.center = here
            steps = steps_to(walk, self.center, self.shut)
            if steps[here[1], here[0]] > 6:
                self.center, steps = here, self.reach()
            walk = np.where((walk == FLOOR) & (steps >= np.sort(steps[walk == FLOOR])[MANY // 2]), WALL, walk).astype(np.int8)
        if self.ways is None or not np.array_equal(self.terrain, walk) or not np.array_equal(self.ways.shut, self.shut):
            self.terrain, self.ways = walk, Ways(walk, self.shut)
        return self.ways

    def threat(self):
        """A monster in view, or one out of sight that may be here soon."""
        s = self.scene
        return bool(s.alive[0].any()) or any(h.distance(int(s.x[0]), int(s.y[0])) <= 10 for h in self.hidden)

    def overruled(self):
        """Something else was played than the planner said (apprentice.py). A walk goes on from here; the rest is decided anew."""
        if self.execution is not None and self.execution.kind[0] != WALK:
            self.execution, self.goal, self.age = None, None, 10 ** 6

    def walking(self):
        return self.execution is not None and bool(self.execution.busy[0]) and self.execution.kind[0] == WALK

    def shooting(self):
        """Is a zap under way? No longer when the game does not ask what it has to ask: then the wand is empty."""
        e = self.execution
        return e is not None and bool(e.busy[0]) and e.kind[0] == SHOT and self.scene.mode[0] == ASKED[e.t]


class PlanningAgent:
    """Plays with a trained network and a planner. act() is the interface of agents.py for one game (bind(env)
    gives it the screen); play() plays many games side by side, which is much faster: their imagined games
    share one batch."""

    def __init__(self, policy, source='none', copies=4, horizon=60, every=8, squares=3, margin=0.02, doubt=1.0, search=12, again=12, gamma=0.99,
                 parallel=2, width=8, safe=0, solve=0, hunt=1, sweeps=SWEEPS, rules=1, rewards=REWARDS, seed=0):
        if policy.meta['n_actions'] != 11:
            raise ValueError('Planning needs an agent with the 11 native inputs')
        self.policy, self.source = policy, source   # source: a ScreenModel, 'real', 'rule' or 'none'
        self.pace = source.pace.numpy() if isinstance(source, ScreenModel) else None
        self.physics, self.solving = Physics(source) if isinstance(source, ScreenModel) else None, bool(solve)   # solve=1: exact play against known monsters
        self.sweeps = sweeps       # turns that the exact play looks ahead
        self.hunting = bool(hunt)  # solve=1: mind the monsters while looking for the wand as well (solver.Search)
        self.copies, self.horizon, self.every = copies, horizon, every   # copies=0: no imagined games, only the rules (and the exact play)
        self.squares, self.margin, self.doubt, self.gamma, self.parallel, self.width = squares, margin, doubt, gamma, parallel, width
        self.search = search   # copies per plan while the wand has not been found, each with its own guess of the place; 0: no guesses
        self.again = again     # more copies for the best few plans, when luck matters; 0: no second round
        self.rewards = rewards # of the agent's training, for copies of the real game
        self.safe = safe       # 1: on a map that the planner cannot handle, play on as the agent and count it (totals['failed'])
        self.rules = bool(rules)   # False: imagined games go on as the agent after the plan, nothing is told about how to play
        if not copies and not self.rules:
            raise ValueError('Without looking ahead (copies=0) only the rules are left to play by')
        self.macro = False
        self.on_item, self.text = layout(policy.meta['obs_dim'])
        self.seed, self.rng = seed, np.random.default_rng(seed)   # rng: for the imagined games; every real game has its own dice
        self.watch = None      # called after every decision with everything that was imagined (tools/show_decision.py)
        self.totals = dict(moves=0, decisions=0, changed=0, failed=0, imagined=0, seconds=0.0)

    # --- one game ---

    def bind(self, env):
        self.player = Player(env, self.policy.initial_state(1), self.rng.spawn(1)[0])

    def reset(self):
        self.player = None   # bind() starts the next game

    def act(self, obs):
        return self.moves([self.player], [obs])[0]

    # --- several games side by side ---

    def play(self, level, seeds, **options):
        """One game per seed; returns the final metrics of every game, in the order of the seeds."""
        from .env import AgentEnv
        from .evaluate import outcome
        seeds, results = list(seeds), {}
        envs = [AgentEnv(level, on_item=self.on_item, text=self.text, **options) for _ in range(min(self.width, len(seeds)))]
        waiting, games = list(enumerate(seeds)), []
        try:
            for env in envs:
                games.append(self._start(env, *waiting.pop(0)))
            while games:
                for game, action in zip(list(games), self.moves([g[0] for g in games], [g[1] for g in games])):
                    player, _, i = game
                    game[1], _, done, metrics = player.env.step(action)
                    if done:
                        results[i] = outcome(player.env, seeds[i], metrics)
                        games.remove(game)
                        if waiting:
                            games.append(self._start(player.env, *waiting.pop(0)))
        finally:
            for env in envs:
                env.close()
        return [results[i] for i in range(len(seeds))]

    def _start(self, env, i, seed):
        obs = env.reset(seed)
        return [Player(env, self.policy.initial_state(1), np.random.default_rng([self.seed, seed])), obs, i]

    def moves(self, players, observations):
        """The next input of every game."""
        state = None
        if self.policy.recurrent:
            state = tuple(torch.cat([p.state[k] for p in players], 1) for k in (0, 1))
        with torch.inference_mode():
            logits, values, state = self.policy.step(torch.from_numpy(np.stack(observations)), state)
        logits, values, start = logits.numpy(), values[:, 0].numpy(), time.perf_counter()
        thinking, ruled = [], []
        for i, p in enumerate(players):
            p.state = None if state is None else tuple(v[:, i:i + 1] for v in state)
            p.own, p.logits, p.value = int(logits[i].argmax()), logits[i], values[i]
            what = self._try(self._read, p)
            if what is None:   # an error: the agent goes on alone
                p.execution, p.ruled = None, False
            elif what in (AGENT, RULES) and self._try(self.prepare, p, logits[i], values[i]):
                (thinking if what == AGENT else ruled).append(p)
        if thinking:
            best = self._try(self.think, thinking)
            if not best:   # find out which game it was; it goes on as the agent
                best = [(self._try(self.think, [p]) or [Plan(AGENT)])[0] for p in thinking]
            for p, plan in zip(thinking, best):
                p.execution, p.goal, p.age = Execution([plan], np.zeros(1, int)), plan.target, 0
                p.peeking = plan.kind == WALK and p.root.guesses is not None and plan.target in p.root.guesses.entries()
                p.ruled = plan.kind == RULES
                self.totals['decisions'] += 1
                self.totals['changed'] += plan.kind != AGENT
            ruled += [p for p in thinking if p.ruled]
        for p in ruled:
            p.execution = Execution([self._try(self.solved, p) or self._try(self.searched, p) or self._try(self.by_rules, p) or Plan(AGENT)], np.zeros(1, int))
        actions = []
        for p in players:
            p.age += 1
            p.planned = p.execution is not None and bool(p.execution.busy[0])
            action = self._try(p.execution.actions, p.scene, np.array([p.own])) if p.execution else None
            actions.append(p.own if action is None else int(action[0]))
        self.totals['moves'] += len(players)
        self.totals['seconds'] += time.perf_counter() - start
        return actions

    def _read(self, p):
        """The new screen. Returns AGENT: time to look for a plan, RULES: the next move by the rules, or STEP: just go on."""
        p.look(self.physics, p.rng)
        p.own = int(choose(p.logits[None], p.env.memory.visits[p.scene.y, p.scene.x], p.rng)[0])
        if self.source == 'none':
            return STEP
        if self._time_to_think(p):
            return AGENT
        return RULES if p.ruled and p.scene.mode[0] == NO_PROMPT and not p.shooting() else STEP

    def prepare(self, p, logits, value):
        """Everything known now, from which the imagined games start."""
        guesses = self.guesses(p)
        p.root = Root(p.scene, p.env.raw, p.env.memory, p.env.elapsed, p.state, logits, value, p.hidden, guesses, p.env.kills > 0, p.walk, p.shut)
        if p.peeking and (guesses is None or p.goal not in guesses.entries()):   # there is nothing left to see
            p.execution, p.goal, p.peeking = None, None, False
        return p.root

    def _try(self, job, *args):
        """The result of job(*args); with safe=1 an error is counted and the result is None."""
        try:
            return job(*args)
        except Exception:
            if not self.safe:
                raise
            self.totals['failed'] += 1

    def _time_to_think(self, p):
        """With a monster in view or close before every move; otherwise when something new is on screen, the plan
        is finished, or every few moves."""
        s = p.scene
        known = (int(s.alive.sum()), int(s.present.sum()), int(s.exits.sum()), bool(s.wand[0]))
        new, p.known = known != p.known, known
        if s.mode[0] != NO_PROMPT or p.shooting():
            return False
        if self.source == 'rule' or new or p.threat() and self.copies or p.age >= self.every:
            return True
        return p.goal is not None and not p.execution.busy[0]

    # --- decisions ---

    def guesses(self, p):
        """Where the wand may be, when it has not been found and there are places left to look at; later the same for
        the stairs, unless a monster has to be dealt with first."""
        what = p.missing() if self.pace is not None and self.search else None
        if what is None or what == STAIRS and p.threat():
            return None
        places = Places(p.walk, p.looked)
        if not len(places):
            return None
        reach = p.reach()
        steps = reach[places.entry[:, 1], places.entry[:, 0]]
        chance = self.source.place_chance(places) * (steps < FAR)
        if not chance.sum():
            return None
        # The same draws at every decision of a game: new ones each time would send the player to and fro.
        if p.luck is None:
            p.luck = int(p.rng.integers(2**31))
        return Guesses(what, places, chance, p.known_ways(), self.search + self.again, np.random.default_rng(p.luck), self.search, p.shut)

    def rule(self, p):
        """Walk to a wand in view, or to the stairs once a monster was killed; else the agent."""
        s = p.scene
        if not s.wand[0]:
            goals = [(int(a), int(b)) for a, b, on, wand in zip(s.ox[0], s.oy[0], s.present[0], s.is_wand[0]) if on and wand]
        else:
            goals = [(int(a), int(b)) for a, b, on in zip(s.ex[0], s.ey[0], s.exits[0]) if on and p.env.kills]
        reach = p.reach()
        goals = [g for g in goals if reach[g[1], g[0]] < FAR]
        if not goals:
            return Plan(AGENT)
        goal = min(goals, key=lambda g: reach[g[1], g[0]])
        return Plan(WALK, goal, steps_to(p.walk, goal, p.shut), shut=p.shut)

    def solved(self, p):
        """The best move against the monsters that are known, on the known map (solver.py). None: there are none, the wand has
        to be found first, or nothing helps."""
        s, ways = p.scene, p.known_ways()
        x, y, n = int(s.x[0]), int(s.y[0]), len(ways.x)
        here, armed = int(ways.index[y, x]), bool(s.wand[0]) and not s.empty[0]
        wands = [(int(a), int(b)) for a, b, on, wand in zip(s.ox[0], s.oy[0], s.present[0], s.is_wand[0]) if on and wand and not s.wand[0]]
        if not self.solving or not (s.alive[0].any() or p.hidden) or here == n or n > MANY or not s.wand[0] and not wands:
            return None
        exits = tuple((int(a), int(b)) for a, b, on in zip(s.ex[0], s.ey[0], s.exits[0]) if on)
        what = ways, exits, wands[0] if wands else None, not exits and len(Places(p.walk, p.looked)) > 0, self.sweeps, p.dark
        if p.duel is None or p.duel_of[0] is not ways or p.duel_of[1:] != what[1:]:
            p.duel, p.duel_of = Duel(self.physics, s.terrain[0], *what), what
        worth, target = [], np.zeros(8)
        known = self.monsters(p, ways)
        if known and not s.alive[0].any():
            return self.watched(p, known, here, armed)
        for squares, share, asleep in known:
            each = [p.duel.moves(here, int(m), float(a), armed) for m, a in zip(squares, asleep)]
            worth.append(sum(k * moves for k, (moves, _) in zip(share, each)))
            target += sum(k * hit for k, (_, hit) in zip(share, each))
        if not worth:
            return None
        total = np.prod(worth, 0) / np.maximum(p.duel.alone(here, armed), 1e-6) ** (len(worth) - 1)
        total[8:16] *= p.duel.shots(here) * (target > LITTLE)
        p.worth, best = total, int(total.argmax())
        if total[best] < 0.01:
            return None
        if best < 8:   # to and fro in the same situation: something is not as the model thinks
            situation = here, armed, tuple(sorted(int(squares[0]) for squares, _, _ in known))
            p.met[situation] = p.met.get(situation, 0) + 1
            return Plan(STEP, key=best) if p.met[situation] <= 3 else None
        return Plan(SHOT, key=best - 8) if best < 16 else Plan(WALK, (x, y), steps_to(s.terrain[0], (x, y)))

    def monsters(self, p, ways):
        """What is known of every monster: [(squares where it may be, their shares, the chances that it sleeps there)]"""
        s, n, out = p.scene, len(ways.x), []
        for x, y, on, still in zip(s.mx[0], s.my[0], s.alive[0], s.still[0]):
            if on and ways.index[y, x] < n:
                asleep = p.sleeps((int(x), int(y)) in p.tracker.awake, int(still), self.physics)
                out.append((np.array([ways.index[y, x]]), np.ones(1), np.array([asleep])))
        for h in p.hidden:
            y, x = np.nonzero(h.belief)
            here = ways.index[y, x]
            here = np.where(here < n, here, ways.index[p.entry[y, x, 1], p.entry[y, x, 0]])   # behind an entry counts as standing in it
            awake, asleep = np.bincount(here, h.belief[y, x], n + 1)[:n], np.zeros(n)
            last = ways.index[h.last[1], h.last[0]]
            if last < n:
                asleep[last] = h.asleep
            share = awake + asleep
            squares = np.nonzero(share > 0.02 * share.max())[0]
            if len(squares):
                share = share[squares]
                out.append((squares, share / share.sum(), asleep[squares] / share))
        return out

    @staticmethod
    def spread(known, n):
        """The same as chances for every one of the n squares: [(awake there, asleep there)]"""
        return [(np.bincount(squares, share * (1 - asleep), n), np.bincount(squares, share * asleep, n)) for squares, share, asleep in known]

    @staticmethod
    def sight(ways, terrain, dark):
        """A function: which of the squares are in view from this one? (numbers of `ways`; targets=None: all of them)"""
        def view(square, targets=slice(None)):
            x, y, tx, ty = ways.x[square], ways.y[square], ways.x[targets], ways.y[targets]
            if dark:
                return np.maximum(np.abs(tx - x), np.abs(ty - y)) <= 1
            eye = SimpleNamespace(x=np.array([x]), y=np.array([y]), map=np.zeros(1, int), terrain=terrain[None])
            return in_sight(eye, np.zeros(len(tx), int), tx, ty)
        return view

    def watched(self, p, known, here, armed):
        """The next step while no monster is in view, but some are known to be about (solver.Lookout)."""
        s, ways = p.scene, p.duel.ways
        best = Lookout(p.duel, self.spread(known, len(ways.x)), self.sight(ways, s.terrain[0], p.dark)).best(here, armed)
        if best is None or best[0] < 0.01:
            return None
        p.worth, square = best
        situation = here, armed, 'nobody in view'
        p.met[situation] = p.met.get(situation, 0) + 1
        if p.met[situation] > 3:      # the longer nothing comes, the less there is to wait for: let us go on
            return None
        if square == here:
            x, y = int(s.x[0]), int(s.y[0])
            return Plan(WALK, (x, y), steps_to(s.terrain[0], (x, y)))
        return Plan(STEP, key=int(np.nonzero(p.duel.next[here] == square)[0][0]))

    def searched(self, p):
        """The next step of the search for the wand when a monster is about (solver.Search). None: there is no danger, and the
        quickest order is the best one (Guesses.order), or nothing can be reached."""
        s, guesses = p.scene, p.root.guesses
        if not self.solving or not self.hunting or guesses is None or guesses.what != WAND or not (s.alive[0].any() or p.hidden):
            return None
        exits = tuple((int(a), int(b)) for a, b, on in zip(s.ex[0], s.ey[0], s.exits[0]) if on)
        # Blocks of 3 x 3 squares: the likeliest one of each stands for all.
        places, chance = guesses.places, guesses.chance / guesses.chance.sum()
        block, which = np.unique(places.y // 3 * W + places.x // 3, return_inverse=True)
        mass, order = np.bincount(which.ravel(), chance), np.argsort(-chance, kind='stable')
        picks = order[np.unique(which.ravel()[order], return_index=True)[1]]
        picks, mass = picks[mass > 0.005], mass[mass > 0.005]
        if not len(picks):
            return None
        walk = places.carve(picks)
        if np.count_nonzero(walk == FLOOR) > MANY // 2:
            return None
        if p.hunt is None or p.hunt_of[1] != exits or not np.array_equal(p.hunt_of[0], walk):
            ground = np.where((walk == FLOOR) & (s.terrain[0] == UNKNOWN), FLOOR, s.terrain[0])
            p.hunt, p.hunt_of = Duel(self.physics, ground, Ways(walk, p.shut), exits, None, True, self.sweeps, p.dark), (walk, exits)
        ways, here = p.hunt.ways, int(p.hunt.ways.index[s.y[0], s.x[0]])
        monsters = self.monsters(p, ways)
        if not monsters or here == len(ways.x):
            return None
        view = s.terrain[0].copy()                     # what the player will see from there: also squares that are probably floor are free
        likely = self.physics.model.floor_chance(places) > 0.5
        view[places.y[likely], places.x[likely]] = FLOOR
        view[(walk == FLOOR) & (view == UNKNOWN)] = FLOOR
        squares = ways.index[places.y[picks], places.x[picks]]
        search = Search(p.hunt, self.spread(monsters, len(ways.x)), list(zip(squares.tolist(), (mass / mass.sum()).tolist())), self.sight(ways, view, p.dark))
        before = None if p.door is None else search.bits(np.maximum(np.abs(places.x[picks] - p.door[0]), np.abs(places.y[picks] - p.door[1])) <= 2)
        best = search.best(here, before)
        if best is None or best[0] <= 0:
            return None
        value, room, square = best
        if room is None:
            p.door = None
        else:
            goal = picks[max(search.numbers(room), key=lambda k: mass[k])]
            p.door = int(places.x[goal]), int(places.y[goal])
        self.totals['searched'] = self.totals.get('searched', 0) + 1
        return Plan(STEP, key=int(np.nonzero(p.hunt.next[here] == square)[0][0]))

    def by_rules(self, p):
        """The next move by the rules (Dream.guide), as a plan."""
        x, y = int(p.scene.x[0]), int(p.scene.y[0])
        if not p.scene.wand[0] and p.root.guesses is None and p.root.wand_way[y, x] >= FAR and p.root.exit_way[y, x] < FAR:
            return Plan(WALK, field=p.root.exit_way, shut=p.shut)   # there is no wand to be had; perhaps we get past the monsters
        game, none = Dream(self.source, self.policy, [p.root], np.zeros(1, int), p.rng), -1
        key = int(game.guide(np.array([none]), np.ones(1, bool))[0])
        if game.aiming[0]:
            return Plan(SHOT, key=int(game._fight(np.zeros(1, int))[1][0]))
        if key != none:
            return Plan(STEP, key=key)
        key = int(game.guide(np.array([p.own]), np.ones(1, bool))[0])   # no rule says what to do; the agent, but it does not zap at nothing
        return Plan(AGENT) if key == p.own else Plan(STEP, key=key)

    def plans(self, p):
        """The plans worth imagining on this screen; the first one is always "as the agent"."""
        s = p.scene
        x, y, terrain, reach = int(s.x[0]), int(s.y[0]), p.walk, p.reach()
        monsters = [(int(a), int(b)) for a, b, on in zip(s.mx[0], s.my[0], s.alive[0]) if on]
        objects = [(int(a), int(b)) for a, b, on in zip(s.ox[0], s.oy[0], s.present[0]) if on][:4]
        exits = [(int(a), int(b)) for a, b, on in zip(s.ex[0], s.ey[0], s.exits[0]) if on]
        targets = [t for t in objects if reach[t[1], t[0]] < FAR] + [t for t in exits if 0 < reach[t[1], t[0]] < FAR]
        # The edge of what has been seen, a few places far from each other.
        ys, xs = np.nonzero(edge_of_known(terrain, p.env.memory.visits) & (reach < FAR) & (reach > 0))
        far_apart = []
        for i in np.argsort(reach[ys, xs], kind='stable'):
            c = int(xs[i]), int(ys[i])
            if all(max(abs(c[0] - o[0]), abs(c[1] - o[1])) > 3 for o in far_apart):
                far_apart.append(c)
            if len(far_apart) == self.squares:
                break
        targets += far_apart if p.root.guesses is None else p.root.guesses.entries()
        ys, xs = np.nonzero((reach > 1) & (reach <= 20))
        if len(xs):
            pick = p.rng.choice(len(xs), min(self.squares, len(xs)), replace=False)
            targets += [(int(xs[i]), int(ys[i])) for i in pick]
        if p.walking() and p.goal is not None:   # None: the rules walk by a map of steps (by_rules)
            targets.append(p.goal)   # what we are doing now
        out = [Plan(AGENT)] + [Plan(RULES)] * (isinstance(self.source, ScreenModel) and self.rules)
        out += [Plan(WALK, t, steps_to(terrain, t, p.shut), shut=p.shut) for t in dict.fromkeys(targets) if t not in monsters]
        if p.threat():
            for key, (dx, dy) in enumerate(MOVES):
                if reach[min(max(y + dy, 0), H - 1), min(max(x + dx, 0), W - 1)] == 1 and (x + dx, y + dy) not in monsters:
                    out.append(Plan(STEP, key=key))
                if s.wand[0]:
                    out.append(Plan(SHOT, key=key))
        return out

    def think(self, players):
        """The best plan of every player."""
        if self.source == 'rule' or not self.copies:
            return [self.rule(p) if self.source == 'rule' else Plan(RULES) for p in players]
        plans = [self.plans(p) for p in players]
        # Little is random without a monster; while something is hidden every imagined game hides it in another place.
        copies = [self.search if p.root.guesses is not None else self.copies if p.threat() else max(1, self.copies // 2) for p in players]
        rows, scores, trace = self._round(players, plans, copies)
        scores = [part.reshape(len(mine), k) for part, mine, k in zip(np.split(scores, np.cumsum([len(m) * k for m, k in zip(plans, copies)])[:-1]), plans, copies)]
        average = [self._weigh(p, mine, each) for p, mine, each in zip(players, plans, scores)]
        best = [int(a.argmax()) for a in average]
        if self.again and self.source != 'real':
            # The second round: luck decides between the best few, so these are imagined more often (sequential halving).
            finals = [np.argsort(-a, kind='stable')[:max(4, len(a) // 4)] if p.threat() or p.root.guesses is not None else [] for p, a in zip(players, average)]
            finals = [np.union1d(f, [self._now(p, mine, each)]).astype(int) if len(f) else f for f, p, mine, each in zip(finals, players, plans, scores)]
            few = [[mine[j] for j in f] for f, mine in zip(finals, plans)]
            if any(few):
                more = np.split(self._round(players, few, [self.again] * len(few), self.search)[1], np.cumsum([len(m) * self.again for m in few])[:-1])
                for i, (p, f, mine) in enumerate(zip(players, finals, few)):
                    if len(f):
                        average[i][f] = self._weigh(p, mine, np.concatenate([scores[i][f], more[i].reshape(len(f), self.again)], 1))
                        best[i] = int(f[average[i][f].argmax()])
        for p, mine, a in zip(players, plans, average):
            p.scores = list(zip(mine, a))   # for the viewer and the tests
        best = [mine[j] for mine, j in zip(plans, best)]
        if self.watch is not None and self.source != 'real':   # shows the first round
            ends = np.cumsum([0] + [len(m) * k for m, k in zip(plans, copies)])
            firsts = np.cumsum([0] + [len(m) for m in plans])
            self.watch(players, best, rows, np.concatenate([x.ravel() for x in scores]),
                       [(firsts[i], len(plans[i]), ends[i], copies[i]) for i in range(len(players))], trace)
        return best

    @staticmethod
    def _now(p, plans, each):
        """Which plan is to be beaten: the walk under way; without one the rules (copies of the real game have none: the agent)."""
        under_way = [j for j, plan in enumerate(plans) if p.walking() and plan.kind == WALK and plan.target == p.goal]
        return (under_way or [j for j, plan in enumerate(plans) if plan.kind == RULES] or [0])[0]

    def _weigh(self, p, plans, each):
        """The score of every plan from its imagined games each [plans, copies]. The plan to be beaten is left only for a
        clear gain: better by the margin and by `doubt` standard errors of the difference under the same dice. Without
        this two goals that are equally good turn the player round every few moves, and it reaches neither."""
        now, copies = self._now(p, plans, each), each.shape[1]
        gain = each - each[now]
        average = each.mean(1) - self.doubt * gain.std(1) / np.sqrt(max(1, copies - 1))
        average[now] += self.margin
        return average

    def _round(self, players, plans, copies, guess=0):
        """Imagine every plan of every player that many times -> (plan of every row, its score, trace for the viewer).
        guess: the first of the guessed places to use."""
        rows, start, dice, horizon, first = [], [], [], [], 0
        for i, (p, mine, k) in enumerate(zip(players, plans, copies)):
            # Imagined until the hidden thing is found: a search that is cut off looks like time well spent.
            ahead = self.horizon if p.root.guesses is None else max(self.horizon, SEARCH_HORIZON)
            rows += [first + j for j in range(len(mine)) for _ in range(k)]
            start += [i] * (len(mine) * k)
            horizon += [ahead] * (len(mine) * k)
            luck = dice[-1] + 1 if dice else 0
            dice += [luck + c for _ in mine for c in range(k)]   # copy c of every plan has the same luck
            first += len(mine)
        rows, start, everything = np.array(rows), np.array(start), [plan for mine in plans for plan in mine]
        self.totals['imagined'] += len(rows)
        if self.source == 'real':
            return rows, self._real(players, everything, rows, start), None
        game = Dream(self.source, self.policy, [p.root for p in players], start, self.rng, dice, guess)
        trace = None if self.watch is None else []
        return rows, imagine(game, everything, rows, np.array(horizon), self.gamma, self.rng, trace, self.rules), trace

    def _real(self, players, plans, rows, start):
        """The same with copies of the real game, a few child processes at a time."""
        seeds = self.rng.integers(2**31, size=len(rows))
        scores = np.zeros(len(rows))
        for first in range(0, len(rows), self.parallel):
            children = []
            for i in range(first, min(first + self.parallel, len(rows))):
                read, write = os.pipe()
                child = os.fork()
                if child == 0:
                    try:
                        os.close(read)
                        game = RealCopy(self.policy, players[start[i]], seeds[i], self.rewards)
                        score = imagine(game, [plans[rows[i]]], np.zeros(1, int), self.horizon, self.gamma,
                                        np.random.default_rng(seeds[i]))
                        os.write(write, np.float64(score[0]).tobytes())
                    finally:
                        os._exit(0)
                os.close(write)
                children.append((i, child, read))
            for i, child, read in children:
                data = os.read(read, 8)
                os.close(read)
                os.waitpid(child, 0)
                if len(data) != 8:
                    raise RuntimeError('A copy of the game failed')
                scores[i] = np.frombuffer(data, np.float64)[0]
        return scores


def parse(spec):
    """'plan:agent=...,model=...,copies=4' -> settings; model: a file, 'real', 'rule' or 'none'."""
    settings = dict(item.split('=', 1) for item in spec.partition(':')[2].split(',') if item)
    kinds = dict(agent=str, model=str, copies=int, horizon=int, every=int, squares=int, margin=float, doubt=float, search=int, again=int, parallel=int, width=int, safe=int, solve=int, hunt=int, sweeps=int, rules=int, seed=int)
    unknown = set(settings) - set(kinds)
    if unknown or 'agent' not in settings:
        raise ValueError(f'Planning needs agent=...; unknown settings: {sorted(unknown)}')
    return {k: kinds[k](v) for k, v in settings.items()}


def load(spec, seed=0):
    from .ppo import load_model
    settings = parse(spec)
    agent, model = settings.pop('agent'), settings.pop('model', 'none')
    source = model if model in ('real', 'rule', 'none') else ScreenModel.load(model)
    config = Path(agent).parent / 'config.json'   # of the training run
    trained = json.loads(config.read_text()) if config.exists() else {}
    rewards = {name: trained.get(name, value) for name, value in REWARDS.items()}
    return PlanningAgent(load_model(agent), source, **{'rewards': rewards, 'seed': seed, **settings})
# // END GENAI
