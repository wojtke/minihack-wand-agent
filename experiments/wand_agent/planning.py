"""Looking ahead before a move: a trained agent that imagines a few plans and starts the best one.

At a decision the planner lists plans that make sense on the screen it sees, imagines each of them
several times and compares the average results:
    agent   whatever the agent's own network would do
    walk    go to a square: an object, the stairs, the edge of what has been seen, a few random squares
    step    one step in each direction (with a monster in view)
    zap     the wand in each direction (with the wand in hand and a monster in view)
Every plan then goes on as the agent would. Its score is the imagined reward plus the agent's own
estimate (critic) of the last imagined screen. This is the rollout algorithm of Sutton and Barto
(chapter 8.10) with plans instead of single actions.

Where the imagined games come from:
    a learned model of the screen (screen_model.py): the planner proper. It remembers monsters that went
           out of sight (Hidden); without that it feels safe behind every corner;
    real:  copies of the real game with new dice. They know the hidden part of the map and the true
           rules, so they are the ceiling for any model, not a fair player;
    rule:  no imagination: walk to the wand, and to the stairs after the kill, else the agent;
    none:  the agent alone, with the same way of breaking loops (see choose).

As a player for evaluate and the tools:
    plan:agent=runs/x/latest.npz,model=runs/models/x.npz,copies=4,horizon=60
"""
# // START GENAI — Claude, 24.12.2026
import os
import time

import numpy as np
import torch

from .features import PublicMemory, layout
from .native import text
from .screen_model import (FIRE, FLOOR, MOVES, NO_PROMPT, NO_WAY, PICKUP, UNKNOWN, ZAP, H, W, Dream, Root, Scenes, ScreenModel,
                           Tracker, Ways, approach, in_sight, monsters_in_view)

FAR = 9999
AGENT, WALK, STEP, SHOT = range(4)
KINDS = ('agent', 'walk', 'step', 'zap')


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


class Plan:
    def __init__(self, kind, target=None, field=None, key=0):
        self.kind, self.target, self.field, self.key = kind, target, field, key

    def __repr__(self):
        return KINDS[self.kind] + (f' to {self.target}' if self.kind == WALK else f' {"kljhunby"[self.key]}' if self.kind != AGENT else '')


class Execution:
    """Carries out plans, one per row of a game (real or imagined): actions() gives the next input of every row."""

    def __init__(self, plans, rows):
        self.kind = np.array([p.kind for p in plans])[rows]
        self.key = np.array([p.key for p in plans])[rows]
        self.which = np.asarray(rows)
        blank = np.full((H, W), FAR, np.int32)
        self.fields = np.stack([blank if p.field is None else p.field for p in plans])
        self.busy = self.kind != AGENT   # rows whose plan is not finished
        self.t = 0

    def keep(self, rows):
        self.kind, self.key, self.which, self.busy = self.kind[rows], self.key[rows], self.which[rows], self.busy[rows]

    def actions(self, s, own):
        """s: Scenes now; own: what the agent would do in every row."""
        out = own.copy()
        shot = self.busy & (self.kind == SHOT)
        if shot.any():
            out[shot] = self.key[shot] if self.t == 2 else (ZAP, FIRE)[self.t]
            if self.t == 2:
                self.busy &= ~shot
        single = self.busy & (self.kind == STEP)
        out[single] = self.key[single]
        self.busy &= ~single
        r = np.nonzero(self.busy & (self.kind == WALK) & (s.mode == NO_PROMPT))[0]
        if len(r):
            x, y = s.x[r], s.y[r]
            nx, ny = np.clip(x[:, None] + MOVES[:, 0], 0, W - 1), np.clip(y[:, None] + MOVES[:, 1], 0, H - 1)
            field = self.fields[self.which[r]]
            k = np.arange(len(r))
            ahead = field[k[:, None], ny, nx]
            taken = (s.alive[r][:, None] & (s.mx[r][:, None] == nx[..., None]) & (s.my[r][:, None] == ny[..., None])).any(-1)
            ahead = np.where(taken, FAR, ahead)
            there = field[k, y, x] == 0
            item = s.object_at(s.x[:, None], s.y[:, None])[r, 0]
            stuck = ahead.min(1) >= FAR
            out[r] = np.where(there, np.where(item, PICKUP, out[r]), np.where(stuck, out[r], ahead.argmin(1)))
            self.busy[r[there | stuck]] = False
        self.t += 1
        return out


def choose(logits, visits, rng):
    """The agent's own input: its first choice, or a draw from its policy on a square it keeps coming back to."""
    best = logits.argmax(1)
    looping = visits >= 3
    if looping.any():
        best[looping] = (logits[looping] + rng.gumbel(size=(int(looping.sum()), logits.shape[1]))).argmax(1)
    return best


def imagine(game, plans, rows, horizon, gamma, rng):
    """Play every row of `game` by its plan and then as the agent; returns the score of every row."""
    execution = Execution(plans, rows)
    score, total, discount, going = np.zeros(len(rows)), np.zeros(len(rows)), 1.0, np.arange(len(rows))
    for _ in range(horizon):
        visits = game.visits[np.arange(len(going)), game.s.y, game.s.x]
        action = execution.actions(game.s, choose(game.logits, visits, rng))
        total += discount * game.step(action)
        discount *= gamma
        if game.over.sum() >= max(1, len(going) // 4):   # drop finished games now and then
            score[going[game.over]] = total[game.over]
            left = np.nonzero(~game.over)[0]
            if not len(left):
                return score
            game.keep(left)
            execution.keep(left)
            going, total = going[left], total[left]
    score[going] = total + discount * game.weight * np.where(game.over, 0, game.values)
    return score


class RealCopy:
    """One copy of the real game, in a child process, with new dice; the interface of Dream for one row."""

    def __init__(self, policy, player, seed):
        self.policy, self.env, self.tracker = policy, player.env, player.tracker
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
    """A monster that went out of sight alive: a few guesses of where it is now.

    Every turn each guess comes closer to the player on the shortest known way. A guess on a square that the
    player sees is wrong; it starts again on any square out of sight that the monster can have reached. So a
    monster that should be here by now, but is not, is believed to have stayed somewhere, not to wait behind
    the corner (in the agent's games: 1.2 squares per turn in the first 10 turns out of sight, 0.5 after 20)."""
    GUESSES, MEMORY = 8, 40    # per monster; turns until it is forgotten

    def __init__(self, place, still):
        self.last = place      # where it was seen last
        self.places, self.still, self.turns = np.array([place] * self.GUESSES), max(1, still), 0

    def turn(self, scene, ways, pace, rng):
        """A turn has passed and the monster is not on the screen. Returns False when it can be nowhere."""
        self.turns += 1
        n = np.zeros(self.GUESSES, int)
        squares = (rng.random(self.GUESSES)[:, None] > np.cumsum(pace[self.still])).sum(1)
        x, y = approach(ways, *self.places.T, n + scene.x[0], n + scene.y[0], squares, rng)
        wrong = np.nonzero(in_sight(scene, n, x, y))[0]
        if len(wrong):
            dark = ~in_sight(scene, np.zeros(len(ways.x), int), ways.x, ways.y)
            far = ways.steps[ways.index[self.last[1], self.last[0]], :len(ways.x)]
            near = np.nonzero(dark & (far <= 1.25 * self.turns + 1))[0]
            if not len(near):
                near = np.nonzero(dark & (far == far[dark].min(initial=NO_WAY)) & (far < NO_WAY))[0]
            if not len(near):
                return False
            pick = near[rng.integers(len(near), size=len(wrong))]
            x[wrong], y[wrong] = ways.x[pick], ways.y[pick]
        self.places = np.stack([x, y], 1)
        return self.turns <= self.MEMORY

    def distance(self, x, y):
        return int(np.abs(self.places - (x, y)).max(1).min())


class Player:
    """One real game and what the planner remembers about it."""

    def __init__(self, env, state):
        self.env, self.state, self.tracker = env, state, Tracker()
        self.time = self.execution = self.known = self.goal = self.ways = self.terrain = None
        self.hidden = []
        self.age = 0   # moves since the last decision

    def look(self, pace=None, rng=None):
        """Read the screen. With pace (ScreenModel.pace) also follow the monsters that are out of sight."""
        raw = self.env.raw
        now = int(raw['blstats'][20])
        passed = self.time is not None and now > self.time
        before = dict(zip(self.tracker.monsters, self.tracker.codes(self.tracker.monsters)))
        places = monsters_in_view(raw)
        if self.time is not None:
            self.tracker.use(self.env.memory, PublicMemory.mode(raw), passed)
        match = self.tracker.update(places, passed)
        self.time = now
        self.scene = Scenes.of_screen(raw, self.env.memory, self.tracker)
        if pace is None or not passed:
            return
        for place in set(places) - set(match.values()):   # a monster that comes into view is one that we had lost
            near = [h.distance(*place) for h in self.hidden]
            if near and min(near) <= 6:
                del self.hidden[int(np.argmin(near))]
        if 'kill' not in text(raw['message']):
            self.hidden += [Hidden(place, still) for place, still in before.items() if place not in match]
        if self.hidden:
            self.hidden = [h for h in self.hidden if h.turn(self.scene, self.known_ways(), pace, rng)]

    def known_ways(self):
        if self.ways is None or not np.array_equal(self.terrain, self.scene.terrain[0]):
            self.terrain = self.scene.terrain[0]
            self.ways = Ways(self.terrain)
        return self.ways

    def threat(self):
        """A monster in view, or one out of sight that may be here soon."""
        s = self.scene
        return bool(s.alive.any()) or any(h.distance(int(s.x[0]), int(s.y[0])) <= 10 for h in self.hidden)

    def walking(self):
        return self.execution is not None and bool(self.execution.busy[0]) and self.execution.kind[0] == WALK

    def shooting(self):
        return self.execution is not None and bool(self.execution.busy[0]) and self.execution.kind[0] == SHOT


class PlanningAgent:
    """Plays with a trained network and a planner. act() is the interface of agents.py for one game (bind(env)
    gives it the screen); play() plays many games side by side, which is much faster: their imagined games
    share one batch."""

    def __init__(self, policy, source='none', copies=4, horizon=60, every=8, squares=3, margin=0.02, doubt=1.0, gamma=0.99,
                 parallel=2, width=8, seed=0):
        if policy.meta['n_actions'] != 11:
            raise ValueError('Planning needs an agent with the 11 native inputs')
        self.policy, self.source = policy, source   # source: a ScreenModel, 'real', 'rule' or 'none'
        self.pace = source.pace.numpy() if isinstance(source, ScreenModel) else None
        self.copies, self.horizon, self.every = copies, horizon, every
        self.squares, self.margin, self.doubt, self.gamma, self.parallel, self.width = squares, margin, doubt, gamma, parallel, width
        self.macro = False
        self.on_item, self.text = layout(policy.meta['obs_dim'])
        self.rng = np.random.default_rng(seed)
        self.totals = dict(moves=0, decisions=0, changed=0, imagined=0, seconds=0.0)

    # --- one game ---

    def bind(self, env):
        self.player = Player(env, self.policy.initial_state(1))

    def reset(self):
        self.player = None   # bind() starts the next game

    def act(self, obs):
        return self.moves([self.player], [obs])[0]

    # --- several games side by side ---

    def play(self, level, seeds, **options):
        """One game per seed; returns the final metrics of every game, in the order of the seeds."""
        from .env import AgentEnv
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
                        results[i] = dict(seed=seeds[i], **metrics)
                        games.remove(game)
                        if waiting:
                            games.append(self._start(player.env, *waiting.pop(0)))
        finally:
            for env in envs:
                env.close()
        return [results[i] for i in range(len(seeds))]

    def _start(self, env, i, seed):
        obs = env.reset(seed)
        return [Player(env, self.policy.initial_state(1)), obs, i]

    def moves(self, players, observations):
        """The next input of every game."""
        state = None
        if self.policy.recurrent:
            state = tuple(torch.cat([p.state[k] for p in players], 1) for k in (0, 1))
        with torch.inference_mode():
            logits, values, state = self.policy.step(torch.from_numpy(np.stack(observations)), state)
        logits, values = logits.numpy(), values[:, 0].numpy()
        thinking, own = [], []
        for i, p in enumerate(players):
            p.state = None if state is None else tuple(v[:, i:i + 1] for v in state)
            p.look(self.pace, self.rng)
            own.append(choose(logits[i:i + 1], p.env.memory.visits[p.scene.y, p.scene.x], self.rng))
            if self.source != 'none' and self._time_to_think(p):
                p.root = Root(p.scene, p.env.raw, p.env.memory, p.env.elapsed, p.state, logits[i], values[i], p.hidden)
                thinking.append(p)
        self.totals['moves'] += len(players)
        if thinking:
            start = time.perf_counter()
            for p, plan in zip(thinking, self.think(thinking)):
                p.execution, p.goal, p.age = Execution([plan], np.zeros(1, int)), plan.target, 0
                self.totals['decisions'] += 1
                self.totals['changed'] += plan.kind != AGENT
            self.totals['seconds'] += time.perf_counter() - start
        actions = []
        for p, action in zip(players, own):
            p.age += 1
            actions.append(int(p.execution.actions(p.scene, action)[0]) if p.execution else int(action[0]))
        return actions

    def _time_to_think(self, p):
        """With a monster in view or close before every move; otherwise when something new is on screen, the plan
        is finished, or every few moves."""
        s = p.scene
        known = (int(s.alive.sum()), int(s.present.sum()), int(s.exits.sum()), bool(s.wand[0]))
        new, p.known = known != p.known, known
        if s.mode[0] != NO_PROMPT or p.shooting():
            return False
        if self.source == 'rule' or new or p.threat() or p.age >= self.every:
            return True
        return p.goal is not None and not p.execution.busy[0]

    # --- decisions ---

    def rule(self, p):
        """Walk to a wand in view, or to the stairs once a monster was killed; else the agent."""
        s = p.scene
        x, y, terrain = int(s.x[0]), int(s.y[0]), s.terrain[0]
        if not s.wand[0]:
            goals = [(int(a), int(b)) for a, b, on, wand in zip(s.ox[0], s.oy[0], s.present[0], s.is_wand[0]) if on and wand]
        else:
            goals = [(int(a), int(b)) for a, b, on in zip(s.ex[0], s.ey[0], s.exits[0]) if on and p.env.killed]
        reach = steps_to(terrain, (x, y))
        goals = [g for g in goals if reach[g[1], g[0]] < FAR]
        if not goals:
            return Plan(AGENT)
        goal = min(goals, key=lambda g: reach[g[1], g[0]])
        return Plan(WALK, goal, steps_to(terrain, goal))

    def plans(self, p):
        """The plans worth imagining on this screen; the first one is always "as the agent"."""
        s = p.scene
        x, y, terrain = int(s.x[0]), int(s.y[0]), s.terrain[0]
        reach = steps_to(terrain, (x, y))
        monsters = [(int(a), int(b)) for a, b, on in zip(s.mx[0], s.my[0], s.alive[0]) if on]
        objects = [(int(a), int(b)) for a, b, on in zip(s.ox[0], s.oy[0], s.present[0]) if on][:4]
        exits = [(int(a), int(b)) for a, b, on in zip(s.ex[0], s.ey[0], s.exits[0]) if on]
        targets = [t for t in objects if reach[t[1], t[0]] < FAR] + [t for t in exits if 0 < reach[t[1], t[0]] < FAR]
        # The edge of what has been seen: floor next to unknown squares, a few places far from each other.
        dark = np.zeros((H + 2, W + 2), bool)
        dark[1:-1, 1:-1] = terrain == UNKNOWN
        edge = np.zeros((H, W), bool)
        for dx, dy in MOVES:
            edge |= dark[1 + dy:H + 1 + dy, 1 + dx:W + 1 + dx]
        ys, xs = np.nonzero(edge & (terrain == FLOOR) & (reach < FAR) & (reach > 0))
        far_apart = []
        for i in np.argsort(reach[ys, xs], kind='stable'):
            c = int(xs[i]), int(ys[i])
            if all(max(abs(c[0] - o[0]), abs(c[1] - o[1])) > 3 for o in far_apart):
                far_apart.append(c)
            if len(far_apart) == self.squares:
                break
        targets += far_apart
        ys, xs = np.nonzero((reach > 1) & (reach <= 20))
        if len(xs):
            pick = self.rng.choice(len(xs), min(self.squares, len(xs)), replace=False)
            targets += [(int(xs[i]), int(ys[i])) for i in pick]
        if p.walking():
            targets.append(p.goal)   # what we are doing now
        out = [Plan(AGENT)]
        out += [Plan(WALK, t, steps_to(terrain, t)) for t in dict.fromkeys(targets) if t not in monsters]
        if p.threat():
            for key, (dx, dy) in enumerate(MOVES):
                if reach[min(max(y + dy, 0), H - 1), min(max(x + dx, 0), W - 1)] == 1 and (x + dx, y + dy) not in monsters:
                    out.append(Plan(STEP, key=key))
                if s.wand[0]:
                    out.append(Plan(SHOT, key=key))
        return out

    def think(self, players):
        """The best plan of every player."""
        if self.source == 'rule':
            return [self.rule(p) for p in players]
        plans, rows, start, slices, dice = [], [], [], [], []
        for i, p in enumerate(players):
            mine = self.plans(p)
            copies = self.copies if p.threat() else max(1, self.copies // 2)   # little is random without a monster
            slices.append((len(plans), len(mine), len(rows), copies))
            rows += [len(plans) + j for j in range(len(mine)) for _ in range(copies)]
            start += [i] * (len(mine) * copies)
            dice += [i * self.copies + k for _ in mine for k in range(copies)]   # copy k of every plan has the same luck
            plans += mine
        rows, start = np.array(rows), np.array(start)
        if self.source == 'real':
            scores = self._real(players, plans, rows, start)
        else:
            game = Dream(self.source, self.policy, [p.root for p in players], start, self.rng, dice)
            scores = imagine(game, plans, rows, self.horizon, self.gamma, self.rng)
        self.totals['imagined'] += len(rows)
        best = []
        for p, (first, count, row, copies) in zip(players, slices):
            each = scores[row:row + count * copies].reshape(count, copies)
            # Leave the agent's plan (the first) only for a clear gain: better by the margin and by `doubt`
            # standard errors of the difference under the same dice.
            gain = each - each[0]
            doubt = self.doubt * gain.std(1) / np.sqrt(max(1, copies - 1))
            average = each.mean(1) - doubt
            average[0] += self.margin
            p.scores = list(zip(plans[first:first + count], average))   # for the viewer and the tests
            best.append(plans[first + int(average.argmax())])
        return best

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
                        game = RealCopy(self.policy, players[start[i]], seeds[i])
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
    kinds = dict(agent=str, model=str, copies=int, horizon=int, every=int, squares=int, margin=float, doubt=float, parallel=int, width=int, seed=int)
    unknown = set(settings) - set(kinds)
    if unknown or 'agent' not in settings:
        raise ValueError(f'Planning needs agent=...; unknown settings: {sorted(unknown)}')
    return {k: kinds[k](v) for k, v in settings.items()}


def load(spec, seed=0):
    from .ppo import load_model
    settings = parse(spec)
    policy, model = load_model(settings.pop('agent')), settings.pop('model', 'none')
    source = model if model in ('real', 'rule', 'none') else ScreenModel.load(model)
    return PlanningAgent(policy, source, **{'seed': seed, **settings})
# // END GENAI
