"""Shared observation interface; optional training-only rewards and zap macro-actions.

All extra rewards default to 0 and never enter native_return or evaluation:
- visit_bonus: +visit_bonus per newly visited position, capped at bonus_cap per game.
- wand_bonus: shaping from the potential "holds a wand" (Ng et al., 1999):
  reward wand_bonus * (has_wand(next) - has_wand(now)), i.e. +wand_bonus when a
  wand enters the inventory and -wand_bonus if it leaves. On Easy the wand is
  there from the start, so it adds nothing; per game it adds at most +wand_bonus.
- death_penalty: -death_penalty when the game ends in death. Natively death
  gives 0 while every action that takes no game time costs -0.01, so dying
  early can beat surviving to the action limit; this removes that incentive.
- align_bonus: potential-based shaping F = gamma * Phi(next) - Phi(now) with
  Phi = align_bonus if the player holds a wand and a visible monster is on the
  same row, column or diagonal (a straight line a wand ray can travel), else 0.
  Phi is 0 after the game ends, so the shaping sums to at most -Phi(start) over
  a game and cannot be farmed by stepping in and out of line.
- frozen_penalty: -frozen_penalty for every input that takes no game time (the turn
  counter does not move) after the first FROZEN_FREE such inputs in a row. A valid zap
  is z, f (both take no time) and a direction, so it is never charged; answering a
  prompt wrongly, walking into a wall or cancelling over and over is. Natively such
  inputs cost only -0.01, so with gamma 0.99 stopping the clock forever costs about as
  much as dying, while the monster never moves; this makes it clearly worse.
- kill_bonus: +kill_bonus once per game, read from the game message: the first message
  with "You kill" (e.g. "You kill the minotaur!"). The native reward pays only at the
  stairs, long after the shot; this pays the shot that removes the monster. When the ray
  bounces after the kill the message is overwritten ("The death ray bounces!") and nothing is
  paid; `kills` counts every kill, by the experience points in the status line.
- drop_penalty: -drop_penalty for every inventory item that leaves the inventory
  (thrown flint stones, the thrown sling), counted from the public inventory strings.
  Throwing takes game time, so frozen_penalty does not see it; it never kills the
  minotaur (at most 3 hits in 40 Easy games of throwing at it in line, all deaths).
  Zapping uses a charge, not an item, and is not charged.
- waste_penalty: -waste_penalty for every input whose game message says it did nothing
  (WASTE_MESSAGES: a cancelled throw or zap, z without a wand, picking up nothing, a wall).
  Unlike frozen_penalty it is charged from the first such input and also when the input
  takes game time (a zap that fizzles in a strange direction).

on_item=True adds one observation input: 1 when a remembered object lies under
the player (its glyph is hidden by the player's), e.g. standing on the wand.

text=True adds the game message as input: a hashed bag of words of the message of
this observation and of the previous one (features.encode_message), after on_item.

macro=True replaces the native inputs z and f by eight "zap the wand in
direction d" actions (17 in all: kljhunby, pick up, zap kljhunby). Each one
plays the native inputs z, f, d inside this wrapper and stops early if a prompt
does not appear or the game ends. Every native input still counts against the
action limit and its time penalty, so evaluation is on the same native game.
"""
import numpy as np
from nle import nethack

from .features import MONSTER, PublicMemory
from .map_pool import MapPool, compile_levels, install, prepared
from .native import ALL_LEVELS, HORIZONS, KEYS, MAP_LEVEL_NAMES, make_by_name, make_env, text
from .terminal import FinalObservation

DIRECTIONS = 'kljhunby'
MACRO_NAMES = tuple(DIRECTIONS + ',') + tuple('z' + d for d in DIRECTIONS)
FROZEN_FREE = 2  # inputs without game time in a row that are not charged (z, f of a zap)
# Game messages of inputs that did nothing (waste_penalty).
WASTE_MESSAGES = ('What a strange direction', "You don't have anything to zap", 'Never mind',
                  'That is a silly thing to zap', 'There is nothing here to pick up', "It's a wall",
                  'The stairs are solidly fixed', "You don't have that object")


class AgentEnv:
    def __init__(self, level, visit_bonus=0.0, bonus_cap=2.0, wand_bonus=0.0, death_penalty=0.0,
                 align_bonus=0.0, gamma=0.99, macro=False, on_item=False, text=False,
                 frozen_penalty=0.0, kill_bonus=0.0, drop_penalty=0.0, waste_penalty=0.0, mirror_maps=True,
                 map_pool=None, map_count=None):
        if min(visit_bonus, bonus_cap, wand_bonus, death_penalty, align_bonus, frozen_penalty,
               kill_bonus, drop_penalty, waste_penalty) < 0:
            raise ValueError('Bonuses and penalties must be nonnegative')
        if not 0 <= gamma <= 1:
            raise ValueError('gamma must be in [0, 1]')
        self.level, self.visit_bonus, self.bonus_cap = level, visit_bonus, bonus_cap
        self.wand_bonus, self.death_penalty = wand_bonus, death_penalty
        self.align_bonus, self.gamma, self.macro = align_bonus, gamma, macro
        self.on_item, self.text = on_item, text
        self.frozen_penalty = frozen_penalty
        self.kill_bonus, self.drop_penalty, self.waste_penalty = kill_bonus, drop_penalty, waste_penalty
        self.obs_dim = PublicMemory(on_item, text).dim
        self.map_level = isinstance(level, str) and level.partition(':')[0] in MAP_LEVEL_NAMES
        self.mirror_maps = mirror_maps   # generated levels: flip maps at random (training ablation)
        self.spec = None
        self.map_pool, self.map_count, self.pools = map_pool, map_count, {}
        if self.map_level:   # a generated level: every reset(seed) builds the map of that seed
            from .maps import make_env as make_map_env, map_for
            self.native = FinalObservation(make_map_env(map_for(level, 0, mirror_maps)))
        elif isinstance(level, str) and level not in ALL_LEVELS:   # by the name of the environment
            self.native = FinalObservation(make_by_name(level))
        elif isinstance(level, str):
            self.native = FinalObservation(make_env(level))
            assert self.native.unwrapped._max_episode_steps == HORIZONS[level]
        else:   # one fixed generated map (maps.MapSpec)
            from .maps import make_env as make_map_env
            self.spec = level
            self.native = FinalObservation(make_map_env(level))
            self.level = level.name
        assert ''.join(chr(int(a)) for a in self.native.unwrapped.actions) == KEYS
        self.active = False

    @property
    def n_actions(self):
        return len(MACRO_NAMES) if self.macro else len(KEYS)

    def set_level(self, level):
        """Play another generated level from the next reset on: only the map file differs between them."""
        if not (self.map_level and level in MAP_LEVEL_NAMES):
            raise ValueError(f'Cannot switch from {self.level} to {level}')
        self.level = level

    def _compiled_map(self, seed):
        if self.map_pool:   # training maps compiled ahead of time (map_pool.py); self.spec stays None
            if self.level not in self.pools:
                self.pools[self.level] = MapPool(self.map_pool, self.level, self.mirror_maps, self.map_count)
            return self.pools[self.level][seed]
        from .maps import map_for
        self.spec = map_for(self.level, seed, self.mirror_maps)
        return prepared(self.level, seed, self.mirror_maps) or compile_levels([self.spec.to_des()])[0]

    def reset(self, seed):
        if self.map_level:
            install(self.native, self._compiled_map(seed))
        self.raw, _ = self.native.reset(seed=seed)
        self.memory = PublicMemory(self.on_item, self.text)
        self.elapsed = 0
        self.total = self.bonus_total = self.shaping_total = 0.0
        self.has_wand = has_wand(self.raw)
        self.potential = self._potential()
        self.visited = {tuple(map(int, self.raw['blstats'][:2]))}
        self.frozen = 0  # inputs in a row that took no game time
        self.killed = False  # has the kill bonus been earned?
        self.kills, self.points = 0, int(self.raw['blstats'][nethack.NLE_BL_EXP])
        self.items = inventory_count(self.raw)
        self.armed = has_wand(self.raw)   # has the player ever held the wand? (for evaluations)
        self.active = True
        return self.memory.encode(self.raw)

    def pay(self, **rewards):
        """Change the training rewards in the middle of a game: a planner's copies of a game are paid like training."""
        for name, value in rewards.items():
            if not hasattr(self, name):
                raise ValueError(f'Unknown reward {name!r}')
            setattr(self, name, value)
        self.has_wand, self.items, self.potential = has_wand(self.raw), inventory_count(self.raw), self._potential()

    def _potential(self):
        return self.align_bonus * float(self.has_wand and aligned(self.raw)) if self.align_bonus else 0.0

    def step(self, action):
        if not self.active:
            raise RuntimeError('Reset before stepping a completed game')
        action = int(action)
        name = MACRO_NAMES[action] if self.macro else KEYS[action]
        return self._macro_step(name) if len(name) == 2 else self._native_step(KEYS.index(name))

    def _macro_step(self, name):
        # Zap macro: z, then the wand (always inventory letter f), then the direction,
        # each only if the game asks for it.
        total = 0.0
        for key, prompt in (('z', None), ('f', 'What do you want to zap?'), (name[1], 'In what direction?')):
            if prompt is not None and prompt not in text(self.raw['message']):
                break
            obs, reward, done, metrics = self._native_step(KEYS.index(key))
            total += reward
            if done:
                break
        return obs, total, done, metrics

    def _native_step(self, index):
        key = KEYS[index]
        message = text(self.raw['message'])
        if 'What do you want to' not in message and 'In what direction?' not in message:
            self.memory.command = key if key in 'zf' else None
        self.memory.previous_mode = self.memory.mode(self.raw)
        turn = int(self.raw['blstats'][nethack.NLE_BL_TIME])
        self.raw, reward, term, trunc, info = self.native.step(index)
        self.elapsed += 1
        self.memory.previous_action = index
        done = bool(term or trunc)
        bonus = 0.0
        if not done:
            point = tuple(map(int, self.raw['blstats'][:2]))
            if point not in self.visited:
                bonus = min(self.visit_bonus, max(0., self.bonus_cap-self.bonus_total))
                self.visited.add(point)
        shaping = 0.0
        if self.wand_bonus or self.align_bonus:
            holds = has_wand(self.raw)
            shaping += self.wand_bonus * (int(holds) - int(self.has_wand))
            self.has_wand = holds
        if self.align_bonus:
            potential = 0.0 if done else self._potential()
            shaping += self.gamma * potential - self.potential
            self.potential = potential
        if done and info['end_status'].name == 'DEATH':
            shaping -= self.death_penalty
        self.armed = self.armed or has_wand(self.raw)
        points = int(self.raw['blstats'][nethack.NLE_BL_EXP])
        self.kills, self.points = self.kills + (points > self.points), max(points, self.points)
        if not self.killed and 'You kill' in text(self.raw['message']):
            self.killed = True
            shaping += self.kill_bonus
        if self.waste_penalty and not done:
            after = text(self.raw['message'])
            if any(m in after for m in WASTE_MESSAGES):
                shaping -= self.waste_penalty
        if self.drop_penalty and not done:
            items = inventory_count(self.raw)
            shaping -= self.drop_penalty * max(0, self.items - items)
            self.items = items
        if not done:
            self.frozen = self.frozen + 1 if int(self.raw['blstats'][nethack.NLE_BL_TIME]) == turn else 0
            if self.frozen > FROZEN_FREE:
                shaping -= self.frozen_penalty
        self.total += float(reward)
        self.bonus_total += bonus
        self.shaping_total += shaping
        self.active = not done
        # Native action limits define a finite task. Ended episodes never bootstrap.
        obs = np.zeros(self.obs_dim, np.float32) if done else self.memory.encode(self.raw, self.elapsed)
        success = info['end_status'].name == 'TASK_SUCCESSFUL'
        metrics = dict(level=self.level, steps=self.elapsed, native_reward=float(reward),
                       native_return=self.total, bonus=self.bonus_total, shaping=self.shaping_total,
                       success=success, end_status=info['end_status'].name)
        return obs, float(reward) + bonus + shaping, done, metrics

    def close(self):
        self.native.close()


def has_wand(raw):
    return b'wand' in raw['inv_strs'].tobytes()


def inventory_count(raw):
    """Number of items in the inventory: the leading count of a stack ('15 uncursed flint stones'), else 1."""
    total = 0
    for i, letter in enumerate(raw['inv_letters'].tolist()):
        if letter:
            words = raw['inv_strs'][i].tobytes().split(b'\0', 1)[0].split(maxsplit=1)
            total += int(words[0]) if words and words[0].isdigit() else 1
    return total


def aligned(raw):
    """A visible monster on the player's row, column or diagonal."""
    x, y = map(int, raw['blstats'][:2])
    monsters = MONSTER[raw['glyphs']]
    monsters[y, x] = False
    ys, xs = np.nonzero(monsters)
    dx, dy = xs - x, ys - y
    return bool(np.any((dx == 0) | (dy == 0) | (np.abs(dx) == np.abs(dy))))

