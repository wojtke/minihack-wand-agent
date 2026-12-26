"""PPO (clipped objective, GAE) for one policy on all four levels, optionally with
memory (LSTM), a curiosity bonus (RND) and self-imitation of won games (SIL).

Structure follows CleanRL's ppo.py, ppo_atari_lstm.py and ppo_rnd_envpool.py
(MIT licence, https://github.com/vwxyzjn/cleanrl): collect num_steps from every
game, compute GAE advantages backwards, then run a few epochs of minibatch
updates on that rollout and discard it.

Conventions used throughout:
  ends[t]  True when action t ended its game. The observation after it already
           belongs to the next game, so neither the advantage nor the critic's
           estimate of the game's reward crosses that boundary.
  first[t] True when observation t is the first of a game. With memory (LSTM),
           the memory of that game is zeroed before observation t is read.
  values   [..., K]: K = 1 critic head for the game's reward, K = 2 with RND
           (second head for the curiosity bonus).
"""
import argparse
import hashlib
import json
import math
import os
import signal
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from . import fast_lstm
from .features import TEXT_DIM
from .rnd import RND
from .native import ALL_LEVELS as LEVELS  # the original four and the generated map levels
from .toy import MemoryCue
from .vector import GymVector, VectorEnv

ACTIVATIONS = {'tanh': nn.Tanh, 'relu': nn.ReLU}


def _layer(inputs, outputs, std=math.sqrt(2)):
    """Orthogonal weights, zero bias (one of PPO's standard details)."""
    layer = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(layer.weight, std)
    nn.init.zeros_(layer.bias)
    return layer


def _body(sizes, activation):
    layers = []
    for inputs, outputs in zip(sizes[:-1], sizes[1:]):
        layers += [_layer(inputs, outputs), ACTIVATIONS[activation]()]
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Policy (logits) and critic (values) from the same observation.

    shared=False: two separate MLPs. shared=True: one trunk, two output heads.
    lstm=H > 0: shared trunk -> LSTM with H units -> both heads, as in CleanRL's
    LSTM agent. The LSTM state (h, c) is the agent's memory between steps.
    value_heads: 1, or 2 when the critic also predicts the curiosity bonus.
    """

    def __init__(self, obs_dim, n_actions, hidden=(128, 128), activation='relu', shared=False, lstm=0,
                 value_heads=1):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f'Unknown activation {activation!r}')
        shared = bool(shared or lstm)
        self.meta = dict(obs_dim=int(obs_dim), n_actions=int(n_actions), hidden=list(hidden),
                         activation=activation, shared=shared, lstm=int(lstm), value_heads=int(value_heads))
        sizes = [obs_dim, *hidden]
        if shared:
            self.body = _body(sizes, activation)
        else:
            self.actor_body = _body(sizes, activation)
            self.critic_body = _body(sizes, activation)
        features = sizes[-1]
        if lstm:
            self.lstm = nn.LSTM(features, lstm)
            for name, param in self.lstm.named_parameters():
                if 'bias' in name:
                    nn.init.zeros_(param)
                else:
                    nn.init.orthogonal_(param, 1.0)
            features = lstm
        # Small actor weights: every action starts almost equally likely.
        self.actor = _layer(features, n_actions, std=0.01)
        self.critic = _layer(features, value_heads, std=1.0)

    @property
    def recurrent(self):
        return self.meta['lstm'] > 0

    def initial_state(self, n):
        """Empty memory for n games (None without LSTM)."""
        if not self.recurrent:
            return None
        return torch.zeros(1, n, self.meta['lstm']), torch.zeros(1, n, self.meta['lstm'])

    def sequence(self, obs, state=None, first=None):
        """Run T steps of N games in order.

        obs [T, N, D], first [T, N] -> logits [T, N, A], values [T, N, K], memory after step T.
        Without LSTM the steps are independent and state stays None.
        """
        steps, n = obs.shape[:2]
        flat = obs.reshape(steps * n, -1)
        if self.meta['shared']:
            actor_features = critic_features = self.body(flat)
        else:
            actor_features, critic_features = self.actor_body(flat), self.critic_body(flat)
        if self.recurrent:
            # first clears the memory of games whose observation t starts a new game.
            h, c = fast_lstm.run(self.lstm, actor_features.reshape(steps, n, -1), state, first)
            actor_features = critic_features = h.reshape(steps * n, -1)
            state = (h[-1:], c[-1:])
        return (self.actor(actor_features).reshape(steps, n, -1),
                self.critic(critic_features).reshape(steps, n, -1), state)

    def step(self, obs, state=None, first=None):
        """One step of N games: obs [N, D] -> logits [N, A], values [N, K], new memory."""
        logits, values, state = self.sequence(obs[None], state, None if first is None else first[None])
        return logits[0], values[0], state

    def forward(self, obs):
        """Memoryless policy only: obs [B, D] -> logits [B, A], values [B, K]."""
        if self.recurrent:
            raise RuntimeError('A model with memory needs step() or sequence() and a memory state')
        logits, values, _ = self.step(obs)
        return logits, values


def save_model(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f'w/{k}': v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, kind=np.array('ppo'), meta=np.array(json.dumps(model.meta)), **arrays)
    temporary.replace(path)


def load_model(path):
    with np.load(path, allow_pickle=False) as data:
        if str(data['kind']) != 'ppo':
            raise ValueError(f'{path} is not a PPO checkpoint')
        meta = json.loads(str(data['meta']))
        state = {k[2:]: torch.from_numpy(data[k].copy()) for k in data.files if k.startswith('w/')}
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise ValueError('Checkpoint has nonfinite weights')
    model = ActorCritic(**meta)
    model.load_state_dict(state, strict=True)
    return model.eval()


def compute_gae(rewards, values, ends, next_value, gamma, lam):
    """Advantages and critic targets for a rollout of shape [T, N].

    delta(t) = r(t) + gamma * V(next state) - V(s(t)), with V(next state) = 0 when
    action t ended the game; next_value[N] is the critic's estimate after the
    last step (the bootstrap). A(t) = delta(t) + gamma * lam * A(t+1), computed
    from the end, also cut at game ends. Returns (advantages, advantages + values).
    """
    steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    following = torch.zeros_like(next_value)
    for t in reversed(range(steps)):
        continues = 1.0 - ends[t].float()
        next_values = next_value if t == steps - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_values * continues - values[t]
        following = delta + gamma * lam * continues * following
        advantages[t] = following
    return advantages, advantages + values


def _minibatches(model, rollout, c, rng):
    """Yield (logits, values, pick) for each minibatch of one epoch.

    pick(x) selects the entries of a [T, N, ...] rollout tensor that belong to
    the minibatch, in the same order as logits and values. Without memory a
    minibatch is any set of transitions. With memory it is a set of whole game
    columns, replayed in order from the memory saved before the rollout.
    """
    obs = rollout['obs']
    steps, n = rollout['actions'].shape
    parts = c['num_minibatches']
    if model.recurrent:
        for columns in np.array_split(rng.permutation(n), min(parts, n)):
            columns = torch.from_numpy(columns)
            state = tuple(s[:, columns] for s in rollout['state'])
            logits, values, _ = model.sequence(obs[:, columns], state, rollout['first'][:, columns])
            yield (logits.reshape(-1, logits.shape[-1]), values.reshape(-1, values.shape[-1]),
                   lambda x, columns=columns: x[:, columns].reshape(-1, *x.shape[2:]))
    else:
        flat_obs = obs.reshape(steps * n, -1)
        for index in np.array_split(rng.permutation(steps * n), parts):
            index = torch.from_numpy(index)
            logits, values = model(flat_obs[index])
            yield logits, values, lambda x, index=index: x.reshape(-1, *x.shape[2:])[index]


def _value_loss(values, old_values, targets, c):
    """Sum over critic heads of 0.5 * mean squared error, optionally clipped as in PPO."""
    if c['clip_vloss']:
        clipped = old_values + (values - old_values).clamp(-c['clip_coef'], c['clip_coef'])
        errors = torch.max((values - targets) ** 2, (clipped - targets) ** 2)
    else:
        errors = (values - targets) ** 2
    return 0.5 * errors.mean(0).sum()


def ppo_update(model, optimizer, rollout, c, rng, rnd=None, ent_coef=None):
    """Several epochs of clipped-objective minibatch updates on one rollout.

    rollout: dict of [T, N] tensors: obs [T, N, D], actions, logp, advantages,
    returns [T, N, K], values [T, N, K], first; 'state', the memory before
    step 0; and next_obs [T, N, D] when rnd (the curiosity module) is given.
    """
    stats = defaultdict(list)
    for _ in range(c['update_epochs']):
        for logits, values, pick in _minibatches(model, rollout, c, rng):
            dist = Categorical(logits=logits)
            logp = dist.log_prob(pick(rollout['actions']))
            log_ratio = logp - pick(rollout['logp'])
            ratio = log_ratio.exp()
            with torch.no_grad():
                stats['approx_kl'].append(((ratio - 1) - log_ratio).mean().item())
                stats['clipfrac'].append(((ratio - 1).abs() > c['clip_coef']).float().mean().item())

            adv = pick(rollout['advantages'])
            if c['norm_adv']:
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            # Pessimistic (larger) of the two losses: no gain for moving ratio beyond 1 +/- clip.
            policy_loss = torch.max(-adv * ratio,
                                    -adv * ratio.clamp(1 - c['clip_coef'], 1 + c['clip_coef'])).mean()
            value_loss = _value_loss(values, pick(rollout['values']), pick(rollout['returns']), c)
            entropy = dist.entropy().mean()
            loss = policy_loss - (c['ent_coef'] if ent_coef is None else ent_coef) * entropy + c['vf_coef'] * value_loss
            if rnd is not None:
                rnd_loss = rnd.loss(pick(rollout['next_obs']))
                loss = loss + rnd_loss
                stats['rnd_loss'].append(rnd_loss.item())
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g['params']], c['max_grad_norm'])
            optimizer.step()
            stats['policy_loss'].append(policy_loss.item())
            stats['value_loss'].append(value_loss.item())
            stats['entropy'].append(entropy.item())
        if c['target_kl'] is not None and np.mean(stats['approx_kl'][-c['num_minibatches']:]) > c['target_kl']:
            break
    result = {k: float(np.mean(v)) for k, v in stats.items()}
    # How much of the spread of the game-reward targets the critic explains.
    returns, values = rollout['returns'][..., 0], rollout['values'][..., 0]
    variance = returns.var().item()
    result['explained_variance'] = (float('nan') if variance == 0
                                    else 1 - (returns - values).var().item() / variance)
    return result


class PackedInputs:
    """The inputs [T, D] of one game in about a tenth of the memory, without loss: most are exactly 0 or 1.
    One bit per input says "is 1", another "is something else"; only those others are kept as numbers."""

    def __init__(self, x):
        other = (x != 0) & (x != 1)
        self.shape, self.ones, self.other, self.values = x.shape, np.packbits(x == 1), np.packbits(other), x[other]

    def __len__(self):
        return self.shape[0]

    def unpack(self):
        size = self.shape[0] * self.shape[1]
        x = np.unpackbits(self.ones, count=size).astype(np.float32)
        x[np.flatnonzero(np.unpackbits(self.other, count=size))] = self.values
        return x.reshape(self.shape)


class SelfImitation:
    """Self-Imitation Learning (Oh et al., 2018) on won games only.

    Every finished game whose info says success is stored with its discounted
    training returns R(t). After each PPO update the policy is pushed towards
    the stored actions where R(t) exceeds the critic's estimate V(s(t)):
        loss = -log pi(a|s) * max(R - V, 0) + value_coef * 0.5 * max(R - V, 0)^2
    so a rare win is learned from many times instead of once. Each level keeps
    its own buffer of at most `capacity` transitions (oldest games dropped) and
    gets an equal share of every batch, so thousands of short Easy wins cannot
    crowd out a few Medium ones. With memory (LSTM) whole games are sampled
    instead of single steps, since the memory at step t depends on all earlier
    steps of the game: see sample_games.
    """

    def __init__(self, num_envs, gamma, capacity):
        self.gamma, self.capacity = gamma, capacity
        self.current = [[] for _ in range(num_envs)]
        self.levels = {}  # level -> dict(games=deque, size=int, flat=joined arrays or None)
        self.wins = 0

    def record(self, obs, actions, rewards, ends, infos):
        for i in range(len(self.current)):
            self.current[i].append((obs[i].numpy(), int(actions[i]), float(rewards[i])))
            if ends[i]:
                if infos[i] is not None and infos[i].get('success'):
                    self._add(infos[i].get('level'), self.current[i])
                self.current[i] = []

    def _add(self, level, game):
        returns, following = np.zeros(len(game), np.float32), 0.0
        for t in reversed(range(len(game))):
            following = game[t][2] + self.gamma * following
            returns[t] = following
        buffer = self.levels.setdefault(level, dict(games=deque(), size=0, flat=None))
        buffer['games'].append((PackedInputs(np.stack([g[0] for g in game])), np.array([g[1] for g in game]), returns))
        buffer['size'] += len(game)
        buffer['flat'] = None
        self.wins += 1
        while buffer['size'] > self.capacity and len(buffer['games']) > 1:
            buffer['size'] -= len(buffer['games'].popleft()[0])

    @property
    def games(self):
        return sum(len(b['games']) for b in self.levels.values())

    def sample(self, batch, rng):
        parts = []
        for buffer, share in zip(self.levels.values(), np.array_split(np.arange(batch), len(self.levels))):
            if buffer['flat'] is None:  # joined again only after this level's buffer changed
                buffer['flat'] = tuple(np.concatenate([g[k].unpack() if k == 0 else g[k] for g in buffer['games']]) for k in range(3))
            index = rng.integers(0, len(buffer['flat'][0]), len(share))
            parts.append([x[index] for x in buffer['flat']])
        return tuple(torch.from_numpy(np.concatenate(x)) for x in zip(*parts))

    def sample_games(self, batch, rng):
        """Whole won games for a model with memory, padded to the longest one.

        Random games of each level are drawn until that level has about batch/levels
        steps (at least one game). A game is never cut, so a level of long games (Pro)
        would get more steps than a level of short ones (Easy); the weights undo this:
        every level gets the same total weight, spread evenly over its steps, and all
        weights sum to 1. Returns obs [T, B, D], actions [T, B], returns [T, B],
        mask [T, B] (False on padding) and weights [T, B] (0 on padding).
        """
        return pad_games(self.draw_games(batch, rng))

    def draw_games(self, batch, rng):
        """(obs, actions, returns, step weight) of the games sample_games pads."""
        games = []
        for buffer, share in zip(self.levels.values(), np.array_split(np.arange(batch), len(self.levels))):
            stored, taken, drawn = buffer['games'], 0, []
            while taken < max(1, len(share)):
                game = stored[int(rng.integers(len(stored)))]
                drawn.append(game)
                taken += len(game[0])
            games += [(game[0].unpack(), *game[1:], 1.0 / (len(self.levels) * taken)) for game in drawn]
        return games


def pad_games(games):
    """Games (obs, actions, returns, step weight) padded to the longest: see SelfImitation.sample_games."""
    steps, width = max(len(g[0]) for g in games), len(games)
    obs = np.zeros((steps, width, games[0][0].shape[1]), np.float32)
    actions, returns = np.zeros((steps, width), np.int64), np.zeros((steps, width), np.float32)
    mask, weights = np.zeros((steps, width), bool), np.zeros((steps, width), np.float32)
    for i, (o, a, r, w) in enumerate(games):
        n = len(o)
        obs[:n, i], actions[:n, i], returns[:n, i], mask[:n, i], weights[:n, i] = o, a, r, True, w
    return tuple(torch.from_numpy(x) for x in (obs, actions, returns, mask, weights))


def length_groups(games):
    """Games sorted by length and split so that no group pads a game to more than twice
    its length: short Easy games are not run through hundreds of padding steps of Pro."""
    groups = []
    for game in sorted(games, key=lambda g: len(g[0])):
        if groups and len(game[0]) <= 2 * len(groups[-1][0][0]):
            groups[-1].append(game)
        else:
            groups.append([game])
    return groups


def sil_update(model, optimizer, sil, c, rng):
    stats = defaultdict(list)
    if not sil.levels:
        return {}
    for _ in range(c['sil_updates']):
        if model.recurrent:
            parts = []
            for group in length_groups(sil.draw_games(c['sil_batch'], rng)):
                obs, actions, returns, mask, weights = pad_games(group)
                logits, values, _ = model.sequence(obs, model.initial_state(obs.shape[1]))
                parts.append((logits[mask], values[mask], actions[mask], returns[mask], weights[mask]))
            logits, values, actions, returns, weights = (torch.cat(x) for x in zip(*parts))
        else:
            obs, actions, returns = sil.sample(c['sil_batch'], rng)
            logits, values = model(obs)
            weights = torch.full((len(actions),), 1.0 / len(actions))   # equal steps per level already
        gap = (returns - values[:, 0]).clamp_min(0)
        logp = Categorical(logits=logits).log_prob(actions)
        policy_loss = -(weights * logp * gap.detach()).sum()
        value_loss = 0.5 * (weights * gap ** 2).sum()
        loss = c['sil_coef'] * (policy_loss + c['sil_value_coef'] * value_loss)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g['params']], c['max_grad_norm'])
        optimizer.step()
        stats['sil_policy_loss'].append(policy_loss.item())
        stats['sil_positive'].append((gap > 0).float().mean().item())
    result = {k: float(np.mean(v)) for k, v in stats.items()}
    result.update(sil_games=sil.games, sil_wins=sil.wins)
    return result


def env_options(c):
    """AgentEnv settings of a training configuration."""
    names = ('visit_bonus', 'bonus_cap', 'wand_bonus', 'death_penalty', 'align_bonus', 'gamma', 'macro', 'on_item', 'text',
             'frozen_penalty', 'kill_bonus', 'drop_penalty', 'waste_penalty', 'mirror_maps', 'map_pool', 'map_count')
    return {name: c[name] for name in names}


def make_envs(c):
    if c['env'] == 'wod':
        return VectorEnv(c['games'], seed=c.get('env_seed', c['seed']), workers=c['env_workers'],
                         processes=c['env_workers'] != 0, **env_options(c))
    if c['env'] == 'memory':
        return MemoryCue(c['num_envs'], seed=c['seed'], delay=c['delay'])
    return GymVector(c['env'], c['num_envs'], seed=c['seed'])


def entropy_coef(c, iteration, iterations):
    """Entropy bonus of this update: ent_coef, or linear from ent_coef to ent_final when ent_final is set.

    A lower entropy bonus at the end makes the policy surer of its choices, so the greedy policy
    of the checkpoint plays more like the sampled one that was trained.
    """
    if c['ent_final'] is None:
        return c['ent_coef']
    return c['ent_coef'] + (c['ent_final'] - c['ent_coef']) * (iteration - 1) / max(1, iterations - 1)


def check_config(c):
    positive = ('steps', 'num_steps', 'num_minibatches', 'update_epochs', 'save_every', 'log_every')
    if any(c[k] <= 0 for k in positive):
        raise ValueError(f'These settings must be positive: {positive}')
    if c['env'] == 'wod' and not c['games']:
        raise ValueError('Use at least one game')
    if not (0 <= c['gamma'] <= 1 and 0 <= c['gae_lambda'] <= 1 and c['clip_coef'] > 0 and c['learning_rate'] > 0):
        raise ValueError('Invalid gamma, gae_lambda, clip_coef or learning_rate')
    if c['ent_coef'] < 0 or (c['ent_final'] is not None and c['ent_final'] < 0):
        raise ValueError('ent_coef and ent_final must not be negative')
    if c['lstm'] < 0:
        raise ValueError('lstm must be 0 (off) or the number of LSTM units')
    if c['rnd'] and not 0 < c['rnd_update_proportion'] <= 1:
        raise ValueError('rnd_update_proportion must be in (0, 1]')
    if c['macro'] and c['env'] != 'wod':
        raise ValueError('Macro-actions exist only for MiniHack (env wod)')
    if (c['text'] or c['on_item']) and c['env'] != 'wod':
        raise ValueError('The on_item and text inputs exist only for MiniHack (env wod)')
    if c['adaptive_levels'] and (c['env'] != 'wod' or not 0 <= c['min_level_share'] * len(set(c['games'])) <= 1):
        raise ValueError('adaptive_levels needs MiniHack (env wod) and min_level_share * levels in [0, 1]')


def level_mix(window, levels, min_share):
    """Adaptive level mix: (target share of training steps, probability of the next game) per LEVELS.

    Each level in levels gets at least min_share of the steps; the rest is split in
    proportion to its recent loss rate (1 - win rate over the games in window), so
    levels the agent already solves get little more than min_share. Games differ in
    length (an Easy win takes a few steps, a Pro game hundreds), so the probability
    of the next game is the step share divided by the level's mean game length.
    """
    recent = {level: window.get(level) for level in levels}
    losses = np.array([1 - np.mean([g['success'] for g in games]) if games else 1.0
                       for games in recent.values()])
    if losses.sum() == 0:
        losses = np.ones(len(levels))
    shares = min_share + (1 - len(levels) * min_share) * losses / losses.sum()
    known = [np.mean([g['steps'] for g in games]) for games in recent.values() if games]
    default = np.mean(known) if known else 1.0
    lengths = np.array([np.mean([g['steps'] for g in games]) if games else default for games in recent.values()])
    target, games = np.zeros(len(LEVELS)), np.zeros(len(LEVELS))
    index = [LEVELS.index(level) for level in levels]
    target[index] = shares
    games[index] = shares / lengths
    return target, games / games.sum()


def progress(window):
    """Mean return and win rate per level over the most recent finished games."""
    out = {}
    for level, games in window.items():
        out[level] = dict(games=len(games), mean_return=round(float(np.mean([g['native_return'] for g in games])), 3))
        if 'success' in games[0]:
            out[level]['success'] = round(float(np.mean([g['success'] for g in games])), 3)
    return out


DEFAULTS = dict(lstm=0, ent_final=None, wand_bonus=0.0, death_penalty=0.0, align_bonus=0.0, frozen_penalty=0.0,
                kill_bonus=0.0, drop_penalty=0.0, waste_penalty=0.0,
                macro=False, on_item=False, text=False, mirror_maps=True,
                map_pool=None, map_count=None, env_workers=None,
                adaptive_levels=False, min_level_share=0.05,
                rnd=False, rnd_ext_coef=2.0, rnd_int_coef=1.0, rnd_gamma=0.99,
                rnd_update_proportion=0.25, rnd_hidden=256, rnd_output=64,
                sil=False, sil_coef=1.0, sil_value_coef=0.01, sil_updates=4, sil_batch=512, sil_capacity=50000,
                resume_warmup=200)


# // START GENAI — Claude, 26.12.2026
def save_state(path, step, model, optimizer, rnd):
    """Everything a run needs to go on after an interruption, but the games in progress and the won games kept for imitation."""
    state = dict(step=step, model=model.state_dict(), optimizer=optimizer.state_dict())
    if rnd is not None:
        stats = {name: [s.mean, s.var, torch.tensor(s.count, dtype=torch.float64)] for name, s in (('obs', rnd.obs_stats), ('return', rnd.return_stats))}
        state['rnd'] = dict(networks=rnd.state_dict(), stats=stats, discounted=rnd.discounted)
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def find_checkpoint(out):
    """(moves done, saved state or None, weights) of an interrupted run; (0, None, None) if it has saved nothing yet."""
    states = [torch.load(path, weights_only=True) for path in [out / 'state.pt'] if path.exists()]
    steps = sorted(out.glob('step-*.npz'))
    if states and (not steps or states[0]['step'] >= int(steps[-1].stem.split('-')[1])):
        return states[0]['step'], states[0], states[0]['model']
    if steps:
        return int(steps[-1].stem.split('-')[1]), None, load_model(steps[-1]).state_dict()
    return 0, None, None


def restore(state, optimizer, rnd):
    optimizer.load_state_dict(state['optimizer'])
    if rnd is not None:
        rnd.load_state_dict(state['rnd']['networks'])
        rnd.discounted = state['rnd']['discounted']
        for name, stats in (('obs', rnd.obs_stats), ('return', rnd.return_stats)):
            stats.mean, stats.var, count = state['rnd']['stats'][name]
            stats.count = float(count)


def cut_log(path, step):
    """Remove the rows after `step` from the end of a log: these moves are played again. Returns the last row that stays."""
    data = path.read_bytes() if path.exists() else b''
    end, last = len(data), None
    while end and last is None:
        begin = data.rfind(b'\n', 0, end - 1) + 1
        try:
            row = json.loads(data[begin:end])
            last = row if row['global_step'] <= step else None
        except ValueError:   # the last row may be cut off in the middle
            pass
        end = end if last is not None else begin
    if path.exists():
        os.truncate(path, end)
    return last
# // END GENAI


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', type=Path, default=Path('configs/ppo.json'))
    p.add_argument('--out', type=Path, default=Path('runs/ppo'))
    p.add_argument('--steps', type=int, help='Override total game steps')
    p.add_argument('--seed', type=int)
    p.add_argument('--games', nargs='+', help='MiniHack: one level name per parallel game, e.g. Easy Medium Medium')
    p.add_argument('--levels', nargs='+', help='MiniHack: shorthand with --envs-per-level for equal shares')
    p.add_argument('--envs-per-level', type=int, default=1)
    p.add_argument('--lstm', type=int, help='LSTM units (0 = no memory)')
    p.add_argument('--rnd', action=argparse.BooleanOptionalAction, help='Curiosity bonus (RND) on or off')
    p.add_argument('--wand-bonus', type=float, help='Training reward for picking up a wand (shaping)')
    p.add_argument('--death-penalty', type=float, help='Training penalty for dying')
    p.add_argument('--align-bonus', type=float, help='Potential for holding a wand in line with a monster (shaping)')
    p.add_argument('--frozen-penalty', type=float,
                   help='Training penalty per input without game time after 2 such inputs in a row')
    p.add_argument('--kill-bonus', type=float,
                   help='Training reward, once per game, for the first "You kill" game message (shaping)')
    p.add_argument('--drop-penalty', type=float,
                   help='Training penalty per item that leaves the inventory, e.g. thrown (shaping)')
    p.add_argument('--waste-penalty', type=float,
                   help='Training penalty per game message of a wasted input, e.g. "What a strange direction!" (shaping)')
    p.add_argument('--macro', action=argparse.BooleanOptionalAction, help='Zap macro-actions instead of z and f')
    p.add_argument('--sil', action=argparse.BooleanOptionalAction, help='Self-imitation of won games on or off')
    p.add_argument('--ent-coef', type=float, help='Entropy bonus coefficient')
    p.add_argument('--ent-final', type=float, help='Entropy bonus at the end of training, reached linearly from '
                   'ent_coef (default: constant ent_coef)')
    p.add_argument('--clip-vloss', action=argparse.BooleanOptionalAction, help='Clip the value loss as in PPO')
    p.add_argument('--visit-bonus', type=float, help='Training reward per newly visited square')
    p.add_argument('--bonus-cap', type=float, help='Most visit bonus per game')
    p.add_argument('--on-item', action=argparse.BooleanOptionalAction,
                   help='Extra input: 1 when an object lies under the player')
    p.add_argument('--text', action=argparse.BooleanOptionalAction,
                   help='Extra input: hashed bag of words of the current and previous game message')
    p.add_argument('--mirror-maps', action=argparse.BooleanOptionalAction,
                   help='Flip generated training maps at random (default on); evaluation always flips them')
    p.add_argument('--map-pool', help='Folder of maps compiled ahead of time (map_pool.py); default: compile every map on the spot')
    p.add_argument('--map-count', type=int, help='Train on only the first N maps of each level in the pool')
    p.add_argument('--env-workers', type=int, help='Processes that step the games (default: one per game, at most 8; 0: all games in the training '
                                                    'process, which costs the least processor time per step)')
    p.add_argument('--adaptive-levels', action=argparse.BooleanOptionalAction,
                   help='Choose the level of each next game by recent win rate (levels of --games/--levels only)')
    p.add_argument('--min-level-share', type=float,
                   help='With --adaptive-levels: least share of training steps per level (default 0.05)')
    p.add_argument('--init-from', type=Path, help='Start from the weights of a PPO checkpoint with the same network '
                   '(curriculum); the optimizer and the RND networks start fresh')
    p.add_argument('--save-every', type=int, help='Moves between two checkpoints')
    p.add_argument('--resume', action='store_true',
                   help='Go on with the run in --out if it was interrupted (nothing to do if it is finished). First the policy plays '
                        'resume_warmup iterations without learning, which are not counted: they fill the memory of won games and, if only '
                        'the weights were saved, teach the new curiosity networks and set the step sizes of the optimizer')
    a = p.parse_args()
    c = {**DEFAULTS, **json.loads(a.config.read_text())}
    if a.levels:
        c['games'] = [level for _ in range(a.envs_per_level) for level in a.levels]
    for key, value in (('steps', a.steps), ('seed', a.seed), ('games', a.games), ('lstm', a.lstm), ('rnd', a.rnd),
                       ('wand_bonus', a.wand_bonus), ('death_penalty', a.death_penalty),
                       ('align_bonus', a.align_bonus), ('frozen_penalty', a.frozen_penalty),
                       ('kill_bonus', a.kill_bonus), ('drop_penalty', a.drop_penalty),
                       ('waste_penalty', a.waste_penalty),
                       ('macro', a.macro), ('sil', a.sil), ('ent_coef', a.ent_coef), ('ent_final', a.ent_final),
                       ('clip_vloss', a.clip_vloss),
                       ('visit_bonus', a.visit_bonus), ('bonus_cap', a.bonus_cap),
                       ('on_item', a.on_item), ('text', a.text), ('mirror_maps', a.mirror_maps), ('adaptive_levels', a.adaptive_levels),
                       ('map_pool', a.map_pool), ('map_count', a.map_count), ('env_workers', a.env_workers),
                       ('min_level_share', a.min_level_share), ('save_every', a.save_every)):
        if value is not None:
            c[key] = value
    if a.init_from:
        c['init_from'] = dict(path=str(a.init_from), sha256=hashlib.sha256(a.init_from.read_bytes()).hexdigest())
        # A resumed run with the same seed would replay the same game seeds as the run it resumes;
        # games of a resumed run draw from a seed derived from the checkpoint instead.
        c.setdefault('env_seed', int(np.random.SeedSequence([c['seed'], int(c['init_from']['sha256'][:8], 16)])
                                     .generate_state(1)[0] % 2**31))
    try:
        check_config(c)
    except ValueError as error:
        p.error(str(error))
    # // START GENAI — Claude, 26.12.2026
    done, state_, weights = 0, None, None   # moves already learned from
    going_on = a.resume and (a.out / 'config.json').exists()
    if going_on:
        summary = a.out / 'summary.json'
        if summary.exists() and json.loads(summary.read_text())['status'] == 'finished':
            print('This run is finished already.', flush=True)
            return
        before = json.loads((a.out / 'config.json').read_text())
        other = [k for k in c if k in before and k not in ('num_envs', 'env_workers') and before[k] != json.loads(json.dumps(c[k]))]
        if other:
            p.error(f'--resume: the run in {a.out} has other settings: {other}')
        done, state_, weights = find_checkpoint(a.out)
    seed = c['seed'] if not done else int(np.random.SeedSequence([c['seed'], done]).generate_state(1)[0] % 2**31)   # not the same games again
    # // END GENAI
    a.out.mkdir(parents=True, exist_ok=going_on)  # never overwrite earlier evidence

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    envs = make_envs({**c, 'seed': seed, 'env_seed': seed} if done else c)
    n, steps = envs.num_envs, c['num_steps']
    batch_size = n * steps
    iterations = max(1, c['steps'] // batch_size)
    c.update(num_envs=n, batch_size=batch_size, iterations=iterations)
    if not done:
        (a.out / 'config.json').write_text(json.dumps(c, indent=2) + '\n')

    heads = 2 if c['rnd'] else 1
    model = ActorCritic(envs.obs_dim, envs.n_actions, c['hidden'], c['activation'], c['shared'], c['lstm'], heads)
    if a.init_from:
        start = load_model(a.init_from)
        if start.meta != model.meta:
            p.error(f'--init-from network {start.meta} differs from this run {model.meta}')
        model.load_state_dict(start.state_dict())
        model.train()
    if weights is not None:
        model.load_state_dict(weights)
    groups = [dict(params=list(model.parameters()))]
    rnd = None
    if c['rnd']:
        # The curiosity bonus sees the inputs without the message, so text changes only what the policy sees.
        rnd_inputs = envs.obs_dim - (TEXT_DIM if c['text'] else 0)
        rnd = RND(rnd_inputs, c['rnd_hidden'], c['rnd_output'], c['rnd_gamma'], c['rnd_update_proportion'])
        groups.append(dict(params=list(rnd.predictor.parameters())))
    optimizer = torch.optim.Adam(groups, lr=c['learning_rate'], eps=1e-5)
    if state_ is not None:
        restore(state_, optimizer, rnd)
    sil = SelfImitation(n, c['gamma'], c['sil_capacity']) if c['sil'] else None
    rollout = dict(obs=torch.zeros(steps, n, envs.obs_dim), next_obs=torch.zeros(steps, n, envs.obs_dim),
                   actions=torch.zeros(steps, n, dtype=torch.long), logp=torch.zeros(steps, n),
                   rewards=torch.zeros(steps, n), values=torch.zeros(steps, n, heads),
                   ends=torch.zeros(steps, n, dtype=torch.bool), first=torch.zeros(steps, n, dtype=torch.bool))

    window = defaultdict(lambda: deque(maxlen=100))
    mix_levels = [level for level in LEVELS if level in c['games']] if c['adaptive_levels'] else None
    global_step, status, started = done, 'failed', time.monotonic()
    first_iteration, warmup, last_row = done // batch_size + 1, 0, None
    if going_on:
        cut_log(a.out / 'episodes.jsonl', done)
        last_row = cut_log(a.out / 'metrics.jsonl', done)
    if done:
        warmup = c['resume_warmup']
        with (a.out / 'resumed.jsonl').open('a') as file:
            file.write(json.dumps(dict(global_step=done, time=time.strftime('%Y-%m-%d %H:%M:%S'), only_weights=state_ is None,
                                       warmup_moves=warmup * batch_size, env_seed=seed)) + '\n')
    earlier = last_row['seconds'] if last_row else 0.0   # seconds of the parts before this one
    for number in (signal.SIGINT, signal.SIGTERM):   # Ctrl-C, which background programs ignore otherwise; the computer shuts down
        signal.signal(number, signal.default_int_handler)
    try:
        obs = torch.as_tensor(envs.reset())
        state = model.initial_state(n)
        first = torch.ones(n, dtype=torch.bool)
        with (a.out / 'episodes.jsonl').open('a', buffering=1) as episodes, \
                (a.out / 'metrics.jsonl').open('a', buffering=1) as metrics:
            for iteration in range(first_iteration - warmup, iterations + 1):
                warming = iteration < first_iteration   # after an interruption: play and measure, but leave the policy as it is
                rate = c['learning_rate']
                if c['anneal_lr']:
                    rate *= 1 - (max(iteration, first_iteration) - 1) / iterations
                for i, group in enumerate(optimizer.param_groups):   # the policy; the predictor of the curiosity bonus
                    group['lr'] = 0.0 if warming and i == 0 else rate
                # The update replays every game of this rollout from this memory.
                rollout['state'] = None if state is None else tuple(s.clone() for s in state)

                # 1. Collect: the current policy plays num_steps in every game.
                for t in range(steps):
                    with torch.no_grad():
                        logits, values, state = model.step(obs, state, first)
                        dist = Categorical(logits=logits)
                        action = dist.sample()
                    rollout['obs'][t], rollout['first'][t] = obs, first
                    rollout['actions'][t], rollout['logp'][t], rollout['values'][t] = action, dist.log_prob(action), values
                    next_obs, rewards, ends, infos = envs.step(action.numpy())
                    global_step += 0 if warming else n
                    rollout['rewards'][t] = torch.from_numpy(rewards)
                    rollout['ends'][t] = first = torch.from_numpy(ends)
                    if sil is not None:
                        sil.record(obs, action, rewards, ends, infos)
                    for info in infos:
                        if info is not None:
                            if not warming:
                                episodes.write(json.dumps(dict(global_step=global_step, **info)) + '\n')
                            window[info['level']].append(info)
                    obs = rollout['next_obs'][t] = torch.as_tensor(next_obs)

                # 2. Advantages, bootstrapping from the critic after the last step.
                extra = {}
                if mix_levels:
                    target, chance = level_mix(window, mix_levels, c['min_level_share'])
                    envs.set_level_weights(chance)
                    extra.update(level_share={l: round(float(x), 3) for l, x in zip(LEVELS, target) if l in mix_levels},
                                 level_chance={l: round(float(x), 3) for l, x in zip(LEVELS, chance) if l in mix_levels})
                with torch.no_grad():
                    next_values = model.step(obs, state, first)[1]
                    advantages, returns = compute_gae(rollout['rewards'], rollout['values'][..., 0], rollout['ends'],
                                                      next_values[:, 0], c['gamma'], c['gae_lambda'])
                    if rnd is not None:
                        # The bonus does not stop at game ends: novelty carries over to the next game.
                        rnd.update_obs_stats(rollout['next_obs'])
                        bonus, raw = rnd.intrinsic_reward(rollout['next_obs'])
                        int_advantages, int_returns = compute_gae(
                            bonus, rollout['values'][..., 1], torch.zeros_like(rollout['ends']),
                            next_values[:, 1], c['rnd_gamma'], c['gae_lambda'])
                        advantages = c['rnd_ext_coef'] * advantages + c['rnd_int_coef'] * int_advantages
                        returns = torch.stack([returns, int_returns], -1)
                        extra.update(bonus_mean=float(bonus.mean()), bonus_raw_mean=float(raw.mean()),
                                     bonus_by_game=[round(float(x), 4) for x in bonus.mean(0)])
                    else:
                        returns = returns[..., None]
                rollout['advantages'], rollout['returns'] = advantages, returns

                # 3. Learn from this rollout, then it is discarded.
                stats = ppo_update(model, optimizer, rollout, c, rng, rnd, entropy_coef(c, iteration, iterations))
                if sil is not None:
                    stats.update(sil_update(model, optimizer, sil, c, rng))
                if warming:
                    if iteration == first_iteration - 1:
                        print(json.dumps(dict(resumed_at=global_step, warmup_moves=warmup * batch_size, recent=progress(window))), flush=True)
                    continue

                seconds = earlier + time.monotonic() - started
                row = dict(iteration=iteration, global_step=global_step, seconds=round(seconds, 1),
                           sps=round(global_step / seconds), learning_rate=optimizer.param_groups[0]['lr'],
                           rollout_reward=float(rollout['rewards'].sum() / n), **stats, **extra)
                metrics.write(json.dumps(row) + '\n')
                if iteration % c['log_every'] == 0 or iteration == iterations:
                    shown = dict(step=global_step, sps=row['sps'], entropy=round(stats['entropy'], 3),
                                 approx_kl=round(stats['approx_kl'], 4),
                                 explained_variance=round(stats['explained_variance'], 3))
                    if rnd is not None:
                        shown['bonus_raw'] = round(extra['bonus_raw_mean'], 4)
                    if mix_levels:
                        shown['level_share'] = extra['level_share']
                    print(json.dumps(dict(**shown, recent=progress(window))), flush=True)
                done = global_step
                if global_step // c['save_every'] != (global_step - batch_size) // c['save_every']:
                    save_model(model, a.out / f'step-{global_step:09d}.npz')
                    save_state(a.out / 'state.pt', done, model, optimizer, rnd)
        status = 'finished'
    except KeyboardInterrupt:
        status = 'interrupted'
        print('Interrupted; saving the latest policy.', flush=True)
    finally:
        if status == 'interrupted' and done:
            save_state(a.out / 'state.pt', done, model, optimizer, rnd)
        envs.close()
        save_model(model, a.out / 'latest.npz')
        summary = dict(status=status, steps=global_step, seconds=round(earlier + time.monotonic() - started, 1),
                       recent=progress(window))
        (a.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary), flush=True)
    if status == 'interrupted':
        raise SystemExit(130)   # not a success: what comes next in a job must not take it for a finished run


if __name__ == '__main__':
    main()
