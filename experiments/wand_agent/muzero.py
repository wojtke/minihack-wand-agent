"""A small MuZero: the network learns its own model of the game, searches in it before every move and
then learns from what the search found.

    python -m wand_agent.muzero --init-from runs/x/latest.npz --steps 10000000 --out runs/muzero/x

After Schrittwieser et al. (2020), with the search of Gumbel MuZero (Danihelka et al., 2022), which is
made for few simulations. Own code; no MuZero library is used.

The network is a trained PPO agent (ppo.ActorCritic) plus a model:
  agent   screen -> features e -> memory (h, c) of its LSTM -> policy and value
  model   (e, h, c) and an input -> features of the next screen, reward, does the game end;
          the agent's own LSTM, actor and critic then give the next memory, policy and value.
So the model never draws the next screen. It only has to predict what the search needs: rewards, how
good the next situation is, and which input is good there.

One iteration, like in PPO: play num_steps in every game, choosing each input by search; then learn
from recent games. Imagined and real steps are compared for `unroll` steps ahead:
  policy  towards the improved policy of the search
  value   towards the return that followed (lambda-return, as the critic in PPO)
  reward, end of the game   towards what happened
  features of the next screen   towards the features of the real one ("consistency", EfficientZero)

The games are split into two groups that take turns: one steps in other processes while the search
works for the other. `copies` = parallel games per entry of `games`.

With --init-from the first `model_steps` real steps only teach the model, from the games of the given
agent; then everything learns. Simulations = 0 is the agent without search.
"""
# // START GENAI — Claude, 24.12.2026
import argparse
import hashlib
import json
import math
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .features import layout
from .ppo import ActorCritic, compute_gae, level_mix, load_model, make_envs, progress
from .native import ALL_LEVELS as LEVELS


class MuZeroNet(nn.Module):
    def __init__(self, agent, width=256):
        super().__init__()
        if not agent.recurrent:
            raise ValueError('MuZero here needs an agent with memory (lstm > 0)')
        self.agent, self.width = agent, width
        self.features, self.memory, self.n_actions = agent.meta['hidden'][-1], agent.meta['lstm'], agent.meta['n_actions']
        self.trunk = nn.Sequential(nn.Linear(self.features + 2 * self.memory + self.n_actions, width), nn.ReLU(),
                                   nn.Linear(width, width), nn.ReLU())
        self.next_features = nn.Linear(width, self.features)
        self.reward = nn.Linear(width, 1)
        self.end = nn.Linear(width, 1)
        nn.init.zeros_(self.reward.weight), nn.init.zeros_(self.reward.bias)
        nn.init.constant_(self.end.bias, -4.0)   # most steps do not end the game

    def model_parameters(self):
        return [p for part in (self.trunk, self.next_features, self.reward, self.end) for p in part.parameters()]

    def imagine(self, e, h, c, action):
        """[B, ...] state and inputs -> next (e, h, c), reward [B], logit of "the game ends" [B]."""
        x = self.trunk(torch.cat([e, h, c, F.one_hot(action, self.n_actions).float()], -1))
        e = e + self.next_features(x)   # features change little from screen to screen
        e = F.relu(e) if self.agent.meta['activation'] == 'relu' else e.clamp(-1, 1)
        _, (h, c) = self.agent.lstm(e[None], (h[None], c[None]))
        return e, h[0], c[0], self.reward(x)[:, 0], self.end(x)[:, 0]

    def observe(self, obs, state, first):
        """Real screens [T, N, D] in order -> e, h, c, each [T, N, ...] (after reading every screen)."""
        steps, n = obs.shape[:2]
        e = self.agent.body(obs.reshape(steps * n, -1)).reshape(steps, n, -1)
        (h, c), hs, cs = state, [], []
        for t in range(steps):
            keep = (~first[t]).float().view(1, n, 1)
            _, (h, c) = self.agent.lstm(e[t:t + 1], (h * keep, c * keep))
            hs.append(h[0])
            cs.append(c[0])
        return e, torch.stack(hs), torch.stack(cs)

    def predict(self, h):
        return self.agent.actor(h), self.agent.critic(h)[..., 0]


def save(net, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, kind=np.array('muzero'), meta=np.array(json.dumps(dict(agent=net.agent.meta, width=net.width))),
                            **{f'w/{k}': v.detach().numpy() for k, v in net.state_dict().items()})
    temporary.replace(path)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        if str(data['kind']) != 'muzero':
            raise ValueError(f'{path} is not a MuZero checkpoint')
        meta = json.loads(str(data['meta']))
        net = MuZeroNet(ActorCritic(**meta['agent']), meta['width'])
        net.load_state_dict({k[2:]: torch.from_numpy(data[k].copy()) for k in data.files if k.startswith('w/')})
    return net.eval()


# --- the same network in numpy: many tiny calls are faster there --------------------------

def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


class Fast:
    """The current weights of a MuZeroNet for playing and searching."""

    def __init__(self, net):
        self.net, self.n_actions = net, net.n_actions
        self.refresh()

    def refresh(self):
        w = {k: v.detach().numpy() for k, v in self.net.state_dict().items()}
        pair = lambda name: (w[name + '.weight'].T.copy(), w[name + '.bias'].copy())
        relu = self.net.agent.meta['activation'] == 'relu'
        self.act = (lambda x: np.maximum(x, 0)) if relu else np.tanh
        self.low, self.high = (0, None) if relu else (-1, 1)
        self.body = [pair(f'agent.body.{2 * i}') for i in range(len(self.net.agent.meta['hidden']))]
        self.lstm = (np.concatenate([w['agent.lstm.weight_ih_l0'], w['agent.lstm.weight_hh_l0']], 1).T.copy(),
                     w['agent.lstm.bias_ih_l0'] + w['agent.lstm.bias_hh_l0'])
        actor, critic = pair('agent.actor'), pair('agent.critic')
        self.heads = np.concatenate([actor[0], critic[0][:, :1]], 1), np.concatenate([actor[1], critic[1][:1]])
        self.trunk = [pair('trunk.0'), pair('trunk.2')]
        parts = [pair('next_features'), pair('reward'), pair('end')]
        self.outs = np.concatenate([p[0] for p in parts], 1), np.concatenate([p[1] for p in parts])

    def _remember(self, e, h, c):
        n = h.shape[1]
        g = np.concatenate([e, h], 1) @ self.lstm[0] + self.lstm[1]
        c = _sigmoid(g[:, n:2 * n]) * c + _sigmoid(g[:, :n]) * np.tanh(g[:, 2 * n:3 * n])
        return _sigmoid(g[:, 3 * n:]) * np.tanh(c), c

    def _predict(self, h):
        out = h @ self.heads[0] + self.heads[1]
        return out[:, :-1], out[:, -1]

    def observe(self, obs, h, c):
        """Real screens [B, D] and memory -> (e, h, c), logits, value."""
        e = obs
        for weight, bias in self.body:
            e = self.act(e @ weight + bias)
        h, c = self._remember(e, h, c)
        return (e, h, c), *self._predict(h)

    def imagine(self, e, h, c, action):
        """-> next (e, h, c), reward, chance that the game goes on, logits, value."""
        x = np.concatenate([e, h, c, np.eye(self.n_actions, dtype=np.float32)[action]], 1)
        for weight, bias in self.trunk:
            x = np.maximum(x @ weight + bias, 0)
        out = x @ self.outs[0] + self.outs[1]
        e = np.clip(e + out[:, :-2], self.low, self.high)
        h, c = self._remember(e, h, c)
        return (e, h, c), out[:, -2], _sigmoid(-out[:, -1]), *self._predict(h)


# --- search -------------------------------------------------------------------------------

def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def visit_plan(actions, simulations):
    """Sequential halving: how often an input must have been tried to be tried now. All candidates get
    a few simulations, then the better half gets more, and so on."""
    if actions <= 1:
        return list(range(simulations))
    rounds, plan, visits, left = math.ceil(math.log2(actions)), [], [0] * actions, actions
    while len(plan) < simulations:
        for _ in range(max(1, simulations // (rounds * left))):
            plan += visits[:left]
            visits = [v + 1 for v in visits[:left]] + visits[left:]
        left = max(2, left // 2)
    return plan[:simulations]


def completed(q, visits, prior, value):
    """Q of every input. For inputs not tried yet: the network's value mixed with the Q of the tried ones."""
    tried, total = visits > 0, visits.sum(-1, keepdims=True)
    share = np.where(tried, np.maximum(prior, 1e-12), 0)
    mean = (share * q).sum(-1, keepdims=True) / np.maximum(share.sum(-1, keepdims=True), 1e-12)
    return np.where(tried, q, (value[:, None] + total * mean) / (total + 1))


def search(model, state, logits, value, simulations, rng, gamma=0.99, noise=1.0, considered=8, trust=0.1):
    """Gumbel MuZero search for B situations at once.

    model.imagine(e, h, c, action): the learned model. noise: 1 while training (tries different inputs),
    0 for play. trust: weight of Q against the policy; a difference of 1 in return outweighs a policy
    ratio of about exp(50 * trust).
    Returns (input [B], improved policy [B, A], value of the situation [B]).
    """
    n, actions = logits.shape
    g = np.arange(n)
    gumbel = noise * rng.gumbel(size=(n, actions)) if noise else np.zeros((n, actions))
    prior0 = log_softmax(logits)
    if simulations == 0:
        return (gumbel + prior0).argmax(1), np.exp(prior0), value
    size = simulations + 1
    states = [np.zeros((n, size, x.shape[1]), np.float32) for x in state]
    prior, values = np.zeros((n, size, actions)), np.zeros((n, size))
    visits, total = np.zeros((n, size, actions)), np.zeros((n, size, actions))
    reward, go_on = np.zeros((n, size, actions)), np.zeros((n, size, actions))
    child = np.full((n, size, actions), -1)
    for kept, x in zip(states, state):
        kept[:, 0] = x
    prior[:, 0], values[:, 0] = prior0, value

    def weigh(node):
        """trust * Q (completed) and the visits of the inputs at each game's current node."""
        count = visits[g, node]
        q = completed(total[g, node] / np.maximum(count, 1), count, np.exp(prior[g, node]), values[g, node])
        return trust * (50 + count.max(-1, keepdims=True)) * q, count, q

    for i, wanted in enumerate(visit_plan(min(considered, actions), simulations)):
        node, live, path = np.zeros(n, int), np.ones(n, bool), []
        leaf, chosen = np.zeros(n, int), np.zeros(n, int)
        while live.any():
            bonus, count, _ = weigh(node)
            if not path:
                score = np.where(count == wanted, gumbel + prior0 + bonus, -np.inf)
            else:   # inside the tree: keep the visits in proportion to the improved policy
                score = np.exp(log_softmax(prior[g, node] + bonus)) - count / (1 + count.sum(-1, keepdims=True))
            action = score.argmax(-1)
            path.append((node, action, live))
            below = child[g, node, action]
            new = live & (below < 0)
            leaf[new], chosen[new] = node[new], action[new]
            live = live & (below >= 0)
            node = np.where(live, below, node)
        here, r, on, new_logits, v = model.imagine(*(kept[g, leaf] for kept in states), chosen)
        for kept, x in zip(states, here):
            kept[:, i + 1] = x
        prior[:, i + 1], values[:, i + 1] = log_softmax(new_logits), v
        reward[g, leaf, chosen], go_on[g, leaf, chosen], child[g, leaf, chosen] = r, on, i + 1
        back = v.astype(float)
        for node, action, on_path in reversed(path):
            back = np.where(on_path, reward[g, node, action] + gamma * go_on[g, node, action] * back, back)
            total[g, node, action] += np.where(on_path, back, 0)
            visits[g, node, action] += on_path
    bonus, count, q = weigh(np.zeros(n, int))
    improved = np.exp(log_softmax(prior0 + bonus))
    best = np.where(count == count.max(-1, keepdims=True), gumbel + prior0 + bonus, -np.inf).argmax(-1)
    return best, improved, (improved * q).sum(-1)


class MuZeroAgent:
    """Agent interface (agents.py): searches before every input, without noise."""
    macro = False

    def __init__(self, net, simulations=16, considered=8, trust=0.1, gamma=0.99):
        self.fast, self.settings = Fast(net), dict(simulations=simulations, considered=considered, trust=trust, gamma=gamma)
        self.on_item, self.text = layout(net.agent.meta['obs_dim'])
        self.memory = net.memory
        self.reset()

    def reset(self):
        self.h, self.c = np.zeros((1, self.memory), np.float32), np.zeros((1, self.memory), np.float32)

    def act(self, obs):
        state, logits, value = self.fast.observe(np.asarray(obs, np.float32)[None], self.h, self.c)
        _, self.h, self.c = state
        action, _, _ = search(self.fast, state, logits, value, rng=None, noise=0.0, **self.settings)
        return int(action[0])


# --- learning -----------------------------------------------------------------------------

def losses(net, batch, c, agent_learns=True):
    """batch: dict of [T, N] tensors (obs, first, actions, rewards, ends, policy, returns) and state, the memory before it."""
    with torch.set_grad_enabled(agent_learns):
        e, h, m = net.observe(batch['obs'], batch['state'], batch['first'])
        logits, values = net.predict(h)
    policy, returns = batch['policy'], batch['returns']
    cross = lambda target, z: -(target * z.log_softmax(-1)).sum(-1)
    out = dict(policy=cross(policy, logits).mean(), value=0.5 * ((values - returns) ** 2).mean())
    # Unroll the model from a part of the real steps, all at once.
    steps, n = batch['actions'].shape
    k = c['unroll']
    starts = torch.from_numpy(np.sort(c['rng'].choice(steps - k, max(1, int((steps - k) * c['unroll_share'])), replace=False)))
    pick = lambda x, d: x[starts + d].reshape(len(starts) * n, *x.shape[2:])
    e1, h1, m1 = pick(e, 0), pick(h, 0), pick(m, 0)
    alive = torch.ones(len(e1))
    sums = defaultdict(float)
    for d in range(k):
        e1, h1, m1, reward, end = net.imagine(e1, h1, m1, pick(batch['actions'], d))
        ends = pick(batch['ends'], d).float()
        sums['reward'] += (alive * (reward - pick(batch['rewards'], d)) ** 2).mean()
        sums['end'] += (alive * F.binary_cross_entropy_with_logits(end, ends, reduction='none')).mean()
        alive = alive * (1 - ends)
        logits, values = net.predict(h1)
        sums['model_policy'] += (alive * cross(pick(policy, d + 1), logits)).mean()
        sums['model_value'] += (alive * 0.5 * (values - pick(returns, d + 1)) ** 2).mean()
        sums['features'] += (alive * F.smooth_l1_loss(e1, pick(e, d + 1).detach(), reduction='none').mean(-1)).mean()
        # Half the gradient per step back in time, as in MuZero: long unrolls do not outweigh short ones.
        e1, h1, m1 = (0.5 * x + 0.5 * x.detach() for x in (e1, h1, m1))
    out.update({name: value / k for name, value in sums.items()})
    return out


WEIGHTS = dict(policy=1.0, value=0.5, model_policy=1.0, model_value=0.5, reward=5.0, end=1.0, features=2.0)
DEFAULTS = dict(copies=2, simulations=16, considered=8, trust=0.1, unroll=5, unroll_share=0.5, updates=8, columns=14, replay=20,
                num_steps=128, model_steps=1_000_000, learning_rate=1e-4, model_learning_rate=5e-4, width=256,
                max_grad_norm=1.0, save_every=500_000, log_every=10)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--init-from', type=Path, help='PPO checkpoint to start from; config.json next to it gives the levels and rewards')
    p.add_argument('--config', type=Path, help='PPO configuration of the task, when there is no --init-from')
    p.add_argument('--steps', type=int, default=10_000_000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--games', nargs='+', choices=LEVELS, help='Level of each parallel game (default: as the given agent)')
    p.add_argument('--map-pool')
    p.add_argument('--env-workers', type=int)
    p.add_argument('--out', type=Path, required=True)
    for name, value in DEFAULTS.items():
        p.add_argument('--' + name.replace('_', '-'), type=type(value), default=value)
    a = p.parse_args()
    if not a.init_from and not a.config:
        p.error('Give --init-from or --config')
    from .ppo import DEFAULTS as TASK
    source = a.config or a.init_from.parent / 'config.json'
    c = {**TASK, **json.loads(source.read_text())}
    c.update({name: getattr(a, name) for name in DEFAULTS}, seed=a.seed, steps=a.steps)
    for name in ('games', 'map_pool', 'env_workers'):
        if getattr(a, name) is not None:
            c[name] = getattr(a, name)
    if a.init_from:
        c.update(init_from=str(a.init_from), init_from_sha256=hashlib.sha256(a.init_from.read_bytes()).hexdigest())
    a.out.mkdir(parents=True, exist_ok=False)
    train(c, a.out, load_model(a.init_from) if a.init_from else None)


class Group:
    """Some of the parallel games. While one group makes its step in other processes, the search works for the next one."""

    def __init__(self, c):
        self.envs = make_envs(c)
        self.n, self.waiting = self.envs.num_envs, None

    def start(self, memory):
        self.obs, self.first = self.envs.reset(), np.ones(self.n, bool)
        self.h, self.m = np.zeros((self.n, memory), np.float32), np.zeros((self.n, memory), np.float32)

    def send(self, action):
        if hasattr(self.envs, 'send'):
            self.envs.send(action)
        else:
            self.waiting = self.envs.step(action)

    def receive(self):
        self.obs, rewards, self.first, infos = self.envs.receive() if self.waiting is None else self.waiting
        self.h, self.m = self.h * ~self.first[:, None], self.m * ~self.first[:, None]
        return rewards, self.first, infos


def groups_of(c):
    """Two groups of games (one for the small test tasks), each with its own seeds."""
    if c['env'] != 'wod' or len(c['games']) < 2:
        return [Group(c)]
    games = c['games'] * c['copies']
    return [Group({**c, 'games': games[i::2], 'env_seed': 2 * c['seed'] + i, 'env_workers': c['env_workers'] and max(1, c['env_workers'] // 2)})
            for i in (0, 1)]


def train(c, out, agent=None):
    torch.set_num_threads(1)
    torch.manual_seed(c['seed'])
    rng = np.random.default_rng(c['seed'])
    groups = groups_of(c)
    n, steps, gamma = sum(g.n for g in groups), c['num_steps'], c['gamma']
    envs = groups[0].envs
    if agent is None:
        agent = ActorCritic(envs.obs_dim, envs.n_actions, c['hidden'], c['activation'], True, c['lstm'], 1)
        c['model_steps'] = 0
    net = MuZeroNet(agent, c['width']).train()
    fast = Fast(net)
    (out / 'config.json').write_text(json.dumps(c, indent=2) + '\n')
    optimizer = torch.optim.Adam([dict(params=list(net.agent.parameters()), lr=c['learning_rate']),
                                  dict(params=net.model_parameters(), lr=c['model_learning_rate'])], eps=1e-5)
    rates = [g['lr'] for g in optimizer.param_groups]
    games = c.get('games') or []
    mix_levels = [level for level in LEVELS if level in games] if c['adaptive_levels'] else None
    window, replay = defaultdict(lambda: deque(maxlen=100)), deque(maxlen=c['replay'])
    batch_size = n * steps
    iterations = max(1, c['steps'] // batch_size)
    settings = {**c, 'rng': rng}
    global_step, status, started, spent = 0, 'failed', time.monotonic(), dict(search=0.0, game=0.0, learning=0.0)
    first_column = 0
    for g in groups:
        g.columns = slice(first_column, first_column + g.n)
        first_column += g.n
    try:
        for g in groups:
            g.start(net.memory)
        with (out / 'episodes.jsonl').open('w', buffering=1) as episodes, (out / 'metrics.jsonl').open('w', buffering=1) as metrics:

            def collect(g, t):
                """Wait for the step t of this group and note what happened in it."""
                clock = time.perf_counter()
                roll['rewards'][t, g.columns], roll['ends'][t, g.columns], infos = g.receive()
                spent['game'] += time.perf_counter() - clock
                for info in infos:
                    if info is not None:
                        episodes.write(json.dumps(dict(global_step=global_step + t * n, **info)) + '\n')
                        window[info['level']].append(info)

            for iteration in range(1, iterations + 1):
                model_only = global_step < c['model_steps']
                for group, rate in zip(optimizer.param_groups, rates):
                    group['lr'] = rate * max(0.05, 1 - (iteration - 1) / iterations)
                roll = dict(obs=np.zeros((steps, n, envs.obs_dim), np.float32), first=np.zeros((steps, n), bool),
                            actions=np.zeros((steps, n), np.int64), rewards=np.zeros((steps, n), np.float32),
                            ends=np.zeros((steps, n), bool), policy=np.zeros((steps, n, envs.n_actions), np.float32),
                            values=np.zeros((steps, n), np.float32),
                            state=(np.concatenate([g.h for g in groups]), np.concatenate([g.m for g in groups])))
                changed = 0
                for t in range(steps):
                    for g in groups:
                        if t:
                            collect(g, t - 1)
                        clock = time.perf_counter()
                        state, logits, value = fast.observe(g.obs, g.h, g.m)
                        # The first real steps only teach the model: the given agent plays as it is.
                        action, policy, _ = search(fast, state, logits, value, 0 if model_only else c['simulations'], rng, gamma,
                                                   1.0, c['considered'], c['trust'])
                        changed += int((policy.argmax(1) != logits.argmax(1)).sum())
                        for name, value_ in (('obs', g.obs), ('first', g.first), ('actions', action), ('policy', policy), ('values', value)):
                            roll[name][t, g.columns] = value_
                        _, g.h, g.m = state
                        spent['search'] += time.perf_counter() - clock
                        g.send(action)
                for g in groups:
                    collect(g, steps - 1)
                global_step += batch_size
                last = np.concatenate([fast.observe(g.obs, g.h, g.m)[2] for g in groups])
                roll = {k: tuple(map(torch.from_numpy, v)) if k == 'state' else torch.from_numpy(v) for k, v in roll.items()}
                roll['returns'] = compute_gae(roll['rewards'], roll['values'], roll['ends'], torch.from_numpy(last), gamma,
                                              c['gae_lambda'])[1]
                replay.append(roll)
                if mix_levels:
                    for g in groups:
                        g.envs.set_level_weights(level_mix(window, mix_levels, c['min_level_share'])[1])

                clock, stats = time.perf_counter(), defaultdict(list)
                for _ in range(c['updates']):
                    out_losses = losses(net, draw(replay, c['columns'], rng), settings, agent_learns=not model_only)
                    loss = sum(WEIGHTS[name] * value for name, value in out_losses.items() if value.requires_grad)
                    optimizer.zero_grad()
                    loss.backward()
                    if model_only:
                        for q in net.agent.parameters():
                            q.grad = None
                    if not torch.isfinite(loss):
                        raise RuntimeError('Nonfinite loss')
                    nn.utils.clip_grad_norm_(net.parameters(), c['max_grad_norm'])
                    optimizer.step()
                    for name, value in out_losses.items():
                        stats[name].append(float(value.detach()))
                fast.refresh()
                spent['learning'] += time.perf_counter() - clock

                seconds = time.monotonic() - started
                row = dict(iteration=iteration, global_step=global_step, seconds=round(seconds, 1), sps=round(global_step / seconds),
                           model_only=model_only, search_changes=round(changed / batch_size, 3),
                           **{k: round(float(np.mean(v)), 5) for k, v in stats.items()})
                metrics.write(json.dumps(row) + '\n')
                if iteration % c['log_every'] == 0 or iteration == iterations:
                    print(json.dumps({**row, 'spent': {k: round(v) for k, v in spent.items()}, 'recent': progress(window)}), flush=True)
                if global_step // c['save_every'] != (global_step - batch_size) // c['save_every']:
                    save(net, out / f'step-{global_step:09d}.npz')
        status = 'finished'
    except KeyboardInterrupt:
        status = 'interrupted'
        print('Interrupted; saving the latest network.', flush=True)
    finally:
        for g in groups:
            g.envs.close()
        save(net, out / 'latest.npz')
        summary = dict(status=status, steps=global_step, seconds=round(time.monotonic() - started, 1), recent=progress(window))
        (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary), flush=True)
    return net


def draw(replay, columns, rng):
    """Whole game columns from recent rollouts, joined side by side."""
    picks = [(replay[int(rng.integers(len(replay)))], int(rng.integers(replay[0]['actions'].shape[1]))) for _ in range(columns)]
    join = lambda key: torch.stack([r[key][:, i] for r, i in picks], 1)
    batch = {key: join(key) for key in ('obs', 'first', 'actions', 'rewards', 'ends', 'policy', 'returns')}
    batch['state'] = tuple(torch.stack([r['state'][k][i] for r, i in picks])[None] for k in (0, 1))
    return batch


if __name__ == '__main__':
    main()
# // END GENAI
