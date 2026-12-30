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
With --gradient 1 the policy also learns from what really happened, by PPO's clipped policy gradient. This is the
idea of Muesli (Hessel et al., 2021): the search compares inputs that were not played but is only as good as the
model; the gradient knows the truth, but only about the input that was played. From the same paper: --limit 1 lets
the search change the policy by a factor of e at most, so that a wrong value of the model does little harm.
--simulations 0 --imitate 0 --gradient 1 is the control: the same learning without any search, that is PPO.
Imitation is also a brake: the target is close to the policy of a moment ago, so it pulls back what the gradient has just taught.
--advice 1 --imitate 0 has no brake. Only what the search would change counts: the clipped gain of PPO, not for the input that was
played but for all of them, with the advantages that the model has found. Where the search agrees with the policy, nothing is taught.
--advice-from 0.2 teaches only loud advice (the size is the standard deviation of these advantages), --advice-to 0.2 only quiet advice.
--act network: the network chooses the inputs, as in PPO, and the search only gives a target to learn from.
--shared 0: the losses of the model do not change the agent, whose features and memory the model uses.

Every search makes the policy a little more certain, and imitating it makes that permanent, so the certainty adds up
from one iteration to the next. --entropy works against it; "entropy" and "search_kl" (how far the search moves the
policy) in metrics.jsonl show it.

The games are split into two groups that take turns: one steps in other processes while the search
works for the other. `copies` = parallel games per entry of `games`.

With --init-from the model comes first: the given agent plays `model_steps` real steps, some of them random
(the model must know what mistakes lead to), and the model alone learns from them in `model_updates` steps.
Then everything learns. --init-from a MuZero checkpoint goes straight to that second part.
Simulations = 0 is the agent without search.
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

from . import fast_lstm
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
        return e, *fast_lstm.run(self.agent.lstm, e, state, first)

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


def is_muzero(path):
    with np.load(path, allow_pickle=False) as data:
        return 'kind' in data.files and str(data['kind']) == 'muzero'


def load(path):
    if not is_muzero(path):
        raise ValueError(f'{path} is not a MuZero checkpoint')
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data['meta']))
        net = MuZeroNet(ActorCritic(**meta['agent']), meta['width'])
        net.load_state_dict({k[2:]: torch.from_numpy(data[k].copy()) for k in data.files if k.startswith('w/')})
    return net.eval()


# --- the same network in numpy: many tiny calls are faster there --------------------------

def _sigmoid(x):
    return 0.5 + 0.5 * np.tanh(0.5 * x)


def _layer(x, weight, bias):
    """x @ weight + bias. The product is left to torch: on a Mac it uses Apple's matrix unit, which numpy does not."""
    return torch.addmm(bias, torch.from_numpy(x), weight).numpy()


class Fast:
    """The current weights of a MuZeroNet for playing and searching."""

    def __init__(self, net):
        self.net, self.n_actions = net, net.n_actions
        self.refresh()

    def refresh(self):
        w = {k: v.detach() for k, v in self.net.state_dict().items()}
        pair = lambda name: (w[name + '.weight'].t().clone(), w[name + '.bias'].clone())
        relu = self.net.agent.meta['activation'] == 'relu'
        self.act = (lambda x: np.maximum(x, 0)) if relu else np.tanh
        self.low, self.high = (0, None) if relu else (-1, 1)
        self.body = [pair(f'agent.body.{2 * i}') for i in range(len(self.net.agent.meta['hidden']))]
        self.lstm = (torch.cat([w['agent.lstm.weight_ih_l0'], w['agent.lstm.weight_hh_l0']], 1).t().contiguous(),
                     w['agent.lstm.bias_ih_l0'] + w['agent.lstm.bias_hh_l0'])
        actor, critic = pair('agent.actor'), pair('agent.critic')
        self.heads = torch.cat([actor[0], critic[0][:, :1]], 1), torch.cat([actor[1], critic[1][:1]])
        self.trunk = [pair('trunk.0'), pair('trunk.2')]
        parts = [pair('next_features'), pair('reward'), pair('end')]
        self.outs = torch.cat([p[0] for p in parts], 1), torch.cat([p[1] for p in parts])

    def _remember(self, e, h, c):
        n = h.shape[1]
        g = _layer(np.concatenate([e, h], 1), *self.lstm)
        c = _sigmoid(g[:, n:2 * n]) * c + _sigmoid(g[:, :n]) * np.tanh(g[:, 2 * n:3 * n])
        return _sigmoid(g[:, 3 * n:]) * np.tanh(c), c

    def _predict(self, h):
        out = _layer(h, *self.heads)
        return out[:, :-1], out[:, -1]

    def observe(self, obs, h, c):
        """Real screens [B, D] and memory -> (e, h, c), logits, value."""
        e = obs
        for weight, bias in self.body:
            e = self.act(_layer(e, weight, bias))
        h, c = self._remember(e, h, c)
        return (e, h, c), *self._predict(h)

    def imagine(self, e, h, c, action):
        """-> next (e, h, c), reward, chance that the game goes on, logits, value."""
        x = np.concatenate([e, h, c, np.eye(self.n_actions, dtype=np.float32)[action]], 1)
        for weight, bias in self.trunk:
            x = np.maximum(_layer(x, weight, bias), 0)
        out = _layer(x, *self.outs)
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


def search(model, state, logits, value, simulations, rng, gamma=0.99, noise=1.0, considered=8, trust=0.1, limit=0.0, rescale=0):
    """Gumbel MuZero search for B situations at once.

    model.imagine(e, h, c, action): the learned model. noise: 1 while training (tries different inputs),
    0 for play. trust: weight of Q against the policy; a difference of 1 in return outweighs a policy
    ratio of about exp(50 * trust). limit: if not 0, the search changes the logits of the policy by at most so much; only
    in the real situation: in the imagined ones it looks for what is best according to the model. rescale=1: as published, the
    values of the inputs in a situation are first stretched to 0 ... 1, so the best and the worst always differ by the same
    amount, trust * (50 + visits), however small the real difference is; with 0 a small difference changes the policy little.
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
        low, high = q.min(-1, keepdims=True), q.max(-1, keepdims=True)
        bonus = trust * (50 + count.max(-1, keepdims=True)) * ((q - low) / np.maximum(high - low, 1e-8) if rescale else q)
        if limit and not node.any():   # measured from what the policy itself would get
            bonus = np.clip(bonus - (np.exp(prior[g, node]) * bonus).sum(-1, keepdims=True), -limit, limit)
        return bonus, count, q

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
    """Agent interface (agents.py): searches before every input. noise=0: always its first choice; noise=1: draws the input
    as in training (without simulations: from the policy), so it gets out of a loop in which its first choice would stay."""
    macro = False

    def __init__(self, net, simulations=16, considered=8, trust=0.1, gamma=0.99, limit=0.0, noise=0.0, rescale=0, seed=0):
        self.fast, self.rng = Fast(net), np.random.default_rng(seed)
        self.settings = dict(simulations=simulations, considered=considered, trust=trust, gamma=gamma, limit=limit, noise=noise, rescale=rescale)
        self.on_item, self.text = layout(net.agent.meta['obs_dim'])
        self.memory = net.memory
        self.reset()

    def reset(self):
        self.h, self.c = np.zeros((1, self.memory), np.float32), np.zeros((1, self.memory), np.float32)

    def act(self, obs):
        state, logits, value = self.fast.observe(np.asarray(obs, np.float32)[None], self.h, self.c)
        _, self.h, self.c = state
        action, _, _ = search(self.fast, state, logits, value, rng=self.rng, **self.settings)
        return int(action[0])


# --- learning -----------------------------------------------------------------------------

def cross_entropy(target, logits):
    return -(target * logits.log_softmax(-1)).sum(-1)


def unroll(net, start, actions, rewards, ends, features, policy, returns):
    """Imagine the next k steps of B real situations and compare each with what really followed.

    start: (e, h, m) [B, ...]; actions, rewards, ends [k, B]; features [k, B, F], policy [k, B, A] and returns [k, B]
    belong to the real screen after each step."""
    (e, h, m), k = start, len(actions)
    alive, sums = torch.ones(len(e)), defaultdict(float)
    for d in range(k):
        e, h, m, reward, end = net.imagine(e, h, m, actions[d])
        sums['reward'] += (alive * (reward - rewards[d]) ** 2).mean()
        sums['end'] += (alive * F.binary_cross_entropy_with_logits(end, ends[d].float(), reduction='none')).mean()
        alive = alive * (1 - ends[d].float())
        logits, values = net.predict(h)
        sums['model_policy'] += (alive * cross_entropy(policy[d], logits)).mean()
        sums['model_value'] += (alive * 0.5 * (values - returns[d]) ** 2).mean()
        sums['features'] += (alive * F.smooth_l1_loss(e, features[d], reduction='none').mean(-1)).mean()
        # Half the gradient per step back in time, as in MuZero: long unrolls do not outweigh short ones.
        e, h, m = (0.5 * x + 0.5 * x.detach() for x in (e, h, m))
    return {name: value / k for name, value in sums.items()}


def taught(size, c):
    """Which advice is taught? By its size, the standard deviation of the advantages under the policy."""
    return (size >= c.get('advice_from', 0.0)) & (size < c.get('advice_to', 1e9))


def losses(net, batch, c):
    """batch: dict of [T, N] tensors (obs, first, actions, rewards, ends, policy, advantages, returns) and state, the memory before it."""
    e, h, m = net.observe(batch['obs'], batch['state'], batch['first'])
    logits, values = net.predict(h)
    log_p = logits.log_softmax(-1)
    out = dict(policy=cross_entropy(batch['policy'], logits).mean(), value=0.5 * ((values - batch['returns']) ** 2).mean(),
               entropy=-(log_p.exp() * log_p).sum(-1).mean())
    if c['gradient']:
        ratio = (log_p.gather(-1, batch['actions'][..., None])[..., 0] - batch['log_p']).exp()
        gain = torch.minimum(ratio * batch['advantages'], ratio.clamp(1 - c['clip_coef'], 1 + c['clip_coef']) * batch['advantages'])
        out['gradient'] = -gain.mean()
    if c.get('advice'):
        old = batch['own']   # what the policy was when it played, for every input
        found = batch['policy'].clamp_min(1e-12).log() - old
        found = found - (old.exp() * found).sum(-1, keepdim=True)   # how much better than the policy itself is each input?
        ratio = (log_p - old).exp()
        gain = torch.minimum(ratio * found, ratio.clamp(1 - c['clip_coef'], 1 + c['clip_coef']) * found)
        size = (old.exp() * found ** 2).sum(-1).sqrt()
        out['advice'] = -(taught(size, c) * (old.exp() * gain).sum(-1)).mean()
    # Unroll the model from a part of the real steps, all at once.
    steps, n = batch['actions'].shape
    k = c['unroll']
    starts = torch.from_numpy(np.sort(c['rng'].choice(steps - k, max(1, int((steps - k) * c['unroll_share'])), replace=False)))
    pick = lambda x, d: x[starts + d].reshape(len(starts) * n, *x.shape[2:])
    follow = lambda x, first: torch.stack([pick(x, d + first) for d in range(k)])
    out.update(unroll(net, (pick(e, 0), pick(h, 0), pick(m, 0)), follow(batch['actions'], 0), follow(batch['rewards'], 0),
                      follow(batch['ends'], 0), follow(e.detach(), 1), follow(batch['policy'], 1), follow(batch['returns'], 1)))
    return out


class Lessons:
    """Games of the given agent as the model needs them: what the agent's network made of every screen, the input,
    the reward and the end of the game. The model must arrive at what the network makes of the real next screen."""

    def __init__(self):
        self.parts = []

    @torch.no_grad()
    def add(self, net, roll):
        e, h, m = net.observe(roll['obs'], tuple(v[None] for v in roll['state']), roll['first'])
        self.parts.append([x.numpy().astype(np.float16) for x in (e, h, m)]
                          + [roll['actions'].numpy().astype(np.int8), roll['rewards'].numpy(), roll['ends'].numpy()])

    def finish(self, held_out=0.1):
        """Join everything; the last share of the games is kept for checking."""
        e, h, m, *rest = (np.concatenate(column, 1) for column in zip(*self.parts))
        self.arrays, self.parts = (e, h, m, *rest), []
        self.split = max(1, int(e.shape[1] * (1 - held_out)))

    def save(self, path):
        np.savez(path, split=self.split, **{f'a{i}': x for i, x in enumerate(self.arrays)})

    @classmethod
    def load(cls, path):
        out = cls()
        with np.load(path) as data:
            out.split, out.arrays = int(data['split']), tuple(data[f'a{i}'] for i in range(6))
        return out

    def draw(self, net, size, k, rng, check=False):
        """Arguments of unroll() for `size` random situations."""
        e, h, m, actions, rewards, ends = self.arrays
        t, column = rng.integers(len(e) - k, size=size), rng.integers(*((self.split, e.shape[1]) if check else (0, self.split)), size=size)
        ahead = t + np.arange(k)[:, None]
        real = lambda x, at: torch.from_numpy(x[at, column].astype(np.float32))
        with torch.no_grad():
            logits, values = net.predict(real(h, ahead + 1))
        return ((real(e, t), real(h, t), real(m, t)), torch.from_numpy(actions[ahead, column].astype(np.int64)), real(rewards, ahead),
                torch.from_numpy(ends[ahead, column]), real(e, ahead + 1), logits.softmax(-1), values)


def step(net, optimizer, out, c):
    """One step of learning from the losses of a batch. The agent and the model are clipped apart: the gradient of the
    model is much larger, and clipped together it would leave the agent almost no step."""
    weights = {**WEIGHTS, 'policy': c['imitate'], 'gradient': c['gradient'], 'advice': c.get('advice', 0), 'entropy': -c['entropy']}
    of_agent = 'policy', 'value', 'gradient', 'advice', 'entropy'
    own = sum(weights[name] * out[name] for name in of_agent if name in out)
    model = sum(weights[name] * value for name, value in out.items() if name not in of_agent)
    if not torch.isfinite(own + model):
        raise RuntimeError('Nonfinite loss')
    optimizer.zero_grad()
    if c['shared']:
        (own + model).backward()
    else:
        own.backward(retain_graph=True)
        kept = [None if q.grad is None else q.grad.clone() for q in net.agent.parameters()]
        model.backward()
        for q, grad in zip(net.agent.parameters(), kept):
            q.grad = grad
    for part in (net.agent.parameters(), net.model_parameters()):
        nn.utils.clip_grad_norm_(part, c['max_grad_norm'])
    optimizer.step()


def teach_model(net, lessons, updates, c, rng, batch=512):
    """The model alone learns from the lessons; the agent stays as it is. Returns losses on games it has not learned from."""
    optimizer = torch.optim.Adam(net.model_parameters(), lr=1e-3, eps=1e-5)
    for update in range(updates):
        for group in optimizer.param_groups:
            group['lr'] = 1e-3 * max(0.05, 1 - update / updates)
        out = unroll(net, *lessons.draw(net, batch, c['unroll'], rng))
        loss = sum(WEIGHTS[name] * value for name, value in out.items())
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.model_parameters(), c['max_grad_norm'])
        optimizer.step()
    for q in net.agent.parameters():   # backward() went through the agent's memory and heads as well
        q.grad = None
    with torch.no_grad():
        checks = [unroll(net, *lessons.draw(net, batch, c['unroll'], rng, check=True)) for _ in range(40)]
    return {name: round(float(np.mean([x[name] for x in checks])), 5) for name in checks[0]}


WEIGHTS = dict(policy=1.0, value=0.5, model_policy=1.0, model_value=0.5, reward=5.0, end=1.0, features=2.0)
DEFAULTS = dict(copies=2, simulations=16, considered=8, trust=0.1, unroll=5, unroll_share=0.5, updates=8, columns=14, replay=20,
                num_steps=128, model_steps=500_000, model_updates=20_000, learning_rate=1e-4, model_learning_rate=5e-4, width=256,
                gradient=0.0, imitate=1.0, advice=0.0, advice_from=0.0, advice_to=1e9, entropy=0.0, limit=0.0, rescale=0, act='search', shared=1, max_grad_norm=1.0, warmup=20,
                save_every=500_000, log_every=10, keep_lessons=0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--init-from', type=Path, help='PPO or MuZero checkpoint to start from; config.json next to it gives the levels and rewards')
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
    if c['act'] not in ('search', 'network'):
        p.error('--act: search or network')
    for name in ('games', 'map_pool', 'env_workers'):
        if getattr(a, name) is not None:
            c[name] = getattr(a, name)
    if a.init_from:
        c.update(init_from=str(a.init_from), init_from_sha256=hashlib.sha256(a.init_from.read_bytes()).hexdigest())
    a.out.mkdir(parents=True, exist_ok=False)
    given = None
    if a.init_from:
        given = load(a.init_from) if is_muzero(a.init_from) else load_model(a.init_from)
    train(c, a.out, given)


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
    if isinstance(agent, MuZeroNet):
        net, c['model_steps'] = agent.train(), 0
    else:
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
    iterations, learned = max(1, c['steps'] // batch_size), 0
    lessons_only = min(iterations, math.ceil(c['model_steps'] / batch_size))   # iterations before the learning starts
    settings = {**c, 'rng': rng}
    global_step, status, started, spent = 0, 'failed', time.monotonic(), dict(search=0.0, game=0.0, learning=0.0)
    lessons = Lessons()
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
                careless = rng.choice([0, 0.05, 0.3], size=n) if model_only else np.zeros(n)   # share of random inputs per game
                # The rates rise during the first `warmup` iterations of learning: the first steps of a new Adam are as large as
                # they can be whatever the gradient is, and a trained agent loses much of what it knows by them.
                learned += not model_only
                for group, rate in zip(optimizer.param_groups, rates):
                    group['lr'] = (rate * max(0.05, 1 - (learned - 1) / max(1, iterations - lessons_only)) * min(1, learned / max(1, c['warmup']))
                                   if learned else 0.0)
                roll = dict(obs=np.zeros((steps, n, envs.obs_dim), np.float32), first=np.zeros((steps, n), bool),
                            actions=np.zeros((steps, n), np.int64), rewards=np.zeros((steps, n), np.float32),
                            ends=np.zeros((steps, n), bool), policy=np.zeros((steps, n, envs.n_actions), np.float32),
                            own=np.zeros((steps, n, envs.n_actions), np.float32),
                            values=np.zeros((steps, n), np.float32), log_p=np.zeros((steps, n), np.float32),
                            state=(np.concatenate([g.h for g in groups]), np.concatenate([g.m for g in groups])))
                changed = moved = loud = 0
                for t in range(steps):
                    for g in groups:
                        if t:
                            collect(g, t - 1)
                        clock = time.perf_counter()
                        state, logits, value = fast.observe(g.obs, g.h, g.m)
                        # The first real steps only teach the model: the given agent plays as it is.
                        action, policy, _ = search(fast, state, logits, value, 0 if model_only else c['simulations'], rng, gamma,
                                                   1.0, c['considered'], c['trust'], c['limit'], c['rescale'])
                        changed += int((policy.argmax(1) != logits.argmax(1)).sum())
                        own = log_softmax(logits)
                        gap = np.log(np.maximum(policy, 1e-12)) - own
                        moved += float((policy * gap).sum())
                        gap -= (np.exp(own) * gap).sum(1, keepdims=True)
                        loud += int(taught(np.sqrt((np.exp(own) * gap ** 2).sum(1)), c).sum())
                        # What the input is drawn from is the "old policy" of PPO.
                        drawn_from = own if c['act'] == 'network' else np.log(np.maximum(policy, 1e-6))
                        if c['act'] == 'network':
                            action = (own + rng.gumbel(size=own.shape)).argmax(1)
                        action = np.where(rng.random(g.n) < careless[g.columns], rng.integers(envs.n_actions, size=g.n), action)
                        for name, value_ in (('obs', g.obs), ('first', g.first), ('actions', action), ('policy', policy), ('own', own), ('values', value),
                                             ('log_p', np.take_along_axis(drawn_from, action[:, None], 1)[:, 0])):
                            roll[name][t, g.columns] = value_
                        _, g.h, g.m = state
                        spent['search'] += time.perf_counter() - clock
                        g.send(action)
                for g in groups:
                    collect(g, steps - 1)
                global_step += batch_size
                last = np.concatenate([fast.observe(g.obs, g.h, g.m)[2] for g in groups])
                roll = {k: tuple(map(torch.from_numpy, v)) if k == 'state' else torch.from_numpy(v) for k, v in roll.items()}
                gained, roll['returns'] = compute_gae(roll['rewards'], roll['values'], roll['ends'], torch.from_numpy(last), gamma,
                                                      c['gae_lambda'])
                roll['advantages'] = (gained - gained.mean()) / (gained.std() + 1e-8)
                if model_only:
                    lessons.add(net, roll)
                else:
                    replay.append(roll)
                if mix_levels:
                    for g in groups:
                        g.envs.set_level_weights(level_mix(window, mix_levels, c['min_level_share'])[1])

                clock, stats = time.perf_counter(), defaultdict(list)
                if model_only and (global_step >= c['model_steps'] or iteration == iterations):   # recorded enough: learn the model
                    lessons.finish()
                    if c['keep_lessons']:
                        lessons.save(out / 'lessons.npz')
                    stats.update({name: [value] for name, value in teach_model(net, lessons, c['model_updates'], c, rng).items()})
                    lessons = None
                for picks in deal(len(replay), n, c['columns'], 0 if model_only else c['updates'], rng):
                    out_losses = losses(net, draw(replay, picks), settings)
                    step(net, optimizer, out_losses, c)
                    for name, value in out_losses.items():
                        stats[name].append(float(value.detach()))
                fast.refresh()
                spent['learning'] += time.perf_counter() - clock

                seconds = time.monotonic() - started
                row = dict(iteration=iteration, global_step=global_step, seconds=round(seconds, 1), sps=round(global_step / seconds),
                           learning_rate=optimizer.param_groups[0]['lr'], model_only=model_only, search_changes=round(changed / batch_size, 3),
                           search_kl=round(moved / batch_size, 5), advice_taught=round(loud / batch_size, 3),
                           **{k: round(float(np.mean(v)), 5) for k, v in stats.items()})
                metrics.write(json.dumps(row) + '\n')
                if iteration % c['log_every'] == 0 or iteration == iterations:
                    print(json.dumps({**row, 'spent': {k: round(v) for k, v in spent.items()}, 'recent': progress(window)}), flush=True)
                if global_step // c['save_every'] != (global_step - batch_size) // c['save_every'] or (model_only and lessons is None):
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


def deal(rollouts, n, columns, updates, rng):
    """Which games to learn from in each update: `columns` pairs (rollout, game). Like cards: none comes again before all have
    been dealt, so with one rollout this is what PPO does, epochs of minibatches."""
    pack = []
    for _ in range(updates):
        if len(pack) < columns:
            pack += [divmod(int(i), n) for i in rng.permutation(rollouts * n)]
        yield pack[:columns]
        pack = pack[columns:]


def draw(replay, picks):
    """Whole game columns from recent rollouts, joined side by side. picks: pairs (rollout, game)."""
    picks = [(replay[r], i) for r, i in picks]
    join = lambda key: torch.stack([r[key][:, i] for r, i in picks], 1)
    batch = {key: join(key) for key in picks[0][0] if key not in ('state', 'values')}
    batch['state'] = tuple(torch.stack([r['state'][k][i] for r, i in picks])[None] for k in (0, 1))
    return batch


if __name__ == '__main__':
    main()
# // END GENAI
