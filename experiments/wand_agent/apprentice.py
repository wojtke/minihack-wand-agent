"""An agent that learns from its own lookahead (expert iteration).

    python -m wand_agent.apprentice --agent runs/x/latest.npz --model runs/models/x.npz --moves 500000 --rounds 2 --out runs/apprentice/x

AlphaZero and MuZero improve a network by training it on the choices of a search that uses this same network.
Here the search is the planner of planning.py with the learned screen model. In every round:

1. The planner plays the training levels. In a part of the games (watch) the agent moves by itself and the planner
   only says at every step what it would do: so the agent also learns to go on after its own mistakes
   (DAgger, Ross et al., 2011).
2. The network learns to play the planner's input where the planner followed a plan of its own, and to stay as it
   was where the planner agreed with it. Its critic learns the training rewards that the planner's games brought.
   The planner is not the better player everywhere: on a map that the agent knows by heart it may be worse. On levels where
   it does not win clearly more of its games than the agent, the network stays as it is (teachers()).
   "As it is" changes a little in every round, though, and what was lost does not come back. With --keep the agents given
   there teach on these levels, on each of them the one that wins most: so the best player of every level is the teacher.

The result is an ordinary checkpoint: it plays without any planning, and the next round (or planning.py) can use it
for better imagined games.
"""
# // START GENAI — Claude, 24.12.2026
import argparse
import json
import multiprocessing as mp
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_

from .agents import load_agent
from .env import AgentEnv
from .evaluate import play_games
from .planning import Player, PlanningAgent
from .ppo import DEFAULTS, PackedInputs, env_options, length_groups, load_model, save_model
from .screen_model import ScreenModel


class Lesson:
    """One game: inputs [T, D], what the planner said, whether it followed a plan of its own, the agent's network
    output, and the discounted rewards that followed (NaN in games that the agent played by itself)."""

    def __init__(self, level, steps, gamma, watched, won):
        inputs, said, planned, logits, rewards = zip(*steps)
        self.level, self.watched, self.won, self.follow = level, watched, won, True   # follow: is the planner the teacher here?
        self.inputs = PackedInputs(np.stack(inputs))
        self.said, self.planned = np.array(said, np.int64), np.array(planned, bool)
        self.logits, self.advice = np.array(logits, np.float32), None   # advice: what another agent would have done (lessons_for)
        self.returns, following = np.full(len(steps), np.nan, np.float32), 0.0
        if not watched:
            for t in reversed(range(len(steps))):
                following = rewards[t] + gamma * following
                self.returns[t] = following

    def __len__(self):
        return len(self.said)


def play(job):
    """Games on the training levels until `moves` moves: (lessons, totals of the planner)."""
    agent, model, config, levels, moves, watch, settings, seed = job
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    source = model if isinstance(model, ScreenModel) else ScreenModel.load(model)
    planner = PlanningAgent(agent if isinstance(agent, torch.nn.Module) else load_model(agent), source,
                            seed=int(rng.integers(2 ** 31)), **settings)
    options, idle, begun, lessons = env_options(config), defaultdict(list), dict.fromkeys(levels, 0), []

    def start():
        # The level with the fewest moves so far, counting a game that has just begun as an average one.
        level = min(levels, key=lambda l: (begun[l], rng.random()))
        env = idle[level].pop() if idle[level] else AgentEnv(level, **options)
        length = [len(x) for x in lessons if x.level == level]
        guess = int(np.mean(length)) if length else 60
        begun[level] += guess
        obs = env.reset(int(rng.integers(100_000_000)))
        return dict(level=level, guess=guess, obs=obs, player=Player(env, planner.policy.initial_state(1), rng.spawn(1)[0]),
                    watched=bool(rng.random() < watch), steps=[])

    games, done_moves = [start() for _ in range(planner.width)], 0
    while games:
        said = planner.moves([g['player'] for g in games], [g['obs'] for g in games])
        for game, word in zip(list(games), said):
            p = game['player']
            action = p.own if game['watched'] else word
            obs, reward, done, info = p.env.step(action)
            game['steps'].append((game['obs'], word, p.planned, p.logits, reward))
            game['obs'] = obs
            if action != word:
                p.overruled()
            if done:
                lesson = Lesson(game['level'], game['steps'], planner.gamma, game['watched'], info['success'])
                lessons.append(lesson)
                done_moves += len(lesson)
                begun[lesson.level] += len(lesson) - game['guess']
                idle[lesson.level].append(p.env)
                games = [g for g in games if g is not game]
                if done_moves + sum(len(g['steps']) for g in games) < moves:
                    games.append(start())
    for env in [e for envs in idle.values() for e in envs]:
        env.close()
    return lessons, planner.totals


def batch(lessons, size, rng):
    """Whole games with about `size` moves in all, an equal part from every level; every move weighs so that the
    levels count the same. Yields padded groups of games of similar length."""
    chosen = []
    for level in lessons:
        taken, drawn = 0, []
        while taken < size / len(lessons):
            x = lessons[level][int(rng.integers(len(lessons[level])))]
            drawn.append(x)
            taken += len(x)
        chosen += [(x, 1 / (len(lessons) * taken)) for x in drawn]
    for group in length_groups([(x.said, x, w) for x, w in chosen]):   # sorted by the length of the first item
        yield pad([(x, w) for _, x, w in group])


def pad(games):
    steps, n = max(len(x) for x, _ in games), len(games)
    dim, actions = games[0][0].inputs.shape[1], games[0][0].logits.shape[1]
    out = dict(inputs=np.zeros((steps, n, dim), np.float32), said=np.zeros((steps, n), np.int64), planned=np.zeros((steps, n), bool),
               logits=np.zeros((steps, n, actions), np.float32), returns=np.full((steps, n), np.nan, np.float32),
               weight=np.zeros((steps, n), np.float32))
    for i, (x, weight) in enumerate(games):
        out['inputs'][:len(x), i], out['weight'][:len(x), i] = x.inputs.unpack(), weight
        out['said'][:len(x), i], out['returns'][:len(x), i] = x.said, x.returns
        out['logits'][:len(x), i] = x.logits if x.follow or x.advice is None else x.advice
        out['planned'][:len(x), i] = x.planned & x.follow
    return {name: torch.from_numpy(v) for name, v in out.items()}


def teachers(won):
    """{level: does the network learn from the planner there?} won: {'planner' or 'agent': {level: (games won, games)}}
    Only if the planner is clearly the better player: by more than two standard errors. To copy an equal costs something, too."""
    def rate(player, level):
        wins, games = won[player][level]
        share = (wins + 1) / (games + 2)
        return share, share * (1 - share) / (games + 2)
    out = {}
    for level in won['planner']:
        (planner, a), (agent, b) = rate('planner', level), rate('agent', level)
        out[level] = planner - agent > 2 * (a + b) ** 0.5
    return out


def exam(job):
    """How many of its games does an agent win by itself? {level: (won, games)}; the same training maps for every agent."""
    path, levels, games, seed = job
    torch.set_num_threads(1)
    agent, first = load_agent(f'plan:agent={path},model=none'), int(np.random.default_rng(seed).integers(100_000_000 - games))
    return {level: (sum(row['success'] for row in play_games(agent, level, range(first, first + games))), games) for level in levels}


def lessons_for(every, number, follow, kept=None):
    """The lessons of all rounds, as in DAgger. Where the network is to stay as it is, only those of this round: the older ones
    tell what an older network would have done. kept: {level: the network that teaches where the planner does not}; its advice is
    the same in every round, so there all lessons count, too."""
    chosen = [x for x in every if follow[x.level] or kept or x.round == number]
    for x in chosen:
        x.follow = follow[x.level]
        if kept and not x.follow and x.advice is None:
            net = kept[x.level]
            with torch.no_grad():
                x.advice = net.sequence(torch.from_numpy(x.inputs.unpack())[:, None], net.initial_state(1))[0][:, 0].numpy()
    return chosen


def losses(net, b):
    """(policy loss, value loss, share of the planner's own inputs that the network would choose, their weight)."""
    logits, values, _ = net.sequence(b['inputs'], net.initial_state(b['inputs'].shape[1]))
    log_p = logits.log_softmax(-1)
    target = torch.where(b['planned'][..., None], F.one_hot(b['said'], logits.shape[-1]).float(), b['logits'].softmax(-1))
    policy = -(b['weight'] * (target * log_p).sum(-1)).sum()
    known = ~torch.isnan(b['returns'])
    value = 0.5 * (b['weight'] * torch.where(known, values[..., 0] - b['returns'].nan_to_num(), 0.) ** 2).sum()
    own = b['weight'] * b['planned']
    return policy, value, (own * (logits.argmax(-1) == b['said'])).sum(), own.sum()


def learn(net, lessons, updates, rng, size=4096, learning_rate=3e-4, value_weight=0.5, checks=10):
    """Train net on the lessons; returns the report. A tenth of the games of every level is held out. The network that
    does best on them is kept, not the last one: of some levels there are few, long games, which are soon known by heart."""
    parts, count = [defaultdict(list), defaultdict(list)], defaultdict(int)
    for i in rng.permutation(len(lessons)):
        x = lessons[i]
        parts[count[x.level] % 10 == 4][x.level].append(x)
        count[x.level] += 1

    def test():
        if not parts[1]:
            return {}
        check = np.random.default_rng(0)
        with torch.no_grad():
            rows = np.array([[float(v) for v in losses(net, b)] for _ in range(5) for b in batch(parts[1], size, check)])
        return dict(policy=rows[:, 0].sum() / 5, value=rows[:, 1].sum() / 5, like_the_planner=rows[:, 2].sum() / max(rows[:, 3].sum(), 1e-9))

    report = dict(before=test(), checks=[])
    best, kept = report['before'].get('policy', np.inf), {name: v.clone() for name, v in net.state_dict().items()} if parts[1] else None
    optimizer = torch.optim.Adam(net.parameters(), learning_rate, eps=1e-5)
    net.train()
    for update in range(updates):
        for g in optimizer.param_groups:
            g['lr'] = learning_rate * (1 - update / updates)
        optimizer.zero_grad()
        for b in batch(parts[0], size, rng):
            policy, value, _, _ = losses(net, b)
            (policy + value_weight * value).backward()
        clip_grad_norm_(net.parameters(), 0.5)
        optimizer.step()
        if parts[1] and (update + 1) % max(1, updates // checks) == 0:
            now = test()
            report['checks'].append(dict(update=update + 1, **now))
            if now['policy'] < best:
                best, kept = now['policy'], {name: v.clone() for name, v in net.state_dict().items()}
    if kept is not None:
        net.load_state_dict(kept)
    net.eval()
    report['after'] = test()
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--agent', type=Path, required=True, help='Checkpoint to start from; config.json must be next to it')
    p.add_argument('--model', type=Path, required=True, help='Screen model (screen_model.py)')
    p.add_argument('--levels', nargs='+', help='Default: the levels the agent was trained on')
    p.add_argument('--keep', nargs='+', type=Path, default=[], help='Agents that teach on the levels where the planner is not clearly better than '
                   'they are, usually the one to start from. Default: there the network stays as it is')
    p.add_argument('--exam', type=int, default=200, help='Games per level that show how good the agents of --keep are')
    p.add_argument('--moves', type=int, default=500_000, help='Per round')
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--updates', type=int, default=4000, help='Gradient steps per round')
    p.add_argument('--watch', type=float, default=0.5, help='Share of games that the agent plays by itself')
    p.add_argument('--plan', default='', help='Settings of the planner, e.g. copies=4,horizon=30')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error('Output already exists; choose a new --out')
    from .planning import parse
    settings = parse(f'plan:agent=-,{a.plan}')
    settings.pop('agent')
    config = {**DEFAULTS, **json.loads((a.agent.parent / 'config.json').read_text())}
    levels = a.levels or list(dict.fromkeys(config['games']))
    a.out.mkdir(parents=True)
    # The next user of the checkpoints (screen_model.py, a further round) finds the training settings next to them.
    (a.out / 'config.json').write_text(json.dumps({**config, 'apprentice': {k: str(v) for k, v in vars(a).items()}}, indent=2) + '\n')
    torch.set_num_threads(1)
    agent, start, every = a.agent, time.monotonic(), []   # every: the lessons of all rounds, as in DAgger
    planner = dict.fromkeys(levels, (0, 0))               # its games so far: (won, played)
    if a.keep:
        with mp.get_context('spawn').Pool(min(a.workers, len(a.keep))) as pool:
            marks = pool.map(exam, [(str(path), levels, a.exam, [a.seed, 13]) for path in a.keep])
        best = {l: max(range(len(marks)), key=lambda i: marks[i][l][0]) for l in levels}   # of equals the first
        (a.out / 'exam.json').write_text(json.dumps(dict(marks={str(path): m for path, m in zip(a.keep, marks)},
                                                         best={l: str(a.keep[i]) for l, i in best.items()}), indent=2) + '\n')
        nets = [load_model(path) for path in a.keep]
    for number in range(1, a.rounds + 1):
        jobs = [(str(agent), str(a.model), config, levels, a.moves // a.workers, a.watch, settings, [a.seed, 11, number, i])
                for i in range(a.workers)]
        with mp.get_context('spawn').Pool(a.workers) as pool:
            parts = pool.map(play, jobs)
        lessons = [x for part in parts for x in part[0]]
        row = dict(round=number, played=round(time.monotonic() - start), games=len(lessons), moves=sum(map(len, lessons)),
                   planned=sum(int(x.planned.sum()) for x in lessons),
                   won={name: {l: [sum(x.won for x in lessons if x.level == l and x.watched == w), sum(x.level == l and x.watched == w for x in lessons)]
                               for l in levels} for name, w in (('planner', False), ('agent', True))})
        net = load_model(agent)
        for x in lessons:
            x.round = number
        every += lessons
        for level, (wins, games) in row['won']['planner'].items():   # the planner plays alike in all rounds, the agent does not
            planner[level] = planner[level][0] + wins, planner[level][1] + games
        row['follow'] = teachers(dict(planner=planner, agent={l: marks[best[l]][l] for l in levels} if a.keep else row['won']['agent']))
        chosen = lessons_for(every, number, row['follow'], {l: nets[best[l]] for l in levels} if a.keep else None)
        row.update(learn(net, chosen, a.updates, np.random.default_rng([a.seed, 12, number])), seconds=round(time.monotonic() - start))
        agent = a.out / f'round-{number}.npz'
        save_model(net, agent)
        save_model(net, a.out / 'latest.npz')
        with open(a.out / 'metrics.jsonl', 'a') as file:
            file.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
# // END GENAI
