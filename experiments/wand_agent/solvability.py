r"""Which evaluation games can be won at all? An analysis that reads the true level state.

    python -m wand_agent.solvability --levels Hard Pro --games 200 --out runs/eval/wygrywalnosc.json \
        --eval runs/training/*/*/eval.json --html runs/viz/wygrywalnosc/index.html

For every seed it reports facts about the starting position (read from NetHack's
memory with truth.py, never shown to the policy) and tries to win the game with an
omniscient scripted player, the oracle:

- Start facts: where the wand, the player, the minotaur and the down stairs are;
  whether the wand lies in a wall (Hard: the wand area includes the bottom wall row,
  so the wand cannot be picked up); shortest walking distances player->wand,
  minotaur->wand, player->minotaur; whether the minotaur stands between the player
  and the wand (every path from the player to the wand passes the minotaur's square).
- Oracle: knows the wand and minotaur positions at every step. It walks to the wand
  (autopickup takes it), zaps the minotaur when it stands in a straight, clear line
  and the ray cannot bounce back to the player, then walks to the down stairs. The
  game's RNG depends on the whole input sequence, so a lost attempt is repeated with
  other variants: zapping even when the ray may bounce back, random extra moves that
  change the timing, and detours through random squares first. The minotaur heads
  for the player in a straight line, even through walls, so a detour can pull it
  into a side corridor (on Pro: the dead end with the stairs) while the player
  slips past the junction to the wand. A win proves
  the seed can be won; a seed never won is evidence, not proof, that it cannot.

Verdict per seed:
  winnable                 proven: the oracle won, or an agent from --eval won
  unwinnable: wand in wall the wand cannot be picked up; without it the minotaur
                           (awake, as fast as the player, ~40 damage per turn)
                           cannot be passed in the one-square corridor
  likely unwinnable        nobody won in --attempts oracle variants; the reason
                           column says why (e.g. the minotaur's square cuts every
                           path from the player to the wand)

The native task and rewards are not changed; this only classifies seeds, so win
rates stay comparable with other work. With --eval, each agent (evaluate.py JSON) also
gets its rate on winnable seeds. --html writes a report with example oracle games;
`replay --model oracle:...` (the command in the report) replays one with the full map.
"""
import argparse
import json
import multiprocessing as mp
from collections import Counter, deque
from pathlib import Path

import numpy as np

from .env import AgentEnv, has_wand
from .native import KEYS, text
from .truth import read_level

DIRECTIONS = dict(k=(0, -1), j=(0, 1), h=(-1, 0), l=(1, 0), y=(-1, -1), u=(1, -1), b=(-1, 1), n=(1, 1))
RAY_MAX, RAY_MIN = 13, 7   # wand ray range: rn1(7, 7) squares; hitting a monster costs 2 more
MINOTAUR = 'minotaur'


def bfs(walk, start, blocked=frozenset()):
    """Walking distances (8 directions) from start over walkable squares, avoiding blocked."""
    dist = {start: 0}
    queue = deque([start])
    height, width = walk.shape
    while queue:
        x, y = queue.popleft()
        for dx, dy in DIRECTIONS.values():
            p = (x + dx, y + dy)
            if 0 <= p[0] < width and 0 <= p[1] < height and walk[p[1], p[0]] and p not in dist and p not in blocked:
                dist[p] = dist[x, y] + 1
                queue.append(p)
    return dist


def step_towards(walk, here, goal, blocked=frozenset()):
    """Direction key of a first step on a shortest path from here to goal, or None."""
    dist = bfs(walk, goal, blocked - {here})
    if here not in dist:
        return None
    best = None
    for key, (dx, dy) in DIRECTIONS.items():
        p = (here[0] + dx, here[1] + dy)
        if p in dist and dist[p] < dist[here] and (best is None or dist[p] < best[0]):
            best = (dist[p], key)
    return best[1] if best else None


def line_to(walk, here, there):
    """Direction key if there is on a straight, clear line from here (no wall between)."""
    dx, dy = there[0] - here[0], there[1] - here[1]
    if (dx, dy) == (0, 0) or not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
        return None, 0
    n = max(abs(dx), abs(dy))
    sx, sy = np.sign(dx), np.sign(dy)
    if any(not walk[here[1] + sy * i, here[0] + sx * i] for i in range(1, n)):
        return None, 0
    key = next(k for k, d in DIRECTIONS.items() if d == (sx, sy))
    return key, n


def ray_safe(walk, here, key, target_distance):
    """True if a ray zapped from here in direction key cannot come straight back to here.

    Straight rays bounce back off a wall; a ray that reaches its range first stops.
    Diagonal rays bounce unpredictably, so they count as safe only if they run out
    of range before the first wall.
    """
    dx, dy = DIRECTIONS[key]
    run = 0
    x, y = here
    while walk[y + dy, x + dx]:
        x, y, run = x + dx, y + dy, run + 1
    if dx and dy:
        return run >= RAY_MAX
    # Out to the wall, back to the player: 2 * run + 1 squares, plus 2 for the monster hit.
    return 2 * run + 1 + 2 >= RAY_MAX


class Oracle:
    """Scripted player with full knowledge of the level, for one AgentEnv game.

    The minotaur always knows where the player is (NetHack's set_apparxy) and steps
    to the neighbouring square closest to the player in a straight line, mostly
    avoiding its last 4 squares; behind a wall it stops at the point of its corridor
    nearest to the player. lure: when the minotaur stands between the player and the
    wand, the oracle uses this to pull it past the wand: it waits at a square of its
    own side whose nearest point (in a straight line, through walls) on the
    minotaur's side lies beyond the wand, then runs for the wand once the minotaur
    is at least `margin` squares beyond it. lure_pick: choose among the best
    lure_pick such squares at random (variants).

    risky: zap even when the ray may bounce back. jitter: probability of a random
    extra move at each step (changes the timing and so the game's RNG). detours:
    number of random squares to walk to before going for the wand. Bind the env with
    bind() after env.reset(); act() then ignores the observation.
    """
    macro = on_item = text = sample = False

    def __init__(self, risky=False, jitter=0.0, detours=0, lure=True, lure_pick=1, margin=3, spot=None, seed=0):
        self.risky, self.jitter, self.detours = risky, jitter, detours
        self.lure, self.lure_pick, self.margin = lure, lure_pick, margin
        self.fixed_spot = tuple(spot) if spot is not None else None
        self.rng = np.random.default_rng(seed)
        self.env = None
        self.reset()

    def bind(self, env):
        self.env = env
        self.reset()

    def reset(self):
        self.pending = None
        self.reason = None
        self.waypoints = None
        self.spot = None
        self.to_stairs = None

    def act(self, obs=None):
        return KEYS.index(self.key())

    def key(self):
        raw = self.env.raw
        message = text(raw['message'])
        if 'What do you want to zap' in message:
            return 'f'
        if 'In what direction' in message:
            return self.pending or 'k'
        level = read_level(self.env.native)
        walk = level.walkable()
        here = tuple(int(v) for v in raw['blstats'][:2])
        minotaur = level.monster(MINOTAUR, near=here)   # the closest one on horde maps
        blocked = frozenset([minotaur]) if minotaur else frozenset()
        if self.jitter and self.rng.random() < self.jitter:
            moves = [k for k, (dx, dy) in DIRECTIONS.items()
                     if walk[here[1] + dy, here[0] + dx] and (here[0] + dx, here[1] + dy) not in blocked]
            if moves:
                return str(self.rng.choice(moves))
        holding = has_wand(raw)
        if holding and minotaur:
            key = self._shot(walk, here, minotaur)
            if key:
                self.pending = key
                return 'z'
            return self._hunt(walk, here, minotaur) or self._any(walk, here, blocked)
        if not holding:
            wands = level.wands()
            if not wands:
                self.reason = 'no wand on the level'
                return self._any(walk, here, blocked)
            wand = wands[0]
            if wand == here:
                return ','
            if not walk[wand[1], wand[0]]:
                self.reason = 'wand in wall'
                return self._away(walk, here, minotaur, blocked) or self._any(walk, here, blocked)
            if self.waypoints is None:
                ys, xs = np.nonzero(walk)
                picks = self.rng.choice(len(xs), self.detours, replace=False) if self.detours else []
                self.waypoints = [(int(xs[i]), int(ys[i])) for i in picks]
            while self.waypoints:
                if self.waypoints[0] != here:
                    step = step_towards(walk, here, self.waypoints[0], blocked)
                    if step:
                        return step
                self.waypoints.pop(0)   # reached or cut off by the minotaur
            if self.to_stairs is None:
                stairs = level.stairs(down=True)
                self.to_stairs = bfs(walk, stairs[0]) if stairs else {}
            if self.lure and minotaur and self._between(here, minotaur, wand):
                self.reason = 'minotaur blocks the way to the wand'
                return self._lure(walk, here, minotaur, wand, blocked)
            self.spot = None
            step = step_towards(walk, here, wand, blocked)
            if step is None:
                self.reason = 'minotaur blocks the way to the wand'
                return self._away(walk, here, minotaur, blocked) or self._any(walk, here, blocked)
            return step
        stairs = level.stairs(down=True)
        step = step_towards(walk, here, stairs[0], blocked) if stairs else None
        return step or self._any(walk, here, blocked)

    def _any(self, walk, here, blocked):
        """Some legal move. Walking into a wall takes no game time, so it never helps."""
        moves = [k for k, (dx, dy) in DIRECTIONS.items()
                 if walk[here[1] + dy, here[0] + dx] and (here[0] + dx, here[1] + dy) not in blocked]
        return str(self.rng.choice(moves)) if moves else 'k'

    def _between(self, here, minotaur, wand):
        """The minotaur's square lies on the way from here to the wand, or within
        `margin` squares beyond the wand (it would be on the wand when we get there)."""
        d = self.to_stairs
        if here not in d or minotaur not in d or wand not in d:
            return False
        if d[here] > d[wand]:
            return d[wand] - self.margin < d[minotaur] < d[here]
        return d[here] < d[minotaur] < d[wand] + self.margin

    def _lure(self, walk, here, minotaur, wand, blocked):
        """Wait at a square that pulls the minotaur past the wand (see the class doc)."""
        d = self.to_stairs
        ours = 1 if d[here] > d[minotaur] else -1   # +1: our side is farther from the stairs
        if self.fixed_spot is not None and (d.get(self.fixed_spot, 0) - d[minotaur]) * ours >= 3:
            self.spot = self.fixed_spot
        if self.spot is None or (d[self.spot] - d[minotaur]) * ours < 3:
            options = []
            for c in d:
                if (d[c] - d[minotaur]) * ours < 3:
                    continue
                end = settle(walk, minotaur, c)
                beyond = (d[wand] - d[end]) * ours        # how far past the wand it would stop
                race = abs(d[c] - d[wand])                # our walk from the spot to the wand
                options.append((beyond - 0.5 * race, beyond, c))
            options.sort(reverse=True)
            good = [o for o in options if o[1] >= self.margin] or options
            pick = good[:max(1, self.lure_pick)]
            self.spot = pick[int(self.rng.integers(len(pick)))][2] if pick else here
        near = max(abs(here[0] - minotaur[0]), abs(here[1] - minotaur[1]))
        if near <= 2:
            return self._away(walk, here, minotaur, blocked) or self._any(walk, here, blocked)
        if here != self.spot:
            step = step_towards(walk, here, self.spot, blocked)
            if step:
                return step
        # At the spot: step back and forth (there is no "wait" input), staying near it.
        moves = [(abs(d.get((here[0] + dx, here[1] + dy), 999) - d[self.spot]), k)
                 for k, (dx, dy) in DIRECTIONS.items()
                 if walk[here[1] + dy, here[0] + dx] and (here[0] + dx, here[1] + dy) not in blocked]
        return min(moves)[1] if moves else self._any(walk, here, blocked)

    def _shot(self, walk, here, minotaur):
        """Direction of a zap from here that reaches the minotaur, or None."""
        key, n = line_to(walk, here, minotaur)
        if key and n <= RAY_MIN and (self.risky or ray_safe(walk, here, key, n)):
            return key
        return None

    def _hunt(self, walk, here, minotaur):
        """Move with the wand: approach while far, otherwise keep 3+ squares away and
        prefer squares with a shot at the minotaur's current position.

        The minotaur moves as fast as the player and sometimes twice per turn, so a
        square within 2 of it (Chebyshev) can mean an attack before the next zap.
        """
        path = bfs(walk, minotaur)
        best = None
        for key, (dx, dy) in DIRECTIONS.items():
            c = (here[0] + dx, here[1] + dy)
            if not walk[c[1], c[0]] or c == minotaur:
                continue
            near = max(abs(c[0] - minotaur[0]), abs(c[1] - minotaur[1]))
            score = 0.0
            if self._shot(walk, c, minotaur):
                score += 100
            score -= 200 if near <= 1 else 60 if near <= 2 else 0
            d = path.get(c, 999)
            score += -d if path.get(here, 999) > 10 else min(d, 6)
            if best is None or score > best[0]:
                best = (score, key)
        return best[1] if best else None

    def _away(self, walk, here, minotaur, blocked):
        if not minotaur:
            return None
        dist = bfs(walk, minotaur)
        best = None
        for key, (dx, dy) in DIRECTIONS.items():
            p = (here[0] + dx, here[1] + dy)
            if p in dist and p not in blocked and dist[p] > dist.get(here, 0) and (best is None or dist[p] > best[0]):
                best = (dist[p], key)
        return best[1] if best else None


def settle(walk, start, target):
    """Where a monster stops that steps greedily to the square closest to target in a
    straight line (NetHack's m_move without its random avoidance of recent squares)."""
    def d2(p):
        return (p[0] - target[0]) ** 2 + (p[1] - target[1]) ** 2
    here, seen = start, {start}
    while True:
        options = [(here[0] + dx, here[1] + dy) for dx, dy in DIRECTIONS.values()]
        options = [p for p in options if walk[p[1], p[0]] and p != target]
        if not options:
            return here
        best = min(options, key=d2)
        if d2(best) >= d2(here) or best in seen:
            return here
        here = best
        seen.add(here)


def play(level, seed, oracle, env=None):
    """One oracle game; returns AgentEnv metrics plus the oracle's last reason."""
    own = env is None
    env = env or AgentEnv(level)
    try:
        env.reset(seed)
        oracle.bind(env)
        done = False
        while not done:
            _, _, done, metrics = env.step(oracle.act())
        return dict(metrics, reason=oracle.reason)
    finally:
        if own:
            env.close()


def lure_spots(walk, here, minotaur, wand, stairs):
    """Squares on the player's side of the minotaur (along the single corridor), best
    first by how far past the wand a greedy minotaur would stop if the player stood there."""
    d = bfs(walk, stairs)
    ours = 1 if d[here] > d[minotaur] else -1
    options = []
    for c in d:
        if (d[c] - d[minotaur]) * ours >= 3:
            end = settle(walk, minotaur, c)
            options.append(((d[wand] - d[end]) * ours, c))
    options.sort(reverse=True)
    return [c for _, c in options]


def spot_search(level, seed, prefix=(), margins=(3, 6), risky=(False, True), limit=None, env=None):
    """Try every lure square (see Oracle) from the state after the native inputs
    `prefix`, in the real game. Returns (won, tries, winning settings or None)."""
    own = env is None
    env = env or AgentEnv(level)
    try:
        env.reset(seed)
        for key in prefix:
            env.step(KEYS.index(key))
        level_now = read_level(env.native)
        walk = level_now.walkable()
        here = tuple(int(v) for v in env.raw['blstats'][:2])
        minotaur, wands, stairs = level_now.monster(MINOTAUR, near=here), level_now.wands(), level_now.stairs()
        if not (minotaur and wands and stairs):
            spots = [None]
        else:
            spots = lure_spots(walk, here, minotaur, wands[0], stairs[0])[:limit] + [None]
        tries = 0
        for spot in spots:
            for margin in margins:
                for r in risky:
                    tries += 1
                    settings = dict(risky=r, margin=margin, spot=list(spot) if spot else None)
                    if replay_and_play(env, seed, prefix, Oracle(**settings))['success']:
                        return True, tries, settings
        return False, tries, None
    finally:
        if own:
            env.close()


def replay_and_play(env, seed, prefix, oracle):
    env.reset(seed)
    done, metrics = False, None
    for key in prefix:
        _, _, done, metrics = env.step(KEYS.index(key))
        if done:
            return metrics
    oracle.bind(env)
    while not done:
        _, _, done, metrics = env.step(oracle.act())
    return dict(metrics, reason=oracle.reason)


def variants(attempts):
    """Oracle settings tried in order until one wins."""
    out = [dict(risky=False, jitter=0.0, detours=0, lure_pick=1, margin=3, seed=0),
           dict(risky=True, jitter=0.0, detours=0, lure_pick=1, margin=3, seed=0)]
    k = 0
    while len(out) < attempts:
        out.append(dict(risky=bool(k % 2), jitter=(0.0, 0.05, 0.15)[k % 3], detours=(0, 1, 0, 2)[k % 4],
                        lure_pick=(1, 5, 20)[k % 3], margin=(3, 6, 2, 10)[k % 4], seed=k + 1))
        k += 1
    return out[:attempts]


def oracle_spec(variant):
    """The load_agent / replay --model string of an oracle variant."""
    return 'oracle:' + ','.join(f'{k}={int(v) if isinstance(v, bool) else v}' for k, v in variant.items())


def start_facts(env, seed):
    """Facts about the starting position of one seed, from the true level state."""
    env.reset(seed)
    level = read_level(env.native, env.raw)
    walk = level.walkable()
    player = tuple(int(v) for v in env.raw['blstats'][:2])
    wands, minotaur, stairs = level.wands(), level.monster(MINOTAUR, near=player), level.stairs(down=True)
    wand = wands[0] if wands else None
    facts = dict(player=list(player), wand=list(wand) if wand else None,
                 minotaur=list(minotaur) if minotaur else None, stairs=list(stairs[0]) if stairs else None,
                 wand_in_wall=bool(wand and not walk[wand[1], wand[0]]))
    if wand and not facts['wand_in_wall']:
        from_player = bfs(walk, player)
        facts['d_player_wand'] = from_player.get(wand)
        if minotaur:
            facts['d_minotaur_wand'] = bfs(walk, minotaur).get(wand)
            facts['d_player_minotaur'] = from_player.get(minotaur)
            # The minotaur's square cuts every path from the player to the wand.
            facts['minotaur_between'] = wand not in bfs(walk, player, frozenset([minotaur]))
    return facts


def analyze(job):
    level, seeds, attempts = job
    env = AgentEnv(level)
    rows = []
    try:
        for seed in seeds:
            facts = start_facts(env, seed)
            row = dict(seed=seed, **facts, attempts=0, winning_variant=None, oracle_steps=None, endings=Counter())
            if not facts['wand_in_wall']:
                for i, variant in enumerate(variants(attempts)):
                    result = play(level, seed, Oracle(**variant), env)
                    row['attempts'] = i + 1
                    if result['success']:
                        row['winning_variant'], row['oracle_steps'] = variant, result['steps']
                        break
                    row['endings'][result['reason'] or result['end_status'].lower()] += 1
            row['endings'] = dict(row['endings'])
            rows.append(row)
    finally:
        env.close()
    return rows


VERDICTS = {'winnable': 'wygrywalna', 'unwinnable: wand in wall': 'niewygrywalna: różdżka w ścianie',
            'likely unwinnable': 'prawdopodobnie niewygrywalna'}


def classify(row, agent_wins):
    """Verdict, proof and a short Polish reason, given the agents that won this seed."""
    row['agents_won'] = sorted(agent_wins)
    if row['winning_variant'] is not None:
        row['verdict'], row['proof'] = 'winnable', 'oracle'
    elif agent_wins:
        row['verdict'], row['proof'] = 'winnable', 'agent'
    elif row['wand_in_wall']:
        row['verdict'], row['proof'] = 'unwinnable: wand in wall', None
    else:
        row['verdict'], row['proof'] = 'likely unwinnable', None
    row['why'] = reason(row)
    return row


def reason(row):
    """Short explanation of a seed nobody won."""
    if row['verdict'] == 'winnable':
        return ''
    if row['wand_in_wall']:
        return 'różdżka w ścianie, nie da się jej podnieść'
    if row.get('minotaur_between'):
        return 'minotaur stoi na jedynej drodze do różdżki'
    if 'minotaur blocks the way to the wand' in row['endings']:
        return 'minotaur odcina drogę do różdżki'
    return 'wyrocznia przegrała (śmierć / limit akcji)'


def agent_results(paths, level):
    """{run label: {seed: success}} from evaluate.py reports that cover this level."""
    out = {}
    for path in paths:
        report = json.loads(Path(path).read_text())
        episodes = report['levels'].get(level, {}).get('episodes')
        if episodes:
            label = Path(path).parent.name + ('' if Path(path).stem == 'eval' else '/' + Path(path).stem)
            out[label] = {e['seed']: bool(e['success']) for e in episodes}
    return out


def agent_table(rows, results):
    """Per agent: wins, wins on winnable seeds and the rate on winnable seeds."""
    winnable = {r['seed'] for r in rows if r['verdict'] == 'winnable'}
    seeds = {r['seed'] for r in rows}
    table = {}
    for label, games in results.items():
        played = seeds & set(games)
        if not played:
            continue
        wins = {s for s in played if games[s]}
        n = len(played & winnable)
        table[label] = dict(games=len(played), wins=len(wins), winnable=n, wins_on_winnable=len(wins & winnable),
                            rate=round(len(wins) / max(1, len(played)), 4),
                            rate_on_winnable=round(len(wins & winnable) / max(1, n), 4))
    return table


def examples(level, rows, count):
    """Recorded games that show the verdicts: nobody-won seeds first, then hard-won ones."""
    from .trajectory import record_game
    lost = [r for r in rows if r['verdict'] != 'winnable']
    hard = sorted((r for r in rows if r['winning_variant'] and r['attempts'] > 2), key=lambda r: -r['attempts'])
    games = []
    for row in (lost + hard)[:count]:
        variant = row['winning_variant'] or variants(1)[0]
        game = record_game(Oracle(**variant), level, row['seed'], label=f"{level} {row['seed']}: wyrocznia")
        game['model'] = oracle_spec(variant)
        game['label'] = f"{level} {row['seed']} · {VERDICTS[row['verdict']]}"
        games.append(game)
    return games


BODY = """<h1>Które gry da się wygrać?</h1>
<p class="sub" id="subtitle"></p>
<div class="sprites" id="sprites"></div>
<div id="levels"></div>
<h2>Przykładowe gry wyroczni</h2>
<p class="sub">Seedy, których nikt nie wygrał (najlepsza próba to pierwsza próba wyroczni), oraz seedy wygrane dopiero
w późnej próbie. Włącz „pełna mapa (prawdziwy stan)”, aby zobaczyć prawdziwe położenie różdżki i minotaura.</p>
<div id="viewer"></div>"""

SCRIPT = r"""
document.getElementById('subtitle').textContent = DATA.subtitle;
spriteLegend(document.getElementById('sprites'));
const root = document.getElementById('levels');
const VERDICT = DATA.verdicts, pct = x => (100 * x).toFixed(1) + '%';
const badge = v => `<span class="badge ${v === 'winnable' ? 'b-win' : v.startsWith('unwinnable') ? 'b-death' : 'b-limit'}">${VERDICT[v]}</span>`;
for (const [level, L] of Object.entries(DATA.levels)) {
  el('h2', {}, root, level);
  const grid = el('div', { class: 'grid2' }, root);
  const c1 = el('div', { class: 'card' }, grid); el('h3', {}, c1, 'Werdykty');
  const tiles = el('div', { class: 'tiles' }, c1), S = L.summary;
  for (const [n, label] of [[S.games, 'gier'], [S.winnable, 'wygrywalnych (dowód)'],
                            [S.games - S.winnable, 'nikt nie wygrał']]) {
    const t = el('div', { class: 'tile' }, tiles); el('div', { class: 'n' }, t, `${n}`); el('div', { class: 'l' }, t, label);
  }
  const reasons = el('div', { class: 'funnel', style: 'margin-top:14px' }, c1);
  for (const [why, n] of Object.entries(S.reasons)) {
    el('span', {}, reasons, why); const b = el('div', { class: 'bar' }, reasons); el('i', { style: `width:${100 * n / S.games}%` }, b);
    el('span', { class: 'v' }, reasons, `${n}`);
  }
  el('p', { class: 'note' }, c1, 'Dowód wygrywalności: wygrana wyroczni (gracza znającego prawdziwy stan) albo wygrana któregokolwiek agenta z podanych ewaluacji.');
  const c2 = el('div', { class: 'card tablewrap' }, grid); el('h3', {}, c2, 'Agenci: wygrane wśród wszystkich i wśród wygrywalnych gier');
  const at = el('table', {}, c2);
  at.innerHTML = '<tr><th>run</th><th class="num">wygrane</th><th class="num">% wszystkich</th><th class="num">% wygrywalnych</th></tr>';
  for (const [run, r] of Object.entries(S.agents).sort((a, b) => b[1].wins - a[1].wins))
    el('tr', {}, at).innerHTML = `<td>${run}</td><td class="num">${r.wins} / ${r.games}</td><td class="num">${pct(r.rate)}</td><td class="num">${r.wins_on_winnable} / ${r.winnable} = ${pct(r.rate_on_winnable)}</td>`;
  if (!Object.keys(S.agents).length) el('div', { class: 'empty' }, c2, 'Brak ewaluacji (--eval)');
  const c3 = el('div', { class: 'card tablewrap', style: 'margin-top:16px' }, root);
  const filter = el('label', { class: 'toggle' }, el('div', { class: 'controls', style: 'margin-top:0' }, c3));
  filter.innerHTML = '<input type="checkbox" checked> tylko gry, których nikt nie wygrał lub wygrane dopiero przez objazd';
  const table = el('table', {}, c3);
  const render = () => {
    table.innerHTML = '<tr><th class="num">seed</th><th>werdykt</th><th>dowód / powód</th><th>różdżka</th><th class="num">gracz→różdżka</th><th class="num">minotaur→różdżka</th><th class="num">próby wyroczni</th><th class="num">agentów wygrało</th><th>replay</th></tr>';
    for (const r of L.seeds) {
      if (filter.firstChild.checked && r.verdict === 'winnable' && r.attempts <= 2 && r.proof === 'oracle') continue;
      const proof = r.proof === 'oracle' ? `wyrocznia (${r.oracle_steps} akcji)` : r.proof === 'agent' ? 'tylko agent' : r.why;
      const tr = el('tr', {}, table);
      tr.innerHTML = `<td class="num">${r.seed}</td><td>${badge(r.verdict)}</td><td>${proof}</td><td>${r.wand ? `(${r.wand[0]}, ${r.wand[1]})` : '–'}</td>
        <td class="num">${r.d_player_wand ?? '–'}</td><td class="num">${r.d_minotaur_wand ?? '–'}</td><td class="num">${r.attempts}</td><td class="num">${r.agents_won.length}</td>`;
      const td = el('td', {}, tr);
      if (r.replay) {
        const c = el('code', { title: 'Kliknij, aby skopiować komendę', style: 'cursor:copy;color:var(--ink-2)' }, td, 'komenda');
        c.onclick = () => { navigator.clipboard && navigator.clipboard.writeText(r.replay); c.textContent = 'skopiowano'; setTimeout(() => c.textContent = 'komenda', 1200); };
      }
    }
  };
  filter.firstChild.onchange = render; render();
}
const vr = document.getElementById('viewer');
if (DATA.examples.length) Viewer(vr, DATA.examples); else vr.innerHTML = '<div class="empty">Brak przykładów</div>';
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--levels', nargs='+', choices=('Hard', 'Pro'), default=['Hard', 'Pro'])
    p.add_argument('--games', type=int, default=200)
    p.add_argument('--seed-start', type=int, default=100_000_000)
    p.add_argument('--attempts', type=int, default=400, help='Oracle variants tried per seed before giving up')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--eval', type=Path, nargs='*', default=[],
                   help='evaluate.py JSON files: their wins also prove a seed winnable, and each gets its rate on winnable seeds')
    p.add_argument('--out', type=Path, required=True, help='JSON with one row per seed')
    p.add_argument('--html', type=Path, help='Also write an HTML report with example oracle games')
    p.add_argument('--lang', choices=('pl', 'en'), default='pl', help='Language of the HTML page')
    p.add_argument('--examples', type=int, default=8, help='Oracle games per level embedded in the HTML report')
    a = p.parse_args()
    if a.games <= 0 or a.attempts <= 0 or a.workers <= 0:
        p.error('Use positive games, attempts and workers')
    seeds = list(range(a.seed_start, a.seed_start + a.games))
    report = dict(seed_start=a.seed_start, games=a.games, attempts=a.attempts,
                  eval=[str(path) for path in a.eval], levels={})
    games = []
    with mp.get_context('spawn').Pool(a.workers) as pool:
        for level in a.levels:
            chunks = [seeds[i:i + 5] for i in range(0, len(seeds), 5)]
            jobs = [(level, chunk, a.attempts) for chunk in chunks]
            rows = sorted((r for part in pool.imap_unordered(analyze, jobs) for r in part), key=lambda r: r['seed'])
            results = agent_results(a.eval, level)
            for row in rows:
                classify(row, {label for label, g in results.items() if g.get(row['seed'])})
                variant = row['winning_variant'] or variants(1)[0]
                row['replay'] = (f"python -m wand_agent.replay --model {oracle_spec(variant)} --level {level} "
                                 f"--seed {row['seed']} --out runs/viz/wygrywalnosc/{level.lower()}-{row['seed']}.html")
            verdicts = Counter(r['verdict'] for r in rows)
            summary = dict(games=len(rows), winnable=verdicts['winnable'], verdicts=dict(verdicts),
                           reasons=dict(Counter(r['why'] for r in rows if r['why'])),
                           agents=agent_table(rows, results))
            report['levels'][level] = dict(summary=summary, seeds=rows)
            print(json.dumps(dict(level=level, **{k: v for k, v in summary.items() if k != 'agents'}),
                             ensure_ascii=False), flush=True)
            for label, r in summary['agents'].items():
                print(f"  {label}: {r['wins']}/{r['games']} wins, {r['wins_on_winnable']}/{r['winnable']} "
                      f"= {100 * r['rate_on_winnable']:.1f}% of winnable", flush=True)
            if a.html:
                games += examples(level, rows, a.examples)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n')
    print(a.out)
    if a.html:
        from .viz_html import attach_tiles, page, write
        data = dict(subtitle=f"seedy {seeds[0]}–{seeds[-1]} · do {a.attempts} prób wyroczni na seed · "
                             f"{len(a.eval)} ewaluacji agentów", verdicts=VERDICTS,
                    levels=report['levels'], examples=games)
        attach_tiles(data, games)
        print(write(a.html, page('Wygrywalność gier', BODY, data, SCRIPT, a.lang)))


if __name__ == '__main__':
    main()
