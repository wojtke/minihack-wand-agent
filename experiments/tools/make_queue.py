"""Write the queue of all runs of the last part of the project (tools/polite_queue.py works through it).

python tools/make_queue.py --code runs/code-0c30bf6/experiments --planning-code runs/code-1234567/experiments

Every job is one shell command that runs a frozen copy of the code, so later changes cannot touch runs in
progress. The order is the order of importance: the first ready job that fits starts. --groups: only a part of
the jobs, e.g. those for another computer.
"""
# // START GENAI — Claude, 24.12.2026
import argparse
import json
from pathlib import Path

PYTHON = '/Users/woj/projects/minihack-wand-agent/experiments/.venv/bin/python'
KINDS = dict(all='ppo-text-lstm-maps-sil', easypro='ppo-text-lstm-easypro-14g-sil',
             noriver='ppo-text-lstm-maps-no-river-sil', nopeek='ppo-text-lstm-maps-no-peek-sil')
TRAINED = 'Easy Medium Hard Pro Arena ArenaPillars Ring Ring3 River River3 Peek4 Peek6 Horde2 Horde3'
LEVELS = TRAINED + ' EasyMirror MediumMirror HardMirror'
STUDY = 'Pro ArenaPillars Ring River Peek4 Peek6 Horde3'    # for the studies with many variants: where there is something to lose
RACES = ' '.join(f'Arena:race={r}' for r in range(-2, 5))   # moves of head start to the wand
SEEDS = 1, 2, 3
FEW = 0, 10_000, 100_000   # moves that the weaker models learn from; the others from 1 000 000
GROUPS = 'agents', 'models', 'pilots', 'drawn', 'trials', 'planning', 'studies', 'student', 'muzero', 'older', 'unseen', 'maps', 'long'
BATCH = 14 * 128   # moves in one iteration of PPO
# What the planner uses of the screen model: which of these parts does it lack on maps that its model has not seen?
PARTS = 'pace', 'player', 'monster', 'ray', 'bounce', 'goal', 'harm', 'place'
STUCK = ['all-s3', 'nopeek-s3']   # their entropy was below 0.6 after 2-3M moves; does the planner get them going again?
TRIAL = 360_000_000   # first game of the trials that decide about settings: never the official games (100 000 000 and on)
# The planner: exact play against known monsters in the learned model, and whole walks while they or the wand are out of sight; the
# same, but rules look for the wand (FIGHT); rules alone; and the older one, that imagines whole games.
SOLVER, FIGHT, RULES, ROLLOUTS = dict(copies=0, solve=1), dict(copies=0, solve=1, hunt=0), dict(copies=0), dict(copies=4, horizon=30)
# MuZero lost to the same training without search. What is the cause? Each trial takes one part away.
PILOT = '--replay 1 --updates 16 --columns 7 --entropy 0.01 --shared 0 --learning-rate 0.00025 --max-grad-norm 0.5'
PILOTS = dict(none='--gradient 1 --simulations 0 --imitate 0',                 # no search: PPO, the control
              self='--gradient 1 --simulations 0 --imitate 1',                 # no search, but the policy imitates itself of a moment ago
              behave='--gradient 1 --simulations 16 --limit 1 --imitate 0',    # the search plays, but does not teach
              weak='--gradient 1 --simulations 16 --limit 1 --imitate 0.1 --act network',   # the search teaches, but does not play
              target='--gradient 1 --simulations 16 --limit 1 --imitate 1 --act network',
              advice='--gradient 1 --simulations 16 --limit 1 --imitate 0 --advice 1 --act network',   # only what the search would change is taught
              advice5='--gradient 1 --simulations 16 --limit 1 --imitate 0 --advice 5 --act network',  # the same, louder: the search changes little
              loud='--gradient 1 --simulations 16 --limit 1 --imitate 0 --advice 1 --advice-from 0.2 --act network',    # in the fight the search is right …
              quiet='--gradient 1 --simulations 16 --limit 1 --imitate 0 --advice 1 --advice-to 0.2 --act network',     # … on the way to the stairs it is not
              loud5='--gradient 1 --simulations 16 --limit 1 --imitate 0 --advice 5 --advice-from 0.2 --act network',
              both='--gradient 1 --simulations 16 --limit 1 --imitate 1',      # the search plays and teaches
              pure='--gradient 0 --simulations 24 --considered 4 --imitate 1',   # as published: no policy gradient, no limit
              # the same with the settings that learn Easy from nothing: it learns from its last 10 batches of games, not only from the newest one
              replay='--gradient 0 --simulations 24 --considered 8 --imitate 1 --replay 10 --columns 14 --learning-rate 0.0005 --shared 1',
              # and closer to the paper: no reward for being unsure; and the values in a situation stretched to 0 ... 1 before they change the policy
              certain='--gradient 0 --simulations 24 --considered 8 --imitate 1 --replay 10 --columns 14 --learning-rate 0.0005 --shared 1 --entropy 0',
              rescaled='--gradient 0 --simulations 24 --considered 8 --imitate 1 --replay 10 --columns 14 --learning-rate 0.0005 --shared 1 --entropy 0 --rescale 1')
SEARCHING = 'pure', 'replay', 'certain', 'rescaled'   # the search plays in training, without a limit


def saved(moves):
    """PPO saves at the end of the iteration in which it has made so many moves."""
    return -(-moves // BATCH) * BATCH


class Queue:
    def __init__(self, runs, code, python=PYTHON):
        self.runs, self.code, self.jobs, self.python = Path(runs).resolve(), Path(code).resolve(), [], f'{python} -W ignore'

    def use(self, code):
        """The jobs added from here on run this copy of the code."""
        self.code = Path(code).resolve()

    def add(self, name, commands, outputs, **settings):
        """commands run one after another and write `outputs`; the last output shows that the job is complete.
        What an interrupted earlier attempt left behind is moved to the folder aside/ first, never deleted."""
        files, aside = ' '.join(map(str, outputs)), self.runs / 'aside'
        clean = f'for f in {files}; do if [ -e $f ]; then mkdir -p {aside} && mv $f {aside}/{name}-$(basename $f).$(date +%m%d-%H%M%S); fi; done'
        self.jobs.append(dict(name=name, command=['bash', '-c', ' && '.join([f'cd {self.code}', clean, *commands])],
                              env=dict(OPENBLAS_NUM_THREADS='1'), result=str(outputs[-1]), **settings))

    def evaluate(self, model, out, levels=LEVELS, games=200, first=None):
        return (f'{self.python} -m wand_agent.evaluate --model "{model}" --levels {levels} --games {games} '
                + (f'--seed-start {first} ' if first else '') + f'--workers 1 --out {out}')

    # --- the agents ---

    def train(self, kind, seed, name=None, options='', after=(), start=None, folder='generalization', **settings):
        name = name or f'{kind}-s{seed}'
        out = self.runs / folder / name
        start = f'--init-from {start} ' if start else ''
        self.add(name if folder == 'generalization' else f'{folder}-{name}', [
            f'{self.python} -m wand_agent.ppo --config configs/{KINDS[kind]}.json --seed {seed} --map-pool {self.runs}/map-pool '
            f'--env-workers 0 {start}{options} --resume --out {out}',   # goes on where it was interrupted, so nothing is moved aside
            self.evaluate(out / 'latest.npz', out / 'eval.json')], [out / 'eval.json'], after=list(after), **settings)

    def agent(self, run):
        return self.runs / 'generalization' / run / 'latest.npz'

    # --- planning with a learned model ---

    def model_file(self, name):
        return self.runs / 'models' / f'{name}.npz'

    @staticmethod
    def player(agent, source, **settings):
        """An agent that looks ahead, as evaluate.py wants it."""
        return ','.join([f'plan:agent={agent}', f'model={source}', *(f'{k}={v}' for k, v in settings.items())])

    def model(self, run, steps=1_000_000, name=None, agent=None, levels='', after=None, seed=0):
        """A screen model learned from so many moves of a finished agent, on the levels it was trained on if none are given."""
        name = name or run
        out = self.model_file(name)
        self.add(f'model-{name}', [
            f'{self.python} -m wand_agent.screen_model --agent {agent or self.agent(run)} --steps {steps} '
            + (f'--levels {levels} ' if levels else '') + (f'--seed {seed} ' if seed else '') + f'--updates 20000 --workers 1 --out {out}'],
            [out, out.with_suffix('.json')], after=after or [run])

    def compare(self, name, players, after, levels=LEVELS, games=200, folder='planning', first=None, **settings):
        """players: {label: model for evaluate.py}, all on the same games -> <folder>/<name>-<label>.json"""
        outs = {label: self.runs / folder / f'{name}-{label}.json' for label in players}
        self.add(f'{folder}-{name}', [self.evaluate(players[label], out, levels, games, first) for label, out in outs.items()],
                 list(outs.values()), after=after, **settings)

    def ladder(self, run):
        """The same agent with more and more help. The first step, the network alone, is eval.json of the training. The jobs are
        separate, so the most important player comes first."""
        agent, model = self.agent(run), self.model_file(run)
        self.compare(run, dict(solver=self.player(agent, model, **SOLVER)), [f'model-{run}'])
        self.compare(run, dict(none=self.player(agent, 'none'), rule=self.player(agent, 'rule'), rules=self.player(agent, model, **RULES),
                               fight=self.player(agent, model, **FIGHT)), [f'model-{run}'], folder='ladder')

    def controls(self, run, seed):
        """Does the planner need a trained agent at all? (Without a trained model: see lessons.)"""
        out = self.runs / 'untrained' / f'untrained-s{seed}' / 'latest.npz'
        self.add(f'untrained-s{seed}', [f'{self.python} tools/untrained_agent.py --like {self.agent(run)} --seed {seed} --out {out}'],
                 [out.parent, out], after=[run])
        self.compare(run, dict(untrained=self.player(out, self.model_file(run), **SOLVER)), [f'model-{run}', f'untrained-s{seed}'], folder='controls')

    def blank(self, run, seed):
        """How much of the planner's strength did we write by hand? The same player with a model that has learned nothing (other random weights
        for every seed; the study of lessons has only one such model)."""
        self.model(run, 0, f'blank-s{seed}', seed=seed)
        self.compare(f'{run}-blank', {label: self.player(self.agent(run), self.model_file(f'blank-s{seed}'), **player)
                                      for label, player in (('solver', SOLVER), ('rules', RULES))}, [f'model-blank-s{seed}'], folder='controls')

    def rollouts(self, run, games=100):
        """The planner that imagines whole games: with the simple rules in them, and with nothing but the agent's own network."""
        agent, model = self.agent(run), self.model_file(run)
        self.compare(run, dict(rollouts=self.player(agent, model, **ROLLOUTS), free=self.player(agent, model, **ROLLOUTS, rules=0)),
                     [f'model-{run}'], STUDY, games, 'rollouts')

    def real(self, run, games=50):
        """Copies of the real game instead of the model: the ceiling. Slow, so fewer games."""
        self.compare(run, dict(real=self.player(self.agent(run), 'real', **ROLLOUTS)), [run], STUDY, games, 'real', cpu=20)

    def check(self, run):
        """Which rules of the game has the model learned, and do its forecasts come true?"""
        agent, model = self.agent(run), self.model_file(run)
        physics, truth = (self.runs / folder / f'{run}.json' for folder in ('physics', 'truth'))
        self.add(f'check-{run}', [
            f'{self.python} tools/check_physics.py --agent {agent} --model {model} --steps 200000 --out {physics}',
            f'{self.python} tools/check_imagination.py --model "{self.player(agent, model, **ROLLOUTS)}" --levels {LEVELS} --games 50 --out {truth}'],
            [physics, truth], after=[f'model-{run}'])

    # --- when does looking ahead help? ---

    def lessons(self, run, games=100):
        """The main experiment: one turn (the rules) or many turns ahead (exact play), with a model that has learned from 0 to 1 000 000 moves."""
        agent, few = self.agent(run), [f'{n // 1000}k' for n in FEW]
        models = {label: self.model_file(f'{run}-{label}') for label in few} | {'1000k': self.model_file(run)}
        self.compare(run, {f'{name}-{label}': self.player(agent, model, **player) for label, model in models.items()
                           for name, player in (('rules', RULES), ('solver', SOLVER))},
                     [f'model-{run}', *(f'model-{run}-{label}' for label in few)], STUDY, games, 'study-lessons')

    def depth(self, run, games=100):
        """How many turns must be looked ahead?"""
        self.compare(run, {f'depth{n}': self.player(self.agent(run), self.model_file(run), **SOLVER, sweeps=n) for n in (1, 2, 4, 8, 16, 32)},
                     [f'model-{run}'], STUDY, games, 'study-depth')

    def shallow(self, run, games=100):
        """One turn ahead with the weaker models of lessons(). The rules are no fair rival there: they expect the minotaur to come straight at
        the player, whatever the model says. Here both players ask the same model for everything, and only the number of turns differs."""
        few = [f'{n // 1000}k' for n in FEW]
        self.compare(run, {f'{label}-depth1': self.player(self.agent(run), self.model_file(f'{run}-{label}'), **SOLVER, sweeps=1) for label in few},
                     [f'model-{run}-{label}' for label in few], STUDY, games, 'study-shallow')

    def race(self, run, games=100):
        """Who reaches the wand first? The harder the race, the more there is to plan."""
        agent, model = self.agent(run), self.model_file(run)
        self.compare(run, dict(none=self.player(agent, 'none'), rules=self.player(agent, model, **RULES), solver=self.player(agent, model, **SOLVER)),
                     [f'model-{run}'], RACES, games, 'study-race')

    def parts(self, run, other, games=100):
        """Which part of the model does not carry over to a new kind of map? One part at a time comes from `other`, whose model knows all maps
        (all: the whole model does; but-place: all of it except the expectation of what lies where nobody has looked yet)."""
        own, strange, swapped = self.model_file(run), self.model_file(other), lambda label: self.runs / 'swapped' / f'{run}-{label}.npz'
        files = {part: (own, strange, part) for part in PARTS} | {'but-place': (strange, own, 'place')}
        self.add(f'swap-{run}', [f'{self.python} tools/swap_part.py --model {model} --other {source} --parts {part} --out {swapped(label)}'
                                 for label, (model, source, part) in files.items()], [swapped(label) for label in files],
                 after=[f'model-{run}', f'model-{other}'])
        self.compare(run, {label: self.player(self.agent(run), model, **SOLVER) for label, model in
                           [('all', strange), *((label, swapped(label)) for label in files)]}, [f'swap-{run}'], 'Peek4 Peek6', games, 'study-parts')

    # --- learning from the planner; as a control as many moves of ordinary training on the same levels ---

    def taught(self, name, agent, model, after, keep=(), moves=250_000, rounds=4, workers=2):
        """An agent learns from its planner. It is measured after every round; the last measurement has more games and more levels."""
        out, plan = self.runs / 'apprentice' / name, ','.join(f'{k}={v}' for k, v in SOLVER.items())
        self.add(f'learn-{name}', [
            f'{self.python} -m wand_agent.apprentice --agent {agent} --model {model} --levels {TRAINED} --moves {moves} --rounds {rounds} '
            f'--workers {workers} --plan {plan} ' + (f'--keep {" ".join(map(str, keep))} ' if keep else '') + f'--out {out}'],
            [out], after=after, cpu=10 * workers, memory=4 * workers)
        self.compare(name, dict(alone=out / 'latest.npz'), [f'learn-{name}'], folder='apprentice-eval')
        self.compare(name, {f'{n * moves // 1000}k': out / f'round-{n}.npz' for n in range(1, rounds)}, [f'learn-{name}'], TRAINED, 100, 'apprentice-curve')
        return out / 'latest.npz'

    def second(self, run):
        """Where the planner is not the better player, the agent as it was at the start teaches (--keep). Then the whole circle once more: the
        student's own games, on all maps now, teach a new model, and the planner with this model teaches the student. The control goes on for
        as many moves with the old model, which has seen Easy-Pro only."""
        start, old, new = self.agent(run), self.model_file(run), self.model_file(f'{run}-second')
        first = self.taught(f'{run}-keep', start, old, [f'model-{run}'], [start])
        self.model(run, name=f'{run}-second', agent=first, levels=TRAINED, after=[f'learn-{run}-keep'])
        self.compare(f'{run}-second', dict(solver=self.player(first, new, **SOLVER)), [f'model-{run}-second'])
        self.taught(f'{run}-second', first, new, [f'model-{run}-second'], [start, first])
        self.taught(f'{run}-more', first, old, [f'learn-{run}-keep'], [start, first])

    def polish(self, run, millions=20):
        """Has the planner anything left to teach to an agent that ordinary training has brought as far as it gets? A new model from the games of
        this agent, the planner with it (the trial games decide which agent plays the test set), and its lessons. The control: once more
        as much time of ordinary training."""
        name, start, earlier = f'{run}-{millions}m', self.runs / f'control{millions}' / run / 'latest.npz', f'control{millions}-{run}'
        self.model(run, name=name, agent=start, levels=TRAINED, after=[earlier])
        solver = self.player(start, self.model_file(name), **SOLVER)
        self.compare(name, dict(solver=solver), [f'model-{name}'])
        self.compare(name, dict(solver=solver, none=self.player(start, 'none')), [f'model-{name}'], games=60, folder='trials', first=TRIAL)
        self.taught(name, start, self.model_file(name), [f'model-{name}'], [start, self.agent(run)])
        self.train('all', int(run.split('-s')[1]), run, f'--steps {millions}000000 --save-every 1000000', [earlier], start, f'control{2 * millions}')

    def apprentice(self, run, moves=250_000, rounds=4):
        self.taught(run, self.agent(run), self.model_file(run), [f'model-{run}'], moves=moves, rounds=rounds)
        later = [(n, f'{n * moves // 1000}k') for n in range(1, rounds)]
        self.train('all', int(run.split('-s')[1]), run, f'--steps {moves * rounds} --save-every {moves}', [run], self.agent(run), 'control')
        self.compare(run, {label: self.runs / 'control' / run / f'step-{saved(n * moves):09d}.npz' for n, label in later},
                     [f'control-{run}'], TRAINED, 100, 'control-curve')

    def same_time(self, run, millions=20):
        """As many moves are not as much work: with the planner 1M moves, and the games for its model, take as long as 20M of ordinary training."""
        name = f'control{millions}'
        self.train('all', int(run.split('-s')[1]), run, f'--steps {millions}000000 --save-every 1000000', [run], self.agent(run), name)
        self.compare(run, {f'{n}m': self.runs / name / run / f'step-{saved(n * 1_000_000):09d}.npz' for n in (2, 5, 10)},
                     [f'{name}-{run}'], TRAINED, 100, f'{name}-curve')

    # --- MuZero ---

    def search(self, name, model, after, simulations, more=''):
        """The same network with searches of different size before every move; "free" without a limit."""
        self.compare(name, {str(n): f'search:model={model}/latest.npz,simulations={str(n).removesuffix("free")}' + ('' if 'free' in str(n) else ',limit=1') + more
                            for n in simulations}, [after], TRAINED, 60, 'pilots-eval', TRIAL)

    def pilot_start(self, run='all-s1', moves=5_001_472):
        """A half-trained agent, and a model learned from its games."""
        out = self.runs / 'pilots' / 'start'
        self.add('pilot-start', [
            f'{self.python} -m wand_agent.muzero --init-from {self.runs}/generalization/{run}/step-{moves:09d}.npz --steps 500000 --seed 3 '
            f'--map-pool {self.runs}/map-pool --env-workers 0 --out {out}'], [out], after=[run])
        self.search('start-s1', out, 'pilot-start', (0, 4, 16, 64, '16free', '64free'))

    def pilot(self, name, seed, steps=1_000_000):
        kind, settings, name = name, PILOTS[name], name + (f'-{steps // 1_000_000}m' if steps > 1_000_000 else '')
        out = self.runs / 'pilots' / f'{name}-s{seed}'
        self.add(f'pilot-{name}-s{seed}', [
            f'{self.python} -m wand_agent.muzero --init-from {self.runs}/pilots/start/latest.npz --steps {steps} --seed {seed} '
            f'--map-pool {self.runs}/map-pool --env-workers 0 {PILOT} {settings} --out {out}'], [out], after=['pilot-start'])
        self.search(f'{name}-s{seed}', out, f'pilot-{name}-s{seed}', (0, 16), ',rescale=1' if kind == 'rescaled' else '')

    @staticmethod
    def searching(name, out):
        """The network with the search of its training."""
        return (f'search:model={out}/latest.npz,simulations=24,considered={4 if name.startswith("pure") else 8}'
                + (',rescale=1' if name.startswith('rescaled') else ''))

    def final(self, name, seed):
        """The longest trials on the official games: alone and with the search of its training, always the first choice or drawn."""
        out = self.runs / 'pilots' / f'{name}-s{seed}'
        players = dict(net=f'search:model={out}/latest.npz,simulations=0')
        if name.split('-')[0] in SEARCHING:
            players['search'] = self.searching(name, out)
        self.compare(f'{name}-s{seed}', players | {f'{label}-drawn': f'{player},noise=1' for label, player in players.items()},
                     [f'pilot-{name}-s{seed}'], folder='muzero-official')

    def drawn(self, name, seed):
        """The trials once more, the same games, but every input is drawn as in training. An agent that hesitates between two good steps
        may otherwise walk to and fro until the step limit: does it know less, or is it only less sure?"""
        run = f'{name}-s{seed}'
        out = self.runs / 'pilots' / (name if name == 'start' else run)
        players = dict(net=f'search:model={out}/latest.npz,simulations=0,noise=1')
        if name.split('-')[0] in SEARCHING:   # and with the search with which they have played in training
            players['search'] = self.searching(name, out) + ',noise=1'
        self.compare(run, players, ['pilot-start' if name == 'start' else f'pilot-{run}'], TRAINED, 60, 'pilots-drawn', TRIAL)

    def from_nothing(self, task, name, seed):
        """Does it work at all? Tasks that PPO solves, without a trained agent to start from."""
        out, options = self.runs / 'pilots' / f'{task}-{name}-s{seed}', PILOTS[name].replace('--considered 4', '--considered 8')
        task = (f'--config configs/muzero-memory.json --steps 100000 --num-steps 32 --columns 8 --updates 8 --width 64 --learning-rate 0.001'
                if task == 'memory' else
                f'--config configs/{KINDS["easypro"]}.json --games {" ".join(["Easy"] * 14)} --steps 600000 --map-pool {self.runs}/map-pool '
                f'--env-workers 0 --updates 16 --columns 14 --learning-rate 0.0005')
        self.add(f'scratch-{out.name}', [f'{self.python} -m wand_agent.muzero {task} --seed {seed} --entropy 0.01 '
                                         f'--replay {10 if name == "pure" else 1} {options} --out {out}'], [out])

    def muzero(self, run, options, steps=3_000_000, simulations=(0, 16)):
        out = self.runs / 'muzero' / run
        self.add(f'muzero-{run}', [
            f'{self.python} -m wand_agent.muzero --init-from {self.agent(run)} --steps {steps} --seed {int(run.split("-s")[1])} '
            f'--map-pool {self.runs}/map-pool --env-workers 0 {options} --out {out}'], [out], after=[run])
        self.compare(run, {f'{n}': f'search:model={out}/latest.npz,simulations={n}' for n in simulations}, [f'muzero-{run}'], folder='muzero-eval')


def fill(queue, a):
    """All jobs, by group."""
    every = [f'{kind}-s{seed}' for kind in ('easypro', 'all') for seed in SEEDS]
    left_out = [f'{kind}-s{seed}' for kind in ('noriver', 'nopeek') for seed in SEEDS]

    def agents():
        queue.use(a.code)
        for kind, seeds in (('all', SEEDS), ('easypro', SEEDS), ('noriver', SEEDS), ('nopeek', SEEDS)):
            for seed in seeds:
                queue.train(kind, seed)

    def models():
        queue.use(a.planning_code)
        for run in every + left_out:
            queue.model(run)
        for seed in SEEDS:
            for steps in FEW:
                queue.model(f'easypro-s{seed}', steps, f'easypro-s{seed}-{steps // 1000}k')

    def pilots():
        queue.use(a.planning_code)
        queue.pilot_start()
        for seed in (1, 2):
            for name in PILOTS:
                queue.pilot(name, seed)
            for name in ('replay', 'none'):      # is it only slow? MuZero as published and PPO, five times as long
                queue.pilot(name, seed, 5_000_000)
        for task in ('memory', 'easy'):
            for name in ('none', 'pure'):
                for seed in (1, 2):
                    queue.from_nothing(task, name, seed)

    def drawn():
        queue.use(a.planning_code)
        for name in ('replay-5m', 'none-5m', 'none', 'replay', 'pure', *(n for n in PILOTS if n not in ('none', 'replay', 'pure'))):
            for seed in (1, 2):
                queue.drawn(name, seed)
        queue.drawn('start', 1)
        for name in ('replay-5m', 'none-5m'):
            for seed in (1, 2):
                queue.final(name, seed)

    def trials():
        """The planner with the finished agents, on trial games: is there anything left to repair before the official evaluation?"""
        queue.use(a.planning_code)
        for run in every[:-1]:
            agent, model = queue.agent(run), queue.model_file(run)
            queue.compare(run, dict(solver=queue.player(agent, model, **SOLVER), none=queue.player(agent, 'none'),
                                    rules=queue.player(agent, model, **RULES), fight=queue.player(agent, model, **FIGHT)),
                          [f'model-{run}'], games=60, folder='trials', first=TRIAL)

    def planning():
        queue.use(a.planning_code)
        for run in every:
            queue.ladder(run)
        for seed in SEEDS:
            queue.controls(f'easypro-s{seed}', seed)
            queue.blank(f'easypro-s{seed}', seed)

    def studies():
        queue.use(a.planning_code)
        for seed in SEEDS:
            queue.lessons(f'easypro-s{seed}')
            queue.depth(f'easypro-s{seed}')
            queue.shallow(f'easypro-s{seed}')
        for run in every:
            queue.race(run)
        for seed in SEEDS:
            queue.parts(f'easypro-s{seed}', f'all-s{seed}')

    def student():
        queue.use(a.planning_code)
        for run in [f'easypro-s{seed}' for seed in SEEDS] + STUCK:
            queue.apprentice(run)
        for run in [f'easypro-s{seed}' for seed in SEEDS] + STUCK:
            queue.same_time(run)
        for seed in SEEDS:
            queue.second(f'easypro-s{seed}')
            queue.polish(f'easypro-s{seed}')

    def muzero():
        queue.use(a.planning_code)
        for seed in SEEDS[:2]:
            queue.muzero(f'all-s{seed}', a.muzero)

    def older():
        """The older planner, the ceiling and what the model has learned."""
        queue.use(a.planning_code)
        for run in ('easypro-s1', 'all-s1'):
            queue.check(run)
            queue.rollouts(run)
            queue.real(run)

    def unseen():
        """Agents that have never met one kind of map, with a planner whose model has not met it either."""
        queue.use(a.planning_code)
        for run in left_out:
            queue.compare(run, dict(solver=queue.player(queue.agent(run), queue.model_file(run), **SOLVER)), [f'model-{run}'])

    def maps():
        """How many different maps does an agent need? About one training in three gets stuck, so two seeds would not tell."""
        queue.use(a.code)
        for seed in SEEDS:
            for count in (10, 100, 1000):
                queue.train('all', seed, f'maps{count}-s{seed}', f'--map-count {count}')

    def long():
        queue.use(a.code)
        queue.train('all', 1, 'long-s1', '--steps 100000000')

    jobs = dict(zip(GROUPS, (agents, models, pilots, drawn, trials, planning, studies, student, muzero, older, unseen, maps, long)))
    for name in a.groups or GROUPS:
        if name != 'muzero' or a.muzero is not None:   # its settings are decided by short trials first
            jobs[name]()


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--code', required=True, help='Frozen copy of experiments/ for training')
    p.add_argument('--planning-code', required=True, help='Frozen copy of experiments/ for planning and MuZero')
    p.add_argument('--runs', default='runs')
    p.add_argument('--out', default='runs/queue.json')
    p.add_argument('--day', type=int, default=60, help='Percent of the computer the jobs may take until 22:00')
    p.add_argument('--night', type=int, default=80)
    p.add_argument('--python', default=PYTHON)
    p.add_argument('--groups', nargs='+', choices=GROUPS, help='Default: all, in the order of importance')
    p.add_argument('--muzero', help='Settings of the MuZero training, e.g. "--imitate 0.1"; without them no MuZero jobs')
    a = p.parse_args()
    queue = Queue(a.runs, a.code, a.python)
    fill(queue, a)
    out = Path(a.out)
    state = out.with_suffix('.state.json')
    if out.exists() and state.exists():   # a queue recognises the jobs it takes over by their exact command
        running = json.loads(state.read_text())['running']
        old = {j['name']: j for j in json.loads(out.read_text())['jobs']}
        queue.jobs = [old[j['name']] if j['name'] in running and j['name'] in old else j for j in queue.jobs]
    temporary = out.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(
        limits=dict(day=a.day, night=a.night, night_from=22, night_to=8), cpu_per_job=10, memory_per_job=6,
        jobs=queue.jobs), indent=1))
    temporary.replace(out)
    print(len(queue.jobs), 'jobs:', ' '.join(j['name'] for j in queue.jobs))


if __name__ == '__main__':
    main()
# // END GENAI
