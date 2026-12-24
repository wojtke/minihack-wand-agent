"""Write the queue of all runs of the last part of the project (tools/polite_queue.py works through it).

python tools/make_queue.py --code runs/code-0c30bf6/experiments --planning-code runs/code-1234567/experiments

Every job is one shell command that runs a frozen copy of the code, so later changes cannot touch runs in
progress. The order is the order of importance: the first ready job that fits starts.
"""
# // START GENAI — Claude, 24.12.2026
import argparse
import json
from pathlib import Path

PYTHON = '/Users/woj/projects/minihack-wand-agent/experiments/.venv/bin/python -W ignore'
KINDS = dict(all='ppo-text-lstm-maps-sil', easypro='ppo-text-lstm-easypro-14g-sil',
             noriver='ppo-text-lstm-maps-no-river-sil', nopeek='ppo-text-lstm-maps-no-peek-sil')
LEVELS = ('Easy Medium Hard Pro Arena ArenaPillars Ring Ring3 River River3 Peek4 Peek6 Horde2 Horde3 '
          'EasyMirror MediumMirror HardMirror')
STUDY = 'Pro Arena Ring River Peek4 Peek6 Horde2'   # one level of every kind, for the studies with many variants
RACES = ' '.join(f'Arena:race={r}' for r in range(-2, 5))   # moves of head start to the wand


class Queue:
    def __init__(self, runs, code, settings):
        self.runs, self.code, self.jobs, self.settings = Path(runs).resolve(), Path(code).resolve(), [], settings

    def use(self, code):
        """The jobs added from here on run this copy of the code."""
        self.code = Path(code).resolve()

    def add(self, name, commands, outputs, **settings):
        """commands run one after another and write `outputs`; the last output shows that the job is complete.
        What an interrupted earlier attempt left behind is moved aside first, never deleted."""
        aside = ' '.join(map(str, outputs))
        clean = f'for f in {aside}; do if [ -e $f ]; then mv $f $f.$(date +%m%d-%H%M%S); fi; done'
        self.jobs.append(dict(name=name, command=['zsh', '-c', ' && '.join([f'cd {self.code}', clean, *commands])],
                              env=dict(OPENBLAS_NUM_THREADS='1'), result=str(outputs[-1]), **settings))

    def evaluate(self, model, out, levels=LEVELS, games=200):
        return (f'{PYTHON} -m wand_agent.evaluate --model "{model}" --levels {levels} --games {games} --workers 1 --out {out}')

    # --- step 2: the agents ---

    def train(self, kind, seed, name=None, options='', **settings):
        name = name or f'{kind}-s{seed}'
        out = self.runs / 'generalization' / name
        self.add(name, [
            f'{PYTHON} -m wand_agent.ppo --config configs/{KINDS[kind]}.json --seed {seed} --map-pool {self.runs}/map-pool '
            f'--env-workers 0 {options} --out {out}',
            self.evaluate(out / 'latest.npz', out / 'eval.json')], [out, out / 'eval.json'], **settings)

    # --- step 3: planning with a learned model ---

    def agent(self, run):
        return self.runs / 'generalization' / run / 'latest.npz'

    def model_file(self, name):
        return self.runs / 'models' / f'{name}.npz'

    def player(self, agent, source, **settings):
        """An agent that looks ahead, as evaluate.py wants it; settings change the usual ones of this queue."""
        settings = {**self.settings, **settings} if source not in ('none', 'rule') else {}
        return ','.join([f'plan:agent={agent}', f'model={source}', *(f'{k}={v}' for k, v in settings.items())])

    def model(self, run, steps=1_000_000, name=None):
        """A screen model learned from the games of a finished agent."""
        name = name or run
        out = self.model_file(name)
        self.add(f'model-{name}', [
            f'{PYTHON} -m wand_agent.screen_model --agent {self.agent(run)} --steps {steps} '
            f'--updates 20000 --workers 1 --out {out}'], [out, out.with_suffix('.json')], after=[run])

    def compare(self, name, players, after, levels=LEVELS, games=200, folder='planning', **settings):
        """players: {label: model for evaluate.py}, all on the same games -> <folder>/<name>-<label>.json"""
        outs = {label: self.runs / folder / f'{name}-{label}.json' for label in players}
        self.add(f'{folder}-{name}', [self.evaluate(players[label], out, levels, games) for label, out in outs.items()],
                 list(outs.values()), after=after, **settings)

    def plan(self, run):
        """The same agent alone, with the walking rule and with the learned model."""
        agent = self.agent(run)
        self.compare(run, dict(none=self.player(agent, 'none'), rule=self.player(agent, 'rule'),
                               model=self.player(agent, self.model_file(run))), [f'model-{run}'])

    def check(self, run):
        """Which rules of the game has the model learned, and do its forecasts come true?"""
        agent, model = self.agent(run), self.model_file(run)
        physics, truth = (self.runs / folder / f'{run}.json' for folder in ('physics', 'truth'))
        self.add(f'check-{run}', [
            f'{PYTHON} tools/check_physics.py --agent {agent} --model {model} --steps 200000 --out {physics}',
            f'{PYTHON} tools/check_imagination.py --model "{self.player(agent, model)}" --levels {LEVELS} --games 50 --out {truth}'],
            [physics, truth], after=[f'model-{run}'])

    def real(self, run, games=50):
        """Copies of the real game instead of the model: the ceiling. Slow, so fewer games."""
        self.compare(run, dict(real=self.player(self.agent(run), 'real')), [run], games=games, folder='real', cpu=20)

    # --- learning from the planner, and as a control the same processor time for ordinary training ---

    def apprentice(self, run, moves=500_000, rounds=2, workers=4):
        out, model = self.runs / 'apprentice' / run, self.model_file(run)
        plan = ','.join(f'{k}={v}' for k, v in self.settings.items())
        self.add(f'learn-{run}', [
            f'{PYTHON} -m wand_agent.apprentice --agent {self.agent(run)} --model {model} --moves {moves} --rounds {rounds} '
            f'--workers {workers} --plan {plan} --out {out}'], [out], after=[f'model-{run}'], cpu=10 * workers, memory=4 * workers)
        self.compare(run, dict(alone=out / 'latest.npz', planning=self.player(out / 'latest.npz', model)), [f'learn-{run}'], folder='apprentice-eval')

    def more(self, run, steps=30_000_000):
        out, kind = self.runs / 'more' / run, run.split('-')[0]
        self.add(f'more-{run}', [
            f'{PYTHON} -m wand_agent.ppo --config configs/{KINDS[kind]}.json --seed {int(run.split("-s")[1])} --map-pool {self.runs}/map-pool '
            f'--env-workers 0 --init-from {self.agent(run)} --steps {steps} --out {out}',
            self.evaluate(out / 'latest.npz', out / 'eval.json')], [out, out / 'eval.json'], after=[run])

    # --- step 4: MuZero ---

    def muzero(self, run, steps=10_000_000, simulations=(0, 16)):
        out = self.runs / 'muzero' / run
        self.add(f'muzero-{run}', [
            f'{PYTHON} -m wand_agent.muzero --init-from {self.agent(run)} --steps {steps} --seed {int(run.split("-s")[1])} '
            f'--map-pool {self.runs}/map-pool --env-workers 0 --out {out}'], [out], after=[run])
        self.compare(run, {f'{n}': f'search:model={out}/latest.npz,simulations={n}' for n in simulations}, [f'muzero-{run}'], folder='muzero-eval')

    # --- step 5: when does looking ahead help? ---

    def studies(self, run):
        agent, model = self.agent(run), self.model_file(run)
        after = [f'model-{run}']
        self.compare(run, {f'copies{n}': self.player(agent, model, copies=n) for n in (1, 16)}
                     | {f'horizon{n}': self.player(agent, model, horizon=n) for n in (5, 15, 60)}, after, STUDY, folder='study-imagination')
        # A worse model: the same networks, learned from fewer moves.
        few = {f'{n // 1000}k': n for n in (10_000, 100_000)}
        for label, steps in few.items():
            self.model(run, steps, f'{run}-{label}')
        self.compare(run, {label: self.player(agent, self.model_file(f'{run}-{label}')) for label in few},
                     [f'model-{run}-{label}' for label in few], STUDY, folder='study-lessons')
        self.compare(run, dict(none=self.player(agent, 'none'), rule=self.player(agent, 'rule'), model=self.player(agent, model)),
                     after, RACES, folder='study-race')

    def exchange(self, seed):
        """What has to know the new maps, the agent or its model? Each with the other's model."""
        few, all_ = f'easypro-s{seed}', f'all-s{seed}'
        self.compare(f'pair-s{seed}', {'easypro-agent-all-model': self.player(self.agent(few), self.model_file(all_)),
                                  'all-agent-easypro-model': self.player(self.agent(all_), self.model_file(few))},
                     [f'model-{few}', f'model-{all_}'], folder='study-exchange')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--code', required=True, help='Frozen copy of experiments/ for training and plain evaluation')
    p.add_argument('--planning-code', required=True, help='Frozen copy of experiments/ for planning and MuZero')
    p.add_argument('--runs', default='runs')
    p.add_argument('--out', default='runs/queue.json')
    p.add_argument('--day', type=int, default=60, help='Percent of the computer the jobs may take until 22:00')
    p.add_argument('--night', type=int, default=80)
    p.add_argument('--plan', required=True, help='Settings of the planner in every job, e.g. copies=4,horizon=30')
    a = p.parse_args()
    queue = Queue(a.runs, a.code, dict(x.split('=') for x in a.plan.split(',')))
    first = (('all', 1), ('easypro', 1), ('noriver', 1), ('all', 2), ('all', 3), ('easypro', 2), ('noriver', 2))
    second = (('easypro', 3), ('noriver', 3), ('nopeek', 1), ('nopeek', 2), ('nopeek', 3))
    best = [f'all-s{seed}' for seed in (1, 2, 3)]
    for runs in (first, second):
        queue.use(a.code)
        for kind, seed in runs:
            queue.train(kind, seed)
        queue.use(a.planning_code)
        for kind, seed in runs:
            queue.model(f'{kind}-s{seed}')
            queue.plan(f'{kind}-s{seed}')
            if kind in ('all', 'easypro'):
                queue.check(f'{kind}-s{seed}')
        if runs is first:
            for run in best:
                queue.apprentice(run)
                queue.muzero(run)
            for run in best:
                queue.real(run)
            queue.use(a.code)
            for run in best:
                queue.more(run)
    for run in best:
        queue.studies(run)
    for seed in (1, 2, 3):
        queue.exchange(seed)
    queue.use(a.code)
    for seed in (1, 2, 3):   # how many different maps does an agent need?
        for count in (10, 100, 1000):
            queue.train('all', seed, f'maps{count}-s{seed}', f'--map-count {count}')
    for seed in (1, 2):
        queue.train('all', seed, f'long-s{seed}', '--steps 100000000')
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
