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


class Queue:
    def __init__(self, runs, code):
        self.runs, self.code, self.jobs = Path(runs).resolve(), Path(code).resolve(), []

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

    def model(self, run, steps=1_000_000):
        """A screen model learned from the games of a finished agent."""
        out = self.runs / 'models' / f'{run}.npz'
        self.add(f'model-{run}', [
            f'{PYTHON} -m wand_agent.screen_model --agent {self.runs}/generalization/{run}/latest.npz --steps {steps} '
            f'--updates 20000 --workers 1 --out {out}'], [out, out.with_suffix('.json')], after=[run])

    def plan(self, run, sources=('none', 'rule', 'model')):
        """The same agent alone, with the walking rule and with the learned model, on the same games."""
        folder, agent = self.runs / 'planning', self.runs / 'generalization' / run / 'latest.npz'
        model = dict(none='none', rule='rule', model=self.runs / 'models' / f'{run}.npz')
        outs = [folder / f'{run}-{source}.json' for source in sources]
        self.add(f'plan-{run}', [self.evaluate(f'plan:agent={agent},model={model[source]}', out)
                                 for source, out in zip(sources, outs)], outs, after=[f'model-{run}'])

    def real(self, run, games=50):
        """Copies of the real game instead of the model: the ceiling. Slow, so fewer games."""
        out = self.runs / 'planning' / f'{run}-real.json'
        self.add(f'real-{run}', [self.evaluate(f'plan:agent={self.runs}/generalization/{run}/latest.npz,model=real', out, games=games)],
                 [out], after=[run])


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--code', required=True, help='Frozen copy of experiments/ for training and plain evaluation')
    p.add_argument('--planning-code', required=True, help='Frozen copy of experiments/ for planning and MuZero')
    p.add_argument('--runs', default='runs')
    p.add_argument('--out', default='runs/queue.json')
    p.add_argument('--day', type=int, default=60, help='Percent of the computer the jobs may take until 22:00')
    p.add_argument('--night', type=int, default=80)
    a = p.parse_args()
    queue = Queue(a.runs, a.code)
    main_runs = (('all', 1), ('easypro', 1), ('noriver', 1), ('all', 2), ('all', 3), ('easypro', 2), ('noriver', 2))
    for kind, seed in main_runs:
        queue.train(kind, seed)
    queue.use(a.planning_code)
    for kind, seed in main_runs:
        queue.model(f'{kind}-s{seed}')
        queue.plan(f'{kind}-s{seed}')
    for seed in (1, 2, 3):
        queue.real(f'all-s{seed}')
    queue.use(a.code)
    for kind, seed in (('easypro', 3), ('noriver', 3), ('nopeek', 1), ('nopeek', 2), ('nopeek', 3)):
        queue.train(kind, seed)
    queue.use(a.planning_code)
    for name in [f'{kind}-s{seed}' for kind, seed in (('easypro', 3), ('noriver', 3), ('nopeek', 1), ('nopeek', 2), ('nopeek', 3))]:
        queue.model(name)
        queue.plan(name)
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
