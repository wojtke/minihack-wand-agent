"""Run a list of long jobs in the background while the computer stays usable.

    caffeinate -is python tools/polite_queue.py runs/queue.json
    python tools/polite_queue.py runs/queue.json --status

queue.json (read again before every start, so jobs can be added, reordered or removed while it runs):
    {"limits": {"day": 60, "night": 80, "night_from": 22, "night_to": 8},
     "cpu_per_job": 20, "memory_per_job": 5,
     "jobs": [{"name": "maps-s1", "command": ["python", "-m", "wand_agent.ppo", ...], "result": "runs/maps-s1/eval.json"}, ...]}

Limits are the share of the computer (all cores, all memory) that the jobs of this queue may take together;
other programs do not count. A job counts with what it takes when it has the computer for itself (cpu_per_job,
memory_per_job, or its own "cpu" and "memory"), or with what it takes now if that is more: when other programs
are busy the jobs get less, and that must not look like room for more jobs. Other programs still go first: the
jobs run at low priority, and nothing new starts while macOS reports that memory is short. Above the limit the
newest job is paused and later continued. On battery every job is paused. A paused job keeps its place in memory
and loses nothing. "after": names of jobs that must finish first.

Stopping the queue (SIGTERM, Ctrl-C) stops its jobs. After SIGUSR1 the queue ends but its jobs go on, and the next
queue started on the same file takes them over; such a job counts as finished if its "result" file exists.
macOS only (ps, sysctl, pmset). Log: <queue>.log; output of each job: <queue folder>/logs/<name>.log.
"""
# // START GENAI — Claude, 24.12.2026
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

SAMPLE = 5          # seconds per processor measurement
SETTLE = 60         # seconds to wait after a start or a change before the next one
PATIENCE = 30       # seconds a job may take to save its work when the queue is stopped


def output(*command):
    return subprocess.run(command, capture_output=True, text=True, env={**os.environ, 'LC_ALL': 'C'}).stdout


def used(jobs):
    """(processor seconds so far, bytes of memory) of the jobs with these process groups, workers included."""
    seconds = memory = 0
    for line in output('ps', '-Ao', 'pgid=,rss=,time=').splitlines():
        group, kilobytes, clock = line.split()
        if int(group) in jobs:
            minutes, rest = clock.rsplit(':', 1)
            seconds += 60 * int(minutes) + float(rest)
            memory += 1024 * int(kilobytes)
    return seconds, memory


def measure(jobs):
    """Over SAMPLE seconds: (processor %, memory %) taken by the jobs, on mains power, macOS reports that memory is short."""
    start, before = time.monotonic(), used(jobs)[0]
    time.sleep(SAMPLE)
    after, memory = used(jobs)
    cpu = max(0, after - before) / (time.monotonic() - start) / os.cpu_count()
    total = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    return (100 * cpu, 100 * memory / total, 'AC Power' in output('pmset', '-g', 'batt').splitlines()[0],
            int(output('sysctl', '-n', 'kern.memorystatus_vm_pressure_level')) > 1)


def limit(limits, now):
    start, end = limits['night_from'], limits['night_to']
    night = now.hour >= start or now.hour < end
    return limits['night'] if night else limits['day']


class Adopted:
    """A job that an earlier queue process started; the system tells only its parent how it ended."""

    def __init__(self, pid, result):
        self.pid, self.result, self.returncode = pid, result, None

    def poll(self):
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            self.returncode = 0 if self.result and Path(self.result).exists() else 1
        return self.returncode


class Queue:
    def __init__(self, path):
        self.path, self.logs = path, path.parent / 'logs'
        self.logs.mkdir(parents=True, exist_ok=True)
        self.running, self.paused, self.done = {}, [], {}   # name -> process; names, newest last; name -> exit code
        self.state = path.with_suffix('.state.json')
        self.leave_jobs = False
        if self.state.exists():   # jobs finished before a restart of this queue are not repeated, running ones are taken over
            state, jobs = json.loads(self.state.read_text()), {j['name']: j for j in json.loads(path.read_text())['jobs']}
            self.done = {k: v for k, v in state['done'].items() if v == 0}
            for name, pid in state['running'].items():
                command = output('ps', '-ww', '-o', 'command=', '-p', str(pid)).strip()
                if name in jobs and command and command.endswith(jobs[name]['command'][-1]):
                    self.running[name] = Adopted(pid, jobs[name].get('result'))
                    if output('ps', '-o', 'state=', '-p', str(pid)).startswith('T'):
                        self.paused.append(name)
                    self.log(f'took over {name}' + (' (paused)' if name in self.paused else ''))

    def log(self, text):
        with self.path.with_suffix('.log').open('a') as file:
            file.write(f'{datetime.now():%d.%m %H:%M:%S} {text}\n')

    def signal(self, name, number):
        os.killpg(self.running[name].pid, number)   # the job and all its worker processes

    def pause(self, name, why):
        self.signal(name, signal.SIGSTOP)
        self.paused.append(name)
        self.log(f'paused {name}: {why}')

    def resume(self, name):
        self.signal(name, signal.SIGCONT)
        self.paused.remove(name)
        self.log(f'continued {name}')

    def start(self, job):
        with (self.logs / f'{job["name"]}.log').open('a') as file:
            self.running[job['name']] = subprocess.Popen(['nice', '-n', '10', *job['command']], stdout=file,
                                                         stderr=subprocess.STDOUT, start_new_session=True,
                                                         env={**os.environ, **job.get('env', {})})
        self.log(f'started {job["name"]}')

    def run(self):
        over = 0
        changed = 0.0
        self.log(f'queue started, process {os.getpid()}')
        try:
            while True:
                settings = json.loads(self.path.read_text())
                for name, process in list(self.running.items()):
                    if process.poll() is not None:
                        self.done[name] = process.returncode
                        del self.running[name]
                        self.paused = [n for n in self.paused if n != name]
                        self.log(f'{"finished" if process.returncode == 0 else "FAILED"} {name} (exit {process.returncode})')
                waiting = [j for j in settings['jobs'] if j['name'] not in self.running and j['name'] not in self.done]
                blocked = [j['name'] for j in waiting if any(self.done.get(d, 0) != 0 for d in j.get('after', []))]
                if len(waiting) == len(blocked) and not self.running:
                    self.log(f'queue empty; not run because an earlier job failed: {blocked}' if blocked else 'queue empty')
                    return
                cpu, memory, mains, short = measure({p.pid for p in self.running.values()})
                top = limit(settings['limits'], datetime.now())
                needs = {j['name']: (j.get('cpu', settings['cpu_per_job']), j.get('memory', settings['memory_per_job']))
                         for j in settings['jobs']}
                need = lambda name, k: needs.get(name, (settings['cpu_per_job'], settings['memory_per_job']))[k]
                active = [name for name in self.running if name not in self.paused]
                cpu, memory = max(cpu, sum(need(n, 0) for n in active)), max(memory, sum(need(n, 1) for n in self.running))
                over = over + 1 if cpu > top else 0
                settled = time.monotonic() - changed > SETTLE
                if not mains:
                    for name in active:
                        self.pause(name, 'on battery')
                elif over >= 3 and active:
                    self.pause(active[-1], f'jobs take {cpu:.0f}% of the processor, limit {top}%')
                    over, changed = 0, time.monotonic()
                elif settled and self.paused:   # started jobs go first
                    if cpu + need(self.paused[0], 0) <= top:
                        self.resume(self.paused[0])
                        changed = time.monotonic()
                elif settled and not short:
                    ready = [j for j in waiting if all(self.done.get(d) == 0 for d in j.get('after', []))
                             and cpu + need(j['name'], 0) <= top and memory + need(j['name'], 1) <= top]
                    if ready:
                        self.start(ready[0])
                        changed = time.monotonic()
                self.state.write_text(json.dumps(dict(
                    time=f'{datetime.now():%d.%m %H:%M:%S}', process=os.getpid(), cpu=round(cpu), memory=round(memory),
                    limit=top, mains=mains, memory_short=short,
                    running={n: p.pid for n, p in self.running.items()}, paused=self.paused, done=self.done,
                    waiting=[j['name'] for j in waiting if j['name'] not in self.running]), indent=1))
                time.sleep(SAMPLE)
        finally:
            if not self.leave_jobs:
                for name in list(self.running):   # stopping the queue stops its jobs: training saves its policy on
                    self.signal(name, signal.SIGINT)   # this signal, and paused jobs must wake up to end
                    self.signal(name, signal.SIGCONT)
                end = time.monotonic() + PATIENCE
                while any(p.poll() is None for p in self.running.values()) and time.monotonic() < end:
                    time.sleep(0.1)
                for name in [n for n, p in self.running.items() if p.poll() is None]:
                    self.log(f'{name} did not stop, ending it')
                    self.signal(name, signal.SIGTERM)
            self.log('queue stopped' + (f', left running: {list(self.running)}' if self.leave_jobs else ''))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('queue', type=Path)
    p.add_argument('--status', action='store_true', help='Print the last state and the end of the log')
    a = p.parse_args()
    if a.status:
        print(a.queue.with_suffix('.state.json').read_text())
        print(''.join(a.queue.with_suffix('.log').read_text().splitlines(keepends=True)[-15:]))
        return
    queue = Queue(a.queue)

    def leave(*_):
        queue.leave_jobs = True
        sys.exit(0)

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    # A shell starts background programs with Ctrl-C ignored, and jobs would inherit that and never stop.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGUSR1, leave)
    queue.run()


if __name__ == '__main__':
    main()
# // END GENAI
