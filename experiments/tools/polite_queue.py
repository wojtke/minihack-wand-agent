"""Run a list of long jobs in the background while the computer stays usable.

    caffeinate -is python tools/polite_queue.py runs/queue.json
    python tools/polite_queue.py runs/queue.json --status

queue.json (read again before every start, so jobs can be added, reordered or removed while it runs):
    {"limits": {"day": 60, "night": 80, "night_from": 22, "night_to": 8},
     "cpu_per_job": 14, "memory_per_job": 4,
     "jobs": [{"name": "maps-s1", "command": ["python", "-m", "wand_agent.ppo", ...]}, ...]}

Limits are the share of the computer (all cores, all memory) that the jobs of this queue may take together;
other programs do not count. They still go first: the jobs run at low priority, and nothing new starts when
the memory of the computer is nearly full. When the jobs stay above the processor limit, the newest one is
paused and later continued. On battery every job is paused. A paused job keeps its place in memory and loses
nothing. macOS only (ps, sysctl, pmset). Log: <queue>.log; output of each job: <queue folder>/logs/<name>.log.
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
FULL = 90           # percent of all memory in use (by any program) above which nothing new starts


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
    """Over SAMPLE seconds: (processor %, memory %) taken by the jobs, on mains power, memory % in use by all programs."""
    start, before = time.monotonic(), used(jobs)[0]
    time.sleep(SAMPLE)
    after, memory = used(jobs)
    cpu = max(0, after - before) / (time.monotonic() - start) / os.cpu_count()
    total = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    return (100 * cpu, 100 * memory / total, 'AC Power' in output('pmset', '-g', 'batt').splitlines()[0],
            100 - int(output('sysctl', '-n', 'kern.memorystatus_level')))


def limit(limits, now):
    start, end = limits['night_from'], limits['night_to']
    night = now.hour >= start or now.hour < end
    return limits['night'] if night else limits['day']


class Queue:
    def __init__(self, path):
        self.path, self.logs = path, path.parent / 'logs'
        self.logs.mkdir(parents=True, exist_ok=True)
        self.running, self.paused, self.done = {}, [], {}   # name -> process; names, newest last; name -> exit code
        self.state = path.with_suffix('.state.json')
        if self.state.exists():   # jobs finished before a restart of this queue are not repeated
            self.done = {k: v for k, v in json.loads(self.state.read_text())['done'].items() if v == 0}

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
                        self.log(f'{"finished" if process.returncode == 0 else "FAILED"} {name} (exit {process.returncode})')
                waiting = [j for j in settings['jobs'] if j['name'] not in self.running and j['name'] not in self.done]
                blocked = [j['name'] for j in waiting if any(self.done.get(d, 0) != 0 for d in j.get('after', []))]
                if len(waiting) == len(blocked) and not self.running:
                    self.log(f'queue empty; not run because an earlier job failed: {blocked}' if blocked else 'queue empty')
                    return
                cpu, memory, mains, everyone = measure({p.pid for p in self.running.values()})
                top = limit(settings['limits'], datetime.now())
                active = [name for name in self.running if name not in self.paused]
                over = over + 1 if cpu > top else 0
                settled = time.monotonic() - changed > SETTLE
                if not mains:
                    for name in active:
                        self.pause(name, 'on battery')
                elif over >= 3 and active:
                    self.pause(active[-1], f'jobs take {cpu:.0f}% of the processor, limit {top}%')
                    over, changed = 0, time.monotonic()
                elif settled and cpu + settings['cpu_per_job'] <= top:
                    ready = [j for j in waiting if all(self.done.get(d) == 0 for d in j.get('after', []))]
                    if self.paused:
                        self.resume(self.paused[0])
                        changed = time.monotonic()
                    elif ready and memory + settings['memory_per_job'] <= top and everyone + settings['memory_per_job'] <= FULL:
                        self.start(ready[0])
                        changed = time.monotonic()
                self.state.write_text(json.dumps(dict(
                    time=f'{datetime.now():%d.%m %H:%M:%S}', process=os.getpid(), cpu=round(cpu), memory=round(memory), limit=top, mains=mains, memory_of_all=everyone,
                    running={n: p.pid for n, p in self.running.items()}, paused=self.paused, done=self.done,
                    waiting=[j['name'] for j in waiting if j['name'] not in self.running]), indent=1))
                time.sleep(SAMPLE)
        finally:
            for name in list(self.running):   # stopping the queue stops its jobs: training saves its policy on
                self.signal(name, signal.SIGINT)   # this signal, and paused jobs must wake up to end
                self.signal(name, signal.SIGCONT)
            self.log('queue stopped')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('queue', type=Path)
    p.add_argument('--status', action='store_true', help='Print the last state and the end of the log')
    a = p.parse_args()
    if a.status:
        print(a.queue.with_suffix('.state.json').read_text())
        print(''.join(a.queue.with_suffix('.log').read_text().splitlines(keepends=True)[-15:]))
        return
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    Queue(a.queue).run()


if __name__ == '__main__':
    main()
# // END GENAI
