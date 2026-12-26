"""Run a list of long jobs in the background while the computer stays usable.

    caffeinate -s python tools/polite_queue.py runs/queue.json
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
and loses nothing. "after": names of jobs that must finish first. Jobs start in the order of the list: when the next
one needs more room than there is, it gets the room that becomes free, and smaller jobs behind it wait.

On a Linux server that others use as well: "others": 35 pauses all jobs while other programs take more than 35% of the
processor, and lets them go on when these have been quiet for a while (QUIET).

Stopping the queue (SIGTERM, Ctrl-C) stops its jobs. After SIGUSR1 the queue ends but its jobs go on, and the next
queue started on the same file takes them over; such a job counts as finished if its "result" file exists.
For macOS (ps, sysctl, pmset) and Linux (/proc). Log: <queue>.log; output of each job: <queue folder>/logs/<name>.log.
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
QUIET = 300         # seconds without much work of other programs before paused jobs go on
LINUX = sys.platform.startswith('linux')


def output(*command):
    return subprocess.run(command, capture_output=True, text=True, env={**os.environ, 'LC_ALL': 'C'}).stdout


def processes(proc=Path('/proc')):
    """Linux: (process group, processor seconds so far, bytes of memory) of every process."""
    tick, page = os.sysconf('SC_CLK_TCK'), os.sysconf('SC_PAGE_SIZE')
    for stat in proc.glob('[0-9]*/stat'):
        try:
            fields = stat.read_text().rsplit(')', 1)[1].split()   # the name of the program may contain blanks
        except OSError:                                           # it has just ended
            continue
        yield int(fields[2]), (int(fields[11]) + int(fields[12])) / tick, page * int(fields[21])


def used(jobs):
    """(processor seconds so far, bytes of memory) of the jobs with these process groups, workers included."""
    if LINUX:
        mine = [(seconds, memory) for group, seconds, memory in processes() if group in jobs]
        return sum(s for s, _ in mine), sum(m for _, m in mine)
    seconds = memory = 0
    for line in output('ps', '-Ao', 'pgid=,rss=,time=').splitlines():
        group, kilobytes, clock = line.split()
        if int(group) in jobs:
            minutes, rest = clock.rsplit(':', 1)
            seconds += 60 * int(minutes) + float(rest)
            memory += 1024 * int(kilobytes)
    return seconds, memory


def busy(stat=Path('/proc/stat')):
    """Linux: processor seconds that all programs together have used so far. Steal, what other customers of the host take, is not work."""
    user, nice, system, _, _, irq, softirq = map(int, stat.read_text().split('\n', 1)[0].split()[1:8])
    return (user + nice + system + irq + softirq) / os.sysconf('SC_CLK_TCK')


def free_memory(meminfo=Path('/proc/meminfo')):
    """Linux: the share of the memory that programs can still get."""
    sizes = {line.split(':')[0]: int(line.split()[1]) for line in meminfo.read_text().splitlines()}
    return sizes['MemAvailable'] / sizes['MemTotal']


def measure(jobs):
    """Over SAMPLE seconds: (processor %, memory %) taken by the jobs, on mains power, the system is short of memory, processor %
    taken by all other programs (None: unknown)."""
    start, before, all_before = time.monotonic(), used(jobs)[0], busy() if LINUX else 0
    time.sleep(SAMPLE)
    after, memory = used(jobs)
    share = 100 / (time.monotonic() - start) / os.cpu_count()
    cpu, memory = share * max(0, after - before), 100 * memory / (os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE'))
    if LINUX:
        return cpu, memory, True, free_memory() < 0.2, max(0., share * (busy() - all_before) - cpu)
    return (cpu, memory, 'AC Power' in output('pmset', '-g', 'batt').splitlines()[0],
            int(output('sysctl', '-n', 'kern.memorystatus_vm_pressure_level')) > 1, None)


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
        disturbed = -QUIET   # when other programs were busy last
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
                cpu, memory, mains, short, *rest = measure({p.pid for p in self.running.values()})
                others = rest[0] if rest else None
                top = limit(settings['limits'], datetime.now())
                if others is not None and others > settings['limits'].get('others', 100):
                    disturbed = time.monotonic()
                quiet = time.monotonic() - disturbed >= QUIET
                needs = {j['name']: (j.get('cpu', settings['cpu_per_job']), j.get('memory', settings['memory_per_job']))
                         for j in settings['jobs']}
                need = lambda name, k: needs.get(name, (settings['cpu_per_job'], settings['memory_per_job']))[k]
                active = [name for name in self.running if name not in self.paused]
                cpu, memory = max(cpu, sum(need(n, 0) for n in active)), max(memory, sum(need(n, 1) for n in self.running))
                over = over + 1 if cpu > top else 0
                settled = time.monotonic() - changed > SETTLE
                if not mains or not quiet:
                    for name in active:
                        self.pause(name, f'other programs take {others:.0f}% of the processor' if mains else 'on battery')
                elif over >= 3 and active:
                    self.pause(active[-1], f'jobs take {cpu:.0f}% of the processor, limit {top}%')
                    over, changed = 0, time.monotonic()
                elif settled and self.paused:   # started jobs go first
                    if cpu + need(self.paused[0], 0) <= top:
                        self.resume(self.paused[0])
                        changed = time.monotonic()
                elif settled and not short:
                    ready = [j for j in waiting if all(self.done.get(d) == 0 for d in j.get('after', []))
                             and max(need(j['name'], 0), need(j['name'], 1)) <= top]
                    # In order: small jobs do not overtake a large one, or it would never find enough room.
                    if ready and cpu + need(ready[0]['name'], 0) <= top and memory + need(ready[0]['name'], 1) <= top:
                        self.start(ready[0])
                        changed = time.monotonic()
                self.state.write_text(json.dumps(dict(
                    time=f'{datetime.now():%d.%m %H:%M:%S}', process=os.getpid(), cpu=round(cpu), memory=round(memory),
                    limit=top, mains=mains, memory_short=short, others=others and round(others), quiet=quiet,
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
