"""The queue must respect the limits, stop on battery and lose no job."""
# // START GENAI — Claude, 24.12.2026
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

spec = importlib.util.spec_from_file_location('polite_queue', Path(__file__).parents[1] / 'tools' / 'polite_queue.py')
polite_queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(polite_queue)
LIMITS = dict(day=60, night=80, night_from=22, night_to=8)


def job(name, seconds, **more):
    return dict(name=name, command=[sys.executable, '-c', f'import time; time.sleep({seconds})'], **more)


class PoliteQueueTests(unittest.TestCase):
    def run_queue(self, folder, jobs, readings):
        """Runs the queue on a list of (processor, memory, mains, memory is short) readings; the last one repeats."""
        path = Path(folder, 'queue.json')
        path.write_text(json.dumps(dict(limits=dict(LIMITS, night=60, others=35), cpu_per_job=20, memory_per_job=4, jobs=jobs)))
        readings = iter(readings + [readings[-1]] * 1000)
        with mock.patch.object(polite_queue, 'measure', lambda jobs: next(readings)), mock.patch.object(polite_queue, 'QUIET', 0.4), \
                mock.patch.object(polite_queue, 'SAMPLE', 0.05), mock.patch.object(polite_queue, 'SETTLE', 0.1):
            polite_queue.Queue(path).run()
        return path.with_suffix('.log').read_text(), json.loads(path.with_suffix('.state.json').read_text())

    def test_limit_follows_the_clock(self):
        for hour, expected in ((9, 60), (21, 60), (22, 80), (23, 80), (3, 80), (8, 60)):
            self.assertEqual(polite_queue.limit(LIMITS, datetime(2026, 12, 24, hour)), expected)

    def test_all_jobs_finish_in_order_and_failures_are_recorded(self):
        with tempfile.TemporaryDirectory() as folder:
            jobs = [job('a', 0.2), dict(name='bad', command=[sys.executable, '-c', 'raise SystemExit(3)']),
                    job('needs-bad', 0.1, after=['bad']), job('needs-a', 0.1, after=['a'])]
            log, state = self.run_queue(folder, jobs, [(10, 30, True, False)])
            self.assertLess(log.index('started a'), log.index('started bad'))
            self.assertLess(log.index('finished a'), log.index('started needs-a'))
            self.assertIn('FAILED bad (exit 3)', log)
            self.assertNotIn('started needs-bad', log)
            self.assertIn("earlier job failed: ['needs-bad']", log)

    def test_starts_nothing_over_the_limits(self):
        with tempfile.TemporaryDirectory() as folder:
            busy = [(45, 30, True, False)] * 5 + [(10, 58, True, False)] * 5 + [(10, 5, True, True)] * 5
            log, _ = self.run_queue(folder, [job('a', 0.1)], busy + [(10, 30, True, False)])
            self.assertIn('finished a', log)
            with mock.patch.object(polite_queue.Queue, 'start', side_effect=AssertionError('started')):
                with self.assertRaises(StopIteration):
                    path = Path(folder, 'q2.json')
                    path.write_text(json.dumps(dict(limits=dict(LIMITS, night=60), cpu_per_job=20, memory_per_job=4, jobs=[job('b', 0.1)])))
                    readings = iter(busy)
                    with mock.patch.object(polite_queue, 'measure', lambda jobs: next(readings)), \
                            mock.patch.object(polite_queue, 'SAMPLE', 0.01), mock.patch.object(polite_queue, 'SETTLE', 0.01):
                        polite_queue.Queue(path).run()

    def test_pauses_on_battery_and_when_busy_then_continues(self):
        with tempfile.TemporaryDirectory() as folder:
            ok, battery, busy = (10, 30, True, False), (30, 30, False, False), (90, 30, True, False)
            log, state = self.run_queue(folder, [job('a', 1.0)], [ok] * 4 + [battery] * 4 + [ok] * 5 + [busy] * 4 + [ok])
            self.assertIn('paused a: on battery', log)
            self.assertIn('paused a: jobs take 90% of the processor, limit 60%', log)
            self.assertEqual(log.count('continued a'), 2)
            self.assertIn('finished a (exit 0)', log)

    def test_makes_room_for_the_other_programs_of_a_server(self):
        """They go first: every job is paused at once, and goes on only after they have been quiet for a while."""
        with tempfile.TemporaryDirectory() as folder:
            free, taken = (10, 30, True, False, 5.), (10, 30, True, False, 50.)
            log, _ = self.run_queue(folder, [job('a', 1.5)], [free] * 4 + [taken] * 3 + [free])
            times = {word: next(datetime.strptime(line[:14], '%d.%m %H:%M:%S') for line in log.splitlines() if word in line) for word in ('paused a', 'continued a')}
            self.assertIn('paused a: other programs take 50% of the processor', log)
            self.assertLessEqual(times['paused a'], times['continued a'])
            self.assertIn('finished a (exit 0)', log)
            log, _ = self.run_queue(folder, [job('b', 0.1)], [taken] * 4 + [free])
            self.assertIn('finished b (exit 0)', log)

    def test_reads_the_numbers_of_linux(self):
        with tempfile.TemporaryDirectory() as folder:
            proc, tick, page = Path(folder), os.sysconf('SC_CLK_TCK'), os.sysconf('SC_PAGE_SIZE')
            for pid, name, group, user, system, pages in ((10, 'python', 10, 5 * tick, tick, 100), (11, 'a (b) c', 10, 2 * tick, 0, 50), (12, 'sshd', 12, 9 * tick, 0, 7)):
                (proc / str(pid)).mkdir()
                before = f'{pid} ({name}) S 1 {group} {group} 0 -1 4194304 1 2 3 4 {user} {system} 0 0 20 0 1 0 12345 99999999 {pages} 18446744073709551615'
                (proc / str(pid) / 'stat').write_text(before)
            self.assertEqual(sorted(polite_queue.processes(proc)), [(10, 2.0, 50 * page), (10, 6.0, 100 * page), (12, 9.0, 7 * page)])
            (proc / 'stat').write_text(f'cpu  {10 * tick} {20 * tick} {5 * tick} 999999 777 {tick} {2 * tick} 5555 0 0\ncpu0 1 1 1\n')
            self.assertEqual(polite_queue.busy(proc / 'stat'), 38)
            (proc / 'meminfo').write_text('MemTotal:       12000000 kB\nMemFree:          100000 kB\nMemAvailable:    3000000 kB\n')
            self.assertEqual(polite_queue.free_memory(proc / 'meminfo'), 0.25)

    def test_measures_only_its_own_jobs_and_their_workers(self):
        """One busy worker process = one core of this job; the same work outside the job does not count."""
        burn = 'import time\nend = time.time() + 6\nwhile time.time() < end: pass'
        worker = f'import subprocess, sys; subprocess.run([sys.executable, "-c", {burn!r}])'
        mine = subprocess.Popen([sys.executable, '-c', worker], start_new_session=True)
        other = subprocess.Popen([sys.executable, '-c', burn], start_new_session=True)
        try:
            time.sleep(0.5)
            with mock.patch.object(polite_queue, 'SAMPLE', 2):
                cpu, memory, *_ = polite_queue.measure({mine.pid})
        finally:
            mine.wait()
            other.wait()
        core = 100 / os.cpu_count()
        self.assertGreater(cpu, 0.4 * core)
        self.assertLess(cpu, 1.3 * core)
        self.assertTrue(0 < memory < 5)

    def test_busy_other_programs_do_not_look_like_room_for_more_jobs(self):
        """24.12: other programs left the jobs 5% of the processor, so the queue started all of its 12 jobs at once."""
        with tempfile.TemporaryDirectory() as folder:
            log, state = self.run_queue(folder, [job(f'j{i}', 0.7) for i in range(6)], [(5, 10, True, False)])
            running = most = 0
            for line in log.splitlines():
                running += (' started j' in line) - (' finished j' in line)
                most = max(most, running)
            self.assertEqual(most, 3)
            self.assertEqual(len(state['done']) + len(state['running']), 6)

    def test_jobs_with_their_own_needs(self):
        with tempfile.TemporaryDirectory() as folder:
            log, _ = self.run_queue(folder, [job('small', 0.8), job('large', 0.1, cpu=50), job('small2', 0.1)], [(5, 10, True, False)])
            self.assertLess(log.index('finished small '), log.index('started large'))
            self.assertLess(log.index('started large'), log.index('started small2'))   # no overtaking, or large would wait for ever

    def test_a_job_that_never_fits_does_not_hold_up_the_others(self):
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(polite_queue.Queue, 'log', autospec=True, side_effect=polite_queue.Queue.log) as log:
                with self.assertRaises(StopIteration):
                    path = Path(folder, 'queue.json')
                    path.write_text(json.dumps(dict(limits=dict(LIMITS, night=60), cpu_per_job=20, memory_per_job=4,
                                                    jobs=[job('giant', 0.1, cpu=70), job('small', 0.1)])))
                    readings = iter([(5, 10, True, False)] * 20)
                    with mock.patch.object(polite_queue, 'measure', lambda jobs: next(readings)), \
                            mock.patch.object(polite_queue, 'SAMPLE', 0.05), mock.patch.object(polite_queue, 'SETTLE', 0.1):
                        polite_queue.Queue(path).run()
            text = ' '.join(c.args[1] for c in log.call_args_list)
            self.assertIn('finished small', text)
            self.assertNotIn('started giant', text)

    def test_stopping_a_queue_started_in_the_background_stops_its_jobs(self):
        """A shell starts background programs with Ctrl-C ignored; on 24.12.2026 the jobs therefore outlived the queue."""
        with tempfile.TemporaryDirectory() as folder:
            path, saved = Path(folder, 'queue.json'), Path(folder, 'saved')
            work = f'import time\ntry:\n    time.sleep(60)\nexcept KeyboardInterrupt:\n    open({str(saved)!r}, "w").close()'
            path.write_text(json.dumps(dict(limits=dict(LIMITS, day=90, night=90), cpu_per_job=5, memory_per_job=5, jobs=[
                dict(name='saves', command=[sys.executable, '-c', work]), dict(name='stubborn', command=['sh', '-c', 'trap "" INT; sleep 60'])])))
            program = f"""import sys; sys.path.insert(0, {str(Path(polite_queue.__file__).parent)!r}); import polite_queue as q
q.measure, q.SAMPLE, q.SETTLE, q.PATIENCE = lambda jobs: (5, 5, True, False), 0.05, 0.1, 2
sys.argv = ['polite_queue.py', {str(path)!r}]; q.main()"""
            queue = subprocess.Popen(['sh', '-c', 'trap "" INT; exec "$0" -c "$1"', sys.executable, program])
            state = path.with_suffix('.state.json')
            for _ in range(200):
                time.sleep(0.05)
                jobs = json.loads(state.read_text() or '{}').get('running', {}) if state.exists() else {}
                if len(jobs) == 2:
                    break
            time.sleep(0.5)   # let the job reach its sleep
            queue.terminate()
            self.assertEqual((queue.wait(20), len(jobs)), (0, 2))
            self.assertTrue(saved.exists())
            time.sleep(0.2)
            for pid in jobs.values():
                self.assertNotIn(str(pid), subprocess.run(['ps', '-o', 'pid=,stat=', '-p', str(pid)], capture_output=True, text=True).stdout.replace('Z', ''))

    def test_the_next_queue_takes_over_running_jobs(self):
        driver = f"""if True:
            import importlib.util, sys
            spec = importlib.util.spec_from_file_location('polite_queue', {str(Path(polite_queue.__file__))!r})
            q = importlib.util.module_from_spec(spec); spec.loader.exec_module(q)
            q.SAMPLE, q.SETTLE, q.measure = 0.05, 0.1, lambda jobs: (5, 10, True, False)
            sys.argv = ['polite_queue', sys.argv[1]]
            q.main()"""
        with tempfile.TemporaryDirectory() as folder:
            path, log = Path(folder, 'queue.json'), Path(folder, 'queue.log')
            code = 'import pathlib, sys, time; time.sleep(3); pathlib.Path({!r}).write_text("x"); sys.exit(0)'
            jobs = [dict(name=n, command=[sys.executable, '-c', code.format(f'{folder}/{n}')], result=f'{folder}/{result}')
                    for n, result in (('good', 'good'), ('bad', 'never-written'))]
            path.write_text(json.dumps(dict(limits=dict(LIMITS, night=60), cpu_per_job=20, memory_per_job=4,
                                            jobs=jobs + [job('last', 0.1, after=['good'])])))
            first = subprocess.Popen([sys.executable, '-c', driver, str(path)])
            while not log.exists() or 'started bad' not in log.read_text() or '"bad"' not in path.with_suffix('.state.json').read_text():
                time.sleep(0.05)
            time.sleep(0.2)
            first.send_signal(signal.SIGUSR1)
            first.wait(10)
            self.assertFalse(Path(folder, 'good').exists())
            subprocess.run([sys.executable, '-c', driver, str(path)], timeout=30, check=True)
            text = log.read_text()
            self.assertEqual(text.count('started good'), 1)
            for expected in ("left running: ['good', 'bad']", 'took over good', 'finished good (exit 0)', 'FAILED bad', 'finished last (exit 0)'):
                self.assertIn(expected, text)


if __name__ == '__main__':
    unittest.main()
# // END GENAI
