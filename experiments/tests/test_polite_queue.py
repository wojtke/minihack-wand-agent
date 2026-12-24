"""The queue must respect the limits, stop on battery and lose no job."""
# // START GENAI — Claude, 24.12.2026
import importlib.util
import json
import os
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
        """Runs the queue on a list of (processor, memory, mains, memory of all programs) readings; the last one repeats."""
        path = Path(folder, 'queue.json')
        path.write_text(json.dumps(dict(limits=dict(LIMITS, night=60), cpu_per_job=20, memory_per_job=4, jobs=jobs)))
        readings = iter(readings + [readings[-1]] * 1000)
        with mock.patch.object(polite_queue, 'measure', lambda jobs: next(readings)), \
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
            log, state = self.run_queue(folder, jobs, [(10, 30, True, 60)])
            self.assertLess(log.index('started a'), log.index('started bad'))
            self.assertLess(log.index('finished a'), log.index('started needs-a'))
            self.assertIn('FAILED bad (exit 3)', log)
            self.assertNotIn('started needs-bad', log)
            self.assertIn("earlier job failed: ['needs-bad']", log)

    def test_starts_nothing_over_the_limits(self):
        with tempfile.TemporaryDirectory() as folder:
            busy = [(45, 30, True, 60)] * 5 + [(10, 58, True, 60)] * 5 + [(10, 5, True, 88)] * 5
            log, _ = self.run_queue(folder, [job('a', 0.1)], busy + [(10, 30, True, 60)])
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
            ok, battery, busy = (10, 30, True, 60), (30, 30, False, 60), (90, 30, True, 60)
            log, state = self.run_queue(folder, [job('a', 1.0)], [ok] * 4 + [battery] * 4 + [ok] * 5 + [busy] * 4 + [ok])
            self.assertIn('paused a: on battery', log)
            self.assertIn('paused a: jobs take 90% of the processor, limit 60%', log)
            self.assertEqual(log.count('continued a'), 2)
            self.assertIn('finished a (exit 0)', log)

    def test_measures_only_its_own_jobs_and_their_workers(self):
        """One busy worker process = one core of this job; the same work outside the job does not count."""
        burn = 'import time\nend = time.time() + 6\nwhile time.time() < end: pass'
        worker = f'import subprocess, sys; subprocess.run([sys.executable, "-c", {burn!r}])'
        mine = subprocess.Popen([sys.executable, '-c', worker], start_new_session=True)
        other = subprocess.Popen([sys.executable, '-c', burn], start_new_session=True)
        try:
            time.sleep(0.5)
            with mock.patch.object(polite_queue, 'SAMPLE', 2):
                cpu, memory, _, everyone = polite_queue.measure({mine.pid})
        finally:
            mine.wait()
            other.wait()
        core = 100 / os.cpu_count()
        self.assertGreater(cpu, 0.4 * core)
        self.assertLess(cpu, 1.3 * core)
        self.assertTrue(0 < memory < 5 and memory < everyone <= 100)


if __name__ == '__main__':
    unittest.main()
# // END GENAI
