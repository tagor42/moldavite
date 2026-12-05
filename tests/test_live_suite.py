"""live_suite.py: the parallel runner of the live mayapy tests, driven here with this Python as mayapy."""
import contextlib
import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_suite  # noqa: E402


class ScheduleTests(unittest.TestCase):
    def test_parallel_starts_the_longest_and_unknown_tests_first(self):
        tests = ["/t/a.py", "/t/b.py", "/t/new.py", "/t/c.py", "/t/ipr.py"]
        pooled, alone = live_suite.schedule(tests, {"ipr.py"}, {"a.py": 5, "b.py": 60, "c.py": 20}, 4)
        self.assertEqual(pooled, ["/t/new.py", "/t/b.py", "/t/c.py", "/t/a.py"])
        self.assertEqual(alone, ["/t/ipr.py"])

    def test_one_job_keeps_the_given_order(self):
        tests = ["/t/a.py", "/t/b.py", "/t/c.py"]
        pooled, alone = live_suite.schedule(tests, set(), {"b.py": 60}, 1)
        self.assertEqual((pooled, alone), (tests, []))


class RunTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="live-suite-test-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(self.dir, ignore_errors=True))
        self.logs = self.dir / "logs"
        self.times = self.dir / "times.json"

    def script(self, name, body):
        path = self.dir / name
        path.write_text(body)
        return str(path)

    def run_suite(self, *extra):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = live_suite.main(["--mayapy", sys.executable, "--logs", str(self.logs),
                                    "--times", str(self.times), *extra])
        return code, out.getvalue()

    def test_failures_and_swallowed_tracebacks_fail_and_print_their_log(self):
        ok = self.script("verify_ok.py", "import os\nprint('PASS ok', os.environ['TMPDIR'])\n")
        raises = self.script("verify_raises.py", "print('before')\nraise RuntimeError('boom')\n")
        code, out = self.run_suite("--jobs", "2", ok, raises)
        self.assertEqual(code, 1)
        self.assertIn("1/2 test gecti, 1 PASS satiri", out)
        self.assertIn("===== verify_raises.py BASARISIZ", out)
        self.assertIn("RuntimeError: boom", out)
        self.assertIn("silica-suite-", (self.logs / "verify_ok.log").read_text())
        self.assertEqual(set(json.loads(self.times.read_text())), {"verify_ok.py"})

    def test_tests_run_at_the_same_time(self):
        tests = [self.script(f"verify_sleep{i}.py", "import time\ntime.sleep(1.0)\nprint('PASS')\n")
                 for i in range(3)]
        start = time.monotonic()
        code, out = self.run_suite("--jobs", "3", *tests)
        self.assertEqual(code, 0, out)
        self.assertLess(time.monotonic() - start, 2.5)
        self.assertIn("3/3 test gecti, 3 PASS satiri", out)

    def test_solo_tests_run_after_the_others_and_alone(self):
        marker = self.dir / "running"
        body = ("import os, sys, time\nfrom pathlib import Path\nm = Path(%r)\n"
                "m.mkdir(exist_ok=True)\n(m / Path(sys.argv[0]).name).touch()\n"
                "time.sleep(0.4)\nprint('PASS', sorted(p.name for p in m.glob('verify_*')))\n"
                "(m / Path(sys.argv[0]).name).unlink()\n") % str(marker)
        a, b, solo = (self.script(n, body) for n in ("verify_a.py", "verify_b.py", "verify_solo.py"))
        code, out = self.run_suite("--jobs", "3", "--solo", "verify_solo.py", solo, a, b)
        self.assertEqual(code, 0, out)
        self.assertIn("PASS ['verify_solo.py']", (self.logs / "verify_solo.log").read_text())
        order = [line.split()[-1] for line in out.splitlines() if line.startswith("PASS ")]
        self.assertEqual(order[-1], "verify_solo.py")

    def test_a_hung_test_is_killed_at_the_timeout(self):
        hung = self.script("verify_hung.py", "import time\ntime.sleep(60)\n")
        start = time.monotonic()
        code, out = self.run_suite("--timeout", "1", hung)
        self.assertEqual(code, 1)
        self.assertLess(time.monotonic() - start, 10)
        self.assertIn("1 s icinde bitmedi", out)

    def test_fail_fast_starts_no_new_test_after_a_failure(self):
        bad = self.script("verify_bad.py", "raise SystemExit(3)\n")
        later = self.script("verify_later.py", "print('PASS')\n")
        code, out = self.run_suite("--jobs", "1", "--fail-fast", bad, later)
        self.assertEqual(code, 1)
        self.assertNotIn("PASS", "\n".join(l for l in out.splitlines() if "verify_later" in l and "s  " in l))
        self.assertFalse((self.logs / "verify_later.log").exists())


if __name__ == "__main__":
    unittest.main()
