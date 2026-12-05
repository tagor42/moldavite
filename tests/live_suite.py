#!/usr/bin/env python3
"""Runs the live mayapy tests of run-all-tests.zsh, several at a time.

Each test runs in its own mayapy with its own scratch TMPDIR and writes its output to its own log.
Tests named with --solo run alone after the others: they check timings that a busy machine could
miss. The longest tests start first, by the durations of the previous run (--times).
SILICA_SUITE_JOBS=1 runs them one after another in the given order, as before.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

# mayapy can print an uncaught traceback and still exit zero.
WRAPPER = '''
import os
import runpy
import sys
import tempfile
import traceback

try:
    with tempfile.TemporaryDirectory(prefix="silica-suite-") as scratch:
        tempfile.tempdir = scratch
        os.environ["TMPDIR"] = scratch
        runpy.run_path(sys.argv[1], run_name="__main__")
except Exception:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
'''

PASS_LINE = re.compile(r"^\s*PASS\b", re.MULTILINE)


def default_jobs() -> int:
    raw = os.environ.get("SILICA_SUITE_JOBS", "").strip()
    if raw:
        return max(1, int(raw))
    return 4


def default_times() -> Path:
    raw = os.environ.get("SILICA_SUITE_TIMES", "").strip()
    return Path(raw).expanduser() if raw else Path.home() / "Library/Caches/Silica/live-suite-times.json"


def load_times(path: Path) -> dict[str, float]:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return {str(k): float(v) for k, v in data.items() if isinstance(v, (int, float))} if isinstance(data, dict) else {}


def save_times(path: Path, times: dict[str, float]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(dict(sorted(times.items())), indent=1) + "\n")
        os.replace(tmp, path)
    except OSError as exc:
        print(f"UYARI: test sureleri yazilamadi ({path}): {exc}", file=sys.stderr)


def schedule(tests: list[str], solo: set[str], times: dict[str, float], jobs: int) -> tuple[list[str], list[str]]:
    """(pooled, solo) in start order. In parallel the longest known tests go first; tests without a
    recorded time count as long so that a new heavy test does not start last."""
    pooled = [t for t in tests if Path(t).name not in solo]
    alone = [t for t in tests if Path(t).name in solo]
    if jobs > 1:
        unknown = max(times.values(), default=0.0) + 1.0
        pooled.sort(key=lambda t: -times.get(Path(t).name, unknown))
    return pooled, alone


class Suite:
    def __init__(self, mayapy: str, logs: Path, timeout: float, fail_fast: bool):
        self.mayapy = mayapy
        self.logs = logs
        self.timeout = timeout
        self.fail_fast = fail_fast
        self.lock = threading.Lock()
        self.procs: set[subprocess.Popen] = set()
        self.stopping = False
        self.results: dict[str, tuple[bool, float, str]] = {}

    def run_one(self, test: str) -> tuple[bool, float, str]:
        name = Path(test).name
        log = self.logs / f"{Path(test).stem}.log"
        start = time.monotonic()
        with self.lock:
            if self.stopping:
                return False, 0.0, "atlandi"
        with open(log, "wb") as out:
            proc = subprocess.Popen([self.mayapy, "-c", WRAPPER, test], stdout=out, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
            with self.lock:
                self.procs.add(proc)
                if self.stopping:  # stop_all ran while this test was starting
                    kill_group(proc)
            try:
                code = proc.wait(timeout=self.timeout)
                note = "" if code == 0 else f"cikis kodu {code}"
            except subprocess.TimeoutExpired:
                kill_group(proc)
                proc.wait()
                code, note = -1, f"{self.timeout:.0f} s icinde bitmedi"
            finally:
                with self.lock:
                    self.procs.discard(proc)
        seconds = time.monotonic() - start
        ok = code == 0
        with self.lock:
            self.results[name] = (ok, seconds, note)
            if not ok and self.fail_fast:
                self.stopping = True
            print(f"{'PASS' if ok else 'FAIL'} {seconds:7.1f} s  {name}" + (f"  ({note})" if note else ""),
                  flush=True)
        return ok, seconds, note

    def stop_all(self) -> None:
        with self.lock:
            self.stopping = True
            procs = list(self.procs)
        for proc in procs:
            kill_group(proc)


def kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _interrupt(*_):
    raise KeyboardInterrupt


def run_pool(suite: Suite, tests: list[str], jobs: int) -> None:
    if not tests:
        return
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending: set[Future] = set()
        queue = list(tests)
        while queue or pending:
            while queue and len(pending) < jobs and not suite.stopping:
                pending.add(pool.submit(suite.run_one, queue.pop(0)))
            if not pending:
                break
            try:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
            except KeyboardInterrupt:
                # Kill the running tests before the pool waits for them on the way out.
                suite.stop_all()
                raise
            for future in done:
                future.result()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mayapy", required=True)
    parser.add_argument("--jobs", type=int, default=default_jobs())
    parser.add_argument("--solo", action="append", default=[], help="test file name that runs alone")
    parser.add_argument("--logs", type=Path, help="log folder (default: a new temporary folder)")
    parser.add_argument("--times", type=Path, default=default_times())
    parser.add_argument("--timeout", type=float, default=float(os.environ.get("SILICA_SUITE_TIMEOUT", 1800)))
    parser.add_argument("--fail-fast", action="store_true",
                        default=os.environ.get("SILICA_SUITE_FAIL_FAST", "") not in ("", "0"))
    parser.add_argument("tests", nargs="+")
    args = parser.parse_args(argv)

    jobs = max(1, args.jobs)
    logs = args.logs or Path(tempfile.mkdtemp(prefix="silica-live-suite-"))
    logs.mkdir(parents=True, exist_ok=True)
    times = load_times(args.times)
    pooled, alone = schedule(args.tests, set(args.solo), times, jobs)
    print(f"{len(args.tests)} test, {jobs} es zamanli ({len(alone)} tek basina); loglar: {logs}", flush=True)

    suite = Suite(args.mayapy, logs, args.timeout, args.fail_fast)
    previous = signal.signal(signal.SIGTERM, _interrupt)
    started = time.monotonic()
    try:
        run_pool(suite, pooled, jobs)
        run_pool(suite, alone, 1)
    except KeyboardInterrupt:
        suite.stop_all()
        print("\nDurduruldu.", file=sys.stderr)
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous)
    wall = time.monotonic() - started

    for name, (ok, seconds, _) in suite.results.items():
        if ok:
            times[name] = round(seconds, 1)
    save_times(args.times, times)

    failed = [name for name in (Path(t).name for t in args.tests) if not suite.results.get(name, (False,))[0]]
    passes = sum(len(PASS_LINE.findall(p.read_text(errors="replace"))) for p in logs.glob("*.log"))
    busy = sum(seconds for _, seconds, _ in suite.results.values())
    for name in failed:
        log = logs / f"{Path(name).stem}.log"
        print(f"\n===== {name} BASARISIZ ({suite.results.get(name, (False, 0, 'calismadi'))[2] or 'hata'}) =====")
        if log.exists():
            print(log.read_text(errors="replace").rstrip())
    print(f"\n{len(args.tests) - len(failed)}/{len(args.tests)} test gecti, {passes} PASS satiri; "
          f"duvar saati {wall / 60:.1f} dk (testlerin toplami {busy / 60:.1f} dk); loglar: {logs}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
