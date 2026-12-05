"""Unit tests for P2.2 Persistent --serve Sequence Pipeline (silica_sequence.py + silica-render-queue.py)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
MAYA_SCRIPTS = REPO_ROOT / "maya_scripts"
if str(MAYA_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(MAYA_SCRIPTS))

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import cycles_preview
import silica_sequence as seq
import silica_sequence as sequence
from test_batch_robustness import QUEUE_SCRIPT, _QueueTestBase


class ServeQueueTests(unittest.TestCase):
    def test_chunk_frame_ranges(self):
        self.assertEqual(seq.chunk_frame_ranges([1, 2, 3, 4, 5], chunk_size=2), [[1, 2], [3, 4], [5]])
        self.assertEqual(seq.chunk_frame_ranges([], chunk_size=4), [])

    def test_render_cycles_frame_uses_serve_session_when_attached(self):
        fake_session = mock.MagicMock()
        fake_session.render.return_value = cycles_preview.CyclesReply("ok", True, {"render": 0.12})
        fake_install = mock.MagicMock()
        fake_install.env.return_value = {}

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            usd = td_p / "f1.cycles.usd"
            usd.write_text("#usda 1.0\n", encoding="utf-8")
            exr = td_p / "f1.exr"
            item = {"frame": 1, "camera_prim": "/cam", "assets": ()}
            job = {
                "width": 64, "height": 64, "spp": 4, "cycles_device": "CPU",
                "_serve_session": fake_session,
            }
            with mock.patch.object(seq.cycles_render, "require_install", return_value=fake_install), \
                 mock.patch.object(seq.cycles_render, "driver_command", return_value=["cycles", str(usd)]), \
                 mock.patch.object(seq.subprocess, "run") as mock_run:
                seq.render_cycles_frame(usd, item, job, exr, {}, {})
                mock_run.assert_not_called()
                fake_session.render.assert_called_once()
                self.assertEqual(len(job["_serve_timings"]), 1)
                self.assertTrue(job["_serve_timings"][0]["updated"])

    def test_render_cycles_frame_falls_back_to_oneshot_when_serve_returns_none(self):
        fake_session = mock.MagicMock()
        fake_session.render.return_value = None
        fake_install = mock.MagicMock()
        fake_install.env.return_value = {}
        fake_proc = mock.MagicMock(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            usd = td_p / "f1.cycles.usd"
            usd.write_text("#usda 1.0\n", encoding="utf-8")
            exr = td_p / "f1.exr"
            item = {"frame": 1, "camera_prim": "/cam", "assets": ()}
            job = {
                "width": 64, "height": 64, "spp": 4, "cycles_device": "CPU",
                "frame_timeout_sec": 12.5,
                "_serve_session": fake_session,
            }
            with mock.patch.object(seq.cycles_render, "require_install", return_value=fake_install), \
                 mock.patch.object(seq.cycles_render, "driver_command", return_value=["cycles", str(usd)]), \
                 mock.patch.object(seq.subprocess, "run", return_value=fake_proc) as mock_run:
                seq.render_cycles_frame(usd, item, job, exr, {}, {})
                fake_session.render.assert_called_once()
                mock_run.assert_called_once()
                self.assertEqual(mock_run.call_args.kwargs.get("timeout"), 12.5)


FAKE_DRIVER = r"""#!/usr/bin/env python3
# Fake silica-cycles-render. One-shot: <usd> ... --output beauty=PATH. Serve (--serve): the same line
# protocol as cycles_preview.CyclesPreviewSession expects (see the top of silica_cycles_render.cpp):
#   stdout  {"ready": true, "protocol": 1, "formats": ["exr"]}\n once the device is "up"
#   stdin   render\t<id>\t<driver args...>[\t--fresh]\n   ->  stdout {"id": id, "status": "ok", "scene": "updated"|"populated", "seconds": {}}\n
#   stdin   cancel\t<id>\n                              ->  {"id": id, "status": "cancelled"} (this fake is single-threaded: a hung render never reads it)
import json, os, sys, time
from pathlib import Path
LOG = Path(__LOG__)
HANG = __HANG__          # "none" | "once" | "always": frame 1 hangs (ignoring cancel) in serve mode
HANG_FLAG = LOG.with_suffix(".hung")

def log(**event):
    with LOG.open("a") as stream:
        stream.write(json.dumps({"pid": os.getpid(), **event}) + "\n")

def open_fds():
    found = []
    for fd in range(3, 256):
        try:
            stat = os.fstat(fd)
        except OSError:
            continue
        found.append([fd, stat.st_dev, stat.st_ino])
    return found

def beauty(args):
    for i, a in enumerate(args):
        if a == "--output" and i + 1 < len(args) and args[i + 1].startswith("beauty="):
            return Path(args[i + 1].split("=", 1)[1])
    raise SystemExit("no beauty output")

def render(args):
    out = beauty(args)
    frame = int(out.stem.split(".")[-1])
    out.write_bytes(b"FAKE_EXR_" + str(frame).encode())
    return frame

argv = sys.argv[1:]
if "--serve" in argv:
    log(event="start", mode="serve", fds=open_fds())
    sys.stdout.write(json.dumps({"ready": True, "protocol": 1, "formats": ["exr"]}) + "\n")
    sys.stdout.flush()
    populated = False
    for line in sys.stdin:
        parts = line.rstrip("\n").split("\t")
        if parts[0] != "render":
            continue
        request_id, args = int(parts[1]), parts[2:]
        fresh = "--fresh" in args
        args = [a for a in args if a != "--fresh"]
        frame = int(beauty(args).stem.split(".")[-1])
        log(event="render", frame=frame, fresh=fresh)
        if frame == 1 and (HANG == "always" or (HANG == "once" and not HANG_FLAG.exists())):
            HANG_FLAG.write_text("x")
            time.sleep(600)
        render(args)
        reply = {"id": request_id, "status": "ok", "scene": "populated" if fresh or not populated else "updated", "seconds": {"render": 0.01}}
        populated = True
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()
    sys.exit(0)
log(event="start", mode="oneshot", fds=open_fds(), argv=argv)
render(argv)
"""


class FakeServeQueueTests(_QueueTestBase):
    def _fake(self, hang: str = "none") -> Path:
        self.log = self.root / "fake.log"
        self.driver.write_text(FAKE_DRIVER.replace("__LOG__", repr(str(self.log))).replace("__HANG__", repr(hang)),
                               encoding="utf-8")
        self.driver.chmod(0o755)
        return self.driver

    def _events(self) -> list[dict]:
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines() if line.strip()]

    def _spawn(self, job_path: Path, *, pass_fds=(), **env) -> subprocess.Popen:
        full = {**os.environ, "SILICA_DISABLE_NOTIFICATIONS": "1"}
        full.pop("SILICA_DISABLE_SERVE_QUEUE", None)
        full.update(env)
        return subprocess.Popen([sys.executable, str(QUEUE_SCRIPT), str(job_path)], env=full,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, pass_fds=pass_fds)

    def _finish(self, worker: subprocess.Popen, timeout: float = 30.0):
        out, err = worker.communicate(timeout=timeout)
        return worker.returncode, out, err

    def _report(self, name: str) -> dict:
        return json.loads((self.out_dir / f"{name}.batch_report.json").read_text())

    @staticmethod
    def _alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True

    def test_hung_frame_times_out_then_next_frame_renders(self):
        """(a) Frame 1 hangs past the timeout and is flagged; the hung process is gone; frame 2 renders
        in a new serve process (the timeout does not leave the session cancelled)."""
        self._fake("always")
        job_path, _ = self._make_job("hangserve", 2, use_serve_session=True, frame_timeout_sec=1.5, max_retries=0)
        rc, out, err = self._finish(self._spawn(job_path))
        self.assertEqual(rc, 2, err)
        report = self._report("hangserve")
        by_frame = {e["frame"]: e for e in report["per_frame"]}
        self.assertEqual(by_frame[1]["status"], "flagged")
        self.assertTrue(any("timed out" in r for r in by_frame[1]["reasons"]), by_frame[1])
        self.assertEqual(by_frame[2]["status"], "completed", report)
        self.assertEqual(report["serve_frames_rendered"], 1)
        self.assertTrue((self.out_dir / "hangserve.0002.exr").is_file())
        starts = [e for e in self._events() if e["event"] == "start"]
        self.assertEqual([e["mode"] for e in starts], ["serve", "serve"])  # restarted, not a one-shot fallback
        for event in starts:
            self.assertFalse(self._alive(event["pid"]), f"serve process {event['pid']} is still running")

    def test_timeout_retry_renders_on_a_restarted_session(self):
        self._fake("once")
        job_path, _ = self._make_job("retryserve", 2, use_serve_session=True, frame_timeout_sec=1.5, max_retries=1)
        rc, out, err = self._finish(self._spawn(job_path))
        self.assertEqual(rc, 0, err)
        report = self._report("retryserve")
        by_frame = {e["frame"]: e for e in report["per_frame"]}
        self.assertEqual(by_frame[1]["status"], "completed")
        self.assertEqual(by_frame[1]["attempts"], 2)
        self.assertEqual(by_frame[2]["attempts"], 1)
        self.assertEqual(report["serve_frames_rendered"], 2)
        for event in (e for e in self._events() if e["event"] == "start"):
            self.assertFalse(self._alive(event["pid"]))

    def test_serve_process_inherits_texture_lease_descriptors(self):
        """(b) The kept serve process sees the queue's lease descriptor, as the one-shot driver does."""
        self._fake()
        lease = self.root / "lease.file"
        lease.write_text("lease")
        fd = os.open(lease, os.O_RDONLY)
        self.addCleanup(lambda: os.close(fd))
        stat = os.fstat(fd)
        job_path, _ = self._make_job("leaseserve", 2, use_serve_session=True)
        rc, out, err = self._finish(self._spawn(job_path, pass_fds=(fd,), SILICA_TEXTURE_LEASE_FDS=str(fd)))
        self.assertEqual(rc, 0, err)
        starts = [e for e in self._events() if e["event"] == "start"]
        self.assertEqual([e["mode"] for e in starts], ["serve"])
        self.assertIn([fd, stat.st_dev, stat.st_ino], starts[0]["fds"])
        self.assertEqual(self._report("leaseserve")["serve_frames_rendered"], 2)

    def test_oversize_textures_fall_back_to_the_oneshot_driver(self):
        self._fake()
        lease = self.root / "lease.file"
        lease.write_text("lease")
        fd = os.open(lease, os.O_RDONLY)
        self.addCleanup(lambda: os.close(fd))
        job_path, _ = self._make_job("bigserve", 1, use_serve_session=True,
                                     oversize_textures={str(self.root / "no-such-dir"): ["big.exr"]})
        rc, out, err = self._finish(self._spawn(job_path, pass_fds=(fd,), SILICA_TEXTURE_LEASE_FDS=str(fd)))
        self.assertEqual(rc, 0, err)
        self.assertEqual([e["mode"] for e in self._events() if e["event"] == "start"], ["oneshot"])

    def test_lock_is_free_when_the_job_reports_completed(self):
        """(c) The serve child does not hold the queue lock, and a client that reads the terminal
        status can take the lock at once (several back-to-back jobs, as verify_paket11 does)."""
        self._fake()
        for index in range(3):
            name = f"lockserve{index}"
            job_path, _ = self._make_job(name, 2, use_serve_session=True)
            holder = sequence.queue_lock(self.out_dir, name)  # Maya's copy of the lock
            stream = holder.__enter__()
            worker = self._spawn(job_path, pass_fds=(stream.fileno(),), SILICA_QUEUE_LOCK_FD=str(stream.fileno()))
            holder.__exit__(None, None, None)
            status_path = self.out_dir / f"{name}.queue_status.json"
            deadline = time.monotonic() + 30
            state = None
            while time.monotonic() < deadline:
                try:
                    state = json.loads(status_path.read_text()).get("state")
                except (OSError, ValueError):
                    state = None
                if state in ("completed", "completed_with_errors", "error", "cancelled"):
                    break
                time.sleep(0.005)
            self.assertEqual(state, "completed")
            with sequence.queue_lock(self.out_dir, name):  # no retry: must be free right now
                pass
            self.assertEqual(self._finish(worker)[0], 0)
        lock_file = sequence._queue_path(self.out_dir, "lockserve0", "queue.lock")
        lock_stat = lock_file.stat()
        for event in (e for e in self._events() if e["event"] == "start"):
            self.assertNotIn([lock_stat.st_dev, lock_stat.st_ino], [f[1:] for f in event["fds"]],
                             "the serve process kept the queue lock open")

    def test_serve_is_off_by_default(self):
        """(d) Without use_serve_session the queue runs the one-shot driver per frame."""
        self._fake()
        job_path, _ = self._make_job("oneshot", 2)
        rc, out, err = self._finish(self._spawn(job_path))
        self.assertEqual(rc, 0, err)
        self.assertEqual([e["mode"] for e in self._events() if e["event"] == "start"], ["oneshot", "oneshot"])
        self.assertEqual(self._report("oneshot")["serve_frames_rendered"], 0)

    def test_disable_env_overrides_the_job_key(self):
        self._fake()
        job_path, _ = self._make_job("disabled", 1, use_serve_session=True)
        rc, out, err = self._finish(self._spawn(job_path, SILICA_DISABLE_SERVE_QUEUE="1"))
        self.assertEqual(rc, 0, err)
        self.assertEqual([e["mode"] for e in self._events() if e["event"] == "start"], ["oneshot"])

    def test_serve_renders_all_frames_in_one_process(self):
        self._fake()
        job_path, _ = self._make_job("keptserve", 3, use_serve_session=True)
        rc, out, err = self._finish(self._spawn(job_path))
        self.assertEqual(rc, 0, err)
        events = self._events()
        self.assertEqual([e["mode"] for e in events if e["event"] == "start"], ["serve"])
        self.assertEqual([e["fresh"] for e in events if e["event"] == "render"][:1], [True])
        self.assertEqual(self._report("keptserve")["serve_frames_rendered"], 3)


if __name__ == "__main__":
    unittest.main()
