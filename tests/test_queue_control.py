"""Exercise queue lock transfer and cancellation with a controlled renderer."""

import json
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
import silica_sequence as sequence


class QueueControlTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.id = uuid4().hex
        self.marker = sequence.queue_cancel_path(self.root, "shot", self.id)
        self.status = self.root / "shot.queue_status.json"
        self.started = self.root / "renderer-started"
        self.exr = self.root / "shot.0001.exr"
        self.exr.write_bytes(b"previous beauty")
        self.usd = self.exr.with_suffix(".cycles.usd")
        self.usd.write_text("#usda 1.0\n")
        renderer = self.root / "install-maya/silica-cycles-render"
        (renderer.parent / "hydra").mkdir(parents=True)
        renderer.write_text(f'#!/bin/sh\n: > "{self.started}"\nexec /bin/sleep 30\n')
        renderer.chmod(0o700)
        self.job = self.root / "shot.render_job.json"
        self.job.write_text(json.dumps({
            "name": "shot", "job_id": self.id, "output_dir": str(self.root),
            "cycles_root": str(self.root), "width": 64, "height": 64, "spp": 1, "max_depth": 4, "max_diffuse_depth": 3, "max_glossy_depth": 4, "max_mirror_depth": 4,
            "adaptive": False, "sample_clamping": False, "transparent_background": False,
            "make_video": False, "denoise": False, "export_aovs": False,
            "frames": [{"frame": 1, "usd": str(self.usd), "camera_prim": "/Cam", "exr": str(self.exr),
                        "png": str(self.exr.with_suffix(".png"))}],
        }))

    def launch(self, lock=None):
        env = os.environ.copy()
        descriptors = () if lock is None else (lock.fileno(),)
        if lock is not None:
            env["SILICA_QUEUE_LOCK_FD"] = str(lock.fileno())
        worker = subprocess.Popen(
            [sys.executable, str(PROJECT / "silica-render-queue.py"), str(self.job)],
            env=env, pass_fds=descriptors, start_new_session=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self.addCleanup(self.stop_worker, worker)
        return worker

    def stop_worker(self, worker):
        if worker.poll() is None:
            self.marker.touch()
            try:
                worker.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(worker.pid, 9)
                worker.wait(timeout=3)

    def assert_cancelled(self, worker):
        self.assertEqual(worker.wait(timeout=5), 130)
        status = json.loads(self.status.read_text())
        self.assertEqual(status["state"], "cancelled")
        self.assertEqual(status["completed"], 0)
        self.assertEqual(status["total"], 1)
        self.assertNotIn("pid", status)
        self.assertEqual(self.exr.read_bytes(), b"previous beauty")
        self.assertFalse(list(self.root.glob(".silica-frame-*")))
        self.assertFalse(self.marker.exists())
        with sequence.queue_lock(self.root, "shot"):
            pass

    def test_running_worker_keeps_lock_and_cleans_up_on_cancel(self):
        with sequence.queue_lock(self.root, "shot") as lock:
            worker = self.launch(lock)
        deadline = time.monotonic() + 5
        while not self.started.exists() and worker.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(self.started.exists())
        with self.assertRaisesRegex(RuntimeError, "already running"):
            with sequence.queue_lock(self.root, "shot"):
                self.fail("Overlapping worker acquired the output lock")
        self.marker.touch()
        self.assert_cancelled(worker)

    def test_cancel_before_renderer_starts(self):
        self.marker.touch()
        self.assert_cancelled(self.launch())
        self.assertFalse(self.started.exists())

    def test_job_from_the_moonray_engine_asks_for_a_resubmit(self):
        # A job the old plug-in queued for MoonRay: an .rdla per frame, no Cycles stage, no cycles_root. The
        # message is the same with or without a Cycles build (SILICA_CYCLES_DIR points to an empty folder).
        job = json.loads(self.job.read_text())
        job.pop("cycles_root")
        job["frames"][0].pop("usd")
        job["frames"][0]["rdla"] = str(self.exr.with_suffix(".rdla"))
        self.job.write_text(json.dumps(job))
        empty = self.root / "no-cycles"
        empty.mkdir()
        result = subprocess.run(
            [sys.executable, str(PROJECT / "silica-render-queue.py"), str(self.job)],
            env={**os.environ, "SILICA_CYCLES_DIR": str(empty)}, capture_output=True, text=True, timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)
        status = json.loads(self.status.read_text())
        self.assertEqual(status["state"], "error")
        self.assertIn("Resubmit the sequence in Maya", json.dumps(status))
        self.assertEqual(self.exr.read_bytes(), b"previous beauty")
