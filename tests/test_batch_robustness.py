"""P1.1 Batch robustness tests: opt-in validation, atomic output, retry, resume, preflight, cancel, and kill tests."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from uuid import uuid4

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT / "maya_scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT / "maya_scripts"))

import silica_pipeline as pipeline
import silica_sequence as sequence

QUEUE_SCRIPT = PROJECT / "silica-render-queue.py"
OIIOTOOL = pipeline.find_tool("oiiotool")


def _write_pfm(path: Path, width: int, height: int, pixels_rgb: list[tuple[float, float, float]]) -> Path:
    import array

    buf = array.array("f")
    # PFM is bottom-up
    for row in range(height - 1, -1, -1):
        for col in range(width):
            r, g, b = pixels_rgb[row * width + col]
            buf.extend((float(r), float(g), float(b)))
    if sys.byteorder != "little":
        buf.byteswap()
    path.write_bytes(f"PF\n{width} {height}\n-1.0\n".encode("ascii") + buf.tobytes())
    return path


def _make_exr(out_path: Path, width: int, height: int, pixels_rgb: list[tuple[float, float, float]]) -> Path:
    assert OIIOTOOL, "oiiotool required to synthesize real EXRs"
    pfm = out_path.with_suffix(".tmp.pfm")
    _write_pfm(pfm, width, height, pixels_rgb)
    try:
        subprocess.run(
            [OIIOTOOL, str(pfm), "-d", "float", "-o", str(out_path)],
            check=True, capture_output=True, text=True,
        )
    finally:
        pfm.unlink(missing_ok=True)
    return out_path


def _gradient_pixels(width: int, height: int) -> list[tuple[float, float, float]]:
    out = []
    for y in range(height):
        for x in range(width):
            out.append(((x + 1) / (width + 1), (y + 1) / (height + 1), 0.25))
    return out


class _QueueTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.cycles_root = self.root / "cycles"
        self.driver = self.cycles_root / "install-maya" / "silica-cycles-render"
        (self.driver.parent / "hydra").mkdir(parents=True)
        self.out_dir = self.root / "out"
        self.out_dir.mkdir(parents=True)

    def _write_driver(self, body: str) -> Path:
        helper = (
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "from pathlib import Path\n"
            "def _beauty_output(argv):\n"
            "    for i, a in enumerate(argv):\n"
            "        if a == '--output' and i + 1 < len(argv) and argv[i + 1].startswith('beauty='):\n"
            "            return Path(argv[i + 1].split('=', 1)[1])\n"
            "    raise SystemExit('no beauty output')\n"
        )
        self.driver.write_text(helper + body, encoding="utf-8")
        self.driver.chmod(0o755)
        return self.driver

    def _make_job(self, name: str, num_frames: int, *, width: int = 16, height: int = 16,
                  assets_per_frame: list[list[str]] | None = None, **extra) -> tuple[Path, dict]:
        frames = []
        for idx in range(1, num_frames + 1):
            exr = self.out_dir / f"{name}.{idx:04d}.exr"
            usd = exr.with_suffix(".cycles.usd")
            usd.write_text(f"#usda 1.0\n# frame {idx}\n", encoding="utf-8")
            frames.append({
                "frame": idx,
                "usd": str(usd),
                "camera_prim": "/Cam",
                "exr": str(exr),
                "png": str(exr.with_suffix(".png")),
                "image": str(exr.with_suffix(".png")),
                "assets": list(assets_per_frame[idx - 1]) if assets_per_frame else [],
            })
        job = {
            "name": name,
            "job_id": uuid4().hex,
            "output_dir": str(self.out_dir),
            "cycles_root": str(self.cycles_root),
            "width": width,
            "height": height,
            "spp": 1,
            "max_depth": 4,
            "max_diffuse_depth": 3,
            "max_glossy_depth": 4,
            "max_mirror_depth": 4,
            "adaptive": False,
            "sample_clamping": False,
            "transparent_background": False,
            "make_video": False,
            "denoise": False,
            "export_aovs": False,
            "write_preview": False,
            "disable_notifications": True,
            "frames": frames,
            **extra,
        }
        job_path = self.out_dir / f"{name}.render_job.json"
        job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
        return job_path, job

    def _run_queue(self, job_path: Path, timeout: float = 30.0) -> subprocess.CompletedProcess:
        env = {**os.environ, "SILICA_DISABLE_NOTIFICATIONS": "1"}
        return subprocess.run(
            [sys.executable, str(QUEUE_SCRIPT), str(job_path)],
            env=env, capture_output=True, text=True, timeout=timeout,
        )


@unittest.skipUnless(OIIOTOOL, "oiiotool not found for real EXR validation tests")
class FrameValidationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_valid_gradient_exr_passes(self):
        exr = _make_exr(self.root / "ok.exr", 16, 12, _gradient_pixels(16, 12))
        reasons = sequence.validate_rendered_frame(exr, {}, {}, 16, 12, pipeline.find_tool)
        self.assertEqual(reasons, [])

    def test_black_constant_and_magenta_frames_are_never_failed(self):
        black = _make_exr(self.root / "black.exr", 16, 12, [(0.0, 0.0, 0.0)] * (16 * 12))
        flat = _make_exr(self.root / "flat.exr", 16, 12, [(0.3, 0.5, 0.7)] * (16 * 12))
        pixels = _gradient_pixels(16, 12)
        for i in range(40):
            pixels[i] = (1.0, 0.0, 1.0)
        magenta = _make_exr(self.root / "magenta.exr", 16, 12, pixels)
        self.assertEqual(sequence.validate_rendered_frame(black, {}, {}, 16, 12, pipeline.find_tool), [])
        self.assertEqual(sequence.validate_rendered_frame(flat, {}, {}, 16, 12, pipeline.find_tool), [])
        self.assertEqual(sequence.validate_rendered_frame(magenta, {}, {}, 16, 12, pipeline.find_tool), [])

    def test_nan_and_inf_exr_reported(self):
        pixels = _gradient_pixels(16, 12)
        pixels[5] = (float("nan"), 0.2, 0.3)
        pixels[6] = (0.1, float("inf"), 0.3)
        exr = _make_exr(self.root / "nan.exr", 16, 12, pixels)
        reasons = sequence.validate_rendered_frame(exr, {}, {}, 16, 12, pipeline.find_tool)
        self.assertTrue(any("NaN/Inf" in r for r in reasons), reasons)

    def test_wrong_size_exr_reported(self):
        exr = _make_exr(self.root / "small.exr", 8, 8, _gradient_pixels(8, 8))
        reasons = sequence.validate_rendered_frame(exr, {}, {}, 16, 12, pipeline.find_tool)
        self.assertTrue(any("wrong size" in r for r in reasons), reasons)

    def test_missing_aov_reported(self):
        exr = _make_exr(self.root / "ok.exr", 16, 12, _gradient_pixels(16, 12))
        missing_aov = self.root / "ok.albedo.exr"
        reasons = sequence.validate_rendered_frame(
            exr, {"albedo": missing_aov}, {}, 16, 12, pipeline.find_tool,
        )
        self.assertTrue(any("missing AOV layer: albedo" in r for r in reasons), reasons)


class PreflightAndReportTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_preflight_catches_missing_camera_and_empty_range(self):
        res = sequence.preflight_sequence_checks(
            self.root, "shot", [], 64, 64, camera="missingCam", camera_exists=False,
        )
        self.assertFalse(res["ok"])
        self.assertTrue(any("empty" in e for e in res["errors"]))
        self.assertTrue(any("missingCam" in e for e in res["errors"]))

    def test_preflight_warns_on_low_disk_space_and_respects_skip_existing_with_compressed_size(self):
        # Mark frame 1 as already completed with a .render.json record; frame 2 has an unstamped collision.
        exr1 = self.root / "shot.0001.exr"
        exr1.write_bytes(b"done")
        sequence.record_path(exr1).write_text("{}", encoding="utf-8")
        (self.root / "shot.0002.exr").write_bytes(b"unstamped")

        with mock.patch("shutil.disk_usage", return_value=mock.Mock(free=1024)):
            res = sequence.preflight_sequence_checks(
                self.root, "shot", [1, 2, 3], 1920, 1080, aov_count=3, skip_existing=True,
            )
        # Disk space is a warning, never a preflight refusal
        self.assertTrue(res["ok"], res["errors"])
        self.assertEqual(res["errors"], [])
        self.assertEqual(res["frames_to_write"], 2)
        self.assertTrue(any("Low disk space warning" in w for w in res["warnings"]), res["warnings"])
        self.assertEqual(res["collisions"], ["shot.0002.exr"])
        self.assertTrue(any("Output path collision" in w for w in res["warnings"]))
        # Compressed estimate for 2 frames of 1080p + 3 AOVs must be far below the old uncompressed 36 B/px * 3 frames
        uncompressed_all_three = 1920 * 1080 * 36 * 3
        self.assertLess(res["estimated_bytes"], uncompressed_all_three // 4)

    def test_default_max_retries_is_zero(self):
        self.assertEqual(sequence.DEFAULT_MAX_RETRIES, 0)

    def test_notification_respects_disable_flag(self):
        self.assertFalse(sequence.notify_batch_complete("T", "M", disabled=True))
        with mock.patch.dict(os.environ, {"SILICA_DISABLE_NOTIFICATIONS": "1"}):
            self.assertFalse(sequence.notify_batch_complete("T", "M"))


class BatchQueueRobustnessKillTests(_QueueTestBase):
    def test_retry_only_killed_driver_not_permanent_failure(self):
        counts_file = self.root / "counts.json"
        self._write_driver(f"""
import json, os, signal
out = _beauty_output(sys.argv[1:])
frame = int(out.stem.split(".")[-1])
cf = Path({str(counts_file)!r})
counts = json.loads(cf.read_text()) if cf.exists() else {{}}
n = counts.get(str(frame), 0) + 1
counts[str(frame)] = n
cf.write_text(json.dumps(counts))
if frame == 2 and n < 3:
    os.kill(os.getpid(), signal.SIGKILL)
if frame == 3:
    sys.stderr.write("permanent error on frame 3\\n")
    sys.exit(1)
out.write_bytes(b"VALID_STUB_FRAME_" + str(frame).encode())
""")
        job_path, _ = self._make_job("retryshot", 4, max_retries=2)
        res = self._run_queue(job_path)
        self.assertEqual(res.returncode, 2, res.stderr)

        report = json.loads((self.out_dir / "retryshot.batch_report.json").read_text())
        self.assertEqual(report["state"], "completed_with_errors")
        self.assertEqual(report["frames_requested"], 4)
        self.assertEqual(report["frames_completed"], 3)
        self.assertEqual(report["frames_flagged"], 1)
        by_frame = {entry["frame"]: entry for entry in report["per_frame"]}
        self.assertEqual(by_frame[1]["status"], "completed")
        self.assertEqual(by_frame[2]["status"], "completed")
        self.assertEqual(by_frame[2]["attempts"], 3)
        # Permanent exit(1) on frame 3 must NOT be retried even when max_retries=2
        self.assertEqual(by_frame[3]["status"], "flagged")
        self.assertEqual(by_frame[3]["attempts"], 1)
        self.assertEqual(by_frame[4]["status"], "completed")
        # Frame 3 must NOT be marked done and its USD must remain for resume
        self.assertFalse(sequence.record_path(self.out_dir / "retryshot.0003.exr").exists())
        self.assertTrue((self.out_dir / "retryshot.0003.cycles.usd").exists())
        self.assertTrue((self.out_dir / "retryshot.batch_report.md").is_file())

    def test_timeout_retries_then_flags_and_moves_on(self):
        self._write_driver("""
import time
out = _beauty_output(sys.argv[1:])
frame = int(out.stem.split(".")[-1])
if frame == 1:
    time.sleep(5)
out.write_bytes(b"OK_" + str(frame).encode())
""")
        job_path, _ = self._make_job("timeoutshot", 2, frame_timeout_sec=0.3, max_retries=1)
        res = self._run_queue(job_path, timeout=15)
        self.assertEqual(res.returncode, 2, res.stderr)
        report = json.loads((self.out_dir / "timeoutshot.batch_report.json").read_text())
        self.assertEqual(report["frames_completed"], 1)
        self.assertEqual(report["frames_flagged"], 1)
        self.assertEqual(report["flagged_frames"][0]["frame"], 1)
        self.assertEqual(report["flagged_frames"][0]["attempts"], 2)
        self.assertTrue(any("timed out" in r for r in report["flagged_frames"][0]["reasons"]))
        self.assertTrue((self.out_dir / "timeoutshot.0002.exr").is_file())

    def test_cancel_after_flagged_frame_preserves_flagged_usd_and_cleans_later_stages(self):
        """Cancel cleanup must use the real frame index so a prior flagged frame's USD is preserved for resume."""
        frame3_started = self.root / "frame3.started"
        self._write_driver(f"""
import time
out = _beauty_output(sys.argv[1:])
frame = int(out.stem.split(".")[-1])
if frame == 1:
    sys.stderr.write("permanent failure on frame 1\\n")
    sys.exit(1)
if frame == 3:
    Path({str(frame3_started)!r}).write_text("started")
    time.sleep(30)
out.write_bytes(b"OK_" + str(frame).encode())
""")
        job_path, job = self._make_job("cancelidx", 4, max_retries=0)
        env = {**os.environ, "SILICA_DISABLE_NOTIFICATIONS": "1"}
        worker = subprocess.Popen(
            [sys.executable, str(QUEUE_SCRIPT), str(job_path)],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 10
        while not frame3_started.exists() and worker.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(frame3_started.exists(), "frame 3 never started")
        cancel_marker = sequence.queue_cancel_path(self.out_dir, "cancelidx", job["job_id"])
        cancel_marker.write_text("cancel", encoding="utf-8")
        rc = worker.wait(timeout=10)
        self.assertEqual(rc, 130)

        # Frame 1 was flagged -> its USD MUST be preserved for resume (not deleted by frames[completed:])
        self.assertTrue((self.out_dir / "cancelidx.0001.cycles.usd").exists())
        # Frame 2 completed -> its USD was already removed on publish
        self.assertTrue((self.out_dir / "cancelidx.0002.exr").is_file())
        self.assertFalse((self.out_dir / "cancelidx.0002.cycles.usd").exists())
        # Frames 3 (in-progress) and 4 (unstarted) -> their USDs MUST be cleaned up
        self.assertFalse((self.out_dir / "cancelidx.0003.cycles.usd").exists())
        self.assertFalse((self.out_dir / "cancelidx.0004.cycles.usd").exists())

    def test_kill_driver_mid_frame_never_leaves_reusable_partial_exr(self):
        """Kill test 1: SIGKILL the driver while writing a partial frame; skip_existing must not accept it."""
        pid_file = self.root / "driver.pid"
        self._write_driver(f"""
import os, time
out = _beauty_output(sys.argv[1:])
out.write_bytes(b"HALF_WRITTEN_EXR")
Path({str(pid_file)!r}).write_text(str(os.getpid()))
time.sleep(30)
""")
        job_path, _ = self._make_job("killdriver", 1, max_retries=0)
        env = {**os.environ, "SILICA_DISABLE_NOTIFICATIONS": "1"}
        worker = subprocess.Popen(
            [sys.executable, str(QUEUE_SCRIPT), str(job_path)],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 10
        while not pid_file.exists() and worker.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(pid_file.exists(), "driver did not start")
        driver_pid = int(pid_file.read_text().strip())
        os.kill(driver_pid, signal.SIGKILL)
        rc = worker.wait(timeout=10)
        self.assertEqual(rc, 1)

        exr = self.out_dir / "killdriver.0001.exr"
        self.assertFalse(exr.exists(), "half-written EXR must not be published")
        self.assertFalse(sequence.record_path(exr).exists(), "killed frame must not get a .render.json")
        self.assertTrue((self.out_dir / "killdriver.0001.cycles.usd").exists(), "USD must remain for resume")
        report = json.loads((self.out_dir / "killdriver.batch_report.json").read_text())
        self.assertEqual(report["frames_completed"], 0)
        self.assertEqual(report["frames_flagged"], 1)

        # Now replace with a healthy driver and resume -> completes cleanly
        self._write_driver("""
_beauty_output(sys.argv[1:]).write_bytes(b"COMPLETE_FRAME_1")
""")
        res2 = self._run_queue(job_path)
        self.assertEqual(res2.returncode, 0, res2.stderr)
        self.assertEqual(exr.read_bytes(), b"COMPLETE_FRAME_1")

    def test_kill_queue_mid_sequence_and_resume_completes_cleanly(self):
        """Kill test 2: SIGKILL the queue worker during frame 2, then resume from frame 2 without re-rendering frame 1."""
        frame2_started = self.root / "frame2.started"
        render_log = self.root / "renders.log"
        self._write_driver(f"""
import time
out = _beauty_output(sys.argv[1:])
frame = int(out.stem.split(".")[-1])
with Path({str(render_log)!r}).open("a") as f:
    f.write(f"{{frame}}\\n")
if frame == 2 and not Path({str(frame2_started)!r}).exists():
    Path({str(frame2_started)!r}).write_text("started")
    time.sleep(30)
out.write_bytes(b"FRAME_" + str(frame).encode())
""")
        job_path, _ = self._make_job("killqueue", 3, keep_usd=True)
        env = {**os.environ, "SILICA_DISABLE_NOTIFICATIONS": "1"}
        worker = subprocess.Popen(
            [sys.executable, str(QUEUE_SCRIPT), str(job_path)],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        deadline = time.monotonic() + 10
        while not frame2_started.exists() and worker.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(frame2_started.exists(), "frame 2 never started")
        os.killpg(worker.pid, signal.SIGKILL)
        worker.wait(timeout=10)

        self.assertTrue((self.out_dir / "killqueue.0001.exr").is_file())
        self.assertTrue(sequence.record_path(self.out_dir / "killqueue.0001.exr").is_file())
        self.assertFalse((self.out_dir / "killqueue.0002.exr").exists())
        self.assertFalse((self.out_dir / "killqueue.0003.exr").exists())

        res = self._run_queue(job_path)
        self.assertEqual(res.returncode, 0, res.stderr)
        report = json.loads((self.out_dir / "killqueue.batch_report.json").read_text())
        self.assertEqual(report["state"], "completed")
        self.assertEqual(report["frames_completed"], 3)
        self.assertEqual(report["frames_reused"], 1)
        self.assertEqual(report["frames_flagged"], 0)
        rendered_frames = [int(x) for x in render_log.read_text().splitlines() if x.strip()]
        self.assertEqual(rendered_frames.count(1), 1)
        self.assertTrue((self.out_dir / "killqueue.0002.exr").is_file())
        self.assertTrue((self.out_dir / "killqueue.0003.exr").is_file())

    def test_low_disk_space_warns_without_refusing_job(self):
        """Low disk space emits a warning in preflight and post-frame checks without refusing a fitting job."""
        self._write_driver("""
_beauty_output(sys.argv[1:]).write_bytes(b"X" * 1024)
""")
        job_path, _ = self._make_job("lowdisk", 3, min_free_bytes=100 * 1024**5)
        res = self._run_queue(job_path)
        self.assertEqual(res.returncode, 0, res.stderr)
        report = json.loads((self.out_dir / "lowdisk.batch_report.json").read_text())
        self.assertEqual(report["state"], "completed")
        self.assertEqual(report["frames_completed"], 3)
        self.assertTrue(any("Low disk space warning" in w for w in report["warnings"]), report["warnings"])

    def test_deleted_texture_mid_sequence_warns_by_default_and_flags_when_opt_in(self):
        """Missing texture warns by default (frames still publish) and blocks only when validate_frames=True."""
        tex = self.root / "hero_albedo.png"
        tex.write_bytes(b"PNG_DATA")
        self._write_driver(f"""
out = _beauty_output(sys.argv[1:])
frame = int(out.stem.split(".")[-1])
if frame == 2:
    Path({str(tex)!r}).unlink(missing_ok=True)
out.write_bytes(b"FRAME_" + str(frame).encode())
""")
        # 1. Default (warn-only): all 3 frames complete and warnings record the missing texture
        job_path_warn, _ = self._make_job(
            "deltex_warn", 3,
            assets_per_frame=[[str(tex)], [str(tex)], [str(tex)]],
        )
        res_warn = self._run_queue(job_path_warn)
        self.assertEqual(res_warn.returncode, 0, res_warn.stderr)
        report_warn = json.loads((self.out_dir / "deltex_warn.batch_report.json").read_text())
        self.assertEqual(report_warn["frames_completed"], 3)
        self.assertEqual(report_warn["frames_flagged"], 0)
        self.assertTrue(any("missing texture/asset" in w and "hero_albedo.png" in w for w in report_warn["warnings"]))

        # 2. Opt-in blocking (validate_frames=True): frames 2 and 3 are flagged
        tex.write_bytes(b"PNG_DATA")
        job_path_block, _ = self._make_job(
            "deltex_block", 3,
            validate_frames=True,
            assets_per_frame=[[str(tex)], [str(tex)], [str(tex)]],
        )
        res_block = self._run_queue(job_path_block)
        self.assertEqual(res_block.returncode, 2, res_block.stderr)
        report_block = json.loads((self.out_dir / "deltex_block.batch_report.json").read_text())
        self.assertEqual(report_block["state"], "completed_with_errors")
        self.assertEqual(report_block["frames_completed"], 1)
        self.assertEqual(report_block["frames_flagged"], 2)
        self.assertEqual([e["frame"] for e in report_block["flagged_frames"]], [2, 3])
        self.assertFalse((self.out_dir / "deltex_block.0002.exr").exists())

    def test_driver_failing_on_missing_texture_still_reports_prerender_warning(self):
        tex = self.root / "gone_albedo.png"
        tex.write_bytes(b"PNG_DATA")
        self._write_driver(f"""
out = _beauty_output(sys.argv[1:])
if not Path({str(tex)!r}).is_file():
    sys.stderr.write("cannot open texture\\n")
    sys.exit(1)
out.write_bytes(b"FRAME")
""")
        job_path, _ = self._make_job(
            "gonetex", 2, assets_per_frame=[[str(tex)], [str(tex)]])
        tex.unlink()
        res = self._run_queue(job_path)
        self.assertEqual(res.returncode, 1, res.stderr)  # every frame failed
        report = json.loads((self.out_dir / "gonetex.batch_report.json").read_text())
        self.assertEqual(report["frames_flagged"], 2)
        self.assertTrue(any("missing texture/asset" in w and "gone_albedo.png" in w
                            for w in report["warnings"]), report["warnings"])
        # The warning never blocks: the driver (not the check) is what failed the frame.
        self.assertTrue(any("gone_albedo.png" not in r for e in report["per_frame"] for r in e["reasons"]))


if __name__ == "__main__":
    unittest.main()
