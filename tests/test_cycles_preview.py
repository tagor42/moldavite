"""The kept Cycles IPR process (cycles_preview.CyclesPreviewSession) without Maya or Cycles.

A stand-in silica-cycles-render (a Python script) speaks the driver's serve protocol: a ready line,
one tab-separated request per line, cancel lines read while a request runs, one JSON reply per
request. It writes every --output it is given (a .pfm path gets a 4x2 colour PFM when its ready line
lists that format) and logs its process ID with each request.
"""

import json
import os
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
import cycles_preview  # noqa: E402
import cycles_texture_cache  # noqa: E402
from cycles_preview import CyclesPreviewSession  # noqa: E402


class FrameBufferImportTests(unittest.TestCase):
    def test_import_does_not_load_moonray_modules(self):
        script = """\
import sys
from types import SimpleNamespace

sys.path.insert(0, sys.argv[1])
sys.modules["maya"] = SimpleNamespace(cmds=SimpleNamespace(), mel=None)
sys.modules["PySide6"] = SimpleNamespace(
    QtCore=SimpleNamespace(QThread=object, Signal=lambda *args: None),
    QtGui=SimpleNamespace(),
    QtWidgets=SimpleNamespace(QGraphicsView=object, QWidget=object, QMainWindow=object, QDialog=object),
)
import silica_render_view

loaded = sorted(name for name in sys.modules if name.rsplit(".", 1)[-1].startswith("moonray_"))
assert not loaded, loaded
"""
        result = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(PROJECT / "maya_scripts")],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)

FAKE_SERVE = r'''#!{python}
import json, os, sys, threading, time
from pathlib import Path
env = os.environ
if "--serve" in sys.argv and env.get("FAKE_SERVE_OLD"):
    print("usage: silica-cycles-render --input scene.usda --output KIND=PATH [options]")
    sys.exit(2)
log = env["FAKE_SERVE_LOG"]
def note(text):
    with open(log, "a") as stream:
        stream.write(text + "\n")
note("start %d %s" % (os.getpid(), " ".join(sys.argv[1:])))
lock = threading.Lock()
def send(reply):
    with lock:
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()
if env.get("FAKE_SERVE_NO_READY"):
    time.sleep(60)  # a device that does not come up
if env.get("FAKE_SERVE_EXIT_BEFORE_READY"):
    sys.exit(1)  # a device that fails while coming up
time.sleep(float(env.get("FAKE_SERVE_READY_DELAY", "0")))
ready = {{"ready": True, "protocol": int(env.get("FAKE_SERVE_PROTOCOL", "1")), "device": "fake"}}
if env.get("FAKE_SERVE_FORMATS"):
    ready["formats"] = env["FAKE_SERVE_FORMATS"].split(",")
send(ready)
cond = threading.Condition()
cancelled, requests = set(), []
def reader():
    for line in sys.stdin:
        fields = line.rstrip("\n").split("\t")
        with cond:
            if fields[0] == "cancel":
                cancelled.add(int(fields[1]))
            elif fields[0] == "quit":
                break
            else:
                requests.append(fields)
            cond.notify_all()
    with cond:
        requests.append(None)
        cond.notify_all()
threading.Thread(target=reader, daemon=True).start()
count = 0
while True:
    with cond:
        while not requests:
            cond.wait()
        fields = requests.pop(0)
    if fields is None:
        break
    count += 1
    rid, args = int(fields[1]), fields[2:]
    note("render %d %d %s" % (os.getpid(), rid, "\t".join(args)))
    if env.get("FAKE_SERVE_CRASH_ON") == str(count):
        os._exit(9)
    if env.get("FAKE_SERVE_ERROR"):
        send({{"id": rid, "status": "error", "code": 3, "error": "fake failure", "scene": "new"}})
        continue
    honour = not env.get("FAKE_SERVE_IGNORE_CANCEL")
    sleeps = env.get("FAKE_SERVE_SLEEP_MATCH", "") in "\t".join(args)
    deadline = time.monotonic() + (float(env.get("FAKE_SERVE_SLEEP", "0")) if sleeps else 0.0)
    stopped = False
    while not stopped and time.monotonic() < deadline:
        with cond:
            stopped = honour and rid in cancelled
        time.sleep(0.01)
    with cond:
        stopped = stopped or (honour and rid in cancelled)
    if stopped:
        send({{"id": rid, "status": "cancelled", "code": 0, "error": "", "scene": "new"}})
        continue
    for i, arg in enumerate(args):
        if arg == "--output":
            kind, path = args[i + 1].split("=", 1)
            if path.endswith(".pfm") and env.get("FAKE_SERVE_BAD_PFM"):
                Path(path).write_bytes(b"PF\n4 2\n")
            elif path.endswith(".pfm"):
                import struct  # rows bottom-up: value = 100 * row + 10 * column + channel
                rows = [struct.pack("<12f", *[100.0 * y + 10 * x + c for x in range(4) for c in range(3)])
                        for y in range(2)]
                Path(path).write_bytes(b"PF\n4 2\n-1.0\n" + b"".join(rows))
            else:
                Path(path).write_text("fake " + kind)
    send({{"id": rid, "status": "ok", "code": 0, "error": "", "written": 1,
           "scene": "new" if "--fresh" in args else "updated", "seconds": {{"render": 0.001}}}})
'''


class CyclesPreviewSessionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.driver = self.root / "silica-cycles-render"
        self.driver.write_text(FAKE_SERVE.format(python=sys.executable))
        self.driver.chmod(0o755)
        self.log = self.root / "driver.log"
        self.env = {**os.environ, "FAKE_SERVE_LOG": str(self.log)}
        self.session = CyclesPreviewSession()

    def tearDown(self):
        self.session.close()
        self._tmp.cleanup()

    def command(self, name="out", device="METAL", stage=None):
        stage = stage or self.session.stage_path()
        return [str(self.driver), "--quiet", "--input", str(stage), "--device", device,
                "--output", f"beauty={self.root / (name + '.exr')}"]

    def entries(self, kind):
        lines = self.log.read_text().splitlines() if self.log.exists() else []
        fields = 2 if kind == "start" else 3  # start <pid> <argv> | render <pid> <id> <args>
        return [line.split(" ", fields)[1:] for line in lines if line.startswith(kind + " ")]

    def render(self, command, env=None, assets=(), cancelled=None, pixels=False):
        return self.session.render(command, env or self.env, cancelled or threading.Event(), assets=assets,
                                   pixels=pixels)

    def test_requests_share_one_process_and_update_its_scene(self):
        first = self.render(self.command("a"))
        second_command = self.command("b")
        second = self.render(second_command)
        self.assertEqual((first.status, first.updated), ("ok", False))
        self.assertEqual((second.status, second.updated), ("ok", True))
        self.assertEqual((self.root / "b.exr").read_text(), "fake beauty")
        starts, renders = self.entries("start"), self.entries("render")
        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0][1], "--serve --device METAL --threads 0")
        self.assertEqual({pid for pid, *_ in renders}, {starts[0][0]})
        args = [entry[2].split("\t") for entry in renders]
        self.assertIn("--fresh", args[0])  # a new process populates its scene
        self.assertNotIn("--fresh", args[1])
        self.assertEqual(args[1], second_command[1:])  # the single-render arguments

    def test_pixels_come_back_from_a_driver_that_writes_pfms(self):
        env = {**self.env, "FAKE_SERVE_FORMATS": "exr,pfm"}
        reply = self.render(self.command("px"), env, pixels=True)
        self.assertEqual(reply.status, "ok")
        self.assertEqual(reply.pixels.shape, (2, 4, 3))
        self.assertEqual(reply.pixels.dtype.name, "float32")
        self.assertEqual(reply.pixels[1, 2, 1], 21.0)  # the PFM's first row is the image's last
        self.assertEqual(reply.pixels[0, 3, 2], 132.0)
        self.assertFalse((self.root / "px.pfm").exists())  # read and removed
        self.assertFalse((self.root / "px.exr").exists())
        self.assertIn(f"beauty={self.root / 'px.pfm'}", self.entries("render")[-1][2].split("\t"))
        plain = self.render(self.command("plain"), env)  # without pixels: the EXR as before
        self.assertIsNone(plain.pixels)
        self.assertEqual((self.root / "plain.exr").read_text(), "fake beauty")
        self.assertEqual(len(self.entries("start")), 1)

    def test_denoised_only_pixels_come_back_from_pfm(self):
        env = {**self.env, "FAKE_SERVE_FORMATS": "exr,pfm"}
        stage = self.session.stage_path()
        cmd = [str(self.driver), "--quiet", "--input", str(stage), "--device", "METAL",
               "--denoiser", "metalfx", "--upscale", "1.5",
               "--output", f"denoised={self.root / 'mfx.exr'}"]
        reply = self.render(cmd, env, pixels=True)
        self.assertEqual(reply.status, "ok")
        self.assertEqual(reply.pixels.shape, (2, 4, 3))
        self.assertEqual(reply.pixels.dtype.name, "float32")
        self.assertFalse((self.root / "mfx.pfm").exists())
        self.assertFalse((self.root / "mfx.exr").exists())
        sent = self.entries("render")[-1][2].split("\t")
        self.assertIn(f"denoised={self.root / 'mfx.pfm'}", sent)
        self.assertFalse(any(a.startswith("beauty=") for a in sent))

        # Driver without PFM support writes the denoised EXR as requested.
        old_session = CyclesPreviewSession()
        try:
            old_cmd = [str(self.driver), "--quiet", "--input", str(old_session.stage_path()), "--device", "METAL",
                       "--denoiser", "metalfx", "--upscale", "1.5",
                       "--output", f"denoised={self.root / 'mfx_old.exr'}"]
            old_reply = old_session.render(old_cmd, self.env, threading.Event(), pixels=True)
            self.assertEqual(old_reply.status, "ok")
            self.assertIsNone(old_reply.pixels)
            self.assertEqual((self.root / "mfx_old.exr").read_text(), "fake denoised")
        finally:
            old_session.close()

    def test_driver_without_pfm_writes_the_exr(self):
        reply = self.render(self.command("old"), pixels=True)  # its ready line lists no formats
        self.assertEqual(reply.status, "ok")
        self.assertIsNone(reply.pixels)
        self.assertEqual((self.root / "old.exr").read_text(), "fake beauty")
        self.assertNotIn(".pfm", self.entries("render")[-1][2])

    def test_unreadable_pfm_falls_back_and_keeps_the_process(self):
        env = {**self.env, "FAKE_SERVE_FORMATS": "exr,pfm", "FAKE_SERVE_BAD_PFM": "1"}
        self.assertIsNone(self.render(self.command("bad"), env, pixels=True))
        self.assertFalse((self.root / "bad.pfm").exists())
        self.assertTrue(self.session.running())
        self.assertEqual(self.render(self.command("next"), env).status, "ok")

    def test_cancel_while_the_device_comes_up(self):
        env = {**self.env, "FAKE_SERVE_READY_DELAY": "0.5", "FAKE_SERVE_FORMATS": "exr,pfm"}
        cancelled, replies = threading.Event(), []
        thread = threading.Thread(target=lambda: replies.append(
            self.render(self.command("early"), env, cancelled=cancelled, pixels=True)))
        thread.start()
        deadline = time.monotonic() + 5
        while self.session._current is None and time.monotonic() < deadline:
            time.sleep(0.01)
        cancelled.set()
        self.session.cancel()  # before the ready line: sent first, and the request is cancelled
        thread.join(5)
        self.assertEqual(replies[0].status, "cancelled")
        self.assertFalse((self.root / "early.pfm").exists())
        self.assertTrue(self.session.running())
        self.assertIsNotNone(self.render(self.command("after"), env, pixels=True).pixels)

    def test_close_ends_the_kept_denoiser(self):
        closed = []
        self.session.denoiser.close = lambda: closed.append(True)
        self.session.close()
        self.assertEqual(closed, [True])

    def test_stages_share_one_folder_removed_on_close(self):
        a, b = self.session.stage_path(), self.session.stage_path()
        self.assertEqual(a.parent, b.parent)
        self.assertNotEqual(a, b)
        self.assertTrue(a.parent.is_dir())
        self.session.close()
        self.assertFalse(a.parent.exists())
        self.assertNotEqual(self.session.stage_path().parent, a.parent)

    def test_changed_asset_and_forget_scene_populate_anew(self):
        texture = self.root / "tex.png"
        texture.write_bytes(b"one")
        for name in ("a", "b"):
            self.render(self.command(name), assets=[str(texture)])
        time.sleep(0.01)
        texture.write_bytes(b"two!")
        self.assertFalse(self.render(self.command("c"), assets=[str(texture)]).updated)
        self.assertTrue(self.render(self.command("d"), assets=[str(texture)]).updated)
        self.session.forget_scene()
        self.assertFalse(self.render(self.command("e"), assets=[str(texture)]).updated)
        fresh = ["--fresh" in entry[2].split("\t") for entry in self.entries("render")]
        self.assertEqual(fresh, [True, False, True, False, True])
        self.assertEqual(len(self.entries("start")), 1)

    def test_kept_driver_holds_its_stage_lease_and_restarts_for_new_copies(self):
        cache = cycles_texture_cache
        folder = cache.owned_directory(self.root.resolve() / "cache")
        old = folder / f"associated_{'a' * 64}.tif"
        new = folder / f"associated_{'b' * 64}.tif"
        for image in (old, new):
            image.write_bytes(b"converted")
            with cache.TextureLease() as lease:
                with cache.locked(folder) as directory:
                    lease.pin(folder, directory, image.name, image.name)
                reply = self.session.render(self.command(), self.env, threading.Event(), texture_lease=lease)
                self.assertEqual(reply.status, "ok")
            cache.prune(folder, limit=0)
            self.assertTrue(image.exists())
        self.assertFalse(old.exists())
        self.assertEqual(len(self.entries("start")), 2)
        self.session.close()
        cache.prune(folder, limit=0)
        self.assertFalse(new.exists())

    def test_cancel_stops_the_request_and_keeps_the_process(self):
        env = {**self.env, "FAKE_SERVE_SLEEP": "20", "FAKE_SERVE_SLEEP_MATCH": "long.exr"}
        self.render(self.command("warm"), env)  # start the process
        cancelled, replies = threading.Event(), []
        thread = threading.Thread(target=lambda: replies.append(self.render(self.command("long"), env, cancelled=cancelled)))
        thread.start()
        deadline = time.monotonic() + 5
        while self.session._current is None and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.1)
        t = time.monotonic()
        cancelled.set()
        self.session.cancel()
        thread.join(5)
        self.assertLess(time.monotonic() - t, 1.0)
        self.assertEqual(replies[0].status, "cancelled")
        self.assertFalse((self.root / "long.exr").exists())
        self.assertTrue(self.session.running())
        self.assertEqual(self.render(self.command("after"), env).status, "ok")
        self.assertEqual(len(self.entries("start")), 1)

    def test_forget_scene_during_a_request_is_kept(self):
        env = {**self.env, "FAKE_SERVE_SLEEP": "0.5", "FAKE_SERVE_SLEEP_MATCH": "slow.exr"}
        self.render(self.command("a"), env)
        thread = threading.Thread(target=lambda: self.render(self.command("slow"), env))
        thread.start()
        deadline = time.monotonic() + 5
        while self.session._current is None and time.monotonic() < deadline:
            time.sleep(0.01)
        self.session.forget_scene()  # a new Maya scene while the request renders
        thread.join(5)
        self.assertFalse(self.render(self.command("b"), env).updated)
        fresh = ["--fresh" in entry[2].split("\t") for entry in self.entries("render")]
        self.assertEqual(fresh, [True, False, True])

    def test_device_that_never_comes_up_falls_back(self):
        env = {**self.env, "FAKE_SERVE_NO_READY": "1"}
        timeout, cycles_preview.READY_TIMEOUT_SEC = cycles_preview.READY_TIMEOUT_SEC, 0.3
        try:
            t = time.monotonic()
            self.assertIsNone(self.render(self.command(), env))
            self.assertLess(time.monotonic() - t, 3.0)
            self.assertIsNone(self.render(self.command(), env))  # not tried again
        finally:
            cycles_preview.READY_TIMEOUT_SEC = timeout
        self.assertEqual(len(self.entries("start")), 1)
        self.assertFalse(self.session.running())

    def test_driver_that_exits_before_ready_is_not_tried_again(self):
        # Whichever notices first (the ready timer or the end of its output), a process that ends
        # before its ready line marks the driver: no second start (a race under load, 24 Nov 2026).
        env = {**self.env, "FAKE_SERVE_EXIT_BEFORE_READY": "1"}
        self.assertIsNone(self.render(self.command(), env))
        self.assertIsNone(self.render(self.command(), env))
        self.assertEqual(len(self.entries("start")), 1)

    def test_cancelled_before_it_starts(self):
        cancelled = threading.Event()
        cancelled.set()
        self.assertEqual(self.render(self.command(), cancelled=cancelled).status, "cancelled")
        self.assertFalse(self.session.running())
        self.assertEqual(self.entries("start"), [])

    def test_unanswered_cancel_kills_the_process(self):
        env = {**self.env, "FAKE_SERVE_SLEEP": "30", "FAKE_SERVE_IGNORE_CANCEL": "1"}
        grace, cycles_preview.CANCEL_GRACE_SEC = cycles_preview.CANCEL_GRACE_SEC, 0.3
        try:
            cancelled, replies = threading.Event(), []
            thread = threading.Thread(target=lambda: replies.append(self.render(self.command(), env, cancelled=cancelled)))
            thread.start()
            deadline = time.monotonic() + 5
            while self.session._current is None and time.monotonic() < deadline:
                time.sleep(0.01)
            cancelled.set()
            self.session.cancel()
            thread.join(5)
        finally:
            cycles_preview.CANCEL_GRACE_SEC = grace
        self.assertFalse(thread.is_alive())
        self.assertIsNone(replies[0])  # the worker sees its cancel event and renders nothing
        self.assertFalse(self.session.running())

    def test_crash_and_error_start_a_new_process(self):
        crashes = {**self.env, "FAKE_SERVE_CRASH_ON": "2"}  # the process' second request
        self.render(self.command("a"), crashes)
        self.assertIsNone(self.render(self.command("b"), crashes))
        self.assertFalse(self.session.running())
        again = self.render(self.command("c"))
        self.assertEqual((again.status, again.updated), ("ok", False))
        self.assertEqual(len(self.entries("start")), 2)

        session = CyclesPreviewSession()
        try:
            self.assertIsNone(session.render(self.command("d"), {**self.env, "FAKE_SERVE_ERROR": "1"}, threading.Event()))
            self.assertEqual(session.last_error, "fake failure")
            self.assertFalse(session.running())
        finally:
            session.close()

    def test_driver_without_serve_mode_is_remembered(self):
        env = {**self.env, "FAKE_SERVE_OLD": "1"}
        self.assertIsNone(self.render(self.command(), env))
        self.assertIsNone(self.render(self.command(), env))
        self.assertEqual(self.entries("start"), [])  # usage printed before the log line
        self.assertEqual(len(self.session._unsupported), 1)
        # A rebuilt driver is tried again.
        self.driver.write_text(self.driver.read_text() + "\n# rebuilt\n")
        self.assertEqual(self.render(self.command()).status, "ok")

    def test_other_protocol_is_not_used(self):
        self.assertIsNone(self.render(self.command(), {**self.env, "FAKE_SERVE_PROTOCOL": "99"}))
        self.assertIsNone(self.render(self.command()))
        self.assertEqual(len(self.entries("start")), 1)

    def test_device_change_restarts_and_odd_arguments_fall_back(self):
        self.render(self.command("a"))
        cpu = self.render(self.command("b", device="CPU"))
        self.assertFalse(cpu.updated)
        starts = self.entries("start")
        self.assertEqual([s[1] for s in starts], ["--serve --device METAL --threads 0",
                                                  "--serve --device CPU --threads 0"])
        self.assertIsNone(self.render(self.command(stage=self.root / "tab\there.usd")))
        self.assertEqual(len(self.entries("start")), 2)

    def test_interrupt_ends_a_running_request(self):
        env = {**self.env, "FAKE_SERVE_SLEEP": "20"}
        replies = []
        thread = threading.Thread(target=lambda: replies.append(self.render(self.command(), env)))
        thread.start()
        deadline = time.monotonic() + 5
        while self.session._current is None and time.monotonic() < deadline:
            time.sleep(0.01)
        self.session.interrupt()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertIsNone(replies[0])
        self.assertFalse(self.session.running())

    def test_bvh_change_restarts_and_time_stepping_shares_one_process(self):
        stage = self.session.stage_path()
        self.render(self.command("s0", stage=stage))
        self.render([*self.command("d0", stage=stage), "--bvh", "dynamic", "--time", "1"])
        r1 = self.render([*self.command("d1", stage=stage), "--bvh", "dynamic", "--time", "2"])
        r2 = self.render([*self.command("d2", stage=stage), "--bvh", "dynamic", "--time", "3"])
        self.assertEqual((r1.status, r1.updated), ("ok", True))
        self.assertEqual((r2.status, r2.updated), ("ok", True))
        back = self.render([*self.command("s1", stage=stage), "--bvh", "static", "--time", "4"])
        self.assertEqual((back.status, back.updated), ("ok", False))
        starts = self.entries("start")
        self.assertEqual([s[1] for s in starts], [
            "--serve --device METAL --threads 0",
            "--serve --device METAL --threads 0 --bvh dynamic",
            "--serve --device METAL --threads 0 --bvh static",
        ])
        renders = self.entries("render")
        self.assertEqual(len({renders[1][0], renders[2][0], renders[3][0]}), 1)
        self.assertIn("--fresh", renders[1][2].split("\t"))
        self.assertNotIn("--fresh", renders[2][2].split("\t"))
        self.assertNotIn("--fresh", renders[3][2].split("\t"))
        self.assertIn("--time\t2", renders[2][2])
        self.assertIn("--time\t3", renders[3][2])


if __name__ == "__main__":
    unittest.main()
