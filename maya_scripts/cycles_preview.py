"""Persistent Cycles renderer used by Frame Buffer Auto-IPR (the Cycles PreviewSession).

``silica-cycles-render --serve`` keeps its process, the USD plugins, the Metal device with its
kernels and the populated scene between IPR passes (the protocol is described at the top of
silica_cycles_render.cpp). A request carries the arguments of the single-render command
(cycles_render.command_for), so a served frame is the frame the per-process driver writes.

Stages exported to stage_path() share one folder, so the driver applies each to the open scene in
place: hdCycles syncs only what changed. A changed file the stage points at (asset_stamp),
forget_scene() or a new process populate the scene anew. render() returns None whenever the kept
process cannot render the request (a driver without serve mode, a crash, an error); the caller
then runs the command itself, which is also what reports a real error.

With pixels=True the driver writes the beauty as a PFM instead of the EXR (when its ready line
lists the "pfm" format) and the reply carries its pixels. The Frame Buffer can skip the EXR-to-PNG
conversion. The session also keeps the OIDN helper of the refine pass (denoiser,
silica_oidn.KeptDenoiser), which lives and ends with it.
"""

from __future__ import annotations

import collections
import itertools
import json
import os
import subprocess
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

if __package__:
    from .silica_oidn import KeptDenoiser
    from .silica_pipeline import read_pfm
    from .silica_sequence import asset_stamp
else:
    from silica_oidn import KeptDenoiser
    from silica_pipeline import read_pfm
    from silica_sequence import asset_stamp

PROTOCOL = 1
# A cancelled request that has not answered after this long is ended by killing the process.
CANCEL_GRACE_SEC = 5.0
# A new process that has not created its device after this long is ended (the caller renders per
# process). A running render has no limit, as with the per-process driver.
READY_TIMEOUT_SEC = 30.0


class CyclesReply(NamedTuple):
    status: str     # "ok" or "cancelled"
    updated: bool   # the open scene was updated in place (not populated anew)
    seconds: dict   # the driver's phase times
    pixels: object = None  # render(pixels=True) and a driver that writes PFMs: (H, W, 3) float32 beauty


def _pfm_beauty(args: list[str]) -> tuple[list[str], Path | None]:
    """The request arguments with the beauty (or sole denoised) output moved to a .pfm path, and that path."""
    for kind in ("beauty=", "denoised="):
        for i in range(len(args) - 1):
            if args[i] == "--output" and args[i + 1].startswith(kind):
                path = Path(args[i + 1][len(kind):]).with_suffix(".pfm")
                return [*args[: i + 1], f"{kind}{path}", *args[i + 2:]], path
    return args, None


def _driver_id(driver) -> tuple:
    stat = os.stat(driver)
    return str(driver), stat.st_mtime_ns, stat.st_size


def _option(args: list[str], name: str, default: str) -> str:
    return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else default


class CyclesPreviewSession:
    def __init__(self):
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._render_lock = threading.Lock()  # one request at a time reads the replies
        self._process: subprocess.Popen | None = None
        self._key = None
        self._ready = False
        self._ids = itertools.count(1)
        self._current: int | None = None
        self._fresh = True
        self._scene_generation = 0  # forget_scene() count: a reply only clears _fresh for its own
        self._sampling_seed: int | None = None
        self._stamp = None
        self._unsupported: set = set()
        self._stage_dir: TemporaryDirectory | None = None
        self._stages = itertools.count(1)
        self._stderr: collections.deque[str] = collections.deque(maxlen=40)
        self._formats: frozenset = frozenset()  # output file types of the running driver
        self.last_error = ""
        self.denoiser = KeptDenoiser()  # the refine pass' OIDN (silica_oidn)

    def stage_path(self) -> Path:
        """A new path for an IPR stage. They all share one folder (relative asset paths resolve the
        same), which lets the driver update the open scene in place."""
        with self._lock:
            if self._stage_dir is None or not Path(self._stage_dir.name).is_dir():
                self._stage_dir = TemporaryDirectory(prefix="silica-cycles-ipr-")
            return Path(self._stage_dir.name) / f"ipr.{next(self._stages):05d}.cycles.usd"

    def sampling_seed(self, base_seed: int) -> int:
        """Keep the first seed across updates and refinement, including process restarts."""
        with self._lock:
            if self._sampling_seed is None:
                self._sampling_seed = base_seed
            return self._sampling_seed

    def running(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def log_tail(self) -> str:
        return "\n".join(tuple(self._stderr))  # the drain thread appends meanwhile

    def forget_scene(self) -> None:
        """Populate the scene anew on the next request (a new Maya scene); the process stays."""
        with self._lock:
            self._fresh = True
            self._scene_generation += 1
            self._sampling_seed = None

    def render(self, command: list[str], env: dict, cancelled: threading.Event, *,
               assets=(), pixels: bool = False, texture_lease=None) -> CyclesReply | None:
        """Render a driver command in the kept process; blocks until its outputs are written.

        Returns a "cancelled" reply when `cancelled` is set (cancel() stops a running request), or
        None when the kept process could not render it: the caller renders the command itself.
        With pixels, a driver that writes PFMs hands the beauty (or sole denoised output) back in
        reply.pixels instead of writing the command's EXR (the PFM it writes is removed); a driver
        that does not writes the EXR, and reply.pixels is None."""
        with self._render_lock:
            if texture_lease is not None and texture_lease.oversize():
                self.interrupt()
                return None  # The one-shot driver releases transient copies when the request finishes.
            return self._render(command, env, cancelled, assets, pixels, texture_lease)

    def _render(self, command, env, cancelled, assets, pixels, texture_lease) -> CyclesReply | None:
        if cancelled.is_set():
            return CyclesReply("cancelled", False, {})
        args = [str(a) for a in command[1:]]
        if any(c in a for a in args for c in "\t\n\r"):
            return None
        driver = command[0]
        try:
            ident = _driver_id(driver)
        except OSError:
            return None
        device, threads = _option(args, "--device", "METAL"), _option(args, "--threads", "0")
        ocio_config = _option(args, "--ocio-config", "")
        bvh = _option(args, "--bvh", "")  # "": the driver's default (Cycles' dynamic BVH)
        # A kept driver can inherit descriptors only when it starts; OCIO and the BVH type are set once per process.
        leased_assets = texture_lease.assets() if texture_lease else frozenset()
        key = (ident, device, threads, ocio_config, bvh, env.get("DYLD_LIBRARY_PATH"), env.get("PXR_PLUGINPATH_NAME"),
               leased_assets)
        stamp = asset_stamp(assets)
        replaced = None
        with self._lock:
            if ident in self._unsupported:
                return None
            process = self._process
            if process is None or process.poll() is not None or self._key != key:
                replaced = self._stop_locked()
                try:
                    serve_cmd = [str(driver), "--serve", "--device", device, "--threads", threads]
                    if ocio_config:
                        serve_cmd += ["--ocio-config", ocio_config]
                    if bvh:
                        serve_cmd += ["--bvh", bvh]
                    process = subprocess.Popen(
                        serve_cmd, env=env,
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        # Only the descriptors the driver needs: no queue lock, no job files.
                        close_fds=True, pass_fds=texture_lease.fds() if texture_lease else (),
                    )
                except OSError:
                    process = None
                else:
                    threading.Thread(target=self._drain, args=(process,), daemon=True).start()
                    self._process, self._key, self._ready, self._fresh = process, key, False, True
                    self._formats = frozenset()
                    timer = threading.Timer(READY_TIMEOUT_SEC, self._kill_if_not_ready, args=(process, ident))
                    timer.daemon = True
                    timer.start()
            if process is not None:
                request_id = next(self._ids)
                self._current = request_id
                fresh = self._fresh or stamp != self._stamp
                generation = self._scene_generation
        if replaced is not None:
            self._reap(replaced)
        if process is None:
            return None
        # The ready line says which output files the driver writes: wait for it (the render waits
        # for the device anyway). A cancel meanwhile is sent first and still applies.
        if not self._wait_ready(process, ident):
            with self._lock:
                if self._current == request_id:
                    self._current = None
                # A process that ends before its ready line (killed by the ready timer, or exited by
                # itself) does not get another try, whichever of the two noticed first; a cancel
                # during start-up is not a failure.
                if not cancelled.is_set() and not self._ready:
                    self._unsupported.add(ident)
            self._kill(process)
            return None
        pfm = None
        if pixels and "pfm" in self._formats:
            args, pfm = _pfm_beauty(args)
        line = "\t".join(["render", str(request_id), *args, *(["--fresh"] if fresh else [])]) + "\n"
        try:
            with self._write_lock:
                process.stdin.write(line.encode("utf-8"))
                process.stdin.flush()
            if cancelled.is_set():  # set before this request was known to cancel()
                self.cancel()
            reply = self._read_reply(process, request_id, ident)
        except (OSError, ValueError):
            reply = None
        finally:
            with self._lock:
                if self._current == request_id:
                    self._current = None
        if reply is None:
            self._kill(process)
            return None
        status = reply.get("status")
        if status == "ok":
            with self._lock:
                if self._process is process and self._scene_generation == generation:
                    self._fresh, self._stamp = False, stamp
            image = None
            if pfm is not None:
                image = read_pfm(pfm)
                pfm.unlink(missing_ok=True)
                if image is None:  # rendered, but nothing to show: the caller renders again
                    self.last_error = f"unreadable PFM {pfm.name}"
                    return None
            return CyclesReply("ok", reply.get("scene") == "updated", reply.get("seconds") or {}, image)
        if status == "cancelled":
            return CyclesReply("cancelled", False, reply.get("seconds") or {})
        # An error: start anew next time, and let the caller's own run report it.
        self.last_error = str(reply.get("error", ""))
        self._kill(process)
        return None

    def _wait_ready(self, process: subprocess.Popen, ident: tuple) -> bool:
        with self._lock:
            if self._process is process and self._ready:
                return True
        try:
            return self._read_reply(process, None, ident) is not None
        except (OSError, ValueError):
            return False

    def _read_reply(self, process: subprocess.Popen, request_id: int | None, ident: tuple) -> dict | None:
        """The reply to request_id, or with None the ready line."""
        while True:
            raw = process.stdout.readline()
            if not raw:
                # A driver built before serve mode prints its usage and exits with code 2.
                try:
                    code = process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    code = None
                with self._lock:
                    if code == 2 and not self._ready and self._process is process:
                        self._unsupported.add(ident)
                return None
            try:
                reply = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(reply, dict):
                continue
            if reply.get("ready"):
                if reply.get("protocol") != PROTOCOL:
                    with self._lock:
                        self._unsupported.add(ident)
                    return None
                with self._lock:
                    if self._process is process:
                        self._ready = True
                        self._formats = frozenset(str(f) for f in reply.get("formats") or ("exr",))
                if request_id is None:
                    return reply
                continue
            if request_id is not None and reply.get("id") == request_id:
                return reply

    def _drain(self, process: subprocess.Popen) -> None:
        try:
            with process.stderr as stderr:
                for raw in iter(stderr.readline, b""):
                    self._stderr.append(raw.decode("utf-8", "replace").rstrip())
        except (OSError, ValueError):
            pass

    def cancel(self) -> None:
        """Stop the request in flight; the process and its scene stay. Thread-safe."""
        with self._lock:
            process, request_id = self._process, self._current
        if process is None or request_id is None or process.poll() is not None:
            return
        try:
            with self._write_lock:
                process.stdin.write(f"cancel\t{request_id}\n".encode("ascii"))
                process.stdin.flush()
        except (OSError, ValueError):
            return
        timer = threading.Timer(CANCEL_GRACE_SEC, self._kill_if_stuck, args=(process, request_id))
        timer.daemon = True
        timer.start()

    def _kill_if_not_ready(self, process: subprocess.Popen, ident: tuple) -> None:
        with self._lock:
            stuck = self._process is process and not self._ready
            if stuck:  # the device does not come up: render per process from now on
                self._unsupported.add(ident)
        if stuck:
            self._kill(process)

    def _kill_if_stuck(self, process: subprocess.Popen, request_id: int) -> None:
        with self._lock:
            stuck = self._process is process and self._current == request_id
        if stuck:
            self._kill(process)

    def _stop_locked(self) -> subprocess.Popen | None:
        process, self._process, self._key, self._current = self._process, None, None, None
        if process is not None:
            try:
                process.kill()
            except OSError:
                pass
        return process

    def _kill(self, process: subprocess.Popen) -> None:
        with self._lock:
            if self._process is process:
                self._stop_locked()
        self._reap(process)

    @staticmethod
    def _reap(process: subprocess.Popen) -> None:
        try:
            process.kill()
        except OSError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        for stream in (process.stdin, process.stdout):
            try:
                stream.close()
            except (OSError, ValueError):
                pass

    def interrupt(self) -> None:
        """End the process (a running request returns None); the next render starts a new one."""
        with self._lock:
            process = self._process
        if process is not None:
            self._kill(process)

    def close(self) -> None:
        """End the process and the OIDN helper and remove the stage folder (Auto-IPR off, Frame
        Buffer closed)."""
        self.interrupt()
        self.denoiser.close()
        with self._lock:
            stage_dir, self._stage_dir = self._stage_dir, None
            self._fresh = True
            self._sampling_seed = None
        if stage_dir is not None:
            try:
                stage_dir.cleanup()
            except OSError:
                pass
