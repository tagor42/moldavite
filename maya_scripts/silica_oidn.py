"""A kept OIDN denoiser for the Frame Buffer's Cycles IPR refine pass.

KeptDenoiser loads the Cycles driver's OIDN library in a separate process. It keeps the device
and its last filter warm across refine passes. Preview requests use the RT filter, colour only,
HDR and balanced quality, trying a Metal device followed by the default device. The Frame Buffer
can display the raw preview if the helper fails, without loading OIDN into Maya.

Protocol, binary on stdin/stdout: the helper prints one JSON line, {"ready": true, "device": ...}
or {"ready": false, "error": ...} before it exits. Each request is a header struct "<4sIII"
(b"OIDN", width, height, OIDN quality: 5 balanced, 6 high) and width*height*3 float32 RGB, rows
top-down; each reply is a header "<4sII" (b"OIDN", status 0 ok or 1 error, size) and size bytes:
the denoised pixels or the error text. End of stdin ends the helper.

    python -I silica_oidn.py --serve /path/to/libOpenImageDenoise.2.dylib
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import threading
from pathlib import Path

MAGIC = b"OIDN"
REQUEST = struct.Struct("<4sIII")
REPLY = struct.Struct("<4sII")
QUALITY = {"balanced": 5, "high": 6}  # OIDN_QUALITY_BALANCED / _HIGH
MAX_PIXELS = 1 << 26
# A helper that has not created its device after this long is ended; so is one that has not
# answered a request after REQUEST_TIMEOUT_SEC.
READY_TIMEOUT_SEC = 30.0
REQUEST_TIMEOUT_SEC = 20.0
# Failures in a row after which the helper is not started again for its library.
MAX_FAILURES = 3


def library_for(install=None) -> Path | None:
    """The OIDN library beside the selected Cycles driver, if installed."""
    if install is None:
        if __package__:
            from .cycles_render import find_install
        else:
            from cycles_render import find_install
        install = find_install()
    if install is None:
        return None
    lib_dir = install.driver.parent / "lib"
    for name in ("libOpenImageDenoise.2.dylib", "libOpenImageDenoise.dylib"):
        library = lib_dir / name
        if library.is_file():
            return library
    return None


def _interpreter() -> str | None:
    """A Python for the helper (stdlib only): Maya's mayapy, else this one, else python3."""
    maya = os.environ.get("MAYA_LOCATION")
    if maya:
        mayapy = Path(maya) / "bin" / "mayapy"
        if mayapy.is_file() and os.access(mayapy, os.X_OK):
            return str(mayapy)
    if Path(sys.executable).name.lower().startswith(("python", "mayapy")):
        return sys.executable
    return shutil.which("python3")


class KeptDenoiser:
    """Thread-safe client of the helper. denoise() returns None on failure."""

    def __init__(self, python: str | None = None):
        self._python = python
        self._lock = threading.Lock()          # the process handle and the counters
        self._request_lock = threading.Lock()  # one request at a time on the pipes
        self._process: subprocess.Popen | None = None
        self._starting: subprocess.Popen | None = None  # a helper waiting for its device
        self._closes = 0                       # close() count: work started before one is dropped
        self._library: Path | None = None
        self._failures: dict[Path, int] = {}
        self._warm: tuple | None = None        # (library, width, height, quality) of the last image
        self._warned = False
        self.device = ""

    def running(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def warn_unavailable(self) -> None:
        with self._lock:
            if self._warned:
                return
            self._warned = True
        print("[Moldavite] Cycles OIDN could not denoise the preview; showing the raw render.")

    def denoise(self, rgb, quality: str = "balanced", *, library: Path | None, _since: int | None = None):
        """OIDN-denoised (H, W, 3) float32 top-down HDR RGB, or None.

        (_since: prepare's warm-up, dropped when close() came after it was asked for.)"""
        if rgb is None or library is None or quality not in QUALITY:
            return None
        import numpy as np

        pixels = np.ascontiguousarray(rgb, dtype=np.float32)
        if pixels.ndim != 3 or pixels.shape[2] != 3 or not 0 < pixels.shape[0] * pixels.shape[1] <= MAX_PIXELS:
            return None
        height, width = pixels.shape[:2]
        with self._request_lock:
            with self._lock:
                closes = self._closes
            if _since is not None and _since != closes:
                return None
            process = self._ensure(library, closes)
            if process is None:
                return None
            payload = self._request(process, width, height, QUALITY[quality], pixels)
            if payload is None:
                self._fail(process, library, closes)
                return None
            with self._lock:
                if self._closes == closes:
                    self._failures.pop(library, None)
                    self._warm = (library, width, height, quality)
        return np.frombuffer(payload, dtype=np.float32).reshape(height, width, 3)

    def prepare(self, width: int, height: int, quality: str = "balanced", *,
                library: Path | None) -> threading.Thread | None:
        """Start the helper and set up its filter for this size in the background (returns at
        once, with the warm-up thread when it starts one): the first refine pass then finds OIDN
        warm. close() drops a warm-up that has not started its helper yet."""
        with self._lock:
            if library is None or self._warm == (library, width, height, quality) and self._alive_locked():
                return None
            if self._failures.get(library, 0) >= MAX_FAILURES:
                return None
            self._warm = (library, width, height, quality)  # one warm-up per size
            since = self._closes

        def warm():
            import numpy as np

            self.denoise(np.zeros((height, width, 3), np.float32), quality, library=library, _since=since)

        thread = threading.Thread(target=warm, name="silica-oidn-warm", daemon=True)
        thread.start()
        return thread

    def close(self) -> None:
        """End the helper, also one still starting (Auto-IPR off, Frame Buffer closed); a later
        request starts a new one. A request it interrupts returns None and counts no failure."""
        with self._lock:
            self._closes += 1
            processes = (self._process, self._starting)
            self._process = self._starting = self._warm = None
        for process in processes:
            if process is not None:
                self._reap(process)

    # -- helper process ---------------------------------------------------------------------

    def _alive_locked(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def _ensure(self, library: Path, closes: int) -> subprocess.Popen | None:
        with self._lock:
            if self._closes != closes:
                return None
            if self._alive_locked() and self._library == library:
                return self._process
            if self._failures.get(library, 0) >= MAX_FAILURES:
                return None
            old, self._process = self._process, None
        if old is not None:
            self._reap(old)
        python = self._python or _interpreter()
        if not python:
            return None
        try:
            process = subprocess.Popen(
                [python, "-I", str(Path(__file__).resolve()), "--serve", str(library)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )
        except OSError:
            self._count_failure(library)
            return None
        with self._lock:
            closed = self._closes != closes
            if not closed:
                self._starting = process
        if closed:
            self._reap(process)
            return None
        timer = threading.Timer(READY_TIMEOUT_SEC, self._kill_quietly, args=(process,))
        timer.daemon = True
        timer.start()
        ready = {}
        try:
            for line in iter(process.stdout.readline, b""):
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                if isinstance(message, dict) and "ready" in message:
                    ready = message
                    break
        except (OSError, ValueError):
            pass
        finally:
            timer.cancel()
        with self._lock:
            if self._starting is process:
                self._starting = None
            current = self._closes == closes
            if current and ready.get("ready"):
                self._process, self._library = process, library
                self.device = str(ready.get("device", ""))
        if not current or not ready.get("ready"):
            self._reap(process)
            if current:
                self._count_failure(library)
            return None
        return process

    def _request(self, process: subprocess.Popen, width: int, height: int, quality: int, pixels) -> bytes | None:
        size = width * height * 12
        timer = threading.Timer(REQUEST_TIMEOUT_SEC, self._kill_quietly, args=(process,))
        timer.daemon = True
        timer.start()
        try:
            process.stdin.write(REQUEST.pack(MAGIC, width, height, quality))
            process.stdin.write(memoryview(pixels).cast("B"))
            process.stdin.flush()
            head = process.stdout.read(REPLY.size)
            if len(head) != REPLY.size:
                return None
            magic, status, length = REPLY.unpack(head)
            if magic != MAGIC or length > size:
                return None
            payload = process.stdout.read(length)
            if len(payload) != length or status != 0 or length != size:
                return None  # an OIDN error: the text is in payload
            return payload
        except (OSError, ValueError):
            return None
        finally:
            timer.cancel()

    def _fail(self, process: subprocess.Popen, library: Path, closes: int) -> None:
        with self._lock:
            if self._process is process:
                self._process, self._warm = None, None
            if self._closes == closes:  # not a request close() ended
                self._failures[library] = self._failures.get(library, 0) + 1
        self._reap(process)

    def _count_failure(self, library: Path) -> None:
        with self._lock:
            self._failures[library] = self._failures.get(library, 0) + 1

    @staticmethod
    def _kill_quietly(process: subprocess.Popen) -> None:
        try:
            process.kill()
        except OSError:
            pass

    @classmethod
    def _reap(cls, process: subprocess.Popen) -> None:
        for stream in (process.stdin, process.stdout):
            try:
                stream.close()
            except (OSError, ValueError):
                pass
        cls._kill_quietly(process)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


# -- the helper (standard library only: it runs with python -I) --------------------------------

def _bind(library: str):
    import ctypes

    lib = ctypes.CDLL(library)
    vp, size = ctypes.c_void_p, ctypes.c_size_t
    signatures = {
        "oidnNewDevice": (vp, [ctypes.c_int]),
        "oidnCommitDevice": (None, [vp]),
        "oidnReleaseDevice": (None, [vp]),
        "oidnGetDeviceError": (ctypes.c_int, [vp, ctypes.POINTER(ctypes.c_char_p)]),
        "oidnNewBuffer": (vp, [vp, size]),
        "oidnReleaseBuffer": (None, [vp]),
        "oidnGetBufferData": (vp, [vp]),
        "oidnNewFilter": (vp, [vp, ctypes.c_char_p]),
        "oidnReleaseFilter": (None, [vp]),
        "oidnSetFilterImage": (None, [vp, ctypes.c_char_p, vp, ctypes.c_int, size, size, size, size, size]),
        "oidnSetFilterBool": (None, [vp, ctypes.c_char_p, ctypes.c_bool]),
        "oidnSetFilterInt": (None, [vp, ctypes.c_char_p, ctypes.c_int]),
        "oidnCommitFilter": (None, [vp]),
        "oidnExecuteFilter": (None, [vp]),
    }
    for name, (restype, argtypes) in signatures.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = restype, argtypes
    return lib


def serve(library: str) -> int:
    import ctypes

    out, inp = sys.stdout.buffer, sys.stdin.buffer

    def say(message: dict) -> None:
        out.write((json.dumps(message) + "\n").encode("utf-8"))
        out.flush()

    try:
        lib = _bind(library)
    except (OSError, AttributeError) as exc:
        say({"ready": False, "error": str(exc)})
        return 1

    def error(device) -> str:
        message = ctypes.c_char_p()
        code = lib.oidnGetDeviceError(device, ctypes.byref(message))
        if not code:
            return ""
        return (message.value or b"").decode("utf-8", "replace") or f"OIDN error {code}"

    device, kind = None, ""
    # Prefer Metal, then let OIDN choose a default device.
    for device_type, name in ((5, "metal"), (0, "default")):
        candidate = lib.oidnNewDevice(device_type)
        if not candidate:
            continue
        lib.oidnCommitDevice(candidate)
        if not error(candidate):
            device, kind = candidate, name
            break
        lib.oidnReleaseDevice(candidate)
    if device is None:
        say({"ready": False, "error": "no OIDN device"})
        return 1
    say({"ready": True, "device": kind, "pid": os.getpid()})

    current = None  # (key, filter, colour buffer, output buffer)

    def release(entry) -> None:
        if entry is not None:
            lib.oidnReleaseFilter(entry[1])
            lib.oidnReleaseBuffer(entry[2])
            lib.oidnReleaseBuffer(entry[3])

    def answer(status: int, payload) -> None:
        out.write(REPLY.pack(MAGIC, status, len(payload)))
        out.write(payload)
        out.flush()

    def read_into(view: memoryview) -> bool:
        filled = 0
        while filled < len(view):
            count = inp.readinto(view[filled:])
            if not count:
                return False
            filled += count
        return True

    while True:
        head = inp.read(REQUEST.size)
        if len(head) != REQUEST.size:
            return 0
        magic, width, height, quality = REQUEST.unpack(head)
        if magic != MAGIC or not 0 < width * height <= MAX_PIXELS:
            return 2
        size = width * height * 12
        key = (width, height, quality)
        failure = ""
        if current is None or current[0] != key:
            release(current)
            current = None
            colour, output = lib.oidnNewBuffer(device, size), lib.oidnNewBuffer(device, size)
            filt = lib.oidnNewFilter(device, b"RT")
            if colour and output and filt:
                lib.oidnSetFilterImage(filt, b"color", colour, 3, width, height, 0, 0, 0)  # OIDN_FORMAT_FLOAT3
                lib.oidnSetFilterImage(filt, b"output", output, 3, width, height, 0, 0, 0)
                lib.oidnSetFilterBool(filt, b"hdr", True)
                lib.oidnSetFilterInt(filt, b"quality", quality)
                lib.oidnCommitFilter(filt)
                failure = error(device)
            else:
                failure = error(device) or "could not create the OIDN filter"
            if not failure:
                current = (key, filt, colour, output)
            else:
                if filt:
                    lib.oidnReleaseFilter(filt)
                for buffer in (colour, output):
                    if buffer:
                        lib.oidnReleaseBuffer(buffer)
        if current is None:
            if not read_into(memoryview(bytearray(size))):
                return 0
            answer(1, failure.encode("utf-8"))
            continue
        colour_data = (ctypes.c_char * size).from_address(lib.oidnGetBufferData(current[2]))
        if not read_into(memoryview(colour_data).cast("B")):
            return 0
        lib.oidnExecuteFilter(current[1])
        failure = error(device)
        if failure:
            answer(1, failure.encode("utf-8"))
            continue
        answer(0, memoryview((ctypes.c_char * size).from_address(lib.oidnGetBufferData(current[3]))).cast("B"))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--serve":
        sys.exit(serve(sys.argv[2]))
    sys.stderr.write(__doc__)
    sys.exit(2)
