"""Cycles IPR helper lifecycle and bit-exact parity with a direct OIDN call."""

import ctypes
import os
import signal
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
import cycles_render  # noqa: E402
import silica_oidn  # noqa: E402
from silica_oidn import KeptDenoiser  # noqa: E402

LIBRARY = silica_oidn.library_for()


def noisy(height=36, width=64, seed=7):
    """An HDR image with noise and a few bright pixels (OIDN's autoexposure sees a real range)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    base = np.stack([x / width, y / height, 0.25 + 0.0 * x], axis=-1)
    image = base * rng.gamma(1.0, 1.0, (height, width, 3)).astype(np.float32)
    image[height // 3, width // 4] = 40.0
    return image.astype(np.float32)


class LibraryTests(unittest.TestCase):
    def test_library_is_from_the_selected_cycles_install(self):
        with TemporaryDirectory() as tmp:
            install = cycles_render.CyclesInstall.at(tmp)
            install.hydra_plugins.mkdir(parents=True)
            install.driver.touch(mode=0o755)
            lib_dir = install.driver.parent / "lib"
            lib_dir.mkdir()
            with mock.patch.dict(os.environ, {cycles_render.CYCLES_DIR_ENV: tmp}):
                self.assertIsNone(silica_oidn.library_for())
                plain = lib_dir / "libOpenImageDenoise.dylib"
                plain.touch()
                self.assertEqual(silica_oidn.library_for(), plain)
                versioned = lib_dir / "libOpenImageDenoise.2.dylib"
                versioned.touch()
                self.assertEqual(silica_oidn.library_for(), versioned)

    def test_broken_library_gives_none_and_is_given_up(self):
        with TemporaryDirectory() as tmp:
            library = Path(tmp) / "libOpenImageDenoise.2.dylib"
            library.write_text("not a library")
            denoiser = KeptDenoiser(python=sys.executable)
            try:
                for _ in range(silica_oidn.MAX_FAILURES + 2):
                    self.assertIsNone(denoiser.denoise(noisy(), library=library))
                self.assertFalse(denoiser.running())
                self.assertEqual(denoiser._failures[library], silica_oidn.MAX_FAILURES)
            finally:
                denoiser.close()

    def test_bad_input_is_refused(self):
        denoiser = KeptDenoiser()
        self.assertIsNone(denoiser.denoise(np.zeros((4, 4), np.float32), library=Path("/nonexistent")))
        self.assertIsNone(denoiser.denoise(noisy(), "ultra", library=Path("/nonexistent")))
        self.assertIsNone(denoiser.denoise(noisy(), library=None))
        self.assertFalse(denoiser.running())


@unittest.skipUnless(LIBRARY, "the Cycles OIDN library is not installed")
class KeptDenoiserTests(unittest.TestCase):
    def setUp(self):
        self.denoiser = KeptDenoiser(python=sys.executable)

    def tearDown(self):
        self.denoiser.close()

    def direct(self, image, quality="balanced"):
        lib = silica_oidn._bind(str(LIBRARY))
        device = lib.oidnNewDevice(5 if self.denoiser.device == "metal" else 0)
        self.assertTrue(device)
        colour = output = filt = None
        try:
            lib.oidnCommitDevice(device)
            colour = lib.oidnNewBuffer(device, image.nbytes)
            output = lib.oidnNewBuffer(device, image.nbytes)
            filt = lib.oidnNewFilter(device, b"RT")
            self.assertTrue(colour and output and filt)
            height, width = image.shape[:2]
            ctypes.memmove(lib.oidnGetBufferData(colour), image.ctypes.data, image.nbytes)
            for name, buffer in ((b"color", colour), (b"output", output)):
                lib.oidnSetFilterImage(filt, name, buffer, 3, width, height, 0, 0, 0)
            lib.oidnSetFilterBool(filt, b"hdr", True)
            lib.oidnSetFilterInt(filt, b"quality", {"balanced": 5, "high": 6}[quality])
            lib.oidnCommitFilter(filt)
            lib.oidnExecuteFilter(filt)
            error = ctypes.c_char_p()
            self.assertEqual(lib.oidnGetDeviceError(device, ctypes.byref(error)), 0, error.value)
            pixels = ctypes.string_at(lib.oidnGetBufferData(output), image.nbytes)
            return np.frombuffer(pixels, dtype=np.float32).reshape(image.shape)
        finally:
            if filt:
                lib.oidnReleaseFilter(filt)
            for buffer in (colour, output):
                if buffer:
                    lib.oidnReleaseBuffer(buffer)
            lib.oidnReleaseDevice(device)

    def assert_same_bits(self, actual, expected):
        self.assertIsNotNone(actual)
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

    def test_same_pixels_as_direct_oidn(self):
        image = noisy()
        warm = self.denoiser.prepare(image.shape[1], image.shape[0], library=LIBRARY)  # a black image
        warm.join(30)
        self.assertTrue(self.denoiser.running())
        self.assertIsNone(self.denoiser.prepare(image.shape[1], image.shape[0], library=LIBRARY))  # warm
        first = self.denoiser.denoise(image, library=LIBRARY)
        self.assertIsNotNone(first)
        reference = self.direct(image)
        self.assertFalse(np.array_equal(reference, image))  # it did denoise
        self.assert_same_bits(first, reference)
        self.assert_same_bits(self.denoiser.denoise(image, library=LIBRARY), reference)
        small = np.ascontiguousarray(image[:20, :30])
        self.assert_same_bits(self.denoiser.denoise(small, library=LIBRARY), self.direct(small))
        self.assert_same_bits(self.denoiser.denoise(image, "high", library=LIBRARY), self.direct(image, "high"))
        self.assert_same_bits(self.denoiser.denoise(image, library=LIBRARY), reference)

    def test_one_process_kept_and_restarted_after_a_kill(self):
        image = noisy()
        self.assertIsNotNone(self.denoiser.denoise(image, library=LIBRARY))
        pid = self.denoiser._process.pid
        t = time.perf_counter()
        for _ in range(3):
            self.assertIsNotNone(self.denoiser.denoise(image, library=LIBRARY))
        self.assertLess((time.perf_counter() - t) / 3, 0.1)  # warm: no device or network set-up
        self.assertEqual(self.denoiser._process.pid, pid)
        os.kill(pid, signal.SIGKILL)
        self.denoiser._process.wait(5)
        again = self.denoiser.denoise(image, library=LIBRARY)  # a new helper
        self.assert_same_bits(again, self.direct(image))
        self.assertNotEqual(self.denoiser._process.pid, pid)
        self.denoiser.close()
        self.assertFalse(self.denoiser.running())

    def test_close_during_a_warm_up_leaves_no_helper(self):
        with TemporaryDirectory() as tmp:
            slow = Path(tmp) / "slow-python"  # a helper whose device takes a second to come up
            slow.write_text(f'#!/bin/sh\nsleep 1\nexec "{sys.executable}" "$@"\n')
            slow.chmod(0o755)
            started = []
            popen = silica_oidn.subprocess.Popen

            def record(*args, **kwargs):
                started.append(popen(*args, **kwargs))
                return started[-1]

            denoiser = KeptDenoiser(python=str(slow))
            silica_oidn.subprocess.Popen = record
            try:
                warm = denoiser.prepare(64, 36, library=LIBRARY)
                deadline = time.monotonic() + 5
                while not started and time.monotonic() < deadline:
                    time.sleep(0.01)
                denoiser.close()  # Auto-IPR off while the helper starts
                warm.join(10)
                late = denoiser.prepare(32, 18, library=LIBRARY)  # asked for before the next close
                denoiser.close()
                late.join(10)
            finally:
                silica_oidn.subprocess.Popen = popen
                denoiser.close()
            self.assertFalse(warm.is_alive() or late.is_alive())
            self.assertTrue(started)
            self.assertTrue(all(process.poll() is not None for process in started))
            self.assertFalse(denoiser.running())
            self.assertEqual(denoiser._failures, {})  # ended by close(), not failed


if __name__ == "__main__":
    unittest.main()
