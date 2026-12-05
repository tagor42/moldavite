"""Unit tests for the parsing and fitting helpers in benchmark_core_engines.py."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import benchmark_core_engines as bench  # noqa: E402


class ParseTest(unittest.TestCase):
    def test_times(self):
        self.assertAlmostEqual(bench.parse_hms("0:01.924"), 1.924)
        self.assertAlmostEqual(bench.parse_hms("00:01:02.5"), 62.5)
        self.assertAlmostEqual(bench.arnold_seconds("00:00:02  214MB | render done in 1:02.250\n"), 62.25)
        self.assertIsNone(bench.arnold_seconds("nothing here"))


class FitTest(unittest.TestCase):
    def test_sigma2_removes_reference_noise(self):
        sigma2, ref = 0.36, 256
        errors = {n: math.sqrt(sigma2 * (1 / n + 1 / ref)) for n in (4, 16, 64)}
        self.assertAlmostEqual(bench.fit_sigma2(errors, ref), sigma2, places=9)

    def test_time_fit_and_summary(self):
        times = {n: 0.5 + 0.02 * n for n in (4, 16, 64, 256)}
        t0, k = bench.fit_time(times)
        self.assertAlmostEqual(t0, 0.5)
        self.assertAlmostEqual(k, 0.02)
        errors = {n: math.sqrt(0.25 * (1 / n + 1 / 256)) for n in (4, 16, 64)}
        summary = bench.summarize(errors, times, 256)
        self.assertAlmostEqual(summary["spp_to_5pct"], 0.25 / 0.0025)
        self.assertAlmostEqual(summary["seconds_to_5pct"], 0.5 + 0.02 * 100)
        self.assertAlmostEqual(summary["efficiency"], 1 / (0.25 * 0.02))


class EqualErrorTest(unittest.TestCase):
    def test_interpolation_and_speedup(self):
        engines = {
            "arnold": {"errors": {"4": 0.2, "16": 0.1, "64": 0.05}, "seconds": {"4": 4, "16": 16, "64": 64, "256": 256}},
            "fast": {"errors": {"4": 0.2, "16": 0.1, "64": 0.05}, "seconds": {"4": 1, "16": 2, "64": 4, "256": 9}},
        }
        result = bench.equal_error(engines)
        self.assertAlmostEqual(result["target_error"], 0.05)
        self.assertAlmostEqual(result["seconds"]["arnold"], 64)
        self.assertAlmostEqual(result["speedup_vs_arnold"]["fast"], 16)
        self.assertAlmostEqual(bench.seconds_at_error({4: 0.2, 16: 0.1}, {4: 4, 16: 16}, 0.1414213562), 8, places=5)
        self.assertIsNone(bench.seconds_at_error({4: 0.2, 16: 0.1}, {4: 4, 16: 16}, 0.01))


if __name__ == "__main__":
    unittest.main()
