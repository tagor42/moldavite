"""Pure-Python unit tests for tests/scoreboard.py and tests/bench/shots.json (P0.1 + P0.2)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import scoreboard  # noqa: E402


class ScoreboardTests(unittest.TestCase):
    def test_shots_json_contains_all_six_benchmark_shots(self):
        shots = scoreboard.load_shots()
        self.assertEqual(sorted(shots.keys()), ["S1", "S2", "S3", "S4", "S5", "S6"])
        self.assertTrue(shots["S1"]["motion_blur"])
        self.assertEqual(shots["S1"]["end_frame"], 48)
        self.assertEqual(shots["S6"]["builder"], "embergen_fire_vdb")

    def test_smoke_selection_overrides_size_and_frame_range(self):
        shots = scoreboard.load_shots()
        smoke = scoreboard.select_shots(shots, smoke=True)
        self.assertEqual(len(smoke), 2)
        for s in smoke:
            self.assertEqual((s["width"], s["height"]), (160, 90))
            self.assertEqual(s["end_frame"] - s["start_frame"] + 1, 2)
            self.assertEqual(s["spp"], 4)

    def test_extract_phases_normalizes_driver_stats(self):
        stats = {
            "phases": {
                "plugins": 0.1,
                "session": 0.2,
                "load": 0.5,
                "sync": 0.4,
                "setup": 0.6,
                "bvh": 0.3,
                "path_trace": 4.0,
                "denoise": 0.5,
                "output": 0.1,
            }
        }
        ph = scoreboard.extract_phases(1.0, stats, 7.7, main_thread_blocked_s=1.0)
        self.assertAlmostEqual(ph["export"], 1.0, places=4)
        self.assertAlmostEqual(ph["load_sync"], 0.9, places=4)
        self.assertAlmostEqual(ph["bvh"], 0.3, places=4)
        self.assertAlmostEqual(ph["kernel_texture_setup"], 0.6, places=4)
        self.assertAlmostEqual(ph["path_trace"], 4.0, places=4)
        self.assertAlmostEqual(ph["denoise"], 0.5, places=4)
        self.assertAlmostEqual(ph["write"], 0.1, places=4)
        self.assertAlmostEqual(ph["time_to_first_pixel"], 3.1, places=4)
        self.assertAlmostEqual(ph["total"], 7.7, places=4)

    def test_validate_frame_pixels_flags_black_nan_magenta_and_wrong_size(self):
        import numpy as np

        ok = np.linspace(0.05, 0.8, 16 * 16 * 3, dtype=np.float32).reshape(16, 16, 3)
        self.assertEqual(scoreboard.validate_frame_pixels(ok, (16, 16)), [])

        black = np.zeros((16, 16, 3), dtype=np.float32)
        self.assertIn("all_black", scoreboard.validate_frame_pixels(black, (16, 16)))

        nan_img = ok.copy()
        nan_img[0, 0, 0] = np.nan
        self.assertIn("nan_or_inf", scoreboard.validate_frame_pixels(nan_img, (16, 16)))

        mag = np.zeros((16, 16, 3), dtype=np.float32)
        mag[..., 0] = 1.0
        mag[..., 2] = 1.0
        flags = scoreboard.validate_frame_pixels(mag, (16, 16))
        self.assertTrue(any(f.startswith("magenta_fallback:") for f in flags), flags)
        self.assertTrue(any(f.startswith("wrong_size:") for f in scoreboard.validate_frame_pixels(ok, (32, 16))))

    def test_quality_and_temporal_flicker(self):
        import numpy as np

        ref = np.full((16, 16, 3), 0.25, dtype=np.float32)
        ref[:4, :, :] = 0.0
        ref[4:8, :, :] = 0.05
        ref[8:12, :, :] = 0.8
        img = ref * 0.9
        q = scoreboard.compute_quality_vs_ref(img, ref)
        self.assertGreater(q["mae"], 0.0)
        self.assertAlmostEqual(q["buckets"]["mid"]["ratio"], 0.9, places=3)
        self.assertAlmostEqual(q["buckets"]["high"]["ratio"], 0.9, places=3)

        self.assertAlmostEqual(scoreboard.compute_temporal_flicker([ref, ref]), 0.0, places=6)
        noisy = ref + 0.05
        self.assertGreater(scoreboard.compute_temporal_flicker([ref, noisy]), 0.04)

    def test_compare_runs_flags_time_and_mae_regressions(self):
        old = {
            "shots": {
                "S1": {"still": {"phases": {"total": 10.0}, "quality": {"mae": 0.010}}},
                "S2": {"still": {"phases": {"total": 10.0}, "quality": {"mae": 0.010}}},
            }
        }
        new = {
            "shots": {
                "S1": {"still": {"phases": {"total": 10.8}, "quality": {"mae": 0.010}}},
                "S2": {"still": {"phases": {"total": 10.1}, "quality": {"mae": 0.0105}}},
            }
        }
        diff = scoreboard.compare_runs(old, new)
        self.assertTrue(diff["has_regressions"])
        self.assertEqual(len(diff["regressions"]), 2)
        md = scoreboard.format_compare_markdown(diff)
        self.assertIn("TIME_REGRESSION(+8.0%)", md)
        self.assertIn("MAE_REGRESSION(+5.0%)", md)

        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "old.json"
            p2 = Path(tmp) / "new.json"
            p1.write_text(json.dumps(old))
            p2.write_text(json.dumps(new))
            self.assertEqual(scoreboard.main(["--compare", str(p1), str(p2), "--fail-on-regression"]), 1)
            self.assertEqual(scoreboard.main(["--compare", str(p1), str(p1), "--fail-on-regression"]), 0)


if __name__ == "__main__":
    unittest.main()
