"""Track R Stage R0 measurement harness unit tests (tests/test_r0_harness.py).

Verifies all 6 Track R0 metrics and gates in sandbox without requiring Metal or GUI Maya:
1. refresh p50/p90
2. edit-to-pixel latency p50/p90
3. syncs per frame
4. process memory footprint fields (macOS phys_footprint: unified CPU+GPU)
5. post-settle static-camera temporal stability
6. estimator bias test: tests/test_estimator_bias.py (Welch t per tile on undenoised seeds, tests/bias_test.py)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import analyze_cycles_viewport as acv
import scoreboard as sb


class R0HarnessMetricsTests(unittest.TestCase):
    def test_percentile_p50_and_p90(self):
        self.assertIsNone(acv.percentile([], 50.0))
        self.assertEqual(acv.percentile([12.5], 90.0), 12.5)
        vals = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
        self.assertAlmostEqual(acv.percentile(vals, 50.0), 55.0, places=4)
        self.assertAlmostEqual(acv.percentile(vals, 90.0), 91.0, places=4)

    def test_temporal_stability_detects_static_vs_flicker(self):
        import numpy as np

        base = np.full((32, 32, 3), 0.4, dtype=np.float64)
        stable = acv.compute_temporal_stability([base, base.copy(), base.copy()])
        self.assertIsNotNone(stable)
        self.assertEqual(stable["frame_pairs"], 2)
        self.assertEqual(stable["mean_mae"], 0.0)
        self.assertEqual(stable["max_luma_diff"], 0.0)

        flicker_a = base.copy()
        flicker_b = np.full((32, 32, 3), 0.5, dtype=np.float64)
        noisy = acv.compute_temporal_stability([flicker_a, flicker_b, flicker_a])
        self.assertGreater(noisy["mean_mae"], 0.09)
        self.assertGreater(noisy["p90_mae"], 0.09)

    def test_temporal_stability_16_static_frames_excludes_first_settled_frame(self):
        import numpy as np

        base = np.full((16, 16, 3), 0.4, dtype=np.float64)
        settled = np.full((16, 16, 3), 0.9, dtype=np.float64)  # first settled frame, still different
        frames = [settled] + [base + (0.001 if i % 2 else 0.0) for i in range(16)]  # 1 + 16 static frames
        with_first = acv.compute_temporal_stability(frames)
        self.assertEqual(with_first["frame_pairs"], 16)
        self.assertGreater(with_first["max_mae"], 0.4)  # the settled -> first static jump
        stable = acv.compute_temporal_stability(frames, skip_first=1)
        self.assertEqual(stable["frames_used"], 16)
        self.assertEqual(stable["frame_pairs"], 15)
        self.assertAlmostEqual(stable["mean_mae"], 0.001, places=6)
        self.assertAlmostEqual(stable["p90_mae"], 0.001, places=6)
        self.assertAlmostEqual(stable["max_mae"], 0.001, places=6)
        self.assertIsNone(acv.compute_temporal_stability(frames[:2], skip_first=1))

    def test_summarise_and_check_viewport_nav_all_r0_fields(self):
        record = {
            "scene": "golden_materials",
            "requested_modes": ["oidn_1x", "metalfx_1.5x"],
            "new_errors": 0,
            "modes": {
                "oidn_1x": {
                    "denoiser": "oidn",
                    "upscale": 1.0,
                    "steps": [
                        {"step": i, "phase": "orbit", "refresh_ms": 15.0 + i, "syncs_in_window": 1}
                        for i in range(10)
                    ],
                    "nav_probes": [{"probe": i, "edit_to_image_ms": 10.0 + i, "edit_to_pixel_ms": 18.0 + i} for i in range(8)],
                    "nav_metrics": {"syncs_per_image_p50": 3.0, "syncs_per_image_p90": 5.0, "d2h_per_image_p50": 1.0,
                                    "d2h_per_image_p90": 2.0, "nav_images_per_s": 0.0, "nav_fresh_images_per_s": 0.0,
                                    "nav_max_image_gap_ms": 380.0},
                    "stop_status": "ok",
                    "stop_converge_s": 0.8,
                    "stop_hf_energy": 0.02,
                    "motion_grain_mae": 0.01,
                    "edge_ghost_mae": 0.005,
                    "process_footprint_mb": {"before_mb": 1200.0, "motion_peak_mb": 1280.0, "after_mb": 1240.0, "delta_mb": 40.0},
                    "temporal_stability": {"frame_pairs": 3, "mean_mae": 0.0002, "p90_mae": 0.0003, "max_mae": 0.0003},
                    "bias_test": {"passed": True, "tile_rel_err_p90": 0.005, "p90_threshold": 0.015},
                },
                "metalfx_1.5x": {
                    "denoiser": "metalfx",
                    "upscale": 1.5,
                    "steps": [
                        {"step": i, "phase": "orbit", "refresh_ms": 10.0 + i * 0.5, "syncs_in_window": 1}
                        for i in range(10)
                    ],
                    "nav_probes": [{"probe": i, "edit_to_image_ms": 8.0 + i, "edit_to_pixel_ms": 12.0 + i} for i in range(8)],
                    "nav_metrics": {"syncs_per_image_p50": 2.0, "syncs_per_image_p90": 4.0, "d2h_per_image_p50": 1.0,
                                    "d2h_per_image_p90": 1.0, "nav_images_per_s": 30.0, "nav_fresh_images_per_s": 28.0,
                                    "nav_max_image_gap_ms": 60.0},
                    "stop_status": "ok",
                    "stop_converge_s": 0.6,
                    "stop_hf_energy": 0.018,
                    "motion_grain_mae": 0.008,
                    "edge_ghost_mae": 0.004,
                    "process_footprint_mb": {"before_mb": 1240.0, "motion_peak_mb": 1310.0, "after_mb": 1260.0, "delta_mb": 20.0},
                    "temporal_stability": {"frame_pairs": 3, "mean_mae": 0.0001, "p90_mae": 0.0002, "max_mae": 0.0002},
                    "bias_test": {"passed": True, "tile_rel_err_p90": 0.006, "p90_threshold": 0.015},
                },
            },
        }
        summary = acv.summarise_viewport_nav(record)
        self.assertEqual(len(summary["rows"]), 2)
        r0 = summary["rows"][0]
        self.assertEqual(r0["mode"], "oidn_1x")
        self.assertIsNotNone(r0["refresh_ms_p50"])
        self.assertIsNotNone(r0["refresh_ms_p90"])
        self.assertIsNotNone(r0["edit_to_pixel_ms_p50"])
        self.assertIsNotNone(r0["edit_to_pixel_ms_p90"])
        self.assertEqual(r0["syncs_per_image_p50"], 3.0)
        self.assertEqual(r0["d2h_per_image_p50"], 1.0)
        self.assertEqual(r0["nav_max_image_gap_ms"], 380.0)
        self.assertEqual(r0["e2p_timeouts"], 0)
        self.assertEqual(r0["edit_to_image_ms_p50"], 13.5)
        self.assertEqual(r0["process_footprint_delta_mb"], 40.0)
        self.assertEqual(r0["temporal_stability"]["mean_mae"], 0.0002)

        checks = acv.evaluate_viewport_nav_checks(record)
        self.assertTrue(all(checks.values()), checks)

    def _image(self, wall, syncs=3, reset_gen=5, d2h=2, kind="update"):
        return {"wall": wall, "kind": kind, "sample": 1, "copy_ms": 1.0, "syncs": syncs, "d2h": d2h,
                "reset_gen": reset_gen}

    def test_nav_step_syncs_in_window_sums_the_image_lines_syncs(self):
        images = [self._image(10.00, syncs=4, d2h=1), self._image(10.05, syncs=3, d2h=2)]
        draws = [{"wall": 10.01, "kind": "draw", "reset_req": 5}]  # draw lines are not counted
        got = acv.nav_step_log_metrics(images, draws, [10.02], edit_wall=9.99, gen_floor=4)
        self.assertEqual(got["syncs_in_window"], 7)
        self.assertEqual(got["d2h_in_window"], 3)
        # No fallback: without the field there is no value, not a draw count.
        old = [{"wall": 10.0, "kind": "update", "sample": 1, "copy_ms": 1.0}]
        got_old = acv.nav_step_log_metrics(old, draws, [10.02], edit_wall=9.99, gen_floor=4)
        self.assertIsNone(got_old["syncs_in_window"])
        self.assertIsNone(got_old["d2h_in_window"])
        self.assertIsNone(got_old["edit_to_pixel_ms"])
        # No image line in the window: None, not 0.
        self.assertIsNone(acv.nav_step_log_metrics([], draws, [10.02], edit_wall=9.99, gen_floor=4)["syncs_in_window"])
        # One line without the field makes the sum unknown.
        mixed = [self._image(10.0), {"wall": 10.1, "kind": "update"}]
        self.assertIsNone(acv.nav_step_log_metrics(mixed, [], [], edit_wall=9.99, gen_floor=4)["syncs_in_window"])

    def test_nav_step_edit_to_pixel_uses_first_image_with_newer_reset_gen(self):
        edit = 100.000
        # An old-generation image (rendered before the edit's reset was taken) arrives first, then the
        # image of generation 8 = the first one containing the edit, then a later one of generation 8.
        images = [self._image(100.010, reset_gen=7), self._image(100.040, reset_gen=8), self._image(100.070, reset_gen=8)]
        draws = [{"wall": 100.005, "kind": "draw", "reset_req": 8}, {"wall": 100.045, "kind": "draw", "reset_req": 8}]
        posts = [100.012, 100.050, 100.075]
        got = acv.nav_step_log_metrics(images, draws, posts, edit_wall=edit, gen_floor=7)
        self.assertEqual(got["edit_reset_gen"], 8)
        # first post at or after the generation-8 image line (100.040): 100.050
        self.assertAlmostEqual(got["edit_to_pixel_ms"], 50.0, places=1)
        # Without host callbacks the first draw line at or after the image stands in.
        no_posts = acv.nav_step_log_metrics(images, draws, [], edit_wall=edit, gen_floor=7)
        self.assertAlmostEqual(no_posts["edit_to_pixel_ms"], 45.0, places=1)
        # Every image is old: None. The image arrives but no callback follows it: None.
        old_only = acv.nav_step_log_metrics(images[:1], draws, posts, edit_wall=edit, gen_floor=7)
        self.assertIsNone(old_only["edit_to_pixel_ms"])
        self.assertIsNone(old_only["edit_reset_gen"])
        late = acv.nav_step_log_metrics(images, [], [100.012], edit_wall=edit, gen_floor=7)
        self.assertIsNone(late["edit_to_pixel_ms"])

    def test_nav_reset_gen_floor_from_log_lines_before_the_edit(self):
        images = [self._image(9.0, reset_gen=3), self._image(11.0, reset_gen=9)]
        draws = [{"wall": 9.5, "kind": "draw", "reset_req": 4}, {"wall": 10.5, "kind": "draw", "reset_req": 6}]
        self.assertEqual(acv.nav_reset_gen_floor(images, draws, 10.0), 4)
        self.assertEqual(acv.nav_reset_gen_floor(images, draws, 12.0), 9)
        self.assertEqual(acv.nav_reset_gen_floor([], [], 10.0), 0)
        self.assertEqual(acv.nav_reset_gen_floor([{"wall": 1.0}], [{"wall": 1.0, "kind": "draw"}], 10.0), 0)
        # A late image of the previous edit (generation 6, requested by the previous draw) does not
        # count as the new edit's image: the floor already holds the draw's request.
        late_prev = self._image(10.02, reset_gen=6)
        floor = acv.nav_reset_gen_floor(images[:1], draws, 10.52)
        self.assertEqual(floor, 6)
        got = acv.nav_step_log_metrics([late_prev], [], [10.03], edit_wall=10.0, gen_floor=floor)
        self.assertIsNone(got["edit_to_pixel_ms"])

    def test_viewport_nav_missing_probe_metrics_fail_not_none(self):
        steps = [{"step": i, "phase": "orbit", "refresh_ms": 12.0 + i, "syncs_in_window": None, "d2h_in_window": None} for i in range(4)]
        record = {
            "scene": "s", "requested_modes": ["oidn_1x"], "new_errors": 0,
            "modes": {"oidn_1x": {
                "denoiser": "oidn", "upscale": 1.0, "steps": steps, "stop_status": "ok", "stop_converge_s": 0.5,
                "stop_hf_energy": 0.02, "motion_grain_mae": 0.01, "temporal_stability": None, "bias_test": None}},
        }
        checks = self.acv_checks(record)
        # Probe-based checks are False (never None) when the probes / per-image counts are missing.
        self.assertIs(checks["edit_to_pixel_recorded"], False)
        self.assertIs(checks["syncs_per_image_recorded"], False)
        self.assertIsNone(checks["temporal_stability_recorded"])  # unchanged optional metric
        row = acv.summarise_viewport_nav(record)["rows"][0]
        self.assertIsNone(row["edit_to_pixel_ms_p50"])
        self.assertIsNone(row["syncs_per_image_p50"])
        self.assertEqual(row["e2p_timeouts"], 0)
        self.assertIsNone(row["process_footprint_after_mb"])
        # A failed non-optional check still fails.
        record["modes"]["oidn_1x"]["stop_status"] = "timeout"
        self.assertFalse(self.acv_checks(record)["stop_converged"])
        record["modes"]["oidn_1x"]["stop_status"] = "ok"
        record["new_errors"] = 1
        self.assertFalse(self.acv_checks(record)["no_new_errors"])

    def acv_checks(self, record):
        return acv.evaluate_viewport_nav_checks(record)

    def test_scorer_main_exit_code_ignores_none_but_not_false(self):
        import json
        import tempfile

        def results(checks):
            return {"ran": ["viewport_nav"], "errors": [], "viewport_nav_checks": checks,
                    "viewport_nav": {"scene": "s", "requested_modes": [], "modes": {}}}

        cases = [
            ({"all_modes_ran": True, "edit_to_pixel_recorded": None, "syncs_per_frame_recorded": None,
              "temporal_stability_recorded": None, "no_new_errors": True}, 0),
            ({"all_modes_ran": True, "edit_to_pixel_recorded": None, "stop_converged": False}, 1),
        ]
        for checks, expected in cases:
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp) / "vpnav"
                folder.mkdir()
                (folder / "results.json").write_text(json.dumps(results(checks)))
                self.assertEqual(acv.main([str(folder)]), expected, checks)

    def test_scoreboard_compare_viewport_nav_flags_latency_and_bias_regressions(self):
        old_s = {
            "viewport_nav": {
                "rows": [
                    {
                        "mode": "metalfx_1.5x",
                        "refresh_ms_p50": 12.0,
                        "refresh_ms_p90": 16.0,
                        "edit_to_pixel_ms_p50": 15.0,
                        "edit_to_pixel_ms_p90": 20.0,
                        "syncs_per_frame_mean": 1.0,
                        "process_footprint_after_mb": 1200.0,
                        "temporal_stability": {"mean_mae": 0.0002},
                        "bias_test": {"passed": True},
                    }
                ]
            }
        }
        new_s = {
            "viewport_nav": {
                "rows": [
                    {
                        "mode": "metalfx_1.5x",
                        "refresh_ms_p50": 15.0,  # +25% regression
                        "refresh_ms_p90": 21.0,  # +31% regression
                        "edit_to_pixel_ms_p50": 15.2,
                        "edit_to_pixel_ms_p90": 20.5,
                        "syncs_per_frame_mean": 2.0,
                        "process_footprint_after_mb": 1400.0,
                        "temporal_stability": {"mean_mae": 0.0002},
                        "bias_test": {"passed": False},
                    }
                ]
            }
        }
        diff = sb.compare_viewport_nav_runs(old_s, new_s)
        self.assertTrue(diff["has_regressions"])
        flags = diff["rows"][0]["flags"]
        self.assertTrue(any("REFRESH_P50_REGRESSION" in f for f in flags), flags)
        self.assertIn("BIAS_TEST_FAILED", flags)
        md = sb.format_nav_compare_markdown(diff)
        self.assertIn("metalfx_1.5x", md)
        self.assertIn("FAIL", md)


if __name__ == "__main__":
    unittest.main()

    def test_nav_per_image_counts_p50_p90_not_sums(self):
        images = [self._image(10.0 + i * 0.01, syncs=s, d2h=d) for i, (s, d) in enumerate([(1, 1), (2, 1), (3, 2), (4, 2), (5, 3)])]
        got = acv.nav_per_image_counts(images, 10.0, 11.0)
        self.assertEqual(got["images"], 5)
        self.assertEqual(got["syncs_per_image_p50"], 3.0)
        self.assertEqual(got["syncs_per_image_p90"], 4.6)
        self.assertEqual(got["d2h_per_image_p50"], 2.0)
        # span selects lines; a line without the field is skipped; nothing -> None
        self.assertEqual(acv.nav_per_image_counts(images, 10.02, 10.03)["syncs_per_image_p50"], 3.5)
        self.assertIsNone(acv.nav_per_image_counts([{"wall": 10.0, "kind": "update"}], 9.0, 11.0)["syncs_per_image_p50"])
        self.assertIsNone(acv.nav_per_image_counts([], 9.0, 11.0)["d2h_per_image_p90"])

    def test_nav_loop_image_rates_no_image_during_edits(self):
        got = acv.nav_loop_image_rates([], [{"wall": 5.0, "kind": "draw", "reset_req": 3}], 0.0, 10.0)
        self.assertEqual(got["nav_images_per_s"], 0.0)
        self.assertEqual(got["nav_fresh_images_per_s"], 0.0)
        self.assertEqual(got["nav_max_image_gap_ms"], 10000.0)

    def test_nav_loop_image_rates_fresh_vs_stale_and_gaps(self):
        draws = [{"wall": 0.5, "kind": "draw", "reset_req": 4}, {"wall": 2.0, "kind": "draw", "reset_req": 5}]
        images = [self._image(1.0, reset_gen=4),   # fresh (req 4 at 1.0)
                  self._image(2.5, reset_gen=4),   # stale (req 5 by 2.5)
                  self._image(3.0, reset_gen=5)]   # fresh
        got = acv.nav_loop_image_rates(images, draws, 0.0, 4.0)
        self.assertEqual(got["nav_images_per_s"], 0.75)
        self.assertEqual(got["nav_fresh_images_per_s"], 0.5)
        self.assertEqual(got["nav_max_image_gap_ms"], 1500.0)  # 1.0 -> 2.5

    def test_nav_loop_image_rates_exclude_capture_windows(self):
        # images inside the excluded window do not count; time and gaps are per measured segment
        images = [self._image(5.0, reset_gen=0), self._image(5.2, reset_gen=0), self._image(9.5, reset_gen=0)]
        got = acv.nav_loop_image_rates(images, [], 0.0, 10.0, excluded=[(4.0, 8.0)])
        self.assertEqual(got["nav_seconds"], 6.0)
        self.assertEqual(got["nav_images"], 1)
        self.assertEqual(got["nav_images_per_s"], round(1 / 6.0, 2))
        self.assertEqual(got["nav_max_image_gap_ms"], 4000.0)  # segment 0..4 has no image
        self.assertIsNone(acv.nav_loop_image_rates([], [], 1.0, 1.0)["nav_images_per_s"])

    def test_nav_probe_metrics_and_aggregation_with_timeouts(self):
        images = [self._image(100.010, reset_gen=7), self._image(100.040, reset_gen=8)]
        got = acv.nav_probe_metrics(images, [100.012, 100.050], edit_wall=100.0, gen_floor=7)
        self.assertAlmostEqual(got["edit_to_image_ms"], 40.0, places=1)
        self.assertAlmostEqual(got["edit_to_pixel_ms"], 50.0, places=1)
        # image but no callback after it: pixel None; image only after the timeout: both None
        self.assertIsNone(acv.nav_probe_metrics(images, [100.012], edit_wall=100.0, gen_floor=7)["edit_to_pixel_ms"])
        late = acv.nav_probe_metrics([self._image(103.0, reset_gen=8)], [103.1], edit_wall=100.0, gen_floor=7)
        self.assertEqual(late, {"edit_to_image_ms": None, "edit_to_pixel_ms": None})
        probes = [{"edit_to_image_ms": 10.0 + i, "edit_to_pixel_ms": 20.0 + i} for i in range(6)]
        probes += [{"edit_to_image_ms": 30.0, "edit_to_pixel_ms": None}, {"edit_to_image_ms": None, "edit_to_pixel_ms": None}]
        agg = acv.summarise_nav_probes(probes)
        self.assertEqual((agg["probes"], agg["e2p_valid"], agg["e2p_timeouts"]), (8, 6, 2))
        self.assertEqual(agg["edit_to_pixel_ms_p50"], 22.5)
        self.assertEqual(agg["edit_to_image_ms_p50"], 13.0)
        self.assertEqual(acv.summarise_nav_probes([])["e2p_timeouts"], 0)
        self.assertIsNone(acv.summarise_nav_probes([])["edit_to_pixel_ms_p50"])

    def test_nav_checks_are_never_none_and_carry_reasons(self):
        ok_modes = {"a": {"steps": [{"refresh_ms": 1.0}],
                          "nav_probes": [{"edit_to_image_ms": 1.0, "edit_to_pixel_ms": 2.0}] * 6,
                          "nav_metrics": {"syncs_per_image_p50": 1.0, "d2h_per_image_p50": 1.0},
                          "stop_status": "ok"}}
        rec = {"requested_modes": ["a"], "modes": ok_modes, "new_errors": 0}
        checks = acv.evaluate_viewport_nav_checks(rec)
        self.assertTrue(checks["edit_to_pixel_recorded"] and checks["syncs_per_image_recorded"])
        self.assertEqual(acv.viewport_nav_check_reasons(rec), {})
        few = {**rec, "modes": {"a": {**ok_modes["a"], "nav_probes": [{"edit_to_pixel_ms": 2.0}] * 5, "nav_metrics": {}}}}
        checks = acv.evaluate_viewport_nav_checks(few)
        self.assertIs(checks["edit_to_pixel_recorded"], False)
        self.assertIs(checks["syncs_per_image_recorded"], False)
        self.assertEqual(set(acv.viewport_nav_check_reasons(few)), {"edit_to_pixel_recorded", "syncs_per_image_recorded"})
        self.assertNotIn(None, acv.evaluate_viewport_nav_checks({}).values())
