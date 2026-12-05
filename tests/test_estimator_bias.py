"""Unit tests for the Track R0 estimator bias test (analyze_cycles_viewport.evaluate_estimator_bias)
and the helpers of tests/bias_test.py. No Maya, no Metal: synthetic seed images.

  mayapy -m unittest tests/test_estimator_bias.py
"""

from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import analyze_cycles_viewport as acv
import bias_test

H, W, GRID = 144, 256, 8  # 32 x 18 = 576 pixels per tile


def truth_image() -> np.ndarray:
    """Smooth radiance 0.1 .. 1.5 with a colour cast, so every tile and channel is lit."""
    gx = np.linspace(0.0, 1.0, W)[None, :]
    gy = np.linspace(0.0, 1.0, H)[:, None]
    lum = 0.1 + 1.4 * (0.5 * gx + 0.5 * gy)
    return np.stack([lum * 1.0, lum * 0.8, lum * 0.6], axis=2)


def seeds(rng, truth, k, *, noise=0.08, tile_scale=None):
    """K independent noisy renders: Poisson-like, sd = noise * sqrt(value) per pixel (about 25 % at
    radiance 0.1, 6.5 % at 1.5). tile_scale = {(ty, tx): factor} multiplies the true radiance there."""
    base = truth.copy()
    for (ty, tx), factor in (tile_scale or {}).items():
        base[ty * H // GRID:(ty + 1) * H // GRID, tx * W // GRID:(tx + 1) * W // GRID] *= factor
    return [base + rng.normal(0.0, 1.0, truth.shape) * noise * np.sqrt(base) for _ in range(k)]


class StudentTTests(unittest.TestCase):
    def test_quantiles_match_tables(self):
        for p, df, expected in [(0.975, 10, 2.2281), (0.995, 5, 4.0321), (0.9995, 30, 3.6460),
                                (0.975, 1, 12.7062), (0.975, 3, 3.1824), (0.95, 4, 2.1318),
                                (0.99999, 6, 12.0317), (0.975, 120, 1.9799)]:
            with self.subTest(p=p, df=df):
                self.assertAlmostEqual(acv.student_t_ppf(p, df), expected, places=3)

    def test_two_sided_p_inverts_the_quantile_for_fractional_df(self):
        for df in (4.5, 13.37, 55.2):
            for alpha in (0.05, 1e-3, 4e-5):
                c = acv.student_t_critical(df, alpha)
                self.assertAlmostEqual(acv.student_t_two_sided_p(c, df) / alpha, 1.0, places=6)

    def test_p_value_edge_cases(self):
        self.assertEqual(acv.student_t_two_sided_p(math.inf, 5), 0.0)
        self.assertAlmostEqual(acv.student_t_two_sided_p(0.0, 5), 1.0)
        self.assertAlmostEqual(acv.student_t_two_sided_p(-2.0, 7), acv.student_t_two_sided_p(2.0, 7))

    def test_incomplete_beta_known_values(self):
        self.assertAlmostEqual(acv.regularized_incomplete_beta(1.0, 1.0, 0.3), 0.3, places=12)
        self.assertAlmostEqual(acv.regularized_incomplete_beta(2.0, 3.0, 0.5), 0.6875, places=12)
        self.assertAlmostEqual(acv.regularized_incomplete_beta(0.5, 0.5, 0.5), 0.5, places=12)


class EstimatorBiasTests(unittest.TestCase):
    trials = 100

    def run_trials(self, k, build):
        """build(rng) -> (candidate, reference); returns (number passed, last result)."""
        passed = 0
        result = None
        for trial in range(self.trials):
            rng = np.random.default_rng(1000 * k + trial)
            cand, ref = build(rng)
            result = acv.evaluate_estimator_bias(cand, ref, grid=GRID, alpha=0.01)
            passed += bool(result["passed"])
        return passed, result

    def test_null_passes_at_nominal_rate(self):
        truth = truth_image()
        for k in (4, 8):
            passed, last = self.run_trials(k, lambda rng: (seeds(rng, truth, k), seeds(rng, truth, k)))
            print(f"null K={k}: {passed}/{self.trials} passed (alpha=0.01, {last['tests_performed']} tests, "
                  f"critical_t={last['critical_t']} at df={last['critical_t_df']:.0f})")
            self.assertGreaterEqual(passed, 97, f"K={k}")
            self.assertEqual(last["K"], k)
            self.assertEqual(last["tiles_tested"], GRID * GRID)
            self.assertEqual(last["tests_performed"], GRID * GRID * 4)

    def test_three_percent_bias_in_one_tile_fails_at_k8(self):
        truth = truth_image()
        tile = (3, 4)
        passed, last = self.run_trials(
            8, lambda rng: (seeds(rng, truth, 8, tile_scale={tile: 1.03}), seeds(rng, truth, 8)))
        detected = self.trials - passed
        print(f"+3% in one tile, K=8: {detected}/{self.trials} detected; worst tile {last['worst_tile']}")
        self.assertGreaterEqual(detected, 95)
        self.assertEqual(last["worst_tile"]["tile"], list(tile))
        self.assertAlmostEqual(last["worst_tile"]["rel_bias"], 0.03, delta=0.01)
        others = [t for t in last["tiles"] if t["tile"] != list(tile)]
        self.assertLess(sum(t["exceeds_any_channel"] for t in others), 3)

    def test_bias_that_cancels_over_the_image_fails(self):
        truth = truth_image()
        passed, last = self.run_trials(
            8, lambda rng: (seeds(rng, truth, 8, tile_scale={(1, 1): 1.03, (6, 5): 0.97}), seeds(rng, truth, 8)))
        print(f"+3%/-3% tiles, K=8: {self.trials - passed}/{self.trials} detected; mean ratio {last['overall_mean_ratio']}")
        self.assertGreaterEqual(self.trials - passed, 95)

    def test_mean_ratio_alone_does_not_pass_a_spatial_bias(self):
        rng = np.random.default_rng(7)
        truth = truth_image()
        # Top half +3 %, bottom half about -3 %: image-wide mean ratio ~1.
        up = {(ty, tx): 1.03 for ty in range(GRID // 2) for tx in range(GRID)}
        down = {(ty, tx): 0.97 for ty in range(GRID // 2, GRID) for tx in range(GRID)}
        cand = seeds(rng, truth, 8, tile_scale={**up, **down})
        result = acv.evaluate_estimator_bias(cand, seeds(rng, truth, 8), grid=GRID)
        self.assertFalse(result["passed"])
        self.assertAlmostEqual(result["overall_mean_ratio"], 1.0, delta=0.03)

    def test_black_tiles_are_skipped_not_failed(self):
        rng = np.random.default_rng(3)
        truth = truth_image()
        truth[:H // GRID * 2] = 0.0  # the top two tile rows are black
        cand, ref = seeds(rng, truth, 6, noise=0.0), seeds(rng, truth, 6, noise=0.0)
        cand = [c + rng.normal(0.0, 0.02, c.shape) * (c > 0) for c in cand]
        ref = [r + rng.normal(0.0, 0.02, r.shape) * (r > 0) for r in ref]
        result = acv.evaluate_estimator_bias(cand, ref, grid=GRID)
        self.assertTrue(result["passed"], result["worst_tile"])
        self.assertEqual(result["tiles_skipped"], 2 * GRID)
        self.assertEqual(result["tiles_tested"], GRID * GRID - 2 * GRID)
        self.assertEqual(len(result["tiles"]), GRID * GRID - 2 * GRID)
        self.assertEqual(result["tests_performed"], 4 * (GRID * GRID - 2 * GRID))
        self.assertEqual(result["skipped_candidate_nonzero"], [])

    def test_nothing_tested_is_not_a_pass(self):
        black = [np.zeros((H, W, 3)) for _ in range(4)]
        result = acv.evaluate_estimator_bias(black, black, grid=GRID)
        self.assertFalse(result["passed"])
        self.assertEqual(result["tiles_skipped"], GRID * GRID)
        self.assertIsNone(result["worst_tile"])

    def test_light_leaking_into_a_black_reference_tile_is_reported(self):
        rng = np.random.default_rng(5)
        truth = truth_image()
        truth[:H // GRID, :W // GRID] = 0.0
        ref = seeds(rng, truth, 4, noise=0.0)
        leaky = truth.copy()
        leaky[:H // GRID, :W // GRID] = 0.2
        cand = seeds(rng, leaky, 4, noise=0.0)
        result = acv.evaluate_estimator_bias(cand, ref, grid=GRID)
        self.assertEqual([e["tile"] for e in result["skipped_candidate_nonzero"]], [[0, 0]])

    def test_deterministic_difference_fails_and_identical_images_pass(self):
        truth = truth_image()
        same = [truth.copy() for _ in range(4)]
        self.assertTrue(acv.evaluate_estimator_bias(same, same, grid=GRID)["passed"])
        off = [truth * 1.01 for _ in range(4)]
        result = acv.evaluate_estimator_bias(off, same, grid=GRID)
        self.assertFalse(result["passed"])
        self.assertEqual(result["worst_tile"]["t"], "inf")

    def test_report_fields_and_validation(self):
        rng = np.random.default_rng(11)
        truth = truth_image()
        cand, ref = seeds(rng, truth, 5), seeds(rng, truth, 5)
        r = acv.evaluate_estimator_bias(cand, ref, grid=4, alpha=0.05)
        for key in ("passed", "tiles", "tiles_tested", "tiles_skipped", "worst_tile", "overall_mean_ratio", "K",
                    "alpha", "critical_t"):
            self.assertIn(key, r)
        self.assertEqual((r["K"], r["alpha"], r["grid"]), (5, 0.05, 4))
        self.assertEqual(len(r["tiles"]), 16)
        for key in ("tile", "rel_bias", "t", "df", "min_detectable_rel_bias"):
            self.assertIn(key, r["tiles"][0])
        self.assertAlmostEqual(r["critical_t"], acv.student_t_critical(8.0, 0.05 / 64), places=3)
        with self.assertRaises(ValueError):
            acv.evaluate_estimator_bias(cand[:3], ref)
        with self.assertRaises(ValueError):
            acv.evaluate_estimator_bias(cand, [np.zeros((10, 10, 3))] * 5)

    def test_min_detectable_bias_shrinks_with_more_seeds(self):
        truth = truth_image()
        res = {}
        for k in (4, 16):
            rng = np.random.default_rng(21)
            res[k] = acv.evaluate_estimator_bias(seeds(rng, truth, k), seeds(rng, truth, k), grid=GRID)
        mid = lambda r: next(t for t in r["tiles"] if t["tile"] == [4, 4])["min_detectable_rel_bias"]
        self.assertLess(mid(res[16]), mid(res[4]))


class BiasTestScriptHelpers(unittest.TestCase):
    def test_env_overrides_apply_and_restore(self):
        os.environ["BIAS_T_KEEP"] = "a"
        os.environ.pop("BIAS_T_NEW", None)
        overrides = bias_test.parse_env_overrides(["BIAS_T_NEW=1", "!BIAS_T_KEEP", "BIAS_T_EMPTY=", "BIAS_T_EQ=a=b"])
        self.assertEqual(overrides, {"BIAS_T_NEW": "1", "BIAS_T_KEEP": None, "BIAS_T_EMPTY": "", "BIAS_T_EQ": "a=b"})
        with bias_test.env_overrides(overrides):
            self.assertEqual(os.environ["BIAS_T_NEW"], "1")
            self.assertNotIn("BIAS_T_KEEP", os.environ)
            self.assertEqual(os.environ["BIAS_T_EMPTY"], "")
        self.assertEqual(os.environ["BIAS_T_KEEP"], "a")
        self.assertNotIn("BIAS_T_NEW", os.environ)
        self.assertNotIn("BIAS_T_EMPTY", os.environ)
        with self.assertRaises(RuntimeError), bias_test.env_overrides({"BIAS_T_NEW": "2"}):
            raise RuntimeError
        self.assertNotIn("BIAS_T_NEW", os.environ)
        del os.environ["BIAS_T_KEEP"]
        with self.assertRaises(ValueError):
            bias_test.parse_env_overrides(["NOEQUALS"])

    def test_setting_parsing_and_restore(self):
        self.assertEqual(bias_test.parse_settings(["a=true", "b=3", "c=1.5", "d=foo", "e=False"]),
                         {"a": True, "b": 3, "c": 1.5, "d": "foo", "e": False})

        class FakeCmds:
            def __init__(self):
                self.attrs = {"n.x": 1, "n.s": "old"}

            def attributeQuery(self, attr, node, exists):
                return f"{node}.{attr}" in self.attrs

            def getAttr(self, plug):
                return self.attrs[plug]

            def setAttr(self, plug, value, type=None):
                self.attrs[plug] = value

        cmds = FakeCmds()
        with bias_test.node_settings(cmds, "n", {"x": 5, "s": "new"}):
            self.assertEqual((cmds.attrs["n.x"], cmds.attrs["n.s"]), (5, "new"))
        self.assertEqual((cmds.attrs["n.x"], cmds.attrs["n.s"]), (1, "old"))
        with self.assertRaises(ValueError), bias_test.node_settings(cmds, "n", {"x": 9, "missing": 1}):
            pass
        self.assertEqual(cmds.attrs["n.x"], 1)


if __name__ == "__main__":
    unittest.main()
