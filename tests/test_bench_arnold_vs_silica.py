"""Pure-Python unit tests for tests/bench_arnold_vs_silica.py (no Maya, no kick, no GPU)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tests import bench_arnold_vs_silica as bench


class InterpolationTests(unittest.TestCase):
    def test_log_log_interpolation_exact_on_monte_carlo_power_law(self) -> None:
        # Ideal Monte Carlo: error(s) = 0.16 / sqrt(s), wall_seconds(s) = 0.025 * s.
        points = [
            {
                "samples": s,
                "wall_seconds": 0.025 * s,
                "relative_rmse": 0.16 / math.sqrt(s),
                "display_ssim": 1.0 - 0.2 / math.sqrt(s),
            }
            for s in (16, 32, 64, 128, 256)
        ]
        # At s = 64, error = 0.02 exactly; test an intermediate target at s = 100 -> error = 0.016.
        res = bench.interpolate_curve_at_error(points, 0.016)
        self.assertEqual(res["status"], "interpolated")
        self.assertAlmostEqual(res["samples"], 100.0, places=9)
        self.assertAlmostEqual(res["seconds"], 2.5, places=9)
        self.assertEqual(res["bracket_samples"], [64.0, 128.0])
        self.assertGreater(res["display_ssim"], 0.97)
        self.assertLess(res["display_ssim"], 0.99)

    def test_arnold_aa_interpolated_alongside_camera_samples(self) -> None:
        # error(aa) = 0.08 / aa, wall_seconds(aa) = 0.5 * aa^2.
        points = [
            {
                "aa": aa,
                "samples": aa * aa,
                "wall_seconds": 0.5 * (aa * aa),
                "relative_rmse": 0.08 / aa,
                "display_ssim": 0.95 + 0.005 * aa,
            }
            for aa in (2, 3, 4, 6, 8)
        ]
        # Target 0.016 corresponds to AA = 5.0 (25 camera samples, 12.5 s).
        res = bench.interpolate_curve_at_error(points, 0.016)
        self.assertEqual(res["status"], "interpolated")
        self.assertAlmostEqual(res["aa"], 5.0, places=9)
        self.assertAlmostEqual(res["samples"], 25.0, places=9)
        self.assertAlmostEqual(res["seconds"], 12.5, places=9)

    def test_exact_knot_match_and_unsorted_input(self) -> None:
        points = [
            {"samples": 128, "wall_seconds": 1.8, "relative_rmse": 0.009, "display_ssim": 0.994},
            {"samples": 32, "wall_seconds": 0.5, "relative_rmse": 0.020, "display_ssim": 0.981},
            {"samples": 64, "wall_seconds": 0.95, "relative_rmse": 0.010, "display_ssim": 0.990},
        ]
        exact_first = bench.interpolate_curve_at_error(points, 0.020)
        self.assertEqual(exact_first["status"], "exact")
        self.assertAlmostEqual(exact_first["seconds"], 0.5)
        self.assertAlmostEqual(exact_first["samples"], 32.0)

        exact_mid = bench.interpolate_curve_at_error(points, 0.010)
        self.assertEqual(exact_mid["status"], "exact")
        self.assertAlmostEqual(exact_mid["seconds"], 0.95)
        self.assertAlmostEqual(exact_mid["samples"], 64.0)

    def test_below_min_samples_does_not_extrapolate(self) -> None:
        # Denoised curve already at 1.3% RMSE at 16 spp: 2% target is already beaten.
        points = [
            {"samples": 16, "wall_seconds": 0.38, "relative_rmse": 0.013, "display_ssim": 0.989},
            {"samples": 32, "wall_seconds": 0.52, "relative_rmse": 0.009, "display_ssim": 0.993},
            {"samples": 64, "wall_seconds": 0.80, "relative_rmse": 0.007, "display_ssim": 0.995},
        ]
        res = bench.interpolate_curve_at_error(points, 0.02)
        self.assertEqual(res["status"], "below_min_samples")
        self.assertIsNone(res["seconds"])
        self.assertAlmostEqual(res["upper_bound_seconds"], 0.38)
        self.assertEqual(res["at_samples"], 16.0)
        self.assertAlmostEqual(res["achieved_error"], 0.013)

    def test_above_max_samples_reports_best_error_without_extrapolation(self) -> None:
        # Curve plateaus at 0.64% RMSE and never reaches 0.5%.
        points = [
            {"samples": 16, "wall_seconds": 0.40, "relative_rmse": 0.018},
            {"samples": 64, "wall_seconds": 0.95, "relative_rmse": 0.008},
            {"samples": 256, "wall_seconds": 3.10, "relative_rmse": 0.0064},
        ]
        res = bench.interpolate_curve_at_error(points, 0.005)
        self.assertEqual(res["status"], "above_max_samples")
        self.assertIsNone(res["seconds"])
        self.assertAlmostEqual(res["lower_bound_seconds"], 3.10)
        self.assertAlmostEqual(res["best_error"], 0.0064)
        self.assertEqual(res["best_samples"], 256.0)

    def test_empty_and_invalid_targets(self) -> None:
        self.assertEqual(bench.interpolate_curve_at_error([], 0.01)["status"], "no_data")
        with self.assertRaises(ValueError):
            bench.interpolate_curve_at_error([], 0.0)
        with self.assertRaises(ValueError):
            bench.interpolate_curve_at_error([], -0.01)


class SpeedupAndTableTests(unittest.TestCase):
    def _sample_curves(self) -> dict[str, list[dict]]:
        return {
            "arnold_raw": [
                {"aa": 2, "samples": 4, "wall_seconds": 3.2, "kick_render_seconds": 3.0, "relative_rmse": 0.042, "display_ssim": 0.940},
                {"aa": 4, "samples": 16, "wall_seconds": 12.0, "kick_render_seconds": 11.7, "relative_rmse": 0.020, "display_ssim": 0.975},
                {"aa": 6, "samples": 36, "wall_seconds": 26.5, "kick_render_seconds": 26.1, "relative_rmse": 0.012, "display_ssim": 0.988},
                {"aa": 8, "samples": 64, "wall_seconds": 47.0, "kick_render_seconds": 46.5, "relative_rmse": 0.0085, "display_ssim": 0.993},
            ],
            "arnold_oidn": [
                {"aa": 2, "samples": 4, "wall_seconds": 3.6, "kick_render_seconds": 3.4, "relative_rmse": 0.022, "display_ssim": 0.976},
                {"aa": 4, "samples": 16, "wall_seconds": 12.5, "kick_render_seconds": 12.2, "relative_rmse": 0.010, "display_ssim": 0.991},
                {"aa": 8, "samples": 64, "wall_seconds": 47.6, "kick_render_seconds": 47.1, "relative_rmse": 0.0062, "display_ssim": 0.995},
            ],
            "silica_raw_cold": [
                {"samples": 16, "wall_seconds": 1.15, "path_trace_seconds": 0.22, "denoise_seconds": 0.0, "relative_rmse": 0.036, "display_ssim": 0.952},
                {"samples": 64, "wall_seconds": 1.75, "path_trace_seconds": 0.80, "denoise_seconds": 0.0, "relative_rmse": 0.018, "display_ssim": 0.980},
                {"samples": 128, "wall_seconds": 2.55, "path_trace_seconds": 1.60, "denoise_seconds": 0.0, "relative_rmse": 0.0125, "display_ssim": 0.989},
                {"samples": 256, "wall_seconds": 4.10, "path_trace_seconds": 3.15, "denoise_seconds": 0.0, "relative_rmse": 0.0048, "display_ssim": 0.997},
            ],
            "silica_raw_warm": [
                {"samples": 16, "wall_seconds": 0.26, "path_trace_seconds": 0.21, "denoise_seconds": 0.0, "relative_rmse": 0.036, "display_ssim": 0.952},
                {"samples": 64, "wall_seconds": 0.85, "path_trace_seconds": 0.80, "denoise_seconds": 0.0, "relative_rmse": 0.018, "display_ssim": 0.980},
                {"samples": 128, "wall_seconds": 1.66, "path_trace_seconds": 1.60, "denoise_seconds": 0.0, "relative_rmse": 0.0125, "display_ssim": 0.989},
                {"samples": 256, "wall_seconds": 3.22, "path_trace_seconds": 3.15, "denoise_seconds": 0.0, "relative_rmse": 0.0048, "display_ssim": 0.997},
            ],
            "silica_oidn_cold": [
                {"samples": 16, "wall_seconds": 1.32, "path_trace_seconds": 0.22, "denoise_seconds": 0.14, "relative_rmse": 0.014, "display_ssim": 0.988},
                {"samples": 64, "wall_seconds": 1.92, "path_trace_seconds": 0.80, "denoise_seconds": 0.14, "relative_rmse": 0.0085, "display_ssim": 0.994},
                {"samples": 256, "wall_seconds": 4.30, "path_trace_seconds": 3.15, "denoise_seconds": 0.14, "relative_rmse": 0.0058, "display_ssim": 0.996},
            ],
            "silica_oidn_warm": [
                {"samples": 16, "wall_seconds": 0.39, "path_trace_seconds": 0.21, "denoise_seconds": 0.13, "relative_rmse": 0.014, "display_ssim": 0.988},
                {"samples": 64, "wall_seconds": 0.98, "path_trace_seconds": 0.80, "denoise_seconds": 0.13, "relative_rmse": 0.0085, "display_ssim": 0.994},
                {"samples": 256, "wall_seconds": 3.36, "path_trace_seconds": 3.15, "denoise_seconds": 0.13, "relative_rmse": 0.0058, "display_ssim": 0.996},
            ],
        }

    def test_equal_noise_summary_and_matched_baselines(self) -> None:
        curves = self._sample_curves()
        summary = bench.build_equal_noise_summary(curves, [0.02, 0.01, 0.005])
        self.assertEqual(len(summary), 3)

        # At 2%: arnold_raw is exact 12.0s; silica_oidn_warm is already 1.4% at 16 spp (0.39s) -> lower bound >= 30.77x.
        at_2pct = summary[0]["renderers"]
        self.assertAlmostEqual(at_2pct["arnold_raw"]["seconds"], 12.0)
        self.assertEqual(at_2pct["silica_oidn_warm"]["status"], "below_min_samples")
        self.assertEqual(at_2pct["silica_oidn_warm"]["matched_baseline"], "arnold_oidn")
        raw_ratio = at_2pct["silica_oidn_warm"]["speedup_vs_arnold_raw"]
        self.assertEqual(raw_ratio["kind"], "lower_bound")
        self.assertAlmostEqual(raw_ratio["lower_bound_ratio"], 12.0 / 0.39, places=5)

        # At 1%: arnold_oidn is exact 12.5s; silica_oidn_warm interpolates between 16 spp (1.4%) and 64 spp (0.85%).
        at_1pct = summary[1]["renderers"]
        self.assertAlmostEqual(at_1pct["arnold_oidn"]["seconds"], 12.5)
        self.assertEqual(at_1pct["silica_oidn_warm"]["status"], "interpolated")
        matched = at_1pct["silica_oidn_warm"]["speedup_vs_arnold_matched"]
        self.assertEqual(matched["kind"], "exact")
        self.assertGreater(matched["ratio"], 12.5 / 0.98)

        # At 0.5%: arnold_raw is above_max_samples (>47.0s), silica_raw_warm reaches 0.5% (<3.22s) -> lower bound.
        at_half_pct = summary[2]["renderers"]
        self.assertEqual(at_half_pct["arnold_raw"]["status"], "above_max_samples")
        self.assertEqual(at_half_pct["silica_raw_warm"]["status"], "interpolated")
        lb_speedup = at_half_pct["silica_raw_warm"]["speedup_vs_arnold_raw"]
        self.assertEqual(lb_speedup["kind"], "lower_bound")
        self.assertGreater(lb_speedup["lower_bound_ratio"], 47.0 / 3.22)

    def test_format_benchmark_report_and_json_roundtrip(self) -> None:
        curves = self._sample_curves()
        report = {
            "metadata": {
                "scene": "/shots/character_lookdev.ma",
                "cpu_brand": "Apple M4 Max",
                "logical_cores": 16,
                "kick_version": "7.5.4.0",
                "cycles_device": "Apple M4 Max (GPU - 40 cores)",
            },
            "settings": {
                "frame": 1001.0,
                "camera": "|shotCam",
                "width": 1280,
                "height": 720,
                "color_management": {
                    "rendering_space": "ACEScg",
                    "display": "sRGB",
                    "view": "ACES 1.0 SDR-video",
                },
                "arnold": {"denoiser": {"summary": "imager_denoiser_oidn (colour-only beauty HDR)"}},
                "silica": {"denoiser": {"summary": "Cycles OIDN (quality=high, device=auto, guides=none)"}},
            },
            "setup_timings": {
                "silica_usd_export_seconds": 1.42,
                "arnold_ass_export_seconds": 2.18,
                "serve_startup_seconds": 0.34,
                "raw_warmup_seconds": 0.61,
                "oidn_warmup_seconds": 0.74,
                "warmup_excluded_from_warm_curves": True,
            },
            "references": {
                "silica": {"samples": 2048, "wall_seconds": 24.5},
                "arnold": {"aa": 12, "wall_seconds": 106.2},
                "agreement": {
                    "relative_rmse": 0.0312,
                    "relative_rmse_unclipped": 0.0345,
                    "display_ssim": 0.9865,
                    "display_mae_8bit": 1.84,
                    "mean_luma_ratio_silica_over_arnold": 0.9921,
                },
            },
            "curves": curves,
            "equal_noise": bench.build_equal_noise_summary(curves, [0.02, 0.01, 0.005]),
        }

        serialized = json.dumps(report, allow_nan=False)
        self.assertTrue(serialized)

        text = bench.format_benchmark_report(report)
        self.assertIn("Equal-Noise Benchmark", text)
        self.assertIn("Warm-up raw=0.61s (excluded)", text)
        self.assertIn("Warm-up OIDN=0.74s (excluded)", text)
        self.assertIn("Rel RMSE=3.12%", text)
        self.assertIn("Target Rel RMSE = 2%", text)
        self.assertIn("Target Rel RMSE = 1%", text)
        self.assertIn("Target Rel RMSE = 0.5%", text)
        self.assertIn("<= 0.39 s (@16 spp)", text)
        self.assertIn("> 47.00 s (min 0.85%)", text)
        self.assertIn("Moldavite Metal + OIDN (warm)", text)
        self.assertIn("Arnold CPU + OIDN", text)


class MetricsAndAssHelperTests(unittest.TestCase):
    def test_relative_rmse_and_firefly_clipping(self) -> None:
        ref = np.full((32, 32, 3), 0.5, dtype=np.float32)
        self.assertAlmostEqual(bench.relative_rmse(ref, ref), 0.0)

        # Single extreme firefly in candidate is tamed by 99.9th-percentile clipping.
        cand = ref.copy()
        cand[0, 0, 0] = 500.0
        clipped = bench.relative_rmse(cand, ref, clip_percentile=99.9)
        unclipped = bench.relative_rmse(cand, ref, clip_percentile=None)
        self.assertAlmostEqual(clipped, 0.0)
        self.assertGreater(unclipped, 10.0)

    def test_ssim_and_reference_comparison(self) -> None:
        rng = np.random.default_rng(42)
        base = np.clip(rng.uniform(0.05, 0.85, size=(24, 32, 3)), 0.0, 1.0)
        noisy_low = np.clip(base + rng.normal(0.0, 0.02, size=base.shape), 0.0, 1.0)
        noisy_high = np.clip(base + rng.normal(0.0, 0.12, size=base.shape), 0.0, 1.0)

        self.assertAlmostEqual(bench.compute_ssim(base, base), 1.0, places=10)
        ssim_low = bench.compute_ssim(noisy_low, base)
        ssim_high = bench.compute_ssim(noisy_high, base)
        self.assertAlmostEqual(ssim_low, bench.compute_ssim(base, noisy_low), places=10)
        self.assertGreater(ssim_low, ssim_high)
        self.assertLess(ssim_low, 1.0)

        # Small 4x4 image still evaluates cleanly without window overflow.
        tiny = np.full((4, 4, 3), 0.25, dtype=np.float64)
        self.assertAlmostEqual(bench.compute_ssim(tiny, tiny), 1.0, places=10)

        cmp_res = bench.compare_references(base * 1.02, base)
        self.assertAlmostEqual(cmp_res["mean_luma_ratio_silica_over_arnold"], 1.02, places=6)
        self.assertGreater(cmp_res["display_ssim"], 0.99)

    def test_ass_denoiser_rewriting_and_kick_parsers(self) -> None:
        sample_ass = """options
{
 AA_samples 4
 outputs "RGBA RGBA defaultArnoldFilter defaultArnoldDriver@driver_exr.RGBA"
 ignore_imagers on
}

color_manager_ocio
{
 name defaultColorMgtGlobals
 config "/path/to/config.ocio"
 color_space_linear "ACEScg"
}

driver_exr
{
 name defaultArnoldDriver@driver_exr.RGBA
 filename "/Users/other/shots/out.exr"
 input "defaultArnoldDenoiser"
}
"""
        raw_ass = bench.prepare_raw_ass_text(sample_ass)
        self.assertNotIn("defaultArnoldDenoiser", raw_ass)
        self.assertIn('color_space_linear "ACEScg"', raw_ass)
        self.assertIn('"raw-driver-001.exr"', raw_ass)

        oidn_ass = bench.prepare_oidn_ass_text(
            sample_ass, supported_params={"input", "enable", "output_suffix", "albedo", "normal"}
        )
        self.assertIn("ignore_imagers off", oidn_ass)
        self.assertIn('input "defaultArnoldDenoiser"', oidn_ass)
        self.assertIn("imager_denoiser_oidn\n{", oidn_ass)
        self.assertIn('output_suffix ""', oidn_ass)
        self.assertIn('color_space_linear "ACEScg"', oidn_ass)

        # Also works when MtoA omitted the input line on driver_exr.
        oidn_from_stripped = bench.prepare_oidn_ass_text(raw_ass)
        self.assertIn('input "defaultArnoldDenoiser"', oidn_from_stripped)
        self.assertIn("imager_denoiser_oidn\n{", oidn_from_stripped)

        kick_info = """node:         imager_denoiser_oidn
type:         imager
parameters:   5

Type          Name                              Default
------------  --------------------------------  --------------------------------
NODE          input                             (null)
BOOL          enable                            true
STRING        output_suffix                     ""
"""
        params = bench.parse_kick_node_params(kick_info)
        self.assertEqual(params, {"input", "enable", "output_suffix"})
        self.assertIsNone(bench.parse_kick_node_params("ERROR: unknown node"))

        kick_log = (
            "00:00:01  900MB         | rendering image at 1280 x 720, 4 AA samples\n"
            "00:00:14 1120MB         | render done in 1:04.250\n"
        )
        self.assertAlmostEqual(bench.parse_kick_render_seconds(kick_log), 64.25)

    def test_cli_arg_parsing_and_dimension_scaling(self) -> None:
        args = bench.parse_args([
            "/tmp/character_walk.ma",
            "--targets", "2%, 1%, 0.5%",
            "--arnold-aa", "8,2,4",
            "--silica-samples", "64,16,256",
        ])
        self.assertEqual(args.scene, Path("/tmp/character_walk.ma"))
        self.assertEqual(args.arnold_aa_list, [2, 4, 8])
        self.assertEqual(args.silica_samples_list, [16, 64, 256])
        self.assertEqual(args.target_errors, [0.02, 0.01, 0.005])
        self.assertEqual(bench.resolve_dimensions(1920, 1080, 1280, None), (1280, 720))
        self.assertEqual(bench.resolve_dimensions(1920, 1080, None, 540), (960, 540))
        self.assertEqual(bench.resolve_dimensions(1920, 1080, None, None), (1920, 1080))
        self.assertFalse(args.skip_arnold)

    def test_skip_arnold_option_and_report_formatting(self) -> None:
        args = bench.parse_args([
            "/tmp/character_walk.ma",
            "--skip-arnold",
            "--arnold-ref-aa", "4",
            "--arnold-aa", "2,4,8",
            "--silica-samples", "16,64,256",
        ])
        self.assertTrue(args.skip_arnold)
        self.assertEqual(args.silica_samples_list, [16, 64, 256])

        # Without --skip-arnold, arnold-ref-aa <= max(arnold-aa) still fails validation.
        with self.assertRaises(ValueError):
            bench.parse_args(["/tmp/character_walk.ma", "--arnold-ref-aa", "4", "--arnold-aa", "2,4,8"])

        curves = {
            "silica_raw_cold": [
                {"samples": 16, "wall_seconds": 1.0, "relative_rmse": 0.025, "display_ssim": 0.97},
                {"samples": 64, "wall_seconds": 2.0, "relative_rmse": 0.010, "display_ssim": 0.99},
            ],
            "silica_raw_warm": [
                {"samples": 16, "wall_seconds": 0.2, "relative_rmse": 0.025, "display_ssim": 0.97},
                {"samples": 64, "wall_seconds": 0.8, "relative_rmse": 0.010, "display_ssim": 0.99},
            ],
        }
        report = {
            "metadata": {"scene": "/tmp/character_walk.ma", "cpu_brand": "Apple M4 Max", "logical_cores": 16, "cycles_device": "METAL"},
            "settings": {
                "frame": 0.0,
                "camera": "|SilicaCharacterCamera1",
                "width": 960,
                "height": 540,
                "silica": {"denoiser": {"summary": "Cycles OIDN"}},
            },
            "setup_timings": {"silica_usd_export_seconds": 1.25},
            "references": {"silica": {"samples": 2048, "wall_seconds": 12.0}},
            "curves": curves,
            "equal_noise": bench.build_equal_noise_summary(curves, [0.02, 0.01]),
        }
        text = bench.format_benchmark_report(report)
        self.assertIn("=== Moldavite (Cycles, Metal) Equal-Noise Benchmark ===", text)
        self.assertNotIn("vs Arnold", text)
        self.assertNotIn("Arnold:", text)
        self.assertIn("Moldavite Metal (raw, cold)", text)

    def test_find_maya_workspace_for_standard_and_prodtest_layouts(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Standard <proj>/scenes/shot.ma layout.
            proj = root / "proj"
            (proj / "scenes").mkdir(parents=True)
            (proj / "workspace.mel").write_text("// workspace\n", encoding="utf-8")
            scene_std = proj / "scenes" / "shot.ma"
            scene_std.write_text("//Maya ASCII\n", encoding="utf-8")
            self.assertEqual(bench.find_maya_workspace_for_scene(scene_std), proj)

            # prodtest_character.py <out>/scene/character.ma + <out>/maya/workspace.mel layout.
            prod = root / "prod"
            (prod / "scene").mkdir(parents=True)
            (prod / "maya").mkdir(parents=True)
            (prod / "maya" / "workspace.mel").write_text("// workspace\n", encoding="utf-8")
            scene_prod = prod / "scene" / "character.ma"
            scene_prod.write_text("//Maya ASCII\n", encoding="utf-8")
            self.assertEqual(bench.find_maya_workspace_for_scene(scene_prod), prod / "maya")

            # Standalone scene with no workspace.mel.
            bare = root / "bare" / "test.ma"
            bare.parent.mkdir(parents=True)
            bare.write_text("//Maya ASCII\n", encoding="utf-8")
            self.assertIsNone(bench.find_maya_workspace_for_scene(bare))


if __name__ == "__main__":
    unittest.main()
