"""Unit tests for final-frame & sequence MetalFX denoiser selection."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "maya_scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import cycles_render
import silica_pipeline as pipeline
import silica_sequence as sequence


def _base_cfg(**overrides):
    cfg = {
        "max_depth": 6,
        "max_diffuse_depth": 3,
        "max_glossy_depth": 4,
        "max_mirror_depth": 6,
        "max_volume_depth": 0,
        "adaptive": True,
        "adaptive_error": 0.03,
        "sample_clamping": False,
        "sample_clamping_value": 10.0,
        "transparent_background": False,
        "shading_mode": "full_pathtracing",
        "enable_gi": True,
        "enable_reflections": True,
        "enable_refractions": True,
        "enable_motion_blur": False,
        "shutter": 0.5,
        "shutter_position": "center",
        "pixel_filter_type": "blackman_harris",
        "pixel_filter_width": 1.5,
        "sampling_seed": 0,
        "lock_sampling_pattern": False,
        "render_time_limit_seconds": 0.0,
        "denoise": True,
        "final_denoiser": "oidn",
        "oidn_device": "auto",
        "oidn_quality": "high",
        "oidn_use_aovs": True,
        "oidn_clean_aux": True,
        "denoise_mix": 100,
    }
    cfg.update(overrides)
    return cfg


def _base_meta():
    return {
        "exr": "/tmp/frame.0001.exr",
        "aov_paths": {"albedo": "/tmp/aovs/frame.0001.albedo.exr"},
        "light_group_paths": {},
        "width": 320,
        "height": 180,
        "spp": 16,
    }


class FinalMetalFXTests(unittest.TestCase):
    def test_oidn_remains_default_for_final_frames(self):
        install = cycles_render.CyclesInstall.at("/tmp/fake_cycles")
        cmd = cycles_render.driver_command(install, Path("/tmp/scene.usd"), _base_meta(), _base_cfg(), "/persp")
        self.assertIn("--denoise-quality", cmd)
        self.assertNotIn("--denoiser", cmd)
        self.assertIn("beauty=/tmp/frame.0001.exr", cmd)
        self.assertIn("denoised=/tmp/frame.0001.denoised.exr", cmd)

    def test_final_metalfx_emits_denoiser_flag_and_keeps_all_outputs(self):
        install = cycles_render.CyclesInstall.at("/tmp/fake_cycles")
        cfg = _base_cfg(final_denoiser="metalfx")
        cmd = cycles_render.driver_command(install, Path("/tmp/scene.usd"), _base_meta(), cfg, "/persp")
        idx = cmd.index("--denoiser")
        self.assertEqual(cmd[idx + 1], "metalfx")
        self.assertNotIn("--denoise-quality", cmd)
        self.assertNotIn("--upscale", cmd)
        self.assertIn("beauty=/tmp/frame.0001.exr", cmd)
        self.assertIn("denoised=/tmp/frame.0001.denoised.exr", cmd)
        self.assertIn("albedo=/tmp/aovs/frame.0001.albedo.exr", cmd)

        retry = cycles_render.raw_retry_command(cmd, 4)
        self.assertIsNotNone(retry)
        self.assertNotIn("--denoiser", retry)
        self.assertNotIn("denoised=/tmp/frame.0001.denoised.exr", retry)
        self.assertIn("beauty=/tmp/frame.0001.exr", retry)

    def test_sequence_versions_differ_between_oidn_and_metalfx(self):
        base = {
            **_base_cfg(final_denoiser="oidn"),
            "cycles_root": "/tmp/fake_cycles",
            "width": 320,
            "height": 180,
            "spp": 16,
            "cycles_device": "METAL",
        }
        mfx = {**base, "final_denoiser": "metalfx"}
        v_oidn = sequence.cycles_settings_version(base, "/persp", (), sequence_frame=1)
        v_mfx = sequence.cycles_settings_version(mfx, "/persp", (), sequence_frame=1)
        self.assertNotEqual(v_oidn, v_mfx)
        self.assertNotEqual(
            sequence.denoise_version("r1", base),
            sequence.denoise_version("r1", mfx),
        )
        self.assertIn("final_denoiser", pipeline.DENOISE_SETTINGS)


if __name__ == "__main__":
    unittest.main()
