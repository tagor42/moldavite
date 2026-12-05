"""Unit tests for display transforms, light-group mixing and denoised-output reuse.

The exact OCIO ACES path is covered by verify_aces_ocio.py.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))

import silica_pipeline as pipeline  # noqa: E402
import silica_sequence as sequence  # noqa: E402

# Reference values of the ACES 1.0 SDR-video sRGB output transform, taken from OCIO 2.5.2
# (built-in config cg-config-v2.1.0_aces-v1.3_ocio-v2.3, input "Linear Rec.709 (sRGB)").
OCIO_REFERENCE = {
    (0.18, 0.18, 0.18): (0.356, 0.356, 0.356),
    (1.0, 1.0, 1.0): (0.812, 0.812, 0.812),
    (4.0, 0.5, 0.1): (1.0, 0.7435, 0.4135),
}


class AcesFitTest(unittest.TestCase):
    def test_fit_tracks_ocio_reference(self):
        for rgb, expected in OCIO_REFERENCE.items():
            x = np.array([[rgb]], dtype=np.float32)
            got = pipeline.srgb_encode_np(pipeline.aces_fit_np(x))[0, 0]
            self.assertTrue(np.allclose(got, expected, atol=0.02), (rgb, got, expected))

    def test_tonemap_without_ocio_uses_fit(self):
        saved = list(pipeline._ACES_PROCESSOR)
        pipeline._ACES_PROCESSOR[:] = [None]
        try:
            x = np.array([[[0.18, 0.18, 0.18]]], dtype=np.float32)
            self.assertEqual(pipeline.aces_backend(), "fit")
            got = pipeline.tonemap_display_np(x, "aces", 2.2)
            self.assertAlmostEqual(float(got[0, 0, 0]), 0.3585, delta=0.002)
        finally:
            pipeline._ACES_PROCESSOR[:] = saved

    def test_filmic_is_previous_curve(self):
        x = np.array([[[0.5, 0.5, 0.5]]], dtype=np.float32)
        curve = (0.5 * (2.51 * 0.5 + 0.03)) / (0.5 * (2.43 * 0.5 + 0.59) + 0.14)
        expected = 1.055 * curve ** (1 / 2.4) - 0.055
        self.assertAlmostEqual(float(pipeline.tonemap_display_np(x, "filmic")[0, 0, 0]), expected, places=5)

    def test_scalar_fallbacks_match_vector_curves(self):
        self.assertAlmostEqual(pipeline.narkowicz_scalar(0.7),
                               (0.7 * (2.51 * 0.7 + 0.03)) / (0.7 * (2.43 * 0.7 + 0.59) + 0.14))
        self.assertGreater(pipeline.aces_fit_scalar(1.0), pipeline.aces_fit_scalar(0.18))

    def test_default_exposure_is_neutral(self):
        self.assertEqual(pipeline.DEFAULT_EXPOSURE, 1.0)


class LightMixTest(unittest.TestCase):
    def test_unit_gains_return_beauty_and_zero_gain_removes_group(self):
        rng = np.random.default_rng(3)
        key, rim, rest = (rng.random((4, 5, 3)).astype(np.float32) for _ in range(3))
        beauty = key + rim + rest
        groups = {"key": key, "rim": rim}
        self.assertTrue(np.array_equal(pipeline.mix_light_groups_np(beauty, groups, {"key": 1.0}), beauty))
        self.assertTrue(np.allclose(pipeline.mix_light_groups_np(beauty, groups, {"rim": 0.0}), key + rest, atol=1e-6))
        self.assertTrue(np.allclose(pipeline.mix_light_groups_np(beauty, groups, {"key": 2.0}), 2 * key + rim + rest,
                                    atol=1e-6))

    def test_output_paths(self):
        self.assertEqual(pipeline.denoised_exr_path(Path("/o/shot.0001.exr")), Path("/o/shot.0001.denoised.exr"))
        self.assertEqual(pipeline.light_group_rest_path(Path("/o/aovs"), "shot.0001"),
                         Path("/o/aovs/shot.0001.lightgroups_rest.exr"))


class DenoisedReuseTest(unittest.TestCase):
    def _job(self, **extra):
        return {"write_preview": False, "keep_exr": True, "skip_existing": True, "denoise": True,
                "denoise_mix": 100, **extra}

    def test_denoised_exr_must_match_record_and_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exr, denoised = root / "f.exr", root / "f.denoised.exr"
            exr.write_bytes(b"beauty")
            denoised.write_bytes(b"denoised")
            job = self._job()
            record = {
                "render_version": "v1",
                "outputs": {str(p): sequence.file_stamp(p) for p in (exr, denoised)},
                "denoised_version": sequence.denoise_version("v1", job),
            }
            json.loads(json.dumps(record))  # the record must stay JSON-serialisable
            reuse = sequence.frame_reuse(exr, root / "f.png", [], None, job, "v1", record, denoised)
            self.assertTrue(reuse.complete and reuse.denoised)

            changed = self._job(denoise_mix=50)
            reuse = sequence.frame_reuse(exr, root / "f.png", [], None, changed, "v1", record, denoised)
            self.assertTrue(reuse.beauty and not reuse.denoised and not reuse.complete)

            denoised.unlink()
            reuse = sequence.frame_reuse(exr, root / "f.png", [], None, job, "v1", record, denoised)
            self.assertFalse(reuse.complete)

    def test_denoise_switched_off_marks_frame_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exr = root / "f.exr"
            exr.write_bytes(b"beauty")
            record = {"render_version": "v1", "outputs": {str(exr): sequence.file_stamp(exr)},
                      "denoised_version": "old"}
            reuse = sequence.frame_reuse(exr, root / "f.png", [], None, self._job(denoise=False), "v1", record, None)
            self.assertTrue(reuse.beauty)
            self.assertFalse(reuse.complete, "stale denoised output must be cleaned up")

    def test_tonemap_change_does_not_invalidate_denoised_exr(self):
        a = sequence.denoise_version("v1", self._job(tonemap="aces"))
        b = sequence.denoise_version("v1", self._job(tonemap="filmic"))
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
