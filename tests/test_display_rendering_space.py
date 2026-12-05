"""Pure-Python unit tests for step 6: rendering-space display conversion, Maya View Transform, and EXR metadata."""

from __future__ import annotations

import array
import os
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

try:
    import numpy as np
except ImportError:
    np = None

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT / "maya_scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT / "maya_scripts"))

import cycles_render  # noqa: E402
import silica_pipeline as pipeline  # noqa: E402
import silica_sequence as sequence  # noqa: E402

MAYA_OCIO_CONFIG = Path(os.environ.get("MAYA_LOCATION") or "/Applications/Autodesk/maya2027/Maya.app/Contents") / (
    "Resources/OCIO-configs/Maya2022-default/config.ocio"
)


class _FakeCMCmds:
    def __init__(self, *, enabled=True, config_path="", rendering_space="ACEScg",
                 display="sRGB", view="ACES 1.0 SDR-video"):
        self._enabled = enabled
        self._config_path = config_path
        self._rendering_space = rendering_space
        self._display = display
        self._view = view

    def colorManagementPrefs(self, **kw):
        if kw.get("cmEnabled"):
            return self._enabled
        if kw.get("configFilePath"):
            return self._config_path
        if kw.get("renderingSpaceName"):
            return self._rendering_space
        if kw.get("displayName"):
            return self._display
        if kw.get("viewName"):
            return self._view
        return ""


class ConversionChoiceTests(unittest.TestCase):
    def setUp(self):
        pipeline._SCENE_TO_REC709_CACHE.clear()
        pipeline._OCIO_CONFIG_MATRIX_CACHE.clear()

    def test_rec709_and_empty_spaces_return_no_matrix_and_byte_identical_float_output(self):
        data = array.array("f", [0.8, 0.1, 0.05, 0.18, 0.18, 0.18])
        captured = {}

        def _capture(path, pixels, w, h, **_kw):
            captured["pixels"] = pixels
            return path

        with TemporaryDirectory() as tmp, mock.patch.object(pipeline, "write_image8", side_effect=_capture):
            out_path = Path(tmp) / "out.png"
            pipeline._float_to_image(
                data, 2, 1, out_path, ffmpeg=None, oiiotool=None, tonemap="aces", exposure=1.0,
                fmt="png", image_quality=90, gamma=2.2, raw_data=None, denoise_mix=100,
                postfx=None, alpha_data=None,
            )
            baseline = captured["pixels"]

            for space in ("", "scene-linear Rec.709-sRGB", "lin_rec709_scene", "Linear Rec.709 (sRGB)", "linear"):
                with self.subTest(space=space):
                    self.assertTrue(pipeline.is_rec709_space(space))
                    self.assertIsNone(pipeline.scene_linear_to_rec709_matrix(space, str(MAYA_OCIO_CONFIG)))
                    pipeline._float_to_image(
                        data, 2, 1, out_path, ffmpeg=None, oiiotool=None, tonemap="aces", exposure=1.0,
                        fmt="png", image_quality=90, gamma=2.2, raw_data=None, denoise_mix=100,
                        postfx=None, alpha_data=None,
                        rendering_space=space, render_ocio_config=str(MAYA_OCIO_CONFIG),
                    )
                    self.assertEqual(captured["pixels"], baseline)

    def test_acescg_matrix_derived_from_ocio_config_converts_saturated_colors(self):
        self.assertTrue(MAYA_OCIO_CONFIG.is_file(), f"Missing reference config {MAYA_OCIO_CONFIG}")
        mat = pipeline.scene_linear_to_rec709_matrix("ACEScg", str(MAYA_OCIO_CONFIG))
        self.assertIsNotNone(mat)
        # Neutral grey (1, 1, 1) must map to ~(1, 1, 1) (each row sums to ~1.0).
        for row in mat:
            self.assertAlmostEqual(sum(row), 1.0, places=3)
        # AP1 -> Rec.709 red primary has diagonal > 1.5 and negative off-diagonals (wider AP1 gamut).
        self.assertGreater(mat[0][0], 1.5)
        self.assertLess(mat[0][1], -0.4)

        # Verify pure-Python _float_to_image converts saturated ACEScg red (0.8, 0.05, 0.05)
        # to a more saturated Rec.709 red (higher R, lower G) while keeping neutral grey within 1 level.
        data = array.array("f", [0.8, 0.05, 0.05, 0.18, 0.18, 0.18])
        captured = {}

        def _capture(path, pixels, w, h, **_kw):
            captured["pixels"] = pixels
            return path

        with TemporaryDirectory() as tmp, mock.patch.object(pipeline, "write_image8", side_effect=_capture):
            out_path = Path(tmp) / "out.png"
            pipeline._float_to_image(
                data, 2, 1, out_path, ffmpeg=None, oiiotool=None, tonemap="linear_srgb", exposure=1.0,
                fmt="png", image_quality=90, gamma=2.2, raw_data=None, denoise_mix=100,
                postfx=None, alpha_data=None,
            )
            unconverted = list(captured["pixels"])

            pipeline._float_to_image(
                data, 2, 1, out_path, ffmpeg=None, oiiotool=None, tonemap="linear_srgb", exposure=1.0,
                fmt="png", image_quality=90, gamma=2.2, raw_data=None, denoise_mix=100,
                postfx=None, alpha_data=None,
                rendering_space="ACEScg", render_ocio_config=str(MAYA_OCIO_CONFIG),
            )
            converted = list(captured["pixels"])

        self.assertGreater(converted[0], unconverted[0])
        self.assertLess(converted[1], unconverted[1])
        for c in range(3, 6):
            self.assertLessEqual(abs(converted[c] - unconverted[c]), 1)

    @unittest.skipUnless(np is not None, "numpy not installed")
    def test_acescg_and_converted_rec709_match_under_silica_tonemaps_numpy(self):
        mat = pipeline.scene_linear_to_rec709_matrix("ACEScg", str(MAYA_OCIO_CONFIG))
        inv = pipeline._mat3_inv(mat)
        rec709_rgb = np.array([[[0.6, 0.15, 0.10], [0.10, 0.55, 0.15], [0.18, 0.18, 0.18]]], dtype=np.float32)
        acescg_rgb = rec709_rgb @ np.asarray(inv, dtype=np.float32).T
        for tm in ("aces", "linear_srgb", "reinhard", "filmic"):
            with self.subTest(tonemap=tm):
                out_709 = pipeline.display_rgb8_np(rec709_rgb, tonemap=tm, exposure=1.0, gamma=2.2, postfx=None)
                out_ap1 = pipeline.display_rgb8_np(
                    acescg_rgb, tonemap=tm, exposure=1.0, gamma=2.2, postfx=None,
                    rendering_space="ACEScg", render_ocio_config=str(MAYA_OCIO_CONFIG),
                )
                diff = int(np.max(np.abs(out_709.astype(int) - out_ap1.astype(int))))
                self.assertLessEqual(diff, 1, f"{tm}: diff={diff}")


class MayaViewTransformTests(unittest.TestCase):
    def test_maya_view_registered_in_tonemap_keys(self):
        self.assertIn("maya_view", pipeline.TONEMAP_KEYS)
        self.assertEqual(pipeline.TONEMAP_KEYS[0], "aces")

    def test_direct_display_transform_for_maya_view_uses_ocio_display(self):
        ops = pipeline._direct_display_transform(
            "maya_view",
            1.0,
            2.2,
            rendering_space="ACEScg",
            render_ocio_config=str(MAYA_OCIO_CONFIG),
            maya_display="sRGB",
            maya_view="ACES 1.0 SDR-video",
        )
        self.assertIsNotNone(ops)
        self.assertIn("--ociodisplay:from=ACEScg", ops)
        self.assertIn("sRGB", ops)
        self.assertIn("ACES 1.0 SDR-video", ops)

    def test_direct_display_transform_for_rec709_reinhard_is_unchanged(self):
        ops_default = pipeline._direct_display_transform("reinhard", 1.0, 2.2)
        ops_709 = pipeline._direct_display_transform(
            "reinhard", 1.0, 2.2, rendering_space="scene-linear Rec.709-sRGB",
            render_ocio_config=str(MAYA_OCIO_CONFIG),
        )
        self.assertEqual(ops_default, ops_709)
        self.assertNotIn("lin_rec709_scene", ops_709)

    def test_direct_display_transform_for_acescg_reinhard_converts_before_tonemap(self):
        ops = pipeline._direct_display_transform(
            "reinhard", 1.0, 2.2, rendering_space="ACEScg",
            render_ocio_config=str(MAYA_OCIO_CONFIG),
        )
        self.assertIsNotNone(ops)
        cc_idx = ops.index("--colorconvert")
        self.assertEqual(ops[cc_idx + 1:cc_idx + 3], ["ACEScg", "lin_rec709_scene"])
        self.assertLess(cc_idx, ops.index("--dup"))

    @unittest.skipUnless(np is not None, "numpy not installed")
    def test_tonemap_display_np_uses_maya_view_processor_when_available(self):
        fake_proc = mock.Mock()
        fake_proc.applyRGB.side_effect = lambda arr: arr.__setitem__(slice(None), 0.5)
        x = np.array([[[0.2, 0.4, 0.6]]], dtype=np.float32)
        with mock.patch.object(pipeline, "_maya_view_ocio_processor", return_value=fake_proc) as getter:
            out = pipeline.tonemap_display_np(
                x, "maya_view", 2.2,
                rendering_space="ACEScg",
                render_ocio_config=str(MAYA_OCIO_CONFIG),
                maya_display="sRGB",
                maya_view="ACES 1.0 SDR-video",
            )
        getter.assert_called_once_with(str(MAYA_OCIO_CONFIG), "ACEScg", "sRGB", "ACES 1.0 SDR-video")
        fake_proc.applyRGB.assert_called_once()
        self.assertTrue(np.allclose(out, 0.5))


class ExrMetadataParsingTests(unittest.TestCase):
    def test_parse_exr_color_space_xml_reads_colorspace_and_chromaticities(self):
        xml_text = """
        <ImageSpec version="22">
          <width>64</width>
          <height>64</height>
          <attrib name="oiio:ColorSpace" type="string">ACEScg</attrib>
          <attrib name="chromaticities" type="float[8]">0.713, 0.293, 0.165, 0.83, 0.128, 0.044, 0.32168, 0.33767</attrib>
        </ImageSpec>
        """
        space, chrom = pipeline.parse_exr_color_space_xml(ET.fromstring(xml_text))
        self.assertEqual(space, "ACEScg")
        self.assertEqual(len(chrom), 8)
        self.assertAlmostEqual(chrom[0], 0.713, places=4)
        self.assertAlmostEqual(chrom[7], 0.33767, places=5)

    def test_parse_exr_color_space_xml_ignores_generic_linear_and_unknown(self):
        xml_text = """
        <ImageSpec version="22">
          <attrib name="oiio:ColorSpace" type="string">linear</attrib>
        </ImageSpec>
        """
        space, chrom = pipeline.parse_exr_color_space_xml(ET.fromstring(xml_text))
        self.assertEqual(space, "")
        self.assertIsNone(chrom)

    def test_chromaticities_fallback_converts_when_no_colorspace_name(self):
        ap1_chrom = (0.713, 0.293, 0.165, 0.83, 0.128, 0.044, 0.3127, 0.3290)
        mat = pipeline.scene_linear_to_rec709_matrix("", "", chromaticities=ap1_chrom)
        self.assertIsNotNone(mat)
        self.assertGreater(mat[0][0], 1.5)
        rec709_chrom = (0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290)
        self.assertIsNone(pipeline.scene_linear_to_rec709_matrix("", "", chromaticities=rec709_chrom))

    def test_exr_to_image_reads_exr_metadata_when_rendering_space_omitted(self):
        with TemporaryDirectory() as tmp:
            exr = Path(tmp) / "shot.exr"
            exr.write_bytes(b"fake")
            out = Path(tmp) / "shot.png"
            captured = {}

            def fake_write(exr_arg, stage_arg, tool_arg, **kw):
                captured.update(kw)
                Path(stage_arg).write_bytes(b"PNG")
                return True

            with mock.patch.object(pipeline, "read_exr_color_space", return_value=("ACEScg", None)) as reader, \
                 mock.patch.object(pipeline, "_write_exr_display", side_effect=fake_write):
                pipeline.exr_to_image(exr, out, lambda name: "/usr/bin/oiiotool" if name == "oiiotool" else None)

            reader.assert_called_once()
            self.assertEqual(captured["rendering_space"], "ACEScg")


class DisplayContextAndSequencePlumbingTests(unittest.TestCase):
    def test_resolve_maya_display_context_reads_space_display_and_view(self):
        cmds = _FakeCMCmds(
            enabled=True,
            config_path=str(MAYA_OCIO_CONFIG),
            rendering_space="ACEScg",
            display="sRGB",
            view="ACES 1.0 SDR-video",
        )
        with mock.patch.dict(os.environ, {"SILICA_OCIO": "1"}):
            ctx = cycles_render.resolve_maya_display_context(cmds, ocio_config=str(MAYA_OCIO_CONFIG))
        self.assertEqual(ctx["rendering_space"], "ACEScg")
        self.assertEqual(ctx["render_ocio_config"], str(MAYA_OCIO_CONFIG))
        self.assertEqual(ctx["maya_display"], "sRGB")
        self.assertEqual(ctx["maya_view"], "ACES 1.0 SDR-video")

    def test_resolve_maya_display_context_clears_when_ocio_off_or_fallback(self):
        cmds = _FakeCMCmds(enabled=True, config_path=str(MAYA_OCIO_CONFIG), rendering_space="ACEScg")
        with mock.patch.dict(os.environ, {"SILICA_OCIO": "0"}):
            ctx = cycles_render.resolve_maya_display_context(cmds)
        self.assertEqual(ctx["rendering_space"], "")
        self.assertEqual(ctx["maya_view"], "")

        with mock.patch.dict(os.environ, {"SILICA_OCIO": "1"}):
            ctx_fb = cycles_render.resolve_maya_display_context(cmds, ocio_fallback_rec709=True)
        self.assertEqual(ctx_fb["rendering_space"], "")

    def test_sequence_display_settings_and_image_version_include_rendering_space(self):
        base_job = {
            "tonemap": "aces", "exposure": 1.0, "gamma": 2.2, "image_format": "png",
            "rendering_space": "ACEScg", "render_ocio_config": str(MAYA_OCIO_CONFIG),
            "maya_display": "sRGB", "maya_view": "ACES 1.0 SDR-video",
        }
        disp = sequence.display_settings(base_job)
        self.assertEqual(disp["rendering_space"], "ACEScg")
        self.assertEqual(disp["maya_display"], "sRGB")
        self.assertEqual(disp["maya_view"], "ACES 1.0 SDR-video")

        v_ap1 = sequence.image_version("rv1", base_job)
        v_709 = sequence.image_version("rv1", {**base_job, "rendering_space": "scene-linear Rec.709-sRGB"})
        self.assertNotEqual(v_ap1, v_709)


if __name__ == "__main__":
    unittest.main()
