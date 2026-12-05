"""Unit tests for the Arnold light semantics in maya_scripts/arnold_lights.py that the Cycles export uses
(maya_usd_lights, cycles_render's mesh lights, the light manager, presets and the light-unit migration).

Moved here from tests/test_moonray_lights.py, deleted with the MoonRay engine (stage 5).
"""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))

import arnold_lights  # noqa: E402


class ArnoldLightSemanticsTest(unittest.TestCase):
    def test_exposure_adds_the_plugin_exposure_on_maya_lights(self):
        # aiExposure plus the custom "exposure" a preset adds when MtoA is not loaded.
        self.assertEqual(arnold_lights.light_exposure("areaLight", {"aiExposure": 1.0, "exposure": 2.0}), 3.0)
        self.assertEqual(arnold_lights.light_exposure("pointLight", {"exposure": 2.0}), 2.0)
        self.assertEqual(arnold_lights.light_exposure("spotLight", {}), 0.0)

    def test_ai_area_light_exposure_alias_is_not_counted_twice(self):
        # On aiAreaLight "exposure" is an alias of aiExposure.
        self.assertEqual(arnold_lights.light_exposure("aiAreaLight", {"aiExposure": 1.5, "exposure": 1.5}), 1.5)
        self.assertEqual(arnold_lights.light_exposure("aiAreaLight", {"exposure": 0.75}), 0.75)

    def test_maya_native_fallbacks_without_mtoa(self):
        sun = arnold_lights.arnold_light("directionalLight", {"lightAngle": 0.8})
        self.assertEqual(sun.params["angle"], 0.8)
        sun_ai = arnold_lights.arnold_light("directionalLight", {"lightAngle": 0.8, "aiAngle": 2.0})
        self.assertEqual(sun_ai.params["angle"], 2.0)
        point = arnold_lights.arnold_light("pointLight", {"lightRadius": 0.3})
        self.assertEqual(point.params["radius"], 0.3)
        point_ai = arnold_lights.arnold_light("pointLight", {"lightRadius": 0.3, "aiRadius": 1.0})
        self.assertEqual(point_ai.params["radius"], 1.0)

    def test_temperature_color_has_unit_max_channel(self):
        # cycles_render's mesh lights multiply their colour by it.
        for kelvin in (2000, 3200, 6500, 10000):
            with self.subTest(kelvin=kelvin):
                colour = arnold_lights.temperature_color(kelvin)
                self.assertAlmostEqual(max(colour), 1.0, places=6)
                self.assertTrue(all(c >= 0.0 for c in colour))
        warm, cool = arnold_lights.temperature_color(3200), arnold_lights.temperature_color(10000)
        self.assertGreater(warm[0], warm[2])
        self.assertGreater(cool[2], cool[0])

    def test_mesh_light_strength(self):
        # Arnold's aiMeshLight: intensity * 2^exposure, over the world area when normalized.
        self.assertAlmostEqual(arnold_lights.mesh_light_strength(5.0, 0.0, True, 4.0), 1.25)
        self.assertAlmostEqual(arnold_lights.mesh_light_strength(0.5, 2.0, False, 4.0), 2.0)
        self.assertEqual(arnold_lights.mesh_light_strength(5.0, 0.0, True, 0.0), 0.0)

    def test_legacy_exposure_factors(self):
        # The stops that keep scenes and presets from before the Arnold light units as bright as before.
        legacy = arnold_lights.LEGACY_EXPOSURE
        self.assertAlmostEqual(2 ** legacy["areaLight"], 1e4 * 0.25 / math.pi, places=6)
        self.assertAlmostEqual(2 ** legacy["pointLight"], 1e4 / (4 * math.pi), places=6)
        self.assertAlmostEqual(2 ** legacy["spotLight"], 1e4 / math.pi, places=6)
        self.assertAlmostEqual(2 ** legacy["directionalLight"], math.pi, places=6)
        self.assertAlmostEqual(2 ** legacy["meshLight"], 1e4 / math.pi, places=6)

    def test_from_rec709_matrices_invert_rendering_to_rec709(self):
        for space, inv in arnold_lights._RENDERING_TO_REC709.items():
            with self.subTest(space=space):
                fwd = arnold_lights._FROM_REC709[space]
                for i in range(3):
                    for j in range(3):
                        dot = sum(fwd[i][k] * inv[k][j] for k in range(3))
                        self.assertAlmostEqual(dot, 1.0 if i == j else 0.0, places=9)
                self.assertEqual(
                    tuple(round(c, 6) for c in arnold_lights.rec709_to_rendering_space((1.0, 1.0, 1.0), space)),
                    (1.0, 1.0, 1.0),
                )
        # Spot-check standard sRGB/Rec.709 (D65) -> ACEScg (AP1 D60) first row.
        for actual, expected in zip(arnold_lights._FROM_REC709["acescg"][0], (0.613097, 0.339523, 0.047379)):
            self.assertAlmostEqual(actual, expected, places=5)

    def test_blackbody_and_temperature_in_acescg(self):
        self.assertEqual(arnold_lights.rec709_to_rendering_space((0.8, 0.4, 0.2), None), (0.8, 0.4, 0.2))
        self.assertEqual(arnold_lights.rec709_to_rendering_space((0.8, 0.4, 0.2), "scene-linear Rec.709-sRGB"),
                         (0.8, 0.4, 0.2))
        for kelvin in (2000, 3200, 6500, 10000):
            with self.subTest(kelvin=kelvin):
                bb = arnold_lights.blackbody_in_space(kelvin, "ACEScg")
                self.assertTrue(all(c >= 0.0 for c in bb))
                col = arnold_lights.temperature_color(kelvin, "ACEScg")
                self.assertAlmostEqual(max(col), 1.0, places=6)
                self.assertTrue(all(c >= 0.0 for c in col))
        # At 3200 K, Rec.709 red peak (~1.679) compresses to ~1.339 in ACEScg -> scale is ~1.254x larger.
        scale_709 = arnold_lights.temperature_scale(3200)
        scale_aces = arnold_lights.temperature_scale(3200, "ACEScg")
        self.assertAlmostEqual(scale_aces, 1.0 / 1.3391, places=3)
        self.assertGreater(scale_aces, scale_709 * 1.2)
        self.assertAlmostEqual(arnold_lights.temperature_scale(3200, "lin_ap1_scene"), scale_aces, places=9)
        # At 6500 K, both spaces stay close to neutral white (Planckian 6500 K vs D65 is within ~4%).
        for c in arnold_lights.temperature_color(6500, "ACEScg"):
            self.assertAlmostEqual(c, 1.0, delta=0.05)

    def test_arnold_light_carries_optional_colorspace_and_rendering_space(self):
        plain = arnold_lights.arnold_light("areaLight", {"intensity": 1.0})
        self.assertNotIn("texture_colorspace", plain.params)
        self.assertNotIn("rendering_space", plain.params)
        dome = arnold_lights.arnold_light("aiSkyDomeLight", {"texture": "/sky.hdr",
                                                             "texture_colorspace": "scene-linear Rec.709-sRGB",
                                                             "rendering_space": "ACEScg"})
        self.assertEqual(dome.params["texture_colorspace"], "scene-linear Rec.709-sRGB")
        self.assertEqual(dome.params["rendering_space"], "ACEScg")


if __name__ == "__main__":
    unittest.main()
