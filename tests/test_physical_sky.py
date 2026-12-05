"""Pure-Python unit tests for Arnold aiPhysicalSky translation and Moldavite's physical sky model."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "maya_scripts")]

import arnold_lights  # noqa: E402
import maya_usd_lights as lights  # noqa: E402
import silica_pipeline as pipeline  # noqa: E402

# Stored kick 7.5.4.0 reference (arnold_reference.json -> cycles_lights_colorspace -> physical_sky_info)
# for white Lambert (albedo 1.0) under aiPhysicalSky(elevation=35, azimuth=45, turbidity=3.0) in ACEScg.
KICK_ELEV35_TURB3_ACESCG = (0.3196222376136575, 0.30072490026941523, 0.26895163499284536)


def horizontal_lambert_radiance(sky: np.ndarray) -> np.ndarray:
    """Reflected radiance (E_horiz / pi) of a unit-albedo horizontal Lambertian plane under a latlong sky."""
    h, w, _ = sky.shape
    v = (np.arange(h, dtype=np.float64) + 0.5) / h
    sin_lat = np.sin((0.5 - v) * math.pi)
    lat_top = (0.5 - np.arange(h, dtype=np.float64) / h) * math.pi
    lat_bot = (0.5 - (np.arange(h, dtype=np.float64) + 1.0) / h) * math.pi
    d_omega_row = (2.0 * math.pi / w) * (np.sin(lat_top) - np.sin(lat_bot))
    weight = np.maximum(sin_lat, 0.0) * d_omega_row
    irradiance = np.sum(sky.astype(np.float64) * weight[:, None, None], axis=(0, 1))
    return irradiance / math.pi


def total_solid_angle_integral(sky: np.ndarray) -> np.ndarray:
    """Integral of L(omega) d_omega over the full sphere."""
    h, w, _ = sky.shape
    lat_top = (0.5 - np.arange(h, dtype=np.float64) / h) * math.pi
    lat_bot = (0.5 - (np.arange(h, dtype=np.float64) + 1.0) / h) * math.pi
    d_omega_row = (2.0 * math.pi / w) * (np.sin(lat_top) - np.sin(lat_bot))
    return np.sum(sky.astype(np.float64) * d_omega_row[:, None, None], axis=(0, 1))


class PhysicalSkyParamsTest(unittest.TestCase):
    def test_mtoa_defaults_and_aliases(self):
        defaults = arnold_lights.physical_sky_params({})
        self.assertEqual(defaults["turbidity"], 3.0)
        self.assertEqual(defaults["ground_albedo"], (0.1, 0.1, 0.1))
        self.assertEqual(defaults["elevation"], 45.0)
        self.assertEqual(defaults["azimuth"], 90.0)
        self.assertEqual(defaults["intensity"], 1.0)
        self.assertEqual(defaults["sky_tint"], (1.0, 1.0, 1.0))
        self.assertTrue(defaults["enable_sun"])
        self.assertEqual(defaults["sun_size"], 0.51)
        self.assertEqual(defaults["sun_tint"], (1.0, 1.0, 1.0))
        self.assertTrue(defaults["use_degrees"])
        self.assertEqual(defaults["sun_direction"], (0.0, 1.0, 0.0))

        maya_case = arnold_lights.physical_sky_params({
            "turbidity": 12.0,
            "groundAlbedo": [(-0.2, 0.35, 1.4)],
            "elevation": 10.0,
            "azimuth": 60.0,
            "intensity": 4.0,
            "skyTint": [(0.8, 0.9, 1.1)],
            "enableSun": False,
            "sunSize": 1.2,
            "sunTint": [(1.0, 0.8, 0.6)],
            "useDegrees": False,
            "sunDirection": [(0.0, 0.6, 0.8)],
        })
        self.assertEqual(maya_case["turbidity"], 10.0)
        self.assertEqual(maya_case["ground_albedo"], (0.0, 0.35, 1.0))
        self.assertFalse(maya_case["enable_sun"])
        self.assertEqual(maya_case["sun_size"], 1.2)
        self.assertEqual(maya_case["sky_tint"], (0.8, 0.9, 1.1))
        self.assertEqual(maya_case["sun_tint"], (1.0, 0.8, 0.6))
        self.assertFalse(maya_case["use_degrees"])
        self.assertEqual(maya_case["sun_direction"], (0.0, 0.6, 0.8))

    def test_sun_direction_matches_arnold_axes(self):
        # azimuth=0 -> +X, azimuth=90 (Arnold default) -> +Z, elevation=90 -> +Y
        sx, sy, sz = pipeline.physical_sky_sun_direction(0.0, 0.0)
        self.assertAlmostEqual(sx, 1.0, places=6)
        self.assertAlmostEqual(sy, 0.0, places=6)
        self.assertAlmostEqual(sz, 0.0, places=6)

        sx, sy, sz = pipeline.physical_sky_sun_direction(0.0, 90.0)
        self.assertAlmostEqual(sx, 0.0, places=6)
        self.assertAlmostEqual(sy, 0.0, places=6)
        self.assertAlmostEqual(sz, 1.0, places=6)

        sx, sy, sz = pipeline.physical_sky_sun_direction(90.0, 137.0)
        self.assertAlmostEqual(sx, 0.0, places=6)
        self.assertAlmostEqual(sy, 1.0, places=6)
        self.assertAlmostEqual(sz, 0.0, places=6)

        sx, sy, sz = pipeline.physical_sky_sun_direction(use_degrees=False, sun_direction=(0.0, 3.0, 4.0))
        self.assertAlmostEqual(sx, 0.0, places=6)
        self.assertAlmostEqual(sy, 0.6, places=6)
        self.assertAlmostEqual(sz, 0.8, places=6)


class PhysicalSkyRadiometryTest(unittest.TestCase):
    def test_matches_kick_acescg_reference_at_elev35_turb3(self):
        sky = pipeline.evaluate_physical_sky_array(
            512, 256,
            elevation=35.0,
            azimuth=45.0,
            turbidity=3.0,
            ground_albedo=(0.1, 0.1, 0.1),
            intensity=1.0,
            enable_sun=True,
            rendering_space="ACEScg",
        )
        lambert = horizontal_lambert_radiance(sky)
        for ch, (actual, expected) in enumerate(zip(lambert, KICK_ELEV35_TURB3_ACESCG)):
            ratio = actual / expected
            self.assertAlmostEqual(ratio, 1.0, delta=0.02, msg=f"channel {ch}: actual={actual} expected={expected} ratio={ratio}")

    def test_lower_hemisphere_is_zero(self):
        sky = pipeline.evaluate_physical_sky_array(
            128, 64, elevation=45.0, azimuth=60.0, turbidity=3.0, ground_albedo=(0.5, 0.5, 0.5)
        )
        self.assertEqual(float(np.max(np.abs(sky[32:, :, :]))), 0.0)
        self.assertGreater(float(np.mean(sky[:32, :, :])), 0.0)

    def test_sun_on_off_and_sun_size_conserve_irradiance(self):
        sky_off = pipeline.evaluate_physical_sky_array(
            512, 256, elevation=45.0, azimuth=60.0, turbidity=2.0, enable_sun=False
        )
        sky_on_default = pipeline.evaluate_physical_sky_array(
            512, 256, elevation=45.0, azimuth=60.0, turbidity=2.0, enable_sun=True, sun_size=0.51
        )
        sky_on_wide = pipeline.evaluate_physical_sky_array(
            512, 256, elevation=45.0, azimuth=60.0, turbidity=2.0, enable_sun=True, sun_size=4.0
        )
        sun_only_default = sky_on_default - sky_off
        sun_only_wide = sky_on_wide - sky_off
        self.assertGreaterEqual(float(sun_only_default.min()), -1e-6)
        self.assertGreater(float(sun_only_default.max()), float(sun_only_wide.max()) * 5.0)

        expected_irrad = np.asarray(pipeline.physical_sky_sun_irradiance(45.0, 2.0))
        int_default = total_solid_angle_integral(sun_only_default)
        int_wide = total_solid_angle_integral(sun_only_wide)
        np.testing.assert_allclose(int_default, expected_irrad, rtol=2e-3)
        np.testing.assert_allclose(int_wide, expected_irrad, rtol=2e-3)

    def test_sun_peak_lands_at_domelight_latlong_coordinates(self):
        w, h = 512, 256
        elev, azim = 45.0, 60.0
        sky_off = pipeline.evaluate_physical_sky_array(w, h, elevation=elev, azimuth=azim, enable_sun=False)
        sky_on = pipeline.evaluate_physical_sky_array(w, h, elevation=elev, azimuth=azim, enable_sun=True)
        diff = (sky_on - sky_off).sum(axis=-1)
        peak_row, peak_col = np.unravel_index(int(np.argmax(diff)), diff.shape)
        u = (peak_col + 0.5) / w
        v = (peak_row + 0.5) / h
        lat = (0.5 - v) * math.pi
        dx = math.cos(lat) * math.sin(2.0 * math.pi * u)
        dy = math.sin(lat)
        dz = -math.cos(lat) * math.cos(2.0 * math.pi * u)
        sx, sy, sz = pipeline.physical_sky_sun_direction(elev, azim)
        dot = dx * sx + dy * sy + dz * sz
        self.assertGreater(dot, math.cos(math.radians(1.0)))

    def test_intensity_tints_albedo_and_sweep_trends(self):
        base = pipeline.evaluate_physical_sky_array(128, 64, elevation=45.0, turbidity=2.0, intensity=1.0)
        quad = pipeline.evaluate_physical_sky_array(128, 64, elevation=45.0, turbidity=2.0, intensity=4.0)
        np.testing.assert_allclose(quad, base * 4.0, rtol=1e-5, atol=1e-6)

        sky_untinted = pipeline.evaluate_physical_sky_array(128, 64, elevation=45.0, enable_sun=False)
        sky_tinted = pipeline.evaluate_physical_sky_array(
            128, 64, elevation=45.0, enable_sun=False, sky_tint=(0.5, 1.0, 2.0)
        )
        np.testing.assert_allclose(sky_tinted, sky_untinted * np.array([0.5, 1.0, 2.0], dtype=np.float32), rtol=1e-5)

        dark_ground = horizontal_lambert_radiance(
            pipeline.evaluate_physical_sky_array(128, 64, elevation=45.0, turbidity=6.0, ground_albedo=(0.0, 0.0, 0.0), enable_sun=False)
        )
        bright_ground = horizontal_lambert_radiance(
            pipeline.evaluate_physical_sky_array(128, 64, elevation=45.0, turbidity=6.0, ground_albedo=(0.5, 0.5, 0.5), enable_sun=False)
        )
        self.assertTrue(np.all(bright_ground > dark_ground))

        # Elevation monotonicity for both sun on and sun off
        for enable_sun in (False, True):
            for turb in (2.0, 6.0):
                vals = [
                    float(horizontal_lambert_radiance(
                        pipeline.evaluate_physical_sky_array(256, 128, elevation=el, turbidity=turb, enable_sun=enable_sun)
                    ).mean())
                    for el in (10.0, 45.0, 80.0)
                ]
                self.assertLess(vals[0], vals[1], (enable_sun, turb, vals))
                self.assertLess(vals[1], vals[2], (enable_sun, turb, vals))

        # Sun warms at low elevation and attenuates with turbidity; diffuse sky brightens with turbidity at 45/80 deg.
        sun_10 = pipeline.physical_sky_sun_irradiance(10.0, 2.0)
        sun_80 = pipeline.physical_sky_sun_irradiance(80.0, 2.0)
        self.assertGreater(sun_10[0] / sun_10[2], sun_80[0] / sun_80[2])
        sun_45_t2 = pipeline.physical_sky_sun_irradiance(45.0, 2.0)
        sun_45_t6 = pipeline.physical_sky_sun_irradiance(45.0, 6.0)
        self.assertGreater(sum(sun_45_t2), sum(sun_45_t6))


class MayaUsdPhysicalSkyTranslationTest(unittest.TestCase):
    def test_skydome_with_ai_physical_sky_translates_without_warning_and_caches(self):
        class FakeCmds:
            def __init__(self, sky_intensity=1.0):
                self.types = {"DomeShape": "aiSkyDomeLight", "SkyTex": "aiPhysicalSky"}
                self.conns = {"DomeShape.color": ["SkyTex"]}
                self.attrs = {
                    "DomeShape.intensity": 1.5,
                    "DomeShape.aiExposure": 0.0,
                    "DomeShape.color": [(0.0, 0.0, 0.0)],
                    "DomeShape.camera": 1.0,
                    "DomeShape.format": 2,
                    "SkyTex.turbidity": 2.0,
                    "SkyTex.groundAlbedo": [(0.1, 0.1, 0.1)],
                    "SkyTex.elevation": 45.0,
                    "SkyTex.azimuth": 60.0,
                    "SkyTex.intensity": sky_intensity,
                    "SkyTex.skyTint": [(1.0, 1.0, 1.0)],
                    "SkyTex.enableSun": True,
                    "SkyTex.sunSize": 0.51,
                    "SkyTex.sunTint": [(1.0, 1.0, 1.0)],
                    "SkyTex.useDegrees": True,
                }

            def nodeType(self, node):
                return self.types[node]

            def listConnections(self, plug, **_kwargs):
                return list(self.conns.get(plug, ()))

            def attributeQuery(self, attr, node, exists=True):
                return f"{node}.{attr}" in self.attrs

            def getAttr(self, plug):
                return self.attrs[plug]

        with tempfile.TemporaryDirectory(prefix="silica_sky_cache_") as tmp:
            with mock.patch.dict("os.environ", {"SILICA_TEXTURE_CACHE_DIR": tmp}), \
                 mock.patch.object(lights, "_maya_color_context", return_value=(True, "ACEScg")), \
                 mock.patch.object(lights, "_maya_ocio_config_path", return_value=""), \
                 mock.patch.object(pipeline, "find_tool", return_value=None):
                attrs_1 = lights.read_maya_light(FakeCmds(sky_intensity=1.0), "DomeShape")
                attrs_4 = lights.read_maya_light(FakeCmds(sky_intensity=4.0), "DomeShape")

                self.assertNotIn("color_driver", attrs_1)
                self.assertEqual(attrs_1["texture_colorspace"], "data")
                self.assertEqual(attrs_1["texture"], attrs_4["texture"])
                self.assertTrue(Path(attrs_1["texture"]).is_file())

                usd_1 = lights.usdlux_for_maya_light("aiSkyDomeLight", attrs_1)
                usd_4 = lights.usdlux_for_maya_light("aiSkyDomeLight", attrs_4)
                self.assertEqual(usd_1.usd_type, "DomeLight")
                self.assertEqual(usd_1.warnings, [])
                self.assertEqual(usd_1.inputs["color"], (1.0, 1.0, 1.0))
                self.assertAlmostEqual(usd_1.inputs["intensity"], 1.5)
                self.assertAlmostEqual(usd_4.inputs["intensity"], 6.0)
                self.assertEqual(usd_1.primvars[lights.TEXTURE_COLORSPACE_PRIMVAR], "data")

    def test_ambient_dome_with_ai_physical_sky(self):
        class FakeCmds:
            types = {"AmbShape": "ambientLight", "SkyTex": "aiPhysicalSky"}
            conns = {"AmbShape.color": ["SkyTex"]}
            attrs = {"AmbShape.intensity": 2.0, "SkyTex.elevation": 30.0, "SkyTex.intensity": 3.0}

            def nodeType(self, node):
                return self.types[node]

            def listConnections(self, plug, **_kwargs):
                return list(self.conns.get(plug, ()))

            def attributeQuery(self, attr, node, exists=True):
                return f"{node}.{attr}" in self.attrs

            def getAttr(self, plug):
                return self.attrs[plug]

        with tempfile.TemporaryDirectory(prefix="silica_sky_amb_") as tmp:
            with mock.patch.dict("os.environ", {"SILICA_TEXTURE_CACHE_DIR": tmp}), \
                 mock.patch.object(lights, "_maya_color_context", return_value=(False, "")), \
                 mock.patch.object(pipeline, "find_tool", return_value=None):
                attrs = lights.read_maya_light(FakeCmds(), "AmbShape")
                usd = lights.usdlux_for_maya_light("ambientLight", attrs)
                self.assertIsNotNone(usd)
                self.assertEqual(usd.usd_type, "DomeLight")
                self.assertAlmostEqual(usd.inputs["intensity"], 6.0)


class VerifyPhysicalSkyHelpersTest(unittest.TestCase):
    def test_case_grid_and_synthetic_chrome_ball_regions(self):
        import verify_cycles_physical_sky as vps

        specs = vps.build_case_specs()
        self.assertEqual(len(specs), 24)
        self.assertEqual({s["enable_sun"] for s in specs}, {True, False})
        self.assertEqual({int(s["elevation"]) for s in specs}, {10, 45, 80})
        self.assertEqual({int(s["turbidity"]) for s in specs}, {2, 6})
        self.assertEqual({int(s["intensity"]) for s in specs}, {1, 4})

        size = vps.SIZE
        rows, cols = np.indices((size, size), dtype=np.float64)
        wx = ((cols + 0.5) / size - 0.5) * vps.ORTHO_WIDTH
        wz = ((rows + 0.5) / size - 0.5) * vps.ORTHO_WIDTH
        dx_ball = wx - vps.BALL_CENTER[0]
        dz_ball = wz - vps.BALL_CENTER[2]
        r2 = dx_ball * dx_ball + dz_ball * dz_ball
        on_ball = r2 < (vps.BALL_RADIUS * vps.BALL_RADIUS)
        nx = np.where(on_ball, dx_ball / vps.BALL_RADIUS, 0.0)
        nz = np.where(on_ball, dz_ball / vps.BALL_RADIUS, 0.0)
        ny = np.sqrt(np.maximum(1.0 - nx * nx - nz * nz, 0.0))
        rx, ry, rz = 2.0 * nx * ny, 2.0 * ny * ny - 1.0, 2.0 * nz * ny

        for elev in (10.0, 45.0, 80.0):
            masks = vps.region_masks(elev, vps.AZIMUTH_DEG, size=size)
            keys = list(masks.keys())
            for i, k1 in enumerate(keys):
                for k2 in keys[i + 1:]:
                    self.assertFalse(bool(np.any(masks[k1] & masks[k2])), (elev, k1, k2))

            # Render synthetic image with sun_size=4 deg so single-ray mirror lookup resolves the sun highlight.
            sky_off = pipeline.evaluate_physical_sky_array(
                512, 256, elevation=elev, azimuth=vps.AZIMUTH_DEG, turbidity=2.0,
                enable_sun=False, sun_size=4.0, rendering_space="ACEScg",
            )
            sky_on = pipeline.evaluate_physical_sky_array(
                512, 256, elevation=elev, azimuth=vps.AZIMUTH_DEG, turbidity=2.0,
                enable_sun=True, sun_size=4.0, rendering_space="ACEScg",
            )

            def synth(sky_map):
                img = np.zeros((size, size, 3), dtype=np.float32)
                lam = horizontal_lambert_radiance(sky_map).astype(np.float32)
                img[masks["white"]] = lam
                img[masks["grey"]] = lam * vps.GREY_ALBEDO
                lat = np.arcsin(np.clip(ry, -1.0, 1.0))
                u = (np.arctan2(rx, -rz) / (2.0 * math.pi)) % 1.0
                v = 0.5 - lat / math.pi
                ci = np.clip((u * sky_map.shape[1]).astype(np.int64), 0, sky_map.shape[1] - 1)
                ri = np.clip((v * sky_map.shape[0]).astype(np.int64), 0, sky_map.shape[0] - 1)
                img[on_ball] = sky_map[ri[on_ball], ci[on_ball]]
                return img

            m_off = vps.measure_image(synth(sky_off), elevation_deg=elev, enable_sun=False)
            m_on = vps.measure_image(synth(sky_on), elevation_deg=elev, enable_sun=True)
            pred_xy = vps.ball_sun_pixel(elev, vps.AZIMUTH_DEG, size=size)
            self.assertLess(math.dist(m_on["sun_xy"], pred_xy), 1.0, (elev, m_on["sun_xy"], pred_xy))
            # Sky mask must not be polluted by the solar disc turning on.
            np.testing.assert_allclose(m_on["ball_sky"], m_off["ball_sky"], rtol=1e-5, atol=1e-6)
            self.assertGreater(sum(m_on["ball_sun"]), sum(m_off["ball_sun"]) * 10.0)

            ratios = vps.region_ratios(m_on, m_on)
            self.assertAlmostEqual(ratios["white"]["luma"], 1.0, places=6)
            self.assertEqual(ratios["sun_spot_offset_px"], 0.0)
            formatted = vps.format_case_report(specs[0], ratios)
            self.assertIn("white=1.0000", formatted)


if __name__ == "__main__":
    unittest.main()
