"""Pure-Python unit tests for tests/attribute_sweep.py and tests/attribute_sweep_cases.json."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT / "tests"), str(PROJECT / "maya_scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import attribute_sweep as sweep  # noqa: E402
import cycles_materials  # noqa: E402
import maya_usd_lights  # noqa: E402


def _rot_xyz_vec(rx_deg: float, ry_deg: float, rz_deg: float, vec: tuple[float, float, float]) -> np.ndarray:
    """Apply Maya's default xyz rotation order R = Rz * Ry * Rx to a 3D vector."""
    rx, ry, rz = map(math.radians, (rx_deg, ry_deg, rz_deg))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx @ np.asarray(vec, dtype=np.float64)


class CaseTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = sweep.load_case_table()
        cls.all_cases = sweep.expand_cases(cls.table)

    def test_all_required_node_types_present(self) -> None:
        expected_surfaces = {
            "aiStandardSurface", "standardSurface", "openPBRSurface",
            "lambert", "blinn", "phong", "phongE", "anisotropic",
            "aiStandardHair", "aiStandardVolume",
        }
        expected_lights = {
            "point", "spot", "area", "directional",
            "aiAreaLight", "aiSkyDomeLight", "aiMeshLight", "aiPhotometricLight",
        }
        self.assertEqual(set(self.table["nodes"].keys()), expected_surfaces | expected_lights)
        self.assertEqual(self.table["nodes"]["aiStandardHair"]["rig"], "curves")
        self.assertEqual(self.table["nodes"]["aiStandardVolume"]["rig"], "volume")
        for light in expected_lights:
            self.assertEqual(self.table["nodes"][light]["category"], "light")
            self.assertEqual(self.table["nodes"][light]["rig"], "light")

    def test_attribute_value_levels(self) -> None:
        for node_name, spec in self.table["nodes"].items():
            self.assertGreater(len(spec["attributes"]), 0, node_name)
            for attr in spec["attributes"]:
                levels = set(attr["values"].keys())
                if attr["type"] == "bool":
                    self.assertEqual(levels, {"default", "extreme"}, (node_name, attr["name"]))
                    self.assertNotEqual(attr["values"]["default"], attr["values"]["extreme"])
                else:
                    self.assertEqual(levels, {"default", "mid", "extreme"}, (node_name, attr["name"]))

    def test_pairs_and_unique_case_ids(self) -> None:
        self.assertGreaterEqual(len(self.table["pairs"]), 20)
        ids = [c.case_id for c in self.all_cases]
        self.assertEqual(len(ids), len(set(ids)))
        for cid in ids:
            self.assertRegex(cid, r"^[A-Za-z0-9_]+$")

    def test_subset_first20(self) -> None:
        first20 = sweep.select_cases(self.table, subset="first20")
        self.assertEqual(len(first20), 20)
        self.assertTrue(all(c.node == "aiStandardSurface" for c in first20))
        self.assertEqual({c.lighting for c in first20}, {"distant_30", "distant_70", "dome"})
        ids = {c.case_id for c in first20}
        for mut_name, mut_spec in self.table["mutations"].items():
            self.assertTrue(
                ids.intersection(mut_spec["sentinel_cases"]),
                f"first20 must include a sentinel case for mutation {mut_name}",
            )

    def test_subset_pinned40(self) -> None:
        pinned40 = sweep.select_cases(self.table, subset="pinned40")
        self.assertEqual(len(pinned40), 40)
        # Covers every single node type in the table!
        self.assertEqual({c.node for c in pinned40}, set(self.table["nodes"].keys()))
        self.assertTrue(any(c.is_pair for c in pinned40))
        ids = {c.case_id for c in pinned40}
        for mut_name, mut_spec in self.table["mutations"].items():
            self.assertTrue(
                ids.intersection(mut_spec["sentinel_cases"]),
                f"pinned40 must include a sentinel case for mutation {mut_name}",
            )

    def test_filtering_and_errors(self) -> None:
        only_spot = sweep.select_cases(self.table, subset="all", nodes=["spot"])
        self.assertTrue(only_spot and all(c.node == "spot" and c.lighting == "self" for c in only_spot))

        grazing_lambert = sweep.select_cases(self.table, subset="all", nodes=["lambert"], lightings=["distant_70"])
        self.assertEqual(len(grazing_lambert), 18)
        self.assertTrue(all(c.lighting == "distant_70" for c in grazing_lambert))

        counts = sweep.count_cases_by_node(self.all_cases)
        self.assertEqual(sum(counts.values()), len(self.all_cases))
        self.assertGreater(counts["aiStandardSurface"], 300)

        with self.assertRaises(ValueError):
            sweep.select_cases(self.table, subset="nonexistent")
        with self.assertRaises(ValueError):
            sweep.select_cases(self.table, nodes=["bogusNode"])
        with self.assertRaises(ValueError):
            sweep.select_cases(self.table, lightings=["bogusLight"])
        with self.assertRaises(ValueError):
            sweep.select_cases(self.table, case_ids=["bogus__case"])


class RigAndAssetTests(unittest.TestCase):
    def test_distant_light_angle_matches_view_axis(self) -> None:
        tilt = -15.0
        cam_pos = np.asarray(sweep.camera_position(6.0, tilt), dtype=np.float64)
        view_axis = cam_pos / np.linalg.norm(cam_pos)
        for expected_deg in (30.0, 70.0):
            rx, ry, rz = sweep.distant_light_rotation(expected_deg, tilt)
            # Maya directionalLight points along -Z, so vector toward light is R * (0, 0, 1).
            to_light = _rot_xyz_vec(rx, ry, rz, (0.0, 0.0, 1.0))
            actual_deg = math.degrees(math.acos(float(np.clip(np.dot(to_light, view_axis), -1.0, 1.0))))
            self.assertAlmostEqual(actual_deg, expected_deg, places=6)
            self.assertGreater(to_light[1], 0.0, "light must stay above the ground plane")

    def test_aim_rotation(self) -> None:
        for pos in ((0.0, 4.0, 0.0), (2.5, 2.5, 3.5), (-3.0, 1.0, 2.0), (0.0, 0.0, 5.0)):
            rx, ry, rz = sweep.aim_rotation(pos, (0.0, 0.0, 0.0))
            aimed = _rot_xyz_vec(rx, ry, rz, (0.0, 0.0, -1.0))
            expected = -np.asarray(pos, dtype=np.float64)
            expected /= np.linalg.norm(expected)
            np.testing.assert_allclose(aimed, expected, atol=1e-6)

    def test_hair_strand_points_bounds(self) -> None:
        strands = sweep.hair_strand_points()
        self.assertEqual(len(strands), 7 * 16)
        max_r = max(math.sqrt(x * x + y * y + z * z) for s in strands for (x, y, z) in s)
        self.assertGreater(max_r, 0.85)
        self.assertLess(max_r, 1.25)

    def test_procedural_dome_hdr_deterministic(self) -> None:
        with TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "a.hdr"
            p2 = Path(tmp) / "b.hdr"
            h1 = sweep.write_dome_hdr(p1, width=32, height=16)
            h2 = sweep.write_dome_hdr(p2, width=32, height=16)
            self.assertEqual(h1, h2)
            raw = p1.read_bytes()
            self.assertTrue(raw.startswith(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 16 +X 32\n"))
            header_end = raw.index(b"+X 32\n") + len(b"+X 32\n")
            self.assertEqual(len(raw) - header_end, 32 * 16 * 4)

    def test_ies_fixture_valid_for_cycles_and_deterministic(self) -> None:
        with TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "fixture1.ies"
            p2 = Path(tmp) / "fixture2.ies"
            h1 = sweep.write_ies_fixture(p1)
            h2 = sweep.write_ies_fixture(p2)
            self.assertEqual(h1, h2)
            # Must pass Moldavite's real LM-63 validator.
            maya_usd_lights._check_ies(str(p1))

    def test_parse_maya_enum(self) -> None:
        self.assertEqual(
            sweep.parse_maya_enum(["diffusion:randomwalk:randomwalk_v2"]),
            {0: "diffusion", 1: "randomwalk", 2: "randomwalk_v2"},
        )
        self.assertEqual(
            sweep.parse_maya_enum(["none=0:density=2:blackbody=3"]),
            {0: "none", 2: "density", 3: "blackbody"},
        )
        self.assertEqual(sweep.parse_maya_enum([]), {})


class CacheKeyTests(unittest.TestCase):
    SAMPLE_ASS_A = """### exported: Wed Dec 2 12:00:00 2026
### from: /tmp/run_A/scene.mb
options
{
 AA_samples 4
}
driver_exr
{
 name defaultArnoldDriver
 filename "/tmp/run_A/cases/c1/arnold.exr"
}
image
{
 name SweepDomeFile
 filename "/tmp/assets_A/sweep_dome.hdr"
}
standard_surface
{
 name SweepMat
 diffuse_roughness 0.5
}
"""

    SAMPLE_ASS_B = """### exported: Thu Dec 3 09:15:30 2026
### from: /tmp/run_B/scene.mb
options
{
 AA_samples 4
}
driver_exr
{
 name defaultArnoldDriver
 filename "/tmp/run_B/cases/c1/arnold.exr"
}
image
{
 name SweepDomeFile
 filename "/tmp/assets_B/sweep_dome.hdr"
}
standard_surface
{
 name SweepMat
 diffuse_roughness 0.5
}
"""

    def test_cache_key_ignores_timestamps_and_temp_paths(self) -> None:
        k1 = sweep.kick_exr_cache_key(
            self.SAMPLE_ASS_A, "5.6.0.0", width=160, height=160, aa=4,
            asset_hashes={"/tmp/assets_A/sweep_dome.hdr": "deadbeef"},
        )
        k2 = sweep.kick_exr_cache_key(
            self.SAMPLE_ASS_B, "5.6.0.0", width=160, height=160, aa=4,
            asset_hashes={"/tmp/assets_B/sweep_dome.hdr": "deadbeef"},
        )
        self.assertEqual(k1, k2)

    def test_cache_key_invalidates_on_ass_mtoa_size_aa_or_asset_change(self) -> None:
        base = sweep.kick_exr_cache_key(
            self.SAMPLE_ASS_A, "5.6.0.0", width=160, height=160, aa=4,
            asset_hashes={"/tmp/assets_A/sweep_dome.hdr": "hash1"},
        )
        diff_ass = sweep.kick_exr_cache_key(
            self.SAMPLE_ASS_A.replace("diffuse_roughness 0.5", "diffuse_roughness 1.0"),
            "5.6.0.0", width=160, height=160, aa=4,
            asset_hashes={"/tmp/assets_A/sweep_dome.hdr": "hash1"},
        )
        diff_mtoa = sweep.kick_exr_cache_key(
            self.SAMPLE_ASS_A, "5.6.1.0", width=160, height=160, aa=4,
            asset_hashes={"/tmp/assets_A/sweep_dome.hdr": "hash1"},
        )
        diff_size = sweep.kick_exr_cache_key(
            self.SAMPLE_ASS_A, "5.6.0.0", width=192, height=192, aa=4,
            asset_hashes={"/tmp/assets_A/sweep_dome.hdr": "hash1"},
        )
        diff_aa = sweep.kick_exr_cache_key(
            self.SAMPLE_ASS_A, "5.6.0.0", width=160, height=160, aa=6,
            asset_hashes={"/tmp/assets_A/sweep_dome.hdr": "hash1"},
        )
        diff_asset = sweep.kick_exr_cache_key(
            self.SAMPLE_ASS_A, "5.6.0.0", width=160, height=160, aa=4,
            asset_hashes={"/tmp/assets_A/sweep_dome.hdr": "hash2"},
        )
        self.assertEqual(len({base, diff_ass, diff_mtoa, diff_size, diff_aa, diff_asset}), 6)

    def test_cache_store_and_load_roundtrip(self) -> None:
        with TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            src = Path(tmp) / "arnold.exr"
            src.write_bytes(b"FAKE_EXR_BYTES_12345")
            key = "abc123"
            self.assertIsNone(sweep.load_cached_kick_exr(cache_dir, key))
            stored = sweep.store_cached_kick_exr(cache_dir, key, src, {"mtoa_version": "5.6"})
            loaded = sweep.load_cached_kick_exr(cache_dir, key)
            self.assertEqual(loaded, stored)
            self.assertEqual(loaded.read_bytes(), b"FAKE_EXR_BYTES_12345")


class MetricsTests(unittest.TestCase):
    @staticmethod
    def _synthetic_sphere(size: int = 64, *, scale: float = 1.0, rgb: tuple = (0.5, 0.5, 0.5)) -> np.ndarray:
        img = np.zeros((size, size, 3), dtype=np.float64)
        mask = sweep.sphere_interior_mask(size, size, ortho_width=2.6, sphere_radius=1.0, interior_fraction=1.0)
        j, i = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64))
        x = (j + 0.5) / size * 2.6 - 1.3
        y = 1.3 - (i + 0.5) / size * 2.6
        # Half-lit hemisphere shading (light from right-front)
        ndotl = np.clip(0.6 * x + 0.8 * np.sqrt(np.clip(1.0 - x * x - y * y, 0.0, 1.0)), 0.0, 1.0)
        for ch in range(3):
            img[..., ch] = np.where(mask, ndotl * rgb[ch] * scale, 0.1)
        return img

    def test_identical_images_pass(self) -> None:
        ref = self._synthetic_sphere()
        m = sweep.compute_case_metrics(ref, ref)
        self.assertTrue(m["passed"])
        self.assertEqual(m["mean_luma_ratio"], 1.0)
        self.assertEqual(m["p95_rel_err"], 0.0)
        self.assertGreater(m["lit_pixels"], 500)

    def test_within_tolerance_passes(self) -> None:
        ref = self._synthetic_sphere()
        rng = np.random.default_rng(42)
        noisy = ref * (1.015 + rng.normal(0.0, 0.008, size=ref.shape))
        m = sweep.compute_case_metrics(noisy, ref)
        self.assertTrue(m["passed"], m)
        self.assertGreaterEqual(m["mean_luma_ratio"], 0.97)
        self.assertLessEqual(m["mean_luma_ratio"], 1.03)
        self.assertLess(m["p95_rel_err"], 0.05)

    def test_ratio_failure(self) -> None:
        ref = self._synthetic_sphere()
        bright = self._synthetic_sphere(scale=1.05)
        m = sweep.compute_case_metrics(bright, ref)
        self.assertFalse(m["passed"])
        self.assertAlmostEqual(m["mean_luma_ratio"], 1.05, places=4)
        self.assertIn("ratio=", m["reason"])

    def test_localized_p95_failure_despite_good_mean_ratio(self) -> None:
        ref = self._synthetic_sphere()
        bad = ref.copy()
        inside = sweep.sphere_interior_mask(64, 64)
        ys, xs = np.where(inside & (ref[..., 0] > 0.1))
        # Perturb 12% of lit pixels by +12% -> mean ratio shifts ~1.4% (passes 0.97..1.03), but p95 >= 12% fails!
        count = max(1, int(0.12 * len(ys)))
        bad[ys[:count], xs[:count]] *= 1.12
        m = sweep.compute_case_metrics(bad, ref)
        self.assertTrue(0.97 <= m["mean_luma_ratio"] <= 1.03, m)
        self.assertFalse(m["passed"])
        self.assertGreater(m["p95_rel_err"], 0.05)

    def test_color_hue_mismatch_caught_by_rgb_p95(self) -> None:
        # Construct two colours with identical Rec.709 luminance (~0.5) but different hues.
        ref = self._synthetic_sphere(rgb=(0.5, 0.5, 0.5))
        # 0.2126*0.9 + 0.7152*0.4 + 0.0722*0.3125 ~= 0.5000
        tinted = self._synthetic_sphere(rgb=(0.9, 0.4, 0.3125))
        m = sweep.compute_case_metrics(tinted, ref)
        self.assertAlmostEqual(m["mean_luma_ratio"], 1.0, places=2)
        self.assertFalse(m["passed"])
        self.assertGreater(m["p95_rgb_rel_err"], 0.25)

    def test_specular_spike_does_not_mask_out_diffuse_body(self) -> None:
        ref = self._synthetic_sphere()
        # Inject a 30.0 specular spike on 4 centre pixels; lit pixel count should stay high.
        ref[31:33, 31:33, :] = 30.0
        m = sweep.compute_case_metrics(ref, ref)
        self.assertTrue(m["passed"])
        self.assertGreater(m["lit_pixels"], 500)

    def test_black_and_nan_handling(self) -> None:
        black = np.zeros((32, 32, 3), dtype=np.float64)
        m_both_black = sweep.compute_case_metrics(black, black)
        self.assertTrue(m_both_black["passed"])

        lit = self._synthetic_sphere(size=32)
        m_kick_black = sweep.compute_case_metrics(lit, black)
        self.assertFalse(m_kick_black["passed"])
        self.assertIn("kick rendered black", m_kick_black["reason"])

        with_nan = lit.copy()
        with_nan[16, 16, 0] = np.nan
        m_nan = sweep.compute_case_metrics(with_nan, lit)
        self.assertFalse(m_nan["passed"])
        self.assertEqual(m_nan["non_finite_cycles"], 1)

        # NaN outside sphere silhouette should NOT fail the sphere metric.
        outside_nan = lit.copy()
        outside_nan[0, 0, 0] = np.nan
        m_out = sweep.compute_case_metrics(outside_nan, lit)
        self.assertTrue(m_out["passed"])


class MutationTests(unittest.TestCase):
    @staticmethod
    def _sample_standard_attrs() -> dict:
        return {
            "base": 1.0,
            "baseColor": (0.5, 0.5, 0.5),
            "diffuseRoughness": 1.0,
            "metalness": 0.0,
            "specular": 1.0,
            "specularColor": (1.0, 1.0, 1.0),
            "specularRoughness": 0.5,
            "specularAnisotropy": 0.0,
            "specularIOR": 1.5,
            "transmission": 0.0,
            "transmissionColor": (1.0, 1.0, 1.0),
            "subsurface": 0.0,
            "subsurfaceColor": (1.0, 1.0, 1.0),
            "subsurfaceRadius": (1.0, 0.5, 0.25),
            "subsurfaceScale": 1.0,
            "coat": 1.0,
            "coatColor": (1.0, 1.0, 1.0),
            "coatRoughness": 0.1,
            "coatIOR": 1.5,
            "sheen": 0.0,
            "sheenColor": (1.0, 1.0, 1.0),
            "sheenRoughness": 0.3,
            "thinFilmThickness": 0.0,
            "thinFilmIOR": 1.5,
            "emission": 0.0,
            "emissionColor": (1.0, 1.0, 1.0),
            "opacity": (1.0, 1.0, 1.0),
            "thinWalled": False,
        }

    def test_apply_mutations_breaks_and_restores_cycles_materials(self) -> None:
        attrs = self._sample_standard_attrs()
        before = cycles_materials.standard_to_principled(attrs.__getitem__)
        self.assertEqual(before["diffuse_roughness"], -1.0)
        self.assertEqual(before["roughness"], 0.5)
        self.assertEqual(before["coat_weight"], 1.0)

        with sweep.apply_mutations(cycles_materials, sweep.MUTATION_NAMES):
            mutated = cycles_materials.standard_to_principled(attrs.__getitem__)
            self.assertEqual(mutated["diffuse_roughness"], 1.0)
            self.assertAlmostEqual(mutated["roughness"], 0.25)
            self.assertEqual(mutated["coat_weight"], 0.0)

        after = cycles_materials.standard_to_principled(attrs.__getitem__)
        self.assertEqual(after, before)

    def test_evaluate_mutation_self_test(self) -> None:
        table = sweep.load_case_table()
        all_flagged = [
            {"case_id": "aiStandardSurface__diffuseRoughness__extreme__distant_70", "status": "fail"},
            {"case_id": "aiStandardSurface__specularRoughness__mid__distant_30", "status": "fail"},
            {"case_id": "aiStandardSurface__coat__extreme__dome", "status": "fail"},
        ]
        res_ok = sweep.evaluate_mutation_self_test(all_flagged, table)
        self.assertTrue(res_ok["all_detected"])

        one_missed = [
            {"case_id": "aiStandardSurface__diffuseRoughness__extreme__distant_70", "status": "fail"},
            {"case_id": "aiStandardSurface__specularRoughness__mid__distant_30", "status": "pass"},
            {"case_id": "aiStandardSurface__coat__extreme__dome", "status": "fail"},
        ]
        res_bad = sweep.evaluate_mutation_self_test(one_missed, table)
        self.assertFalse(res_bad["all_detected"])
        self.assertFalse(res_bad["checks"]["specular_roughness_squared"]["detected"])


class ReportAndCliTests(unittest.TestCase):
    def test_failure_sorting_and_report_files(self) -> None:
        table = sweep.load_case_table()
        results = [
            {
                "case_id": "aiStandardSurface__base__default__distant_30",
                "node": "aiStandardSurface",
                "attribute": "base",
                "level": "default",
                "value": 1.0,
                "lighting": "distant_30",
                "status": "pass",
                "mean_luma_ratio": 1.001,
                "p95_rel_err": 0.008,
                "error_score": 0.008,
                "kick_cached": True,
                "total_sec": 0.5,
                "reason": "",
            },
            {
                "case_id": "aiStandardSurface__coat__extreme__dome",
                "node": "aiStandardSurface",
                "attribute": "coat",
                "level": "extreme",
                "value": 1.0,
                "lighting": "dome",
                "status": "fail",
                "mean_luma_ratio": 0.91,
                "p95_rel_err": 0.14,
                "error_score": 0.14,
                "kick_cached": False,
                "total_sec": 1.2,
                "reason": "ratio=0.9100 outside [0.97, 1.03]; p95=14.00% >= 5.0%",
            },
            {
                "case_id": "anisotropic__roughness__mid__distant_30",
                "node": "anisotropic",
                "attribute": "roughness",
                "level": "mid",
                "value": 0.3,
                "lighting": "distant_30",
                "status": "fail",
                "mean_luma_ratio": 0.62,
                "p95_rel_err": 0.41,
                "error_score": 0.41,
                "kick_cached": False,
                "total_sec": 1.1,
                "reason": "ratio=0.6200 outside [0.97, 1.03]; p95=41.00% >= 5.0%",
            },
        ]
        payload = sweep.build_report_payload(
            results,
            metadata={"subset": "pinned40", "size": 160, "spp": 64, "aa": 4, "device": "METAL", "wall_sec": 2.8},
            table=table,
        )
        self.assertEqual([f["case_id"] for f in payload["failures"]], [
            "anisotropic__roughness__mid__distant_30",
            "aiStandardSurface__coat__extreme__dome",
        ])
        with TemporaryDirectory() as tmp:
            jpath, mpath = sweep.write_reports(Path(tmp), payload)
            loaded = json.loads(jpath.read_text(encoding="utf-8"))
            self.assertEqual(loaded["summary"]["failed"], 2)
            self.assertEqual(loaded["summary"]["passed"], 1)
            md = mpath.read_text(encoding="utf-8")
            self.assertIn("Failures Sorted by Error (2)", md)
            self.assertLess(md.index("anisotropic"), md.index("coat"))

    def test_cli_list_subsets(self) -> None:
        import contextlib
        import io

        for subset in ("first20", "pinned40", "all"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(sweep.main(["--list", "--subset", subset]), 0)
            self.assertIn(f"(subset={subset})", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
