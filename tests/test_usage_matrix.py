"""Pure-Python unit tests for tests/usage_matrix.py (no Maya, no reference/ files)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
for _dir in (str(PROJECT / "maya_scripts"), str(PROJECT / "tests")):
    if _dir not in sys.path:
        sys.path.insert(0, _dir)

import cycles_hair
import cycles_materials
import usage_matrix as um


class TestParseAssUsage(unittest.TestCase):
    def test_streams_blocks_payloads_declared_and_channels(self):
        ass = """
        # Header comment
        polymesh
        {
         name meshA
         nsides 2 1 UINT
          4 4
         vidxs 8 1 UINT
          0 1 2 3 4 5 6 7
         vlist 8 1 b85VECTOR
          b85AAAAAAAAAA
         nlist 2 1 VECTOR
          0 1 0 0 1 0
         uvlist 4 1 VECTOR2
          0 0 1 0 1 1 0 1
         shidxs 2 1 BYTE
          0 1
         shader 2 1 NODE
          "mat1" "mat2"
         matrix
          1 0 0 0
          0 1 0 0
          0 0 1 0
          0 0 0 1
         subdiv_type "catclark"
         disp_padding 0
         declare dcc_name constant STRING
         dcc_name "pCubeShape1"
         declare maya_full_name constant STRING
         maya_full_name "|pCube1|pCubeShape1"
         declare UVMap.001 indexed VECTOR2
         UVMap.001 4 1 VECTOR2
          0 0 1 0 1 1 0 1
         UVMap.001idxs 4 1 UINT
          0 1 2 3
        }

        standard_surface {
         name mat1
         base_color 0.8 0.2 0.1
         diffuse_roughness 0.6
         specular_IOR 1.5
         opacity.r file1.r
         opacity.g file1.g
         opacity.b file1.b
        }

        point_light { name p1 radius 0.25 intensity 2.0 }

        curves
        {
         name hair1
         num_points 2 1 UINT
          2 2
         points 4 1 VECTOR
          0 0 0 0 1 0 1 0 0 1 1 0
         radius 4 1 FLOAT
          0.01 0.01 0.01 0.01
         mode "ribbon"
        }
        """
        usage = um.parse_ass_usage_lines(ass.splitlines(), source="sample.ass")
        self.assertEqual(usage.node_counts["polymesh"], 1)
        self.assertEqual(usage.node_counts["standard_surface"], 1)
        self.assertEqual(usage.node_counts["point_light"], 1)
        self.assertEqual(usage.node_counts["curves"], 1)

        poly_params = {p for (n, p) in usage.param_counts if n == "polymesh"}
        self.assertEqual(poly_params, {"shader", "subdiv_type", "disp_padding"})

        # Channel sub-params (.r/.g/.b) collapse to a single count per node.
        self.assertEqual(usage.param_counts[("standard_surface", "opacity")], 1)
        self.assertEqual(usage.param_counts[("standard_surface", "diffuse_roughness")], 1)
        self.assertEqual(usage.param_counts[("standard_surface", "specular_IOR")], 1)

        # point_light.radius is kept while curves.radius (per-vertex payload) is skipped.
        self.assertEqual(usage.param_counts[("point_light", "radius")], 1)
        self.assertNotIn(("curves", "radius"), usage.param_counts)
        self.assertEqual(usage.param_counts[("curves", "mode")], 1)

    def test_skips_bool_array_continuation_lines(self):
        ass = """
        custom_node
        {
         name c1
         flags 3 1 BOOL
          on off on
         weight 0.5
        }
        """
        usage = um.parse_ass_usage_lines(ass.splitlines())
        params = {p for (n, p) in usage.param_counts if n == "custom_node"}
        self.assertEqual(params, {"flags", "weight"})


class TestExtractSilicaTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = um.extract_silica_table()

    def test_camel_to_snake_and_irregular_mapping(self):
        self.assertEqual(um.camel_to_snake("diffuseRoughness"), "diffuse_roughness")
        self.assertEqual(um.camel_to_snake("specularIOR"), "specular_ior")
        self.assertEqual(um.camel_to_snake("aiSubdivUvSmoothing"), "subdiv_uv_smoothing")
        self.assertEqual(um.maya_attr_to_arnold_params("image", "fileTextureName"), ("filename",))
        self.assertEqual(um.maya_attr_to_arnold_params("image", "repeatUV"), ("sscale", "tscale"))
        self.assertEqual(um.maya_attr_to_arnold_params("lambert", "color"), ("kd_color",))

    def test_materials_extracted_from_live_dicts(self):
        # Every DIRECT key in cycles_materials is extracted into openpbr_surface.
        openpbr = self.table["openpbr_surface"]
        for attr in cycles_materials.DIRECT:
            self.assertIn(um.camel_to_snake(attr), openpbr.translated)
        self.assertIn("geometry_coat_normal", openpbr.warned_ignored)

        # Every STANDARD_DIRECT key in cycles_materials is extracted into standard_surface.
        std = self.table["standard_surface"]
        for attr in cycles_materials.STANDARD_DIRECT:
            self.assertIn(um.camel_to_snake(attr), std.translated)
        self.assertIn("diffuse_roughness", std.translated)
        self.assertIn("specular_ior", std.translated)
        self.assertIn("coat_normal", std.warned_ignored)
        self.assertNotIn("transmission_depth", std.translated)

        # Volume: AI_STANDARD_VOLUME_DEFAULTS vs _VOLUME_UNSUPPORTED_WARNINGS
        vol = self.table["standard_volume"]
        self.assertIn("density", vol.translated)
        for attr in cycles_materials._VOLUME_UNSUPPORTED_WARNINGS:
            self.assertIn(um.camel_to_snake(attr), vol.warned_ignored)

        # Hair: STANDARD_HAIR_DEFAULTS vs STANDARD_HAIR_LOBE_TINTS
        hair = self.table["standard_hair"]
        self.assertIn("melanin", hair.translated)
        for attr in cycles_hair.STANDARD_HAIR_LOBE_TINTS:
            self.assertIn(um.camel_to_snake(attr), hair.warned_ignored)

        # Legacy lambert
        lam = self.table["lambert"]
        self.assertTrue({"kd", "kd_color", "opacity"}.issubset(lam.translated))

    def test_graph_utility_and_lights_extracted(self):
        # cycles_graph_utility AST extraction
        cc = self.table["color_correct"]
        self.assertTrue({"input", "gamma", "saturation", "alpha_is_luminance", "multiply", "add"}.issubset(cc.translated))
        rng = self.table["range"]
        self.assertTrue({"input", "input_min", "input_max", "output_min", "output_max", "contrast_pivot"}.issubset(rng.translated))
        self.assertIn("input1", self.table["multiply"].translated)

        # File / image & warned filter
        img = self.table["image"]
        self.assertTrue({"filename", "color_space", "swrap", "twrap", "sscale", "tscale"}.issubset(img.translated))
        self.assertIn("filter", img.warned_ignored)

        # Lights & warned unsupported controls (samples/volume_samples/sampling_mode are noise-only, by design)
        ql = self.table["quad_light"]
        self.assertTrue({"color", "intensity", "exposure", "normalize", "cast_shadows", "aov"}.issubset(ql.translated))
        for w in ("spread", "soft_edge", "roundness", "diffuse", "specular", "shadow_density", "indirect", "sss", "volume", "transmission", "max_bounces"):
            self.assertIn(w, ql.warned_ignored)
        for n in ("samples", "volume_samples", "sampling_mode"):
            self.assertTrue(um.is_noise_only_param("quad_light", n))
        self.assertIn("normalize", self.table["skydome_light"].warned_ignored)
        self.assertIn("normalize", ql.translated)

        # Newly translated shaders & utilities
        for ntype in ("standard", "ray_switch_shader", "state_float", "noise", "trigo"):
            self.assertIn(ntype, self.table)
        self.assertIn("specular_rotation", self.table["standard_surface"].translated)
        self.assertIn("transmission_depth", self.table["standard_surface"].warned_ignored)
        self.assertIn("geometry_tangent", self.table["openpbr_surface"].warned_ignored)

        # Shape, camera & options warnings
        self.assertIn("subdiv_type", self.table["polymesh"].translated)
        self.assertIn("subdiv_adaptive_error", self.table["polymesh"].warned_ignored)
        self.assertIn("sidedness", self.table["polymesh"].warned_ignored)
        self.assertIn("exposure", self.table["persp_camera"].warned_ignored)
        self.assertIn("aa_samples", self.table["options"].warned_ignored)

        # JSON-serializable table export
        raw_json = json.dumps(um.silica_table_to_dict(self.table))
        self.assertIn("standard_surface", raw_json)


class TestKickVerificationAndPassCheck(unittest.TestCase):
    def test_diffuse_roughness_pass_check(self):
        """standard_surface.diffuse_roughness leaves list (c) iff verify_cycles_diffuse_roughness.py is scanned."""
        ass_a = """
        standard_surface
        {
         name s1
         base_color 0.5 0.5 0.5
         diffuse_roughness 0.6
         coat_IOR 1.5
        }
        """
        ass_b = """
        standard_surface
        {
         name s2
         diffuse_roughness 0.4
        }
        """
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "scene_a.ass"
            p2 = Path(tmp) / "scene_b.ass"
            p1.write_text(ass_a, encoding="utf-8")
            p2.write_text(ass_b, encoding="utf-8")

            with_test = um.build_usage_matrix([p1, p2])
            c_with = {(r["node_type"], r["param"]) for r in with_test["unverified_mapped_params"]}
            v_with = {(r["node_type"], r["param"]): r["tests"] for r in with_test["verified_mapped_params"]}
            self.assertNotIn(("standard_surface", "diffuse_roughness"), c_with)
            self.assertIn(
                "verify_cycles_diffuse_roughness.py",
                v_with[("standard_surface", "diffuse_roughness")],
            )

            without_test = um.build_usage_matrix(
                [p1, p2], exclude_verify=("verify_cycles_diffuse_roughness.py",)
            )
            c_without = {
                (r["node_type"], r["param"]): r for r in without_test["unverified_mapped_params"]
            }
            self.assertIn(("standard_surface", "diffuse_roughness"), c_without)
            self.assertEqual(c_without[("standard_surface", "diffuse_roughness")]["scenes"], 2)
            self.assertEqual(c_without[("standard_surface", "diffuse_roughness")]["nodes"], 2)

    def test_ignores_docstrings_non_kick_tests_and_scopes_kwargs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Non-kick test should be ignored completely.
            (tdir / "verify_no_kick.py").write_text(
                'def run(cmds):\n    cmds.shadingNode("aiStandardSurface")\n    cmds.setAttr("m.coatIOR", 1.5)\n',
                encoding="utf-8",
            )
            # Kick test with docstring mention only (must not count) + node-scoped kwargs.
            (tdir / "verify_fake_kick.py").write_text(
                '"""Mentions coatIOR and contrastPivot in docstring only."""\n'
                "import arnold_reference\n"
                "def run(s):\n"
                '    s.node("aiColorCorrect", contrastPivot=0.4)\n'
                '    s.node("aiRange", outputMin=0.1, outputMax=0.9)\n',
                encoding="utf-8",
            )
            verified = um.scan_kick_verified(tests_dir=tdir)
            self.assertNotIn(("standard_surface", "coat_ior"), verified)
            self.assertIn(("color_correct", "contrast_pivot"), verified)
            self.assertIn(("range", "output_min"), verified)
            self.assertIn(("range", "output_max"), verified)
            # contrastPivot was passed on aiColorCorrect, NOT on aiRange.
            self.assertNotIn(("range", "contrast_pivot"), verified)


class TestRankingAndCli(unittest.TestCase):
    def test_ranking_warning_labels_and_cli_outputs(self):
        scene1 = """
        driver_exr { name d1 filename "out.exr" }
        custom_shader_a { name ca1 weight 1 }
        custom_shader_b { name cb1 weight 1 }
        custom_shader_b { name cb2 weight 1 }
        standard_surface { name s1 transmission_depth 0.5 coat_normal n1 coat_IOR 1.5 unknown_flag 1 }
        quad_light { name q1 spread 0.5 volume 0.5 transmission 1 samples 4 volume_samples 2 aov "key" }
        """
        scene2 = """
        custom_shader_a { name ca2 weight 1 }
        standard_surface { name s2 transmission_depth 0.2 coat_IOR 1.5 }
        quad_light { name q2 spread 0.5 volume 0.5 transmission 1 samples 4 aov "fill" }
        """
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            a1 = tpath / "alpha.ass"
            a2 = tpath / "beta.ass"
            out_dir = tpath / "out"
            a1.write_text(scene1, encoding="utf-8")
            a2.write_text(scene2, encoding="utf-8")

            rc = um.main([str(out_dir), str(a1), str(a2)])
            self.assertEqual(rc, 0)
            json_path = out_dir / "usage_matrix.json"
            md_path = out_dir / "usage_matrix.md"
            self.assertTrue(json_path.is_file())
            self.assertTrue(md_path.is_file())

            report = json.loads(json_path.read_text(encoding="utf-8"))
            # List (a): custom_shader_a (2 scenes) ranks above custom_shader_b (1 scene, 2 nodes);
            # pipeline nodes like driver_exr are classified under not_applicable_nodes.
            a_types = [r["node_type"] for r in report["untranslated_nodes"]]
            self.assertEqual(a_types, ["custom_shader_a", "custom_shader_b"])
            na_types = [r["node_type"] for r in report["not_applicable_nodes"]]
            self.assertEqual(na_types, ["driver_exr"])

            # List (b): warned vs silent handling; noise-only light samples are classified separately.
            b_map = {(r["node_type"], r["param"]): r["handling"] for r in report["ignored_params"]}
            self.assertEqual(b_map[("quad_light", "spread")], "warned")
            self.assertEqual(b_map[("quad_light", "volume")], "warned")
            self.assertEqual(b_map[("quad_light", "transmission")], "warned")
            self.assertNotIn(("quad_light", "samples"), b_map)
            self.assertNotIn(("quad_light", "volume_samples"), b_map)
            no_map = {(r["node_type"], r["param"]): r["handling"] for r in report["noise_only_params"]}
            self.assertEqual(no_map[("quad_light", "samples")], "noise-only, by design")
            self.assertEqual(no_map[("quad_light", "volume_samples")], "noise-only, by design")
            self.assertEqual(b_map[("standard_surface", "coat_normal")], "warned")
            self.assertEqual(b_map[("standard_surface", "transmission_depth")], "warned")
            self.assertEqual(b_map[("standard_surface", "unknown_flag")], "silent")

            # List (c): coat_IOR and aov appear (ranked by scenes then nodes)
            c_keys = {(r["node_type"], r["param"]) for r in report["unverified_mapped_params"]}
            self.assertIn(("standard_surface", "coat_IOR"), c_keys)
            self.assertIn(("quad_light", "aov"), c_keys)

            md = md_path.read_text(encoding="utf-8")
            self.assertIn("## (a) Arnold Node Types With No Moldavite Translator", md)
            self.assertIn("## Not Applicable (Pipeline Output / Filter) Node Types", md)
            self.assertIn("## (b) Parameters Moldavite Ignores (Warned vs Silent)", md)
            self.assertIn("## (c) Mapped Parameters Without Kick Verification", md)


if __name__ == "__main__":
    unittest.main()
