"""Pure-Python tests for Moldavite's OCIO colour management plumbing (Steps 0 and 2)."""

from __future__ import annotations

import os
import sys
import unittest
import unittest.mock
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "maya_scripts", ROOT / "tests"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import arnold_reference as ref
import cycles_render as cr


# Maya's own default config, read where Maya installs it (not copied into the repository).
REFERENCE_MAYA_OCIO = Path("/Applications/Autodesk/maya2027/Maya.app/Contents/Resources/OCIO-configs/"
                           "Maya2022-default/config.ocio")


def _fake_cmds(*, enabled: bool, config_path: str, rendering_space: str):
    """Fake maya.cmds implementing colorManagementPrefs(query=True, ...)."""
    def color_management_prefs(*, query=False, cmEnabled=False, configFilePath=False,
                               renderingSpaceName=False, **_kwargs):
        if not query:
            raise AssertionError("Expected query=True")
        if cmEnabled:
            return enabled
        if configFilePath:
            return config_path
        if renderingSpaceName:
            return rendering_space
        raise AssertionError("Unexpected colorManagementPrefs query")

    return SimpleNamespace(colorManagementPrefs=color_management_prefs)


def _sample_cfg(**overrides) -> dict:
    cfg = {
        "max_depth": 8,
        "max_diffuse_depth": 4,
        "max_glossy_depth": 4,
        "max_mirror_depth": 8,
        "adaptive": True,
        "adaptive_error": 0.01,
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
        "denoise": False,
    }
    cfg.update(overrides)
    return cfg


def _sample_meta(root: Path) -> dict:
    return {
        "exr": str(root / "beauty.exr"),
        "aov_paths": {},
        "light_group_paths": {},
        "width": 320,
        "height": 180,
        "spp": 16,
    }


class OcioConfigResolutionTest(unittest.TestCase):
    def setUp(self):
        patcher = unittest.mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        os.environ.pop("SILICA_OCIO", None)
        self.addCleanup(patcher.stop)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache_dir = self.root / "ocio-cache"
        self.install = cr.CyclesInstall.at(self.root / "silica-build/cycles")

    def test_rec709_and_cm_off_produce_no_option_and_byte_identical_command(self):
        baseline = cr.driver_command(
            self.install, self.root / "scene.usd", _sample_meta(self.root),
            _sample_cfg(), "/persp", device="CPU",
        )
        self.assertNotIn("--ocio-config", baseline)

        cases = [
            (False, str(REFERENCE_MAYA_OCIO), "ACEScg"),
            (True, str(REFERENCE_MAYA_OCIO), "scene-linear Rec.709-sRGB"),
            (True, str(REFERENCE_MAYA_OCIO), "lin_rec709_scene"),
            (True, str(REFERENCE_MAYA_OCIO), "Linear Rec.709 (sRGB)"),
            (True, "", "scene-linear Rec.709-sRGB"),
        ]
        for enabled, config_path, space in cases:
            with self.subTest(enabled=enabled, space=space):
                cmds = _fake_cmds(enabled=enabled, config_path=config_path, rendering_space=space)
                path, warning = cr.resolve_maya_ocio_config(cmds, cache_dir=self.cache_dir)
                self.assertIsNone(path)
                self.assertIsNone(warning)
                cmd = cr.driver_command(
                    self.install, self.root / "scene.usd", _sample_meta(self.root),
                    _sample_cfg(cycles_ocio_config=path), "/persp", device="CPU",
                )
                self.assertEqual(cmd, baseline)
        self.assertFalse(self.cache_dir.exists())

    def test_acescg_with_maya_default_config_needs_no_edit(self):
        if not REFERENCE_MAYA_OCIO.is_file():
            self.skipTest(f"Maya's default OCIO config is not installed: {REFERENCE_MAYA_OCIO}")
        cmds = _fake_cmds(enabled=True, config_path=str(REFERENCE_MAYA_OCIO), rendering_space="ACEScg")
        path, warning = cr.resolve_maya_ocio_config(cmds, cache_dir=self.cache_dir)
        self.assertIsNone(warning)
        self.assertEqual(path, str(REFERENCE_MAYA_OCIO))
        self.assertFalse(self.cache_dir.exists())

        cmd = cr.driver_command(
            self.install, self.root / "scene.usd", _sample_meta(self.root),
            _sample_cfg(cycles_ocio_config=path), "/persp", device="CPU",
        )
        idx = cmd.index("--ocio-config")
        self.assertEqual(cmd[idx + 1], str(REFERENCE_MAYA_OCIO))

    def test_differing_scene_linear_writes_cached_edited_copy_and_resolves_search_path(self):
        src_dir = self.root / "studio_ocio"
        src_dir.mkdir()
        src_config = src_dir / "config.ocio"
        src_config.write_text(
            "ocio_profile_version: 2\n"
            "search_path: luts:ctfs\n"
            "roles:\n"
            "  default: sRGB\n"
            "  scene_linear: scene-linear Rec.709-sRGB\n"
            "colorspaces:\n"
            "  - !<ColorSpace>\n"
            "    name: ACEScg\n",
            encoding="utf-8",
        )
        cmds = _fake_cmds(enabled=True, config_path=str(src_config), rendering_space="ACEScg")
        path1, warning1 = cr.resolve_maya_ocio_config(cmds, cache_dir=self.cache_dir)
        self.assertIsNone(warning1)
        self.assertIsNotNone(path1)
        edited_path = Path(path1)
        self.assertEqual(edited_path.parent, self.cache_dir)
        self.assertTrue(edited_path.is_file())
        self.assertNotEqual(edited_path.resolve(), src_config.resolve())

        edited_text = edited_path.read_text(encoding="utf-8")
        self.assertEqual(cr.ocio_scene_linear_role(edited_text), "ACEScg")
        self.assertIn(str((src_dir / "luts").resolve()), edited_text)
        self.assertIn(str((src_dir / "ctfs").resolve()), edited_text)
        # Original file is untouched.
        self.assertEqual(cr.ocio_scene_linear_role(src_config.read_text(encoding="utf-8")),
                         "scene-linear Rec.709-sRGB")

        # Repeated call reuses the exact same cached file.
        path2, warning2 = cr.resolve_maya_ocio_config(cmds, cache_dir=self.cache_dir)
        self.assertIsNone(warning2)
        self.assertEqual(path2, path1)
        self.assertEqual(len(list(self.cache_dir.glob("config_*.ocio"))), 1)

    def test_missing_roles_section_is_added_when_rewriting(self):
        text = "ocio_profile_version: 2\ncolorspaces: []\n"
        edited, changed = cr.rewrite_ocio_scene_linear(text, "ACEScg")
        self.assertTrue(changed)
        self.assertEqual(cr.ocio_scene_linear_role(edited), "ACEScg")

    def test_missing_config_file_warns_and_returns_no_option(self):
        missing = str(self.root / "does_not_exist.ocio")
        cmds = _fake_cmds(enabled=True, config_path=missing, rendering_space="ACEScg")
        path, warning = cr.resolve_maya_ocio_config(cmds, cache_dir=self.cache_dir)
        self.assertIsNone(path)
        self.assertIsNotNone(warning)
        self.assertIn("not found", warning.lower())
        self.assertIn(missing, warning)
        cmd = cr.driver_command(
            self.install, self.root / "scene.usd", _sample_meta(self.root),
            _sample_cfg(cycles_ocio_config=path), "/persp", device="CPU",
        )
        self.assertNotIn("--ocio-config", cmd)


class ArnoldReferenceAcesModeTest(unittest.TestCase):
    def test_keep_rendering_space_env_opt_in(self):
        with patch.dict(os.environ, clear=True):
            self.assertFalse(ref.keep_rendering_space_requested())
            os.environ[ref.KEEP_RENDERING_SPACE_ENV] = "true"
            self.assertFalse(ref.keep_rendering_space_requested())
            os.environ[ref.KEEP_RENDERING_SPACE_ENV] = "1"
            self.assertTrue(ref.keep_rendering_space_requested())

    def test_check_ass_color_manager_accepts_match_and_rejects_mismatch_or_missing(self):
        good_ass = (
            "options\n{\n color_manager \"defaultColorMgtGlobals\"\n}\n"
            "color_manager_ocio\n{\n"
            " name defaultColorMgtGlobals\n"
            " config \"/path/to/config.ocio\"\n"
            " color_space_linear \"ACEScg\"\n"
            "}\n"
        )
        ref.check_ass_color_manager(good_ass, "ACEScg")

        bad_space = good_ass.replace('"ACEScg"', '"scene-linear Rec.709-sRGB"')
        with self.assertRaisesRegex(RuntimeError, "color_space_linear"):
            ref.check_ass_color_manager(bad_space, "ACEScg")

        missing_node = "options\n{\n xres 320\n}\n"
        with self.assertRaisesRegex(RuntimeError, "color_manager_ocio"):
            ref.check_ass_color_manager(missing_node, "ACEScg")

    def test_render_ass_clear_ocio_strips_ocio_from_env(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ass, exr = root / "scene.ass", root / "out.exr"
            with patch.dict(os.environ, {"OCIO": "/stale/config.ocio", "KEEP_ME": "1"}, clear=False), \
                    patch.object(ref, "run_kick") as run:
                ref.render_ass("kick", ass, exr, 64, 64, 2, clear_ocio=True)
            self.assertEqual(run.call_count, 1)
            env = run.call_args.kwargs.get("env")
            self.assertIsNotNone(env)
            self.assertNotIn("OCIO", env)
            self.assertEqual(env.get("KEEP_ME"), "1")


class ViewportOcioSettingTest(unittest.TestCase):
    def test_cycles_viewport_settings_includes_ocio_config(self):
        fake_maya = ModuleType("maya")
        fake_maya.cmds = SimpleNamespace()
        fake_maya.mel = SimpleNamespace()
        with patch.dict(sys.modules, {"maya": fake_maya}):
            import silica_viewport as sv
            default_settings = sv.cycles_viewport_settings(_sample_cfg())
            self.assertNotIn("cycles:ocio_config", default_settings)
            aces_settings = sv.cycles_viewport_settings(_sample_cfg(), ocio_config="/tmp/config.ocio")
            self.assertEqual(aces_settings["cycles:ocio_config"], "/tmp/config.ocio")


if __name__ == "__main__":
    unittest.main()


class MayaPathTokenTest(unittest.TestCase):
    def test_maya_resources_token_expands_from_maya_location(self):
        import cycles_render
        with unittest.mock.patch.dict(os.environ, {"MAYA_LOCATION": "/Apps/Maya.app/Contents"}):
            self.assertEqual(cycles_render.expand_maya_path_tokens("<MAYA_RESOURCES>/OCIO-configs/x/config.ocio"),
                             "/Apps/Maya.app/Contents/Resources/OCIO-configs/x/config.ocio")
        self.assertEqual(cycles_render.expand_maya_path_tokens("/abs/config.ocio"), "/abs/config.ocio")


class OcioGateTest(unittest.TestCase):
    def test_off_with_silica_ocio_zero(self):
        import cycles_render
        with TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.ocio"
            cfg.write_text("ocio_profile_version: 2\nroles:\n  scene_linear: ACEScg\n", encoding="utf-8")
            cmds = _fake_cmds(enabled=True, config_path=str(cfg), rendering_space="ACEScg")
            with unittest.mock.patch.dict(os.environ, {"SILICA_OCIO": "0"}):
                self.assertEqual(cycles_render.resolve_maya_ocio_config(cmds), (None, None))
            with unittest.mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("SILICA_OCIO", None)
                self.assertEqual(cycles_render.resolve_maya_ocio_config(cmds), (str(cfg), None))


class ReferenceConfigFileIoSpacesTest(unittest.TestCase):
    def test_parses_all_25_active_file_io_spaces(self):
        import verify_cycles_texture_colorspaces as vcs

        ref_cfg = ROOT.parents[1] / "reference" / "Maya2022-default-config.ocio"
        if not ref_cfg.is_file():
            self.skipTest(f"Reference OCIO config not present: {ref_cfg}")
        spaces = vcs.parse_file_io_spaces(ref_cfg)
        names = [entry["name"] for entry in spaces]
        self.assertEqual(len(names), 25, names)
        self.assertEqual(len(set(names)), 25)
        self.assertIn("ACEScg", names)
        self.assertIn("Raw", names)
        self.assertIn("sRGB Encoded Rec.709 (sRGB)", names)
        self.assertIn("ARRI LogC (v3-EI800) / AlexaWideGamut", names)
        self.assertIn("DCI-P3 D65", names)
        self.assertNotIn("CIE-XYZ D65", names)
        self.assertNotIn("CIE XYZ-D65 - Scene-referred", names)
        dtypes = {vcs._encoding_spec(entry)[1] for entry in spaces}
        self.assertEqual(dtypes, {"uint8", "uint16", "float"})

