"""Unit tests for P4.1 Readable Render Settings panel (silica_render_settings_ui)
and P4.4 Turkish Quick Start guide (QUICKSTART_TR.md).
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

REPO_MAYA_SCRIPTS = Path(__file__).resolve().parent.parent / "maya_scripts"
if str(REPO_MAYA_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(REPO_MAYA_SCRIPTS))

import silica_render_settings_ui as rsui


class _FakeCmds:
    """Minimal in-memory Maya cmds stub for testing panel read/write logic."""

    def __init__(self):
        self.attrs: dict[str, object] = {
            "defaultResolution.width": 1280,
            "defaultResolution.height": 720,
            "defaultRenderGlobals.startFrame": 1,
            "defaultRenderGlobals.endFrame": 48,
            "defaultRenderGlobals.byFrameStep": 1,
            "silicaGlobals.qualityPreset": 1,
            "silicaGlobals.outputDir": "/tmp/renders",
            "silicaGlobals.outputName": "hero_shot",
            "silicaGlobals.imageFormat": 0,
            "silicaGlobals.videoFormat": 0,
            "silicaGlobals.executionMode": 0,
            "silicaGlobals.pixelSamplesSqrt": 3,
            "silicaGlobals.adaptiveSampling": True,
            "silicaGlobals.adaptiveError": 0.03,
            "silicaGlobals.maxDepth": 6,
            "silicaGlobals.maxDiffuseDepth": 3,
            "silicaGlobals.maxGlossyDepth": 4,
            "silicaGlobals.maxMirrorDepth": 6,
            "silicaGlobals.enableDenoise": True,
            "silicaGlobals.finalDenoiser": 0,
            "silicaGlobals.oidnQuality": 0,
            "silicaGlobals.enableMotionBlur": False,
            "silicaGlobals.motionBlurShutter": 0.5,
            "silicaGlobals.exportAovs": False,
            "silicaGlobals.multilayerExr": False,
            "silicaGlobals.renderTimeLimitSeconds": 0.0,
            "|persp|perspShape.orthographic": False,
            "|persp|perspShape.renderable": True,
            "|shotCam|shotCamShape.orthographic": False,
            "|shotCam|shotCamShape.renderable": False,
            "|top|topShape.orthographic": True,
            "|top|topShape.renderable": False,
        }
        self._parents = {
            "|persp|perspShape": ["|persp"],
            "|shotCam|shotCamShape": ["|shotCam"],
            "|top|topShape": ["|top"],
        }

    def ls(self, type=None, long=False):
        if type == "camera":
            return ["|persp|perspShape", "|shotCam|shotCamShape", "|top|topShape"]
        return []

    def listRelatives(self, node, parent=False, fullPath=False):
        return self._parents.get(node, [node])

    def attributeQuery(self, attr, node=None, exists=False):
        return f"{node}.{attr}" in self.attrs

    def getAttr(self, plug):
        return self.attrs[plug]

    def setAttr(self, plug, val, type=None):
        self.attrs[plug] = val

    def workspace(self, q=False, rootDirectory=False):
        return "/tmp/proj"


class RenderSettingsUITests(unittest.TestCase):
    def test_advanced_collapsed_by_default(self):
        self.assertTrue(rsui.ADVANCED_COLLAPSED_DEFAULT)

    def test_every_primary_and_advanced_control_has_time_cost_tooltip(self):
        time_keywords = (
            "time", "faster", "slower", "x ", "s ", "s/", "budget", "cost",
            "frame", "overhead", "queue", "blocking", "half", "quadratic",
        )
        for key in (*rsui.PRIMARY_CONTROLS, *rsui.ADVANCED_CONTROLS):
            self.assertIn(key, rsui.SETTING_TOOLTIPS, f"Missing tooltip for {key}")
            tip = rsui.SETTING_TOOLTIPS[key].lower()
            self.assertTrue(
                any(kw in tip for kw in time_keywords),
                f"Tooltip for {key} should explain time cost: {tip!r}",
            )

    def test_collect_and_apply_panel_state_roundtrip(self):
        cmds = _FakeCmds()
        st = rsui.collect_panel_state(cmds)
        self.assertEqual(st["width"], 1280)
        self.assertEqual(st["height"], 720)
        self.assertEqual(st["camera"], "persp")
        self.assertEqual(st["cameras"], ["persp", "shotCam"])
        self.assertEqual(st["start_frame"], 1)
        self.assertEqual(st["end_frame"], 48)

        # Apply preset 3 (Cinema Final: 36 spp, sqrt=6, depth=6, adaptive_error=0.015)
        updated = rsui.apply_preset_to_state(st, 3)
        updated["width"] = 1920
        updated["height"] = 1080
        updated["camera"] = "shotCam"
        updated["enable_motion_blur"] = True
        rsui.apply_panel_state(cmds, updated)

        st2 = rsui.collect_panel_state(cmds)
        self.assertEqual(st2["quality_preset"], 3)
        self.assertEqual(st2["pixel_samples_sqrt"], 6)
        self.assertAlmostEqual(st2["adaptive_error"], 0.015)
        self.assertEqual(st2["width"], 1920)
        self.assertEqual(st2["height"], 1080)
        self.assertEqual(st2["camera"], "shotCam")
        self.assertTrue(st2["enable_motion_blur"])
        self.assertFalse(cmds.getAttr("|persp|perspShape.renderable"))
        self.assertTrue(cmds.getAttr("|shotCam|shotCamShape.renderable"))

    def test_resolution_preset_matching(self):
        self.assertEqual(rsui.match_resolution_preset(1280, 720), 0)
        self.assertEqual(rsui.match_resolution_preset(1920, 1080), 1)
        self.assertEqual(rsui.match_resolution_preset(1234, 567), len(rsui.RESOLUTION_PRESETS) - 1)

    def test_no_sys_path_mutation_in_module(self):
        src = (REPO_MAYA_SCRIPTS / "silica_render_settings_ui.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("append", "insert"):
                if isinstance(node.value, ast.Attribute) and node.value.attr == "path":
                    self.fail("silica_render_settings_ui.py must not mutate sys.path")

    @unittest.skip("QUICKSTART_TR.md is not part of the open-source copy")
    def test_turkish_quickstart_covers_all_required_sections(self):
        guide = Path(__file__).resolve().parent.parent / "QUICKSTART_TR.md"
        self.assertTrue(guide.is_file(), "QUICKSTART_TR.md must exist")
        text = guide.read_text(encoding="utf-8")
        for required_topic in (
            "Sahneyi ve Çekimi Hazırlama",
            "Kalite Profili",
            "Tek Kare ve Sekans",
            "Arka Plan Kuyruğu",
            "Scene Check",
            "Arnold'dan Bilinen Farklar",
            "Collect Diagnostics",
        ):
            self.assertIn(required_topic, text, f"Missing required Turkish guide section: {required_topic}")


if __name__ == "__main__":
    unittest.main()
