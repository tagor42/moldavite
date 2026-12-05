"""Track R stage R2: the zero-copy Metal present path's setting (tests/test_r2_present.py).

- cycles:viewport_metal_present is a render setting (default off), never an environment variable;
  it follows the Render Settings attribute silicaGlobals.viewportMetalPresent
  (silica_maya.read_render_settings -> cfg["viewport_metal_present"] -> cycles_viewport_settings).
- Turning it on or off restarts the open Cycles panels, as hdCycles picks its display driver when a
  render pass is created; nothing else restarts them.
- The patched hdCycles reads the setting only (a source check on spike/cycles/hdcycles-viewport.patch:
  no getenv in the new Metal driver, default off).

The Metal side (refresh time, Metal validation, soak) is measured by the main session:
tests/gui_cycles_viewport.py viewport_nav with SILICA_VP_NAV_METAL_PRESENT=1. The ring and texture
lifetime bookkeeping is tests/test_present_ring.cpp (standalone C++).
"""

from __future__ import annotations

import os
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

TESTS = Path(__file__).resolve().parent
PROJECT = TESTS.parent
for path in (PROJECT / "maya_scripts", TESTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from test_cycles_viewport import CFG, ViewportTestCase  # noqa: E402

TOKEN = "cycles:viewport_metal_present"
PATCH = PROJECT / "spike" / "cycles" / "hdcycles-viewport.patch"


class MetalPresentSettingTokenTests(ViewportTestCase):
    def test_default_is_off(self):
        self.assertIs(self.vp.cycles_viewport_settings(dict(CFG))[TOKEN], False)
        self.assertIs(self.vp.cycles_viewport_settings({**CFG, "viewport_metal_present": False})[TOKEN], False)

    def test_cfg_key_turns_it_on_for_either_denoiser(self):
        for denoiser in ("oidn", "metalfx"):
            view = self.vp.cycles_viewport_settings({**CFG, "viewport_denoiser": denoiser,
                                                     "viewport_metal_present": True})
            self.assertIs(view[TOKEN], True, denoiser)

    def test_value_is_a_plain_bool(self):
        for raw in (1, "x", 0.5):
            self.assertIs(self.vp.cycles_viewport_settings({**CFG, "viewport_metal_present": raw})[TOKEN], True)
        for raw in (0, None, ""):
            self.assertIs(self.vp.cycles_viewport_settings({**CFG, "viewport_metal_present": raw})[TOKEN], False)

    def test_token_and_attribute_names(self):
        self.assertEqual(self.vp.METAL_PRESENT_TOKEN, TOKEN)
        self.assertEqual(self.vp.setting_attr(TOKEN), "HdCyclesPlugin__cycles_mtohns_viewport_metal_present")
        self.assertIn("viewportMetalPresent", self.vp.SETTINGS_ATTRS)

    def test_the_setting_does_not_change_the_other_settings(self):
        base = self.vp.cycles_viewport_settings(dict(CFG))
        on = self.vp.cycles_viewport_settings({**CFG, "viewport_metal_present": True})
        self.assertEqual({k: v for k, v in on.items() if k != TOKEN}, {k: v for k, v in base.items() if k != TOKEN})

    def test_an_environment_variable_does_not_turn_it_on(self):
        """Neither the prototype's variable nor a likely new one: the viewport setting is the only switch."""
        with mock.patch.dict(os.environ, {"SILICA_METAL_HGI_DISPLAY": "1", "SILICA_VIEWPORT_METAL_PRESENT": "1",
                                          "SILICA_VP_NAV_METAL_PRESENT": "1"}):
            self.assertIs(self.vp.cycles_viewport_settings(dict(CFG))[TOKEN], False)

    def test_push_sets_the_render_global_and_leaves_the_environment_alone(self):
        before = dict(os.environ)
        changed = self.vp.push_cycles_settings({**CFG, "viewport_metal_present": True})
        attr = self.vp.setting_attr(TOKEN)
        self.assertIs(changed[attr], True)
        self.assertIs(self.cmds.attrs[attr], True)
        self.assertEqual(dict(os.environ).keys() - before.keys() - {"SILICA_CYCLES_OCIO_CONFIG"}, set())
        self.assertNotIn("SILICA_METAL_HGI_DISPLAY", os.environ)
        changed = self.vp.push_cycles_settings({**CFG, "viewport_metal_present": False})
        self.assertIs(changed[attr], False)


class MetalPresentRestartTests(ViewportTestCase):
    def setUp(self):
        super().setUp()
        self.vp._metal_present_pushed = False
        self.overrides_set = []
        real = self.cmds.modelEditor

        def spy(panel, q=False, e=False, rendererOverrideName=None, **kwargs):
            if e and rendererOverrideName is not None:
                self.overrides_set.append((panel, rendererOverrideName))
            return real(panel, q=q, e=e, rendererOverrideName=rendererOverrideName, **kwargs)

        self.cmds.modelEditor = spy

    def tearDown(self):
        self.vp._metal_present_pushed = False
        super().tearDown()

    def test_flipping_it_restarts_an_open_cycles_panel(self):
        self.cmds.panels["modelPanel4"] = self.vp.CYCLES_OVERRIDE
        self.vp.push_cycles_settings({**CFG, "viewport_metal_present": True})
        self.assertEqual(self.overrides_set, [("modelPanel4", ""), ("modelPanel4", self.vp.CYCLES_OVERRIDE)])
        self.assertEqual(self.cmds.panels["modelPanel4"], self.vp.CYCLES_OVERRIDE)
        self.overrides_set.clear()
        self.vp.push_cycles_settings({**CFG, "viewport_metal_present": False})
        self.assertEqual(self.overrides_set, [("modelPanel4", ""), ("modelPanel4", self.vp.CYCLES_OVERRIDE)])

    def test_an_unchanged_value_never_restarts(self):
        self.cmds.panels["modelPanel4"] = self.vp.CYCLES_OVERRIDE
        self.vp.push_cycles_settings({**CFG, "viewport_metal_present": True})
        self.overrides_set.clear()
        self.vp.push_cycles_settings({**CFG, "viewport_metal_present": True, "spp": 32})
        self.vp.push_cycles_settings({**CFG, "viewport_metal_present": True, "denoise": True})
        self.assertEqual(self.overrides_set, [])

    def test_off_and_unchanged_by_default_never_restarts(self):
        self.cmds.panels["modelPanel4"] = self.vp.CYCLES_OVERRIDE
        self.vp.push_cycles_settings(dict(CFG))
        self.vp.push_cycles_settings({**CFG, "spp": 64})
        self.assertEqual(self.overrides_set, [])

    def test_no_cycles_panel_no_restart(self):
        self.vp.push_cycles_settings({**CFG, "viewport_metal_present": True})
        self.assertEqual(self.overrides_set, [])

    def test_only_cycles_panels_are_restarted(self):
        self.cmds.panels.update({"modelPanel4": self.vp.CYCLES_OVERRIDE, "modelPanel5": "", "modelPanel6": "x"})
        self.cmds.panels["modelPanel6"] = "mayaHydraRenderOverride_HdStormRendererPlugin"
        self.vp.push_cycles_settings({**CFG, "viewport_metal_present": True})
        self.assertEqual({panel for panel, _ in self.overrides_set}, {"modelPanel4"})

    def test_a_failing_restart_does_not_break_the_push(self):
        self.cmds.panels["modelPanel4"] = self.vp.CYCLES_OVERRIDE
        with mock.patch.object(self.vp, "restart_panels", side_effect=RuntimeError("boom")):
            changed = self.vp.push_cycles_settings({**CFG, "viewport_metal_present": True})
        self.assertIs(changed[self.vp.setting_attr(TOKEN)], True)

    def test_first_activation_with_it_on_just_applies_the_setting(self):
        self.vp._silica().read_render_settings = lambda: {**CFG, "viewport_metal_present": True}
        self.vp.activate()
        self.assertIs(self.cmds.attrs[self.vp.setting_attr(TOKEN)], True)
        self.assertEqual(self.cmds.panels["modelPanel4"], self.vp.CYCLES_OVERRIDE)


class RenderGlobalsAttributeTests(unittest.TestCase):
    """silicaGlobals.viewportMetalPresent in a real Maya (mayapy): created off, read into the cfg."""

    @classmethod
    def setUpClass(cls):
        try:
            import maya.standalone
            from maya import cmds
        except ImportError:
            raise unittest.SkipTest("maya.standalone unavailable")
        try:
            maya.standalone.initialize(name="python")
        except RuntimeError:
            pass
        cls.cmds = cmds

    def test_attribute_defaults_off_and_follows_the_scene(self):
        import silica_maya

        cmds = self.cmds
        cmds.file(new=True, force=True)
        g = silica_maya.ensure_globals_node()
        self.assertTrue(cmds.attributeQuery("viewportMetalPresent", node=g, exists=True))
        self.assertEqual(cmds.addAttr(f"{g}.viewportMetalPresent", q=True, attributeType=True), "bool")
        self.assertIs(cmds.getAttr(f"{g}.viewportMetalPresent"), False)
        self.assertIs(silica_maya.read_render_settings()["viewport_metal_present"], False)
        cmds.setAttr(f"{g}.viewportMetalPresent", True)
        cfg = silica_maya.read_render_settings()
        self.assertIs(cfg["viewport_metal_present"], True)
        import silica_viewport

        self.assertIs(silica_viewport.cycles_viewport_settings(cfg)[TOKEN], True)
        cmds.setAttr(f"{g}.viewportMetalPresent", False)
        self.assertIs(silica_maya.read_render_settings()["viewport_metal_present"], False)


class PatchSourceTests(unittest.TestCase):
    """hdcycles-viewport.patch: the Metal present path is behind the render setting only."""

    @classmethod
    def setUpClass(cls):
        text = PATCH.read_text(encoding="utf-8")
        cls.sections = {}
        for part in re.split(r"(?m)^(?=diff --git )", text):
            if part.startswith("diff --git"):
                cls.sections[part.split()[2][2:]] = part

    def added(self, path):
        return "\n".join(line[1:] for line in self.sections[path].splitlines()
                         if line.startswith("+") and not line.startswith("+++"))

    def test_new_files_are_in_the_patch(self):
        for path in ("src/hydra/display_driver_metal.h", "src/hydra/display_driver_metal.mm",
                     "src/hydra/present_ring.h"):
            self.assertIn(path, self.sections)
            self.assertIn("new file mode", self.sections[path])

    def test_the_driver_reads_no_environment(self):
        for path in ("src/hydra/display_driver_metal.h", "src/hydra/display_driver_metal.mm",
                     "src/hydra/present_ring.h"):
            code = self.added(path)
            for needle in ("getenv", "TfGetenv", "environ", "SILICA_METAL_HGI_DISPLAY"):
                self.assertNotIn(needle, code, f"{path}: {needle}")

    def test_the_delegate_decides_from_the_setting_only(self):
        header = self.added("src/hydra/render_delegate.h")
        self.assertIn(f'"{TOKEN}"', header)
        self.assertIn("bool _metalPresent = false;", header)
        source = self.added("src/hydra/render_delegate.cpp")
        self.assertNotIn("SILICA_METAL_HGI_DISPLAY", source)
        self.assertIn("VtValue(false)", source)
        self.assertIn("_metalPresent && _hgi", source)
        self.assertIn("params.background", source)  # never a final-frame session

    def test_the_render_pass_creates_the_driver_only_when_supported(self):
        source = self.added("src/hydra/render_pass.cpp")
        self.assertIn("IsDisplaySupported()", self.sections["src/hydra/render_pass.cpp"])
        self.assertIn("HdCyclesMetalDisplayDriver", source)
        self.assertIn("_displayDriverActive", source)

    def test_the_timing_log_says_how_the_image_is_presented(self):
        source = self.added("src/hydra/output_driver.cpp")
        self.assertIn('\\"present\\": \\"%s\\"', source)
        self.assertIn('metal_present ? "metal" : "cpu"', source)

    def test_it_applies_to_the_viewport_patch_only(self):
        """The final-frame driver patch stays disjoint from every file this one touches."""
        final = (PATCH.parent / "cycles-final-driver.patch").read_text(encoding="utf-8")
        final_files = set(re.findall(r"(?m)^diff --git a/(\S+) ", final))
        self.assertEqual(final_files & set(self.sections), set())


if __name__ == "__main__":
    unittest.main()
