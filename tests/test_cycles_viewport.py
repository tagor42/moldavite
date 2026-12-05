"""The Cycles live viewport without Maya (silica_viewport, install-maya-module.zsh): the viewport
settings follow the final-frame driver's rule, the IPR toggle shows the Render Settings engine
and restores the panel's previous renderer, an engine change switches the panel, a missing
delegate is a clear error, and the module installer adds the Cycles Hydra plugin.

tests/gui_cycles_viewport.py (run by tests/run-cycles-viewport-gui.zsh) checks the same in a GUI
Maya and measures the viewport against the final frame.
"""

import importlib
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
import cycles_render  # noqa: E402

STORM = "mayaHydraRenderOverride_HdStormRendererPlugin"
CFG = {"spp": 16, "max_depth": 4, "max_diffuse_depth": 2, "max_glossy_depth": 3, "max_mirror_depth": 5,
       "adaptive": True, "adaptive_error": 0.02, "sample_clamping": False, "sample_clamping_value": 10.0,
       "shading_mode": "full_pathtracing", "enable_gi": True, "enable_reflections": True,
       "enable_refractions": True, "denoise": False, "oidn_device": "auto", "oidn_quality": "high"}


class FakeCmds:
    """The maya.cmds calls silica_viewport makes, on one in-memory scene."""

    def __init__(self, renderers):
        self.renderers = list(renderers)
        self.panels = {"modelPanel4": ""}
        self.lights: dict[str, bool] = {}
        self.joints: dict[str, bool] = {}
        self.textures: dict[str, bool] = {}
        self.deferred = []
        self.attrs: dict[str, object] = {}
        self.undo = True
        self.set_calls = []
        self.mtoa = False
        self.texture_changes = []

    def pluginInfo(self, name, q=False, loaded=False):
        return self.mtoa if name == "mtoa" else True

    def modelEditor(self, panel, q=False, e=False, rendererOverrideName=None, lights=None, joints=None,
                    displayTextures=None):
        if q:
            if lights is not None:
                return self.lights.get(panel, True)
            if joints is not None:
                return self.joints.get(panel, True)
            if displayTextures is not None:
                return self.textures.get(panel, False)
            return self.panels[panel]
        if lights is not None:
            self.lights[panel] = lights
        if joints is not None:
            self.joints[panel] = joints
        if displayTextures is not None:
            self.textures[panel] = displayTextures
            self.texture_changes.append((panel, displayTextures))
        if rendererOverrideName is None:
            return None
        if rendererOverrideName and not rendererOverrideName.startswith("mayaHydraRenderOverride_"):
            raise RuntimeError("unknown override")
        self.panels[panel] = rendererOverrideName
        return None

    def getPanel(self, type=None):  # noqa: A002 - Maya's flag name
        return list(self.panels)

    def mayaHydra(self, listRenderers=False):
        return list(self.renderers)

    def mayaHydraSetVisibleFramePasses(self, reset=False):
        return None

    def refresh(self, force=False):
        return None

    def undoInfo(self, q=False, stateWithoutFlush=None):
        if q:
            return self.undo
        self.undo = stateWithoutFlush
        return None

    def attributeQuery(self, attr, node, exists):
        return attr in self.attrs

    def getAttr(self, plug):
        return self.attrs[plug.split(".", 1)[1]]

    def setAttr(self, plug, value):
        self.set_calls.append((plug, value))
        self.attrs[plug.split(".", 1)[1]] = value

    def objExists(self, _name):
        return True

    def nodeType(self, name):
        return "aiMeshLight" if name.startswith("MeshLight") else "aiLightPortal"

    def evalDeferred(self, function, lowestPriority=False):
        self.deferred.append(function)

    def modelPanel(self, panel, exists=False):
        return panel in self.panels


class FakeMel:
    def __init__(self, cmds, viewport):
        self.cmds, self.viewport, self.calls = cmds, viewport, []

    def eval(self, text):
        self.calls.append(text)
        if "-createRenderGlobals" in text:
            for token, value in self.viewport.cycles_viewport_settings(CFG).items():
                self.cmds.attrs.setdefault(self.viewport.setting_attr(token), type(value)())


class CyclesImportTests(unittest.TestCase):
    def test_cycles_imports_do_not_load_moonray(self):
        cmds = FakeCmds(())
        cmds.allNodeTypes = lambda: []
        cmds.ls = lambda **kwargs: []
        om = types.ModuleType("maya.api.OpenMaya")
        api = types.SimpleNamespace(OpenMaya=om)
        maya = types.SimpleNamespace(cmds=cmds, mel=None, api=api)
        modules = ("cycles_render", "cycles_materials", "cycles_textures", "silica_viewport",
                   "silica_viewport_overrides", "cycles_preview", "maya_scene", "silica_maya",
                   "silica_ae", "silica_library")
        plugin_modules = {path.stem for path in (PROJECT / "maya_scripts").glob("*.py")}
        with mock.patch.dict(sys.modules, {"maya": maya, "maya.cmds": cmds,
                                           "maya.api": api, "maya.api.OpenMaya": om}):
            for name in tuple(sys.modules):
                if name in plugin_modules or name.startswith("moonray_"):
                    sys.modules.pop(name)
            for name in modules:
                importlib.import_module(name)
            silica = sys.modules["silica_maya"]
            self.assertEqual(silica._selected_light_groups(True), ())
            # These paths used to import MoonRay only when called.
            cmds.attrs.update(lightUnitsVersion=2, exposure=0.0)
            self.assertEqual(silica._migrate_light_units("silicaGlobals", created=False), [])
            silica._preset_exposure("presetSun", "directionalLight")
            self.assertNotIn("maya_to_rdla", sys.modules)
            self.assertEqual(sorted(name for name in sys.modules if name.startswith("moonray_")), [])


class ViewportTestCase(unittest.TestCase):
    renderers = ("HdCyclesPlugin", "HdStormRendererPlugin")

    def setUp(self):
        self.cmds = FakeCmds(self.renderers)
        maya = types.ModuleType("maya")
        maya.cmds = self.cmds
        maya.mel = types.SimpleNamespace(eval=lambda text: None)
        maya.utils = types.ModuleType("maya.utils")
        maya.utils.executeDeferred = self.cmds.evalDeferred
        silica = types.ModuleType("silica_maya")
        silica.GLOBALS_NODE = "silicaGlobals"
        silica.ensure_plugins = lambda: None
        silica.get_active_model_panel = lambda: "modelPanel4"
        silica.read_render_settings = lambda: dict(CFG)
        self.modules = mock.patch.dict(sys.modules, {"maya": maya, "maya.cmds": self.cmds, "maya.utils": maya.utils,
                                                     "silica_maya": silica})
        self.modules.start()
        sys.modules.pop("silica_viewport", None)
        sys.modules.pop("silica_vp2_textures", None)
        import silica_viewport

        self.vp = silica_viewport
        self.mel = FakeMel(self.cmds, silica_viewport)
        silica_viewport.mel = self.mel
        silica_viewport._PREVIOUS.clear()
        silica_viewport._STATE["notes_shown"] = True
        self.watchers = mock.patch.object(silica_viewport, "_install_watchers", lambda: None)
        self.watchers.start()
        # Maya's render-override-changed message (needs maya.api.OpenMayaUI; test_vp2_texture_limit)
        self.override_watch = mock.patch.object(silica_viewport, "_watch_override", lambda panel: None)
        self.override_watch.start()
        if "HdCyclesPlugin" in self.renderers:
            self.enterContext(mock.patch.object(silica_viewport, "require_renderer"))
        self.notes = mock.patch.object(silica_viewport, "scene_facts", lambda panels=(): {})  # needs Maya
        self.notes.start()
        fake_overrides = types.SimpleNamespace(start=lambda: True, stop=lambda: None, _STATE={"active": False})
        self.overrides = mock.patch.object(silica_viewport, "_overrides", lambda: fake_overrides)
        self.overrides.start()

    def tearDown(self):
        self.overrides.stop()
        self.notes.stop()
        self.watchers.stop()
        self.override_watch.stop()
        self.modules.stop()
        sys.modules.pop("silica_viewport", None)
        sys.modules.pop("silica_vp2_textures", None)


class SettingsTests(ViewportTestCase):
    def test_attribute_names_are_mayahydras(self):
        # The names MayaHydra 0.8.3 creates for hdCycles (mayaHydra -createRenderGlobals, checked in mayapy).
        self.assertEqual(self.vp.setting_attr("cycles:samples"), "HdCyclesPlugin__cycles_mtohns_samples")
        self.assertEqual(self.vp.setting_attr("cycles:integrator:max_bounce"),
                         "HdCyclesPlugin__cycles_mtohns_integrator_mtohns_max_bounce")

    def _driver_values(self, cfg):
        install = cycles_render.CyclesInstall.at("/nonexistent")
        cmd = cycles_render.driver_command(install, Path("/tmp/x.usd"), {"width": 8, "height": 8, "spp": cfg["spp"], "exr": "/tmp/x.exr", "aov_paths": {}, "light_group_paths": {}},
                                           {**cfg, "transparent_background": False}, "/cam")
        def arg(flag, default=None):
            return cmd[cmd.index(flag) + 1] if flag in cmd else default
        return {"max_bounce": int(arg("--max-bounces")), "max_diffuse_bounce": int(arg("--diffuse-bounces")),
                "max_glossy_bounce": int(arg("--glossy-bounces")),
                "max_transmission_bounce": int(arg("--transmission-bounces")),
                "max_volume_bounce": int(arg("--volume-bounces")),
                "adaptive_threshold": float(arg("--adaptive-threshold")),
                "sample_clamp_direct": float(arg("--clamp-direct", 0.0)),
                "sample_clamp_indirect": float(arg("--clamp-indirect", 0.0)), "samples": int(arg("--samples"))}

    def test_integrator_matches_the_final_frame_driver(self):
        variants = [CFG, {**CFG, "enable_gi": False}, {**CFG, "enable_reflections": False},
                    {**CFG, "enable_refractions": False}, {**CFG, "shading_mode": "direct_only"},
                    {**CFG, "adaptive": False}, {**CFG, "sample_clamping": True, "sample_clamping_value": 3.5},
                    {**CFG, "spp": 64, "max_depth": 12}, {**CFG, "max_volume_depth": 3}]
        for cfg in variants:
            with self.subTest(cfg=cfg):
                driver = self._driver_values(cfg)
                view = self.vp.cycles_viewport_settings(cfg)
                self.assertEqual(view["cycles:samples"], driver.pop("samples"))
                for name, value in driver.items():
                    self.assertAlmostEqual(view[f"cycles:integrator:{name}"], value, places=6, msg=name)
                self.assertEqual(view["cycles:integrator:use_adaptive_sampling"], driver["adaptive_threshold"] > 0)
                self.assertEqual(view["cycles:integrator:seed"], 0)

    def test_denoise_follows_render_settings(self):
        view = self.vp.cycles_viewport_settings(CFG)
        self.assertFalse(view["cycles:integrator:use_denoise"])
        self.assertEqual(view["cycles:viewport_denoiser"], 0)
        self.assertEqual(view["cycles:upscale"], 1.0)
        view = self.vp.cycles_viewport_settings({**CFG, "denoise": True, "oidn_device": "cpu", "oidn_quality": "high"})
        self.assertTrue(view["cycles:integrator:use_denoise"])
        self.assertEqual(view["cycles:viewport_denoiser"], 0)
        self.assertEqual(view["cycles:upscale"], 1.0)
        self.assertEqual(view["cycles:integrator:denoiser_type"], 4)  # OIDN
        self.assertEqual(view["cycles:integrator:denoiser_upscale_factor"], 1.0)
        self.assertFalse(view["cycles:integrator:denoise_use_gpu"])
        # Interactive denoising: fast quality and prefilter, from half the samples on.
        self.assertEqual(view["cycles:integrator:denoiser_quality"], 3)
        self.assertEqual(view["cycles:integrator:denoiser_prefilter"], 2)
        self.assertEqual(view["cycles:integrator:denoise_start_sample"], 8)

    def test_metalfx_viewport_option_and_upscale_clamping(self):
        self.assertIn("viewportDenoiser", self.vp.SETTINGS_ATTRS)
        self.assertIn("viewportUpscale", self.vp.SETTINGS_ATTRS)
        self.assertEqual(self.vp.setting_attr("cycles:viewport_denoiser"),
                         "HdCyclesPlugin__cycles_mtohns_viewport_denoiser")
        self.assertEqual(self.vp.setting_attr("cycles:upscale"),
                         "HdCyclesPlugin__cycles_mtohns_upscale")

        # OIDN ignores viewport_upscale and stays at 1.0.
        oidn_view = self.vp.cycles_viewport_settings({**CFG, "denoise": True, "viewport_denoiser": "oidn",
                                                      "viewport_upscale": 2.0})
        self.assertEqual(oidn_view["cycles:viewport_denoiser"], 0)
        self.assertEqual(oidn_view["cycles:upscale"], 1.0)
        self.assertEqual(oidn_view["cycles:integrator:denoiser_type"], self.vp.OIDN)
        self.assertEqual(oidn_view["cycles:integrator:denoiser_upscale_factor"], 1.0)

        # MetalFX enables temporal denoising from sample 1, disables adaptive sampling, and clamps upscale to [1, 3].
        mfx = self.vp.cycles_viewport_settings({**CFG, "denoise": True, "oidn_device": "cpu",
                                                "viewport_denoiser": "metalfx", "viewport_upscale": 1.5})
        self.assertEqual(mfx["cycles:viewport_denoiser"], 1)
        self.assertEqual(mfx["cycles:upscale"], 1.5)
        self.assertEqual(mfx["cycles:integrator:denoiser_type"], self.vp.METALFX)
        self.assertEqual(mfx["cycles:integrator:denoiser_upscale_factor"], 1.5)
        self.assertEqual(mfx["cycles:integrator:denoise_start_sample"], 1)
        self.assertTrue(mfx["cycles:integrator:denoise_use_gpu"])
        self.assertFalse(mfx["cycles:integrator:use_adaptive_sampling"])

        clamped_low = self.vp.cycles_viewport_settings({**CFG, "denoise": True, "viewport_denoiser": "metalfx",
                                                        "viewport_upscale": 0.5})
        clamped_high = self.vp.cycles_viewport_settings({**CFG, "denoise": True, "viewport_denoiser": "metalfx",
                                                         "viewport_upscale": 5.0})
        self.assertEqual(clamped_low["cycles:upscale"], 1.0)
        self.assertEqual(clamped_high["cycles:upscale"], 3.0)

    def test_push_switches_to_metalfx_and_back(self):
        self.vp.push_cycles_settings(dict(CFG))
        self.mel.calls.clear()
        changed = self.vp.push_cycles_settings({**CFG, "denoise": True, "viewport_denoiser": "metalfx",
                                                "viewport_upscale": 2.0})
        self.assertEqual(changed[self.vp.setting_attr("cycles:viewport_denoiser")], 1)
        self.assertEqual(changed[self.vp.setting_attr("cycles:upscale")], 2.0)
        self.assertEqual(changed[self.vp.setting_attr("cycles:integrator:denoiser_type")], self.vp.METALFX)
        self.assertEqual(changed[self.vp.setting_attr("cycles:integrator:denoiser_upscale_factor")], 2.0)
        self.assertEqual(changed[self.vp.setting_attr("cycles:integrator:denoise_start_sample")], 1)
        self.assertFalse(changed[self.vp.setting_attr("cycles:integrator:use_adaptive_sampling")])

    def test_push_sets_only_changed_values_outside_undo(self):
        changed = self.vp.push_cycles_settings(dict(CFG))
        self.assertTrue(any("-createRenderGlobals" in c for c in self.mel.calls))
        self.assertEqual(changed[self.vp.setting_attr("cycles:samples")], 16)
        updates = [c for c in self.mel.calls if "-updateRenderGlobals" in c]
        self.assertEqual(len(updates), len(changed))
        self.assertTrue(self.cmds.undo)  # restored
        self.mel.calls.clear()
        self.assertEqual(self.vp.push_cycles_settings(dict(CFG)), {})
        self.assertEqual(self.mel.calls, [])
        changed = self.vp.push_cycles_settings({**CFG, "spp": 9})
        self.assertEqual(changed, {self.vp.setting_attr("cycles:samples"): 9,
                                   self.vp.setting_attr("cycles:integrator:denoise_start_sample"): 4})


class NotesTests(ViewportTestCase):
    def test_only_unshown_domes_get_a_note(self):
        self.notes.stop()
        with tempfile.TemporaryDirectory() as scratch:
            hdr = Path(scratch) / "sky.exr"
            hdr.touch()
            named, plain, missing, hidden = ("|Sky|SkyShape", "|Plain|PlainShape", "|Missing|MissingShape",
                                             "|Hidden|HiddenShape")
            attrs = {f"{named}.silicaHdriTexture": str(hdr), f"{named}.exposure": 0.5,
                     f"{missing}.silicaHdriTexture": str(hdr.with_name("missing.exr")),
                     f"{hidden}.silicaHdriTexture": str(hdr)}
            cmds = types.SimpleNamespace(
                allNodeTypes=lambda: ["ambientLight"],
                ls=lambda *, lights=False, visible=False, **_: (
                    [named, plain, missing] if visible else [named, plain, missing, hidden]) if lights else [],
                nodeType=lambda _: "ambientLight", objExists=lambda _: False, getAttr=attrs.__getitem__,
                listConnections=lambda *args, **kwargs: [],
                attributeQuery=lambda attr, *, node, exists: f"{node}.{attr}" in attrs,
            )
            other = "|Other|OtherShape (extra active dome)"
            overrides = types.SimpleNamespace(_STATE={"active": False, "extra_domes": [other]}, light_link_notes=list)
            with mock.patch.object(self.vp, "cmds", cmds), mock.patch.object(self.vp, "silica_panels", return_value=[]), \
                    mock.patch.object(self.vp, "_overrides", return_value=overrides), \
                    mock.patch.dict(sys.modules, {"maya_scene": types.ModuleType("maya_scene")}):
                self.assertEqual(self.vp.notes_for(self.vp.scene_facts()), [f"these lights are not shown: {named}"])
                overrides._STATE["active"] = True
                facts = self.vp.scene_facts()
                self.assertEqual(facts["ignored_exposure"], [])
                self.assertEqual(self.vp.notes_for(facts), [f"these lights are not shown: {other}"])

    def test_light_camera_visibility_uses_arnold_defaults(self):
        self.notes.stop()
        kinds = {"AreaShape": "areaLight", "PointShape": "pointLight", "DomeShape": "aiSkyDomeLight",
                 "VisibleShape": "areaLight"}
        attrs = {"PointShape.lightRadius": 0.5, "VisibleShape.aiCamera": 1.0,
                 "silicaGlobals.lightsVisibleInCamera": True}
        cmds = types.SimpleNamespace(
            allNodeTypes=lambda: list(kinds.values()),
            ls=lambda *, lights=False, type=None, **_: list(kinds) if lights else [
                shape for shape, kind in kinds.items() if isinstance(type, list) and kind in type],
            nodeType=kinds.__getitem__, objExists=self.cmds.objExists, getAttr=attrs.__getitem__,
            attributeQuery=lambda attr, *, node, exists: f"{node}.{attr}" in attrs,
        )
        overrides = types.SimpleNamespace(_STATE={"active": False, "extra_domes": []}, light_link_notes=list)
        with mock.patch.object(self.vp, "cmds", cmds), mock.patch.object(self.vp, "silica_panels", return_value=[]), \
                mock.patch.object(self.vp, "_overrides", return_value=overrides), \
                mock.patch.dict(sys.modules, {"maya_scene": types.ModuleType("maya_scene")}):
            self.assertEqual(self.vp.scene_facts()["light_camera_visibility"], ["VisibleShape"])
            attrs["silicaGlobals.lightsVisibleInCamera"] = False
            self.assertEqual(self.vp.scene_facts()["light_camera_visibility"], ["DomeShape"])
            overrides._STATE["active"] = True
            self.assertEqual(self.vp.scene_facts()["light_camera_visibility"], [])

    def test_no_notes_for_a_scene_the_viewport_shows_alike(self):
        self.assertEqual(self.vp.notes_for({}), [])
        self.assertEqual(self.vp.notes_for({"spot": [], "lobes": []}), [])

    def test_notes_name_what_differs(self):
        notes = self.vp.notes_for({
            "ignored_exposure": [("KeyShape", 9.6)], "spot": ["SpotShape"], "temperature": ["WarmShape"],
            "unshown_lights": ["PhotoShape"], "mesh_lights": ["Lamp"],
            "lobes": [("GlassMtl", ["transmission"]), ("SkinMtl", ["subsurface", "coat"])],
            "textures": ["Checker"], "dof_camera": ["GoldenCamShape"],
            "object_flags": ["Hidden", "CatcherMtl"]})
        text = "\n".join(notes)
        self.assertEqual(len(notes), 9)
        self.assertIn("Checker", text)
        self.assertIn("GoldenCamShape", text)
        for name in ("KeyShape +9.6", "SpotShape", "WarmShape", "PhotoShape", "Lamp", "GlassMtl (transmission)",
                     "SkinMtl (subsurface, coat)", "Hidden", "CatcherMtl"):
            self.assertIn(name, text)
        self.assertIn("aiExposure", text)

    def test_light_link_overflow_is_in_scene_notes(self):
        warning = "Cycles light linking exceeds 63 receiver sets. All lights illuminate: /Ball"
        self.assertEqual(self.vp.notes_for({"light_link_notes": [warning]}), [warning])
        self.assertEqual(self.vp.notes_for({"light_link_notes": []}), [])

    def test_joints_are_said_to_be_hidden(self):
        notes = self.vp.notes_for({"joints": True})
        self.assertEqual(len(notes), 1)
        self.assertIn("joints are hidden", notes[0])
        self.assertIn("Viewport 2.0", notes[0])
        self.assertEqual(self.vp.notes_for({"joints": False}), [])

    def test_motion_blur_is_named_as_the_final_frames(self):
        notes = self.vp.notes_for({"motion_blur": True})
        self.assertEqual(len(notes), 1)
        self.assertIn("motion blur is not shown in the viewport", notes[0])
        self.assertEqual(self.vp.notes_for({"motion_blur": False}), [])

    def test_overridden_facts_are_not_said_while_silica_lays_its_values(self):
        facts = {"spot": ["SpotShape"], "textures": ["Checker"], "dof_camera": ["GoldenCamShape"],
                 "light_camera_visibility": ["|dome|domeShape"],
                 "mesh_lights": ["Lamp"], "object_flags": ["Hidden"], "unshown_lights": ["PortalShape", "MeshLightShape"]}
        overrides = mock.Mock()
        overrides._STATE = {"active": True}
        with mock.patch.object(self.vp, "scene_facts", lambda panels=(): dict(facts)), \
                mock.patch.object(self.vp, "_overrides", lambda: overrides), mock.patch("builtins.print"):
            text = "\n".join(self.vp.print_scene_notes())
        self.assertIn("PortalShape", text)  # still not shown
        self.assertIn("|dome|domeShape", text)
        self.assertIn("light camera visibility", text)
        for gone in ("SpotShape", "Checker", "GoldenCamShape", "Lamp", "Hidden", "MeshLightShape"):  # Moldavite's values
            self.assertNotIn(gone, text)

    def test_unchecked_meshes_are_said(self):
        notes = self.vp.notes_for({"spot": ["S"], "meshes_unchecked": 12})
        self.assertIn("12 were not", notes[-1])
        self.assertEqual(self.vp.notes_for({"meshes_unchecked": 12}), [])  # nothing found, nothing said

    def test_notes_are_printed_after_the_switch_once_per_user_action(self):
        seen = []

        def facts(panels=()):
            seen.append((list(panels), self.cmds.panels["modelPanel4"]))
            return {}

        with mock.patch.object(self.vp, "scene_facts", facts):
            self.vp.toggle()
            self.assertEqual(seen, [(["modelPanel4"], self.vp.CYCLES_OVERRIDE)])  # the new panel's camera counts
            self.cmds.panels["modelPanel4"] = ""
            for function in list(self.cmds.deferred):
                function()  # the guard turns it on again without notes
            self.assertEqual(len(seen), 1)

    def test_long_lists_are_cut(self):
        notes = self.vp.notes_for({"spot": [f"S{i}" for i in range(9)]})
        self.assertIn("S4 and 4 more", notes[0])
        self.assertNotIn("S5", notes[0])


class ToggleTests(ViewportTestCase):
    def test_toggle_shows_the_engine_and_restores_viewport2(self):
        self.assertEqual(self.vp.toggle(), self.vp.CYCLES_OVERRIDE)
        self.assertEqual(self.cmds.attrs[self.vp.setting_attr("cycles:samples")], 16)  # settings pushed
        self.assertEqual(self.vp.toggle(), "")

    def test_toggle_restores_the_previous_renderer(self):
        self.cmds.panels["modelPanel4"] = STORM
        self.vp.toggle()
        self.assertEqual(self.cmds.panels["modelPanel4"], self.vp.CYCLES_OVERRIDE)
        self.assertEqual(self.vp.toggle(), STORM)

    def test_silica_values_reach_hydra_before_the_first_cycles_frame(self):
        # Drawn first, hdCycles compiled MayaHydra's own materials and loaded their textures in
        # another colour space: a second .tx of every texture (GUI txdiag, two files per texture).
        events = []
        overrides = types.SimpleNamespace(start=lambda: events.append(("start", self.cmds.panels["modelPanel4"])) or True,
                                          stop=lambda: None, _STATE={"active": False})
        with mock.patch.object(self.vp, "_overrides", lambda: overrides), \
                mock.patch.object(self.cmds, "refresh", side_effect=lambda force=False: events.append(("refresh", force))):
            self.assertEqual(self.vp.activate(None, "modelPanel4"), self.vp.CYCLES_OVERRIDE)
        self.assertEqual(events, [("start", self.vp.CYCLES_OVERRIDE), ("refresh", True)])

    def test_settings_follow_only_with_a_cycles_panel(self):
        self.assertEqual(self.vp.follow_settings(), {})
        self.vp.activate(None, "modelPanel4")
        self.assertEqual(self.vp.follow_settings(), {})  # nothing changed since activate
        self.vp._silica().read_render_settings = lambda: {**CFG, "spp": 25}
        self.assertEqual(self.vp.follow_settings(), {self.vp.setting_attr("cycles:samples"): 25,
                                                     self.vp.setting_attr("cycles:integrator:denoise_start_sample"): 12})

    def test_light_icons_hidden_while_silica_shows_the_panel(self):
        # MayaHydra 0.8.3 segfaults on light icon render items (UpdateFromDelta).
        self.cmds.lights["modelPanel4"] = True
        self.vp.toggle()
        self.assertFalse(self.cmds.lights["modelPanel4"])
        self.vp.toggle()  # off
        self.assertTrue(self.cmds.lights["modelPanel4"])
        self.cmds.lights["modelPanel4"] = False  # a panel that hid them itself keeps them hidden
        self.vp.toggle()
        self.vp.toggle()
        self.assertFalse(self.cmds.lights["modelPanel4"])

    def test_joints_hidden_while_silica_shows_the_panel(self):
        # MayaHydra 0.8.3 segfaults on a skinned character's joint render items (UpdateFromDelta),
        # in Storm too (measured on a production character, 24 Nov 2026).
        self.cmds.joints["modelPanel4"] = True
        self.vp.toggle()
        self.assertIs(self.cmds.joints["modelPanel4"], False)
        self.vp.toggle()  # off: the panel's own value comes back
        self.assertIs(self.cmds.joints["modelPanel4"], True)
        self.cmds.joints["modelPanel4"] = False  # a panel that hid them itself keeps them hidden
        self.vp.toggle()
        self.vp.toggle()
        self.assertIs(self.cmds.joints["modelPanel4"], False)

    def test_textures_shown_while_silica_shows_the_panel(self):
        # MayaHydra leaves file textures out of a panel that does not display them.
        self.vp.toggle()
        self.assertTrue(self.cmds.textures["modelPanel4"])
        self.vp.toggle()
        self.assertFalse(self.cmds.textures["modelPanel4"])

    def test_viewport_comes_back_after_mtoa_resets_it_on_file_new(self):
        self.cmds.mtoa = True  # with MtoA a File > New happens in Viewport 2.0
        self.vp.toggle()
        self.vp._on_before_new()
        # The scene change happens in Viewport 2.0 (MayaHydra: no UVs for a scene made under it).
        self.assertEqual(self.cmds.panels["modelPanel4"], "")
        self.vp._restore_after_new()
        self.assertEqual(self.cmds.panels["modelPanel4"], self.vp.CYCLES_OVERRIDE)
        self.vp.toggle()  # off: a panel without Moldavite's viewport before File > New stays as it is
        self.vp._on_before_new()
        self.vp._restore_after_new()
        self.assertEqual(self.cmds.panels["modelPanel4"], "")

    def test_guard_turns_the_viewport_on_again_after_a_queued_reset(self):
        self.vp.toggle()
        self.cmds.panels["modelPanel4"] = ""  # MtoA's File > New reset, queued before the toggle
        for function in list(self.cmds.deferred):
            function()
        self.assertEqual(self.cmds.panels["modelPanel4"], self.vp.CYCLES_OVERRIDE)
        self.cmds.deferred.clear()
        self.vp.toggle()  # the user turns it off: the guard of the earlier activation does nothing more
        for function in list(self.cmds.deferred):
            function()
        self.assertEqual(self.cmds.panels["modelPanel4"], "")

    def test_a_failed_round_trip_file_open_still_brings_the_viewport_back(self):
        self.vp.toggle()
        self.cmds.deferred.clear()
        with mock.patch.dict(os.environ, {"SILICA_VIEWPORT_VP2_ROUND_TRIP": "1"}):
            self.vp._on_before_open()  # the open fails: no kAfterOpen
        self.assertEqual(self.cmds.panels["modelPanel4"], "")
        for function in list(self.cmds.deferred):
            function()
        self.assertEqual(self.cmds.panels["modelPanel4"], self.vp.CYCLES_OVERRIDE)

    def test_file_open_keeps_the_viewport_and_toggles_textured(self):
        # Maya gives a scene opened under the override untextured shaders (no UVs): Textured off
        # and on once afterwards gives textured items with UVs; the viewport stays on.
        self.cmds.mtoa = True  # MtoA resets only after File > New
        self.vp.toggle()
        self.cmds.deferred.clear()
        self.cmds.texture_changes.clear()
        self.vp._on_before_open()
        self.assertEqual(self.cmds.panels["modelPanel4"], self.vp.CYCLES_OVERRIDE)
        for function in list(self.cmds.deferred):
            function()
        self.assertEqual(self.cmds.panels["modelPanel4"], self.vp.CYCLES_OVERRIDE)
        self.assertEqual(self.cmds.texture_changes, [("modelPanel4", False), ("modelPanel4", True)])

    def test_file_new_without_mtoa_keeps_the_viewport_and_toggles_textured(self):
        self.vp.toggle()
        self.cmds.deferred.clear()
        self.cmds.texture_changes.clear()
        self.vp._on_before_new()
        self.assertEqual(self.cmds.panels["modelPanel4"], self.vp.CYCLES_OVERRIDE)
        for function in list(self.cmds.deferred):
            function()
        self.assertEqual(self.cmds.texture_changes, [("modelPanel4", False), ("modelPanel4", True)])

    def test_file_new_without_mtoa_turns_light_icons_off_again(self):
        # Measured in GUI Maya: File > New without MtoA keeps the Hydra override and turns
        # Show > Lights back on; a spot / point icon then crashed MayaHydra 0.8.3
        # (MayaHydraRenderItemAdapter::UpdateFromDelta) at the next redraw.
        self.vp.toggle()
        self.assertIs(self.cmds.lights["modelPanel4"], False)
        self.cmds.deferred.clear()
        self.vp._on_before_new()
        self.cmds.lights["modelPanel4"] = True  # what Maya does to the kept panel
        for function in list(self.cmds.deferred):
            function()
        self.assertEqual(self.cmds.panels["modelPanel4"], self.vp.CYCLES_OVERRIDE)
        self.assertIs(self.cmds.lights["modelPanel4"], False)

    def test_file_open_without_mtoa_turns_light_icons_off_in_the_callback(self):
        self.vp.toggle()
        self.vp._on_before_open()
        self.cmds.lights["modelPanel4"] = True  # the opened scene restores its panel configuration
        self.cmds.joints["modelPanel4"] = True
        self.vp._on_after_new()
        self.assertIs(self.cmds.lights["modelPanel4"], False)
        self.assertIs(self.cmds.joints["modelPanel4"], False)

    def test_file_new_without_mtoa_turns_joints_off_again(self):
        self.vp.toggle()
        self.cmds.deferred.clear()
        self.vp._on_before_new()
        self.cmds.joints["modelPanel4"] = True
        for function in list(self.cmds.deferred):
            function()
        self.assertEqual(self.cmds.panels["modelPanel4"], self.vp.CYCLES_OVERRIDE)
        self.assertIs(self.cmds.joints["modelPanel4"], False)

    def test_file_new_without_mtoa_turns_light_icons_off_in_the_callback(self):
        self.vp.toggle()
        self.vp._on_before_new()
        self.cmds.lights["modelPanel4"] = True
        self.vp._on_after_new()
        self.assertIs(self.cmds.lights["modelPanel4"], False)

    def test_file_new_callback_leaves_light_icons_on_in_viewport_2(self):
        self.cmds.mtoa = True
        self.vp.toggle()
        self.vp._on_before_new()
        self.assertEqual(self.cmds.panels["modelPanel4"], "")
        self.cmds.lights["modelPanel4"] = True
        self.vp._on_after_new()
        self.assertIs(self.cmds.lights["modelPanel4"], True)

    def test_scene_change_callback_leaves_light_icons_on_in_a_panel_not_kept(self):
        self.cmds.panels["modelPanel1"] = STORM
        self.cmds.lights["modelPanel1"] = True
        self.vp.toggle()
        self.vp._on_before_open()
        self.vp._on_after_new()
        self.assertIs(self.cmds.lights["modelPanel1"], True)

    def test_textured_is_toggled_on_even_when_maya_reports_it_off(self):
        # After File > New a panel can report Textured off: the toggle must still end with it on.
        self.vp.toggle()
        self.cmds.deferred.clear()
        self.vp._on_before_new()
        self.cmds.textures["modelPanel4"] = False
        self.cmds.texture_changes.clear()
        for function in list(self.cmds.deferred):
            function()
        self.assertEqual(self.cmds.texture_changes, [("modelPanel4", False), ("modelPanel4", True)])
        self.assertTrue(self.cmds.textures["modelPanel4"])

    def test_back_to_back_scene_changes_keep_the_viewport(self):
        # A script's File > New then File > Open before the deferred restore runs: the second
        # change must not forget the panel the first one switched to Viewport 2.0.
        self.cmds.mtoa = True
        self.vp.toggle()
        self.cmds.deferred.clear()
        self.vp._on_before_new()   # round trip: the panel goes to Viewport 2.0
        self.vp._on_before_open()  # silica_panels() is empty now
        self.assertEqual(len(self.cmds.deferred), 1)
        for function in list(self.cmds.deferred):
            function()
        self.assertEqual(self.cmds.panels["modelPanel4"], self.vp.CYCLES_OVERRIDE)

    def test_forced_round_trip_on_file_new_without_mtoa(self):
        self.vp.toggle()
        with mock.patch.dict(os.environ, {"SILICA_VIEWPORT_VP2_ROUND_TRIP": "1"}):
            self.vp._on_before_new()
        self.assertEqual(self.cmds.panels["modelPanel4"], "")
        self.vp._restore_after_new()
        self.assertEqual(self.cmds.panels["modelPanel4"], self.vp.CYCLES_OVERRIDE)

    def test_restore_skips_a_panel_that_is_gone(self):
        self.vp.toggle()
        self.vp._on_before_open()
        del self.cmds.panels["modelPanel4"]
        self.vp._restore_after_new()  # no error
        self.assertFalse(self.vp._STATE.get("restore_pending"))

    def test_file_new_with_mtoa_goes_through_viewport_2(self):
        # MtoA switches the panel to Viewport 2.0 after File > New anyway; a scene built right
        # after it must not live through an off-and-on (MayaHydra 0.8.3 crash).
        self.cmds.mtoa = True
        self.vp.toggle()
        self.cmds.texture_changes.clear()
        self.vp._on_before_new()
        self.assertEqual(self.cmds.panels["modelPanel4"], "")
        self.vp._restore_after_new()
        self.assertEqual(self.cmds.panels["modelPanel4"], self.vp.CYCLES_OVERRIDE)
        self.assertNotIn(("modelPanel4", False), self.cmds.texture_changes)

    def test_file_new_restore_keeps_the_panels_own_renderer(self):
        self.cmds.mtoa = True
        self.cmds.panels["modelPanel4"] = STORM
        self.vp.toggle()
        self.vp._on_before_new()
        self.vp._restore_after_new()
        self.assertEqual(self.cmds.panels["modelPanel4"], self.vp.CYCLES_OVERRIDE)
        self.assertEqual(self.vp.toggle(), STORM)  # off: back to Storm, not Viewport 2.0

    def test_guard_keeps_the_panels_own_renderer(self):
        self.cmds.panels["modelPanel4"] = STORM
        self.vp.toggle()
        self.cmds.panels["modelPanel4"] = ""
        for function in list(self.cmds.deferred):
            function()
        self.assertEqual(self.vp.toggle(), STORM)

    def test_queued_guard_respects_a_user_toggle_off(self):
        self.vp.toggle()
        self.vp.toggle()
        for function in list(self.cmds.deferred):
            function()
        self.assertEqual(self.cmds.panels["modelPanel4"], "")

    def test_negative_exposure_is_not_called_darker_only(self):
        note = self.vp.notes_for({"ignored_exposure": [("Dim", -1.0)]})[0]
        self.assertIn("Dim -1", note)
        self.assertIn("2^exposure off", note)

    def test_viewport2_item_does_not_restore(self):
        self.cmds.panels["modelPanel4"] = STORM
        self.vp.activate()
        self.assertEqual(self.vp.set_panel_override(""), "")


class MissingDelegateTests(ViewportTestCase):
    renderers = ("HdStormRendererPlugin",)

    def test_missing_cycles_delegate_names_the_fix(self):
        install = cycles_render.CyclesInstall.at(PROJECT)  # anything; the hydra folder only has to exist
        with tempfile.TemporaryDirectory() as tmp:
            hydra = Path(tmp) / "install-maya" / "hydra"
            hydra.mkdir(parents=True)
            (hydra / "hdCycles.dylib").write_bytes(b"")
            install = cycles_render.CyclesInstall.at(tmp)
            with mock.patch.object(cycles_render, "find_install", lambda *_: install):
                with self.assertRaisesRegex(RuntimeError, "install-maya-module.zsh"):
                    self.vp.toggle()
            with mock.patch.object(cycles_render, "find_install", lambda *_: None):
                with self.assertRaisesRegex(RuntimeError, "build-cycles-maya.zsh"):
                    self.vp.toggle()
        self.assertEqual(self.cmds.panels["modelPanel4"], "")  # left alone


class InstallerTests(unittest.TestCase):
    def _install(self, cycles_dir: Path | None):
        with tempfile.TemporaryDirectory() as prefs:
            env = {**os.environ, "MAYA_APP_DIR": prefs}
            env.pop("OMR_CYCLES_DIR", None)
            env["SILICA_CYCLES_DIR"] = str(cycles_dir) if cycles_dir else str(Path(prefs) / "no-cycles")
            run = subprocess.run(["zsh", str(PROJECT / "install-maya-module.zsh")], env=env, capture_output=True,
                                 text=True, check=True)
            return (Path(prefs) / "2027" / "modules" / "Moldavite.mod").read_text(), run.stderr

    def test_adds_the_cycles_hydra_plugin_with_a_usd_version_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hydra = root / "install-maya" / "hydra"
            hydra.mkdir(parents=True)
            (hydra / "hdCycles.dylib").write_bytes(b"")
            pxr = root / "maya-usd-sdk" / "include" / "pxr"
            pxr.mkdir(parents=True)
            (pxr / "pxr.h").write_text("#define PXR_MAJOR_VERSION 0\n#define PXR_MINOR_VERSION 25\n"
                                       "#define PXR_PATCH_VERSION 11\n")
            module, _ = self._install(root)
            resolved = root.resolve()
            # Absolute paths take "=" / "+=": ":=" and "+:=" make them relative to the module folder.
            self.assertIn(f"SILICA_CYCLES_DIR = {resolved}\n", module)
            self.assertIn(f"MAYA_PXR_PLUGINPATH_NAME += {resolved}/install-maya/hydra\n", module)
            self.assertIn("CYCLES_DEVICE = METAL", module)
            info = json.loads((hydra / "mayaUsdPlugInfo.json").read_text())
            self.assertEqual(info, {"MayaUsdIncludes": [{"PlugPath": ".", "VersionCheck": {"Python": "3", "USD": "0.25.11"}}]})

    def test_without_a_build_the_module_has_no_cycles_lines(self):
        module, stderr = self._install(None)
        self.assertNotIn("CYCLES", module)
        self.assertIn("build-cycles-maya.zsh", stderr)


class DeformAovSettingTests(ViewportTestCase):
    """The deform AOV is the hdCycles render setting cycles:viewport_deform_aov, not an environment
    variable (a variable set in Maya would leak into final frames)."""

    ENV = "SILICA_METALFX_DEFORM_AOV"

    def setUp(self):
        super().setUp()
        self._prev_deform_env = os.environ.pop(self.ENV, None)
        self.attr = self.vp.setting_attr("cycles:viewport_deform_aov")

    def tearDown(self):
        if self._prev_deform_env is None:
            os.environ.pop(self.ENV, None)
        else:
            os.environ[self.ENV] = self._prev_deform_env
        super().tearDown()

    def test_activate_pushes_the_setting_for_metalfx_and_never_writes_the_variable(self):
        self.vp._silica().read_render_settings = lambda: {**CFG, "viewport_denoiser": "metalfx"}
        self.vp.activate()
        self.assertIs(self.cmds.attrs[self.attr], True)
        self.assertNotIn(self.ENV, os.environ)

    def test_switch_oidn_to_metalfx_and_back_updates_setting_and_resyncs_materials(self):
        overrides = mock.Mock()
        overrides._STATE = {"active": True}
        overrides.resync_materials_for_deform_aov.return_value = 3
        self.cmds.panels["modelPanel4"] = self.vp.CYCLES_OVERRIDE

        with mock.patch.object(self.vp, "_overrides", lambda: overrides):
            self.vp.push_cycles_settings({**CFG, "viewport_denoiser": "oidn"})
            self.assertIs(self.cmds.attrs[self.attr], False)
            overrides.resync_materials_for_deform_aov.assert_not_called()

            self.vp.push_cycles_settings({**CFG, "viewport_denoiser": "metalfx"})
            self.assertIs(self.cmds.attrs[self.attr], True)
            self.assertEqual(overrides.resync_materials_for_deform_aov.call_count, 1)

            # Re-pushing MetalFX without a change of the setting must not re-sync materials again.
            self.vp.push_cycles_settings({**CFG, "viewport_denoiser": "metalfx", "viewport_upscale": 1.5})
            self.assertEqual(overrides.resync_materials_for_deform_aov.call_count, 1)

            # Switching back to OIDN turns the setting off and re-syncs materials.
            self.vp.push_cycles_settings({**CFG, "viewport_denoiser": "oidn"})
            self.assertIs(self.cmds.attrs[self.attr], False)
            self.assertEqual(overrides.resync_materials_for_deform_aov.call_count, 2)
        self.assertNotIn(self.ENV, os.environ)

    def test_cfg_opt_out_keeps_the_setting_off_with_metalfx(self):
        overrides = mock.Mock()
        overrides._STATE = {"active": True}
        self.cmds.panels["modelPanel4"] = self.vp.CYCLES_OVERRIDE

        with mock.patch.object(self.vp, "_overrides", lambda: overrides):
            self.vp.push_cycles_settings({**CFG, "viewport_denoiser": "metalfx", "viewport_deform_aov": False})
            self.assertIs(self.cmds.attrs[self.attr], False)
            overrides.resync_materials_for_deform_aov.assert_not_called()

    def test_v1_fallback_refreshes_panel_when_overrides_inactive(self):
        overrides = mock.Mock()
        overrides._STATE = {"active": False}
        self.cmds.panels["modelPanel4"] = self.vp.CYCLES_OVERRIDE
        calls = []
        orig_set_override = self.vp._set_override

        def record_override(panel, override):
            calls.append((panel, override))
            return orig_set_override(panel, override)

        with mock.patch.object(self.vp, "_overrides", lambda: overrides), \
                mock.patch.object(self.vp, "_set_override", side_effect=record_override):
            self.vp.push_cycles_settings({**CFG, "viewport_denoiser": "metalfx"})
        self.assertEqual(calls, [("modelPanel4", ""), ("modelPanel4", self.vp.CYCLES_OVERRIDE)])

    def test_no_resync_when_no_cycles_panel_is_open(self):
        overrides = mock.Mock()
        overrides._STATE = {"active": True}
        with mock.patch.object(self.vp, "_overrides", lambda: overrides):
            self.vp.push_cycles_settings({**CFG, "viewport_denoiser": "metalfx"})
        self.assertIs(self.cmds.attrs[self.attr], True)
        overrides.resync_materials_for_deform_aov.assert_not_called()


class DeformAovOverridesResyncTests(unittest.TestCase):
    def test_resync_materials_for_deform_aov_dirties_all_overridden_materials(self):
        import silica_viewport_overrides as ov

        saved = {
            "active": ov._STATE["active"],
            "materials": dict(ov._STATE["materials"]),
            "displaced_materials": dict(ov._STATE["displaced_materials"]),
            "curve_materials": dict(ov._STATE["curve_materials"]),
        }
        lib = mock.Mock()
        lib.silica_hd_update_materials.return_value = 0
        scheduled = []
        refreshed = []
        try:
            ov._STATE["active"] = False
            with mock.patch.object(ov, "library", lambda: lib):
                self.assertEqual(ov.resync_materials_for_deform_aov(), 0)
            lib.silica_hd_update_materials.assert_not_called()

            ov._STATE["active"] = True
            ov._STATE["materials"] = {
                "/MayaHydraViewportRenderer/materials/SkinSG": ("sig1",),
                "/MayaHydraViewportRenderer/materials/ClothSG": ("sig2",),
            }
            ov._STATE["displaced_materials"] = {"DispSG": ("sig3",)}
            ov._STATE["curve_materials"] = {"HairSG": ("sig4",)}
            with mock.patch.object(ov, "library", lambda: lib), \
                    mock.patch.object(ov, "_schedule", side_effect=scheduled.append), \
                    mock.patch.object(ov, "_refresh_viewports", side_effect=lambda: refreshed.append(True)):
                count = ov.resync_materials_for_deform_aov()
            self.assertEqual(count, 2)
            expected = json.dumps([
                "/MayaHydraViewportRenderer/materials/ClothSG",
                "/MayaHydraViewportRenderer/materials/SkinSG",
            ]).encode()
            lib.silica_hd_update_materials.assert_called_once_with(expected, expected)
            self.assertEqual(ov._STATE["displaced_materials"], {})
            self.assertEqual(ov._STATE["curve_materials"], {})
            self.assertEqual(scheduled, ["displaced", "curves"])
            self.assertEqual(refreshed, [True])
        finally:
            ov._STATE.update(saved)


class MetalFXDeformAnalyzeTests(unittest.TestCase):
    def setUp(self):
        tests_dir = str(PROJECT / "tests")
        if tests_dir not in sys.path:
            sys.path.insert(0, tests_dir)
        import analyze_cycles_viewport as analyze

        self.analyze = analyze

    def test_select_deform_compare_frames(self):
        self.assertEqual(self.analyze.select_deform_compare_frames(20, count=4), [5, 10, 14, 19])
        self.assertEqual(self.analyze.select_deform_compare_frames(1, count=4), [])
        self.assertEqual(self.analyze.select_deform_compare_frames(6, count=1), [5])

    def test_image_mae(self):
        a = [[[0.0, 1.0, 2.0], [0.5, 0.5, 0.5]]]
        b = [[[0.0, 1.0, 2.0], [0.5, 0.5, 0.5]]]
        self.assertEqual(self.analyze.image_mae(a, b), 0.0)
        c = [[[1.0, 1.0, 2.0], [0.5, 0.5, 0.5]]]
        self.assertAlmostEqual(self.analyze.image_mae(a, c), 1.0 / 6.0, places=6)
        with self.assertRaises(ValueError):
            self.analyze.image_mae([[0.0]], [[0.0, 1.0]])

    def test_evaluate_metalfxdeform_checks(self):
        self.assertEqual(self.analyze.evaluate_metalfxdeform_checks({"skipped": True}), {"skipped": True})
        ok_frames = [{"status": "ok"} for _ in range(6)]
        base = {
            "num_frames": 6,
            "runs": {"off": {"frames": ok_frames}, "on": {"frames": ok_frames}},
            "comparisons": [{"offset": 4, "off_mae": 0.005, "on_mae": 0.003}],
            "off_mean_mae": 0.005,
            "on_mean_mae": 0.003,
            "post_stop_orbit": {
                "steps": [{"status": "ok"}, {"status": "ok"}],
                "new_errors": 0,
                "override_active": True,
            },
        }
        self.assertTrue(all(self.analyze.evaluate_metalfxdeform_checks(base).values()))
        worse = {**base, "on_mean_mae": 0.006}
        self.assertFalse(self.analyze.evaluate_metalfxdeform_checks(worse)["on_mae_lower_than_off"])
        crashed = {**base, "post_stop_orbit": {**base["post_stop_orbit"], "new_errors": 1}}
        self.assertFalse(self.analyze.evaluate_metalfxdeform_checks(crashed)["post_stop_orbit_no_crash"])


class RenderSettingsLayoutAnalyzeTests(unittest.TestCase):
    """The GUI gate's rslayout step: clipped labels or rows past their frame fail the pass."""

    def setUp(self):
        tests_dir = str(PROJECT / "tests")
        if tests_dir not in sys.path:
            sys.path.insert(0, tests_dir)
        import analyze_cycles_viewport as analyze

        self.analyze = analyze

    def run_main(self, results: dict) -> int:
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "results.json").write_text(json.dumps(results))
            with mock.patch("sys.stdout"):
                return self.analyze.main([tmp])

    def test_clean_layout_passes(self):
        self.assertEqual(self.run_main({
            "ran": ["rslayout"], "errors": [],
            "rslayout": {"Moldavite": {"clipped": [], "overflow": []}},
            "rslayout_checks": {"rslayout_window": True, "rslayout_moldavite_labels_fit": True,
                                "rslayout_moldavite_rows_inside": True},
        }), 0)

    def test_clipped_label_fails(self):
        self.assertEqual(self.run_main({
            "ran": ["rslayout"], "errors": [],
            "rslayout": {"Moldavite": {"clipped": [{"text": "Cycles Time Limit (seconds)", "need": 170,
                                                 "have": 145}], "overflow": []}},
            "rslayout_checks": {"rslayout_window": True, "rslayout_moldavite_labels_fit": False,
                                "rslayout_moldavite_rows_inside": True},
        }), 1)

    def test_step_without_checks_fails(self):
        self.assertEqual(self.run_main({"ran": ["rslayout"], "errors": []}), 1)


class ViewportNavAnalyzeTests(unittest.TestCase):
    def setUp(self):
        tests_dir = str(PROJECT / "tests")
        if tests_dir not in sys.path:
            sys.path.insert(0, tests_dir)
        import analyze_cycles_viewport as analyze

        self.analyze = analyze

    def test_high_frequency_energy_separates_flat_from_noisy(self):
        import numpy as np

        flat = np.full((16, 16, 3), 0.5, dtype=np.float32)
        self.assertAlmostEqual(self.analyze.high_frequency_energy(flat), 0.0, places=6)
        checker = np.zeros((16, 16, 3), dtype=np.float32)
        checker[::2, ::2] = 1.0
        checker[1::2, 1::2] = 1.0
        self.assertGreater(self.analyze.high_frequency_energy(checker), 1.0)

    def test_summarise_and_evaluate_viewport_nav(self):
        record = {
            "scene": "golden_materials",
            "requested_modes": ["oidn_1x", "metalfx_1x"],
            "new_errors": 0,
            "modes": {
                "oidn_1x": {
                    "denoiser": "oidn",
                    "upscale": 1.0,
                    "steps": [
                        {"step": 0, "phase": "orbit", "refresh_ms": 18.0, "copy_ms": 4.0, "sample": 1,
                         "effective_size": [320, 180], "hf_energy": 0.02},
                        {"step": 1, "phase": "pan", "refresh_ms": 22.0, "copy_ms": 5.0, "sample": 1,
                         "effective_size": [320, 180], "hf_energy": 0.024},
                    ],
                    "stop_status": "ok",
                    "stop_converge_s": 0.45,
                    "stop_hf_energy": 0.01,
                    "motion_grain_mae": 0.012,
                },
                "metalfx_1x": {
                    "denoiser": "metalfx",
                    "upscale": 1.0,
                    "steps": [
                        {"step": 0, "phase": "orbit", "refresh_ms": 95.0, "copy_ms": 12.0, "sample": 1,
                         "effective_size": [1280, 720], "hf_energy": 0.06},
                        {"step": 1, "phase": "pan", "refresh_ms": 110.0, "copy_ms": 14.0, "sample": 1,
                         "effective_size": [1280, 720], "hf_energy": 0.07},
                    ],
                    "stop_status": "ok",
                    "stop_converge_s": 0.62,
                    "stop_hf_energy": 0.01,
                    "motion_grain_mae": 0.045,
                },
            },
        }
        for entry in record["modes"].values():
            entry["nav_probes"] = [{"edit_to_image_ms": 20.0, "edit_to_pixel_ms": 30.0}] * 8
            entry["nav_metrics"] = {"syncs_per_image_p50": 3.0, "d2h_per_image_p50": 1.0}
        summary = self.analyze.summarise_viewport_nav(record)
        self.assertEqual(summary["scene"], "golden_materials")
        self.assertEqual(len(summary["rows"]), 2)
        mfx_row = summary["rows"][1]
        self.assertEqual(mfx_row["mode"], "metalfx_1x")
        self.assertAlmostEqual(mfx_row["refresh_ms_max"], 110.0, places=2)
        self.assertAlmostEqual(mfx_row["copy_ms_mean"], 13.0, places=2)
        self.assertAlmostEqual(mfx_row["hf_energy_ratio"], 6.5, places=2)

        checks = self.analyze.evaluate_viewport_nav_checks(record)
        self.assertNotIn(False, checks.values(), checks)
        self.assertIs(checks["edit_to_pixel_recorded"], True)
        self.assertIs(checks["syncs_per_image_recorded"], True)

        broken = {**record, "new_errors": 1}
        self.assertFalse(self.analyze.evaluate_viewport_nav_checks(broken)["no_new_errors"])

        with tempfile.TemporaryDirectory() as tmp:
            pass_dir = Path(tmp) / "vpnav"
            pass_dir.mkdir()
            (pass_dir / "results.json").write_text(json.dumps({
                "ran": ["viewport_nav"],
                "errors": [],
                "viewport_nav": record,
                "viewport_nav_checks": checks,
            }))
            out = self.analyze.summarise(pass_dir)
            self.assertEqual(len(out["viewport_nav"]["rows"]), 2)
            self.assertEqual(self.analyze.main([str(pass_dir)]), 0)

    def test_edge_ghost_mae_targets_silhouette_edges(self):
        import numpy as np

        stop = np.zeros((32, 32, 3), dtype=np.float32)
        stop[:, 16:, :] = 1.0
        motion = stop.copy()
        # Shift edge by 1 px -> high edge ghosting, low whole-image MAE
        motion[:, 15:17, :] = 0.5
        ghost = self.analyze.edge_ghost_mae(motion, stop)
        self.assertGreater(ghost, 0.2)
        self.assertAlmostEqual(self.analyze.edge_ghost_mae(stop, stop), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
