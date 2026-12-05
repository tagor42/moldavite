"""Viewport 2.0's texture limit while Moldavite's Cycles viewport is on (silica_vp2_textures, hooked
into silica_viewport), on a fake Maya scene.

Measured on a 4K viewport of a large city scene: Viewport 2.0 loads every file texture at full
size because the panel shows Textured (81 x 85 MB); Custom at 128 px took the peak from 30 GB to
22.5 GB and the Cycles image stayed the same. The module sets that while a Moldavite panel shows the
viewport and puts the scene's own three values back after, without dirtying the scene.
"""

import io
import os
import sys
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
sys.path.insert(0, str(PROJECT / "tests"))
import test_cycles_viewport as base  # noqa: E402

NODE = "hardwareRenderingGlobals"
ENV = "SILICA_VP_VP2_TEXTURE_MAX"
OWN = (True, 0, 2048)  # the city scene: enabled, Automatic, 2048
CYCLES = base.ViewportTestCase  # the shared fake-Maya setUp
OVERRIDE = "mayaHydraRenderOverride_HdCyclesPlugin"


def add_scene(cmds, own=OWN, modified=False, undo=True):
    """The pieces of a Maya scene the limit touches, on the viewport tests' FakeCmds."""
    cmds.attrs.update(enableTextureMaxRes=own[0], textureMaxResMode=own[1], textureMaxResolution=own[2])
    cmds.modified = modified
    cmds.undo = undo
    cmds.undo_queue = []
    cmds.vp2_sets = []
    plain_set = cmds.setAttr

    def file(q=False, modified=None, **_kwargs):
        if q:
            return cmds.modified
        cmds.modified = bool(modified)
        return None

    def set_attr(plug, value):
        plain_set(plug, value)
        if plug.startswith(NODE + "."):
            cmds.vp2_sets.append((plug.split(".", 1)[1], value))
            if cmds.undo:
                cmds.undo_queue.append(plug)
            cmds.modified = True  # Maya dirties the scene on any setAttr

    cmds.file = file
    cmds.setAttr = set_attr


def values(cmds):
    return (bool(cmds.attrs["enableTextureMaxRes"]), int(cmds.attrs["textureMaxResMode"]),
            int(cmds.attrs["textureMaxResolution"]))


class Vp2Case(CYCLES):
    def setUp(self):
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(ENV, None)
        super().setUp()
        add_scene(self.cmds)
        self.cmds.panels["modelPanel5"] = ""
        self.vp2 = sys.modules["silica_vp2_textures"]

    def silica_sets(self):
        return list(self.cmds.vp2_sets)


class ParseTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(PROJECT / "maya_scripts"))
        cmds = base.FakeCmds(())
        maya = types.ModuleType("maya")
        maya.cmds = cmds
        patcher = mock.patch.dict(sys.modules, {"maya": maya, "maya.cmds": cmds})
        patcher.start()
        self.addCleanup(patcher.stop)
        sys.modules.pop("silica_vp2_textures", None)
        self.addCleanup(sys.modules.pop, "silica_vp2_textures", None)
        import silica_vp2_textures

        self.mod = silica_vp2_textures

    def test_default_off_and_sizes(self):
        parse = self.mod.parse_limit
        self.assertEqual(parse(""), (128, True))
        self.assertEqual(parse("  "), (128, True))
        self.assertEqual(parse("0"), (0, True))
        self.assertEqual(parse("64"), (64, True))
        self.assertEqual(parse(" 512 "), (512, True))
        self.assertEqual(parse("16384"), (16384, True))

    def test_invalid_values_fall_back_to_the_default(self):
        for text in ("abc", "-5", "1.5", "99999", "128px", "0x10"):
            self.assertEqual(self.mod.parse_limit(text), (128, False), text)


class ApplyAndRestoreTests(Vp2Case):
    def test_first_activation_sets_custom_at_128(self):
        self.vp.activate(panel="modelPanel4")
        self.assertEqual(values(self.cmds), (True, 1, 128))

    def test_env_sets_the_size(self):
        os.environ[ENV] = "256"
        self.vp.activate(panel="modelPanel4")
        self.assertEqual(values(self.cmds), (True, 1, 256))

    def test_second_panel_does_not_store_again(self):
        self.vp.activate(panel="modelPanel4")
        sets = len(self.silica_sets())
        self.vp.activate(panel="modelPanel5")
        self.assertEqual(len(self.silica_sets()), sets)  # nothing written, nothing re-remembered
        self.vp.deactivate("modelPanel4")
        self.assertEqual(values(self.cmds), (True, 1, 128))  # a panel still shows the viewport
        self.vp.deactivate("modelPanel5")
        self.assertEqual(values(self.cmds), OWN)  # the scene's own, not Moldavite's 128

    def test_restore_when_a_panel_switches_to_another_renderer(self):
        self.vp.activate(panel="modelPanel4")
        self.vp.set_panel_override(base.STORM, "modelPanel4")
        self.assertEqual(values(self.cmds), OWN)

    def test_restore_on_plain_deactivate(self):
        self.vp.activate(panel="modelPanel4")
        self.vp.deactivate("modelPanel4")
        self.assertEqual(values(self.cmds), OWN)
        self.vp.activate(panel="modelPanel4")  # and again, from the restored values
        self.assertEqual(values(self.cmds), (True, 1, 128))
        self.vp.toggle("modelPanel4")
        self.assertEqual(values(self.cmds), OWN)

    def test_a_value_the_user_changed_meanwhile_stays(self):
        self.vp.activate(panel="modelPanel4")
        self.cmds.attrs["textureMaxResolution"] = 4096  # the user raised it in Render Settings
        self.vp.deactivate("modelPanel4")
        self.assertEqual(values(self.cmds), (True, 1, 4096))

    def test_unavailable_node_or_attribute_is_left_alone(self):
        for attr in ("enableTextureMaxRes", "textureMaxResMode", "textureMaxResolution"):
            with self.subTest(missing=attr):
                self.cmds.attrs.pop(attr)
                self.cmds.vp2_sets.clear()
                self.vp.activate(panel="modelPanel4")
                self.vp.deactivate("modelPanel4")
                self.assertEqual(self.silica_sets(), [])
                self.cmds.attrs[attr] = 0

    def test_a_panel_that_does_not_show_cycles_does_not_apply(self):
        self.assertFalse(self.vp2.apply(False))
        self.assertEqual(values(self.cmds), OWN)


class SwitchTests(Vp2Case):
    def test_zero_leaves_maya_alone(self):
        os.environ[ENV] = "0"
        self.vp.activate(panel="modelPanel4")
        self.vp.deactivate("modelPanel4")
        self.assertEqual(self.silica_sets(), [])
        self.assertEqual(values(self.cmds), OWN)
        self.assertEqual(self.cmds.undo_queue, [])

    def test_invalid_value_uses_the_default_and_warns_once(self):
        os.environ[ENV] = "lots"
        out = io.StringIO()
        with redirect_stdout(out):
            self.vp.activate(panel="modelPanel4")
            self.vp.deactivate("modelPanel4")
            self.vp.activate(panel="modelPanel4")
        self.assertEqual(values(self.cmds), (True, 1, 128))
        text = out.getvalue()
        self.assertEqual(text.count(f"{ENV}='lots'"), 1)
        self.assertIn("using 128", text)

    def test_notes_name_the_other_panels_and_the_variable(self):
        for notes in (self.vp.VIEWPORT_NOTES, self.vp.VIEWPORT_NOTES_V2):
            self.assertIn("low-resolution textures", notes)
            self.assertIn(ENV, notes)

    def test_the_variable_is_stripped_from_the_final_frame(self):
        import cycles_render

        self.assertIn(ENV, cycles_render.VIEWPORT_ENV_KEYS)
        self.assertNotIn(ENV, cycles_render.sanitize_final_env({ENV: "64", "PATH": "/bin"}))


class SceneStateTests(Vp2Case):
    def test_a_clean_scene_stays_clean_and_the_undo_queue_stays_empty(self):
        self.vp.activate(panel="modelPanel4")
        self.assertEqual(values(self.cmds), (True, 1, 128))
        self.assertFalse(self.cmds.modified)
        self.assertEqual(self.cmds.undo_queue, [])
        self.assertTrue(self.cmds.undo)  # undo recording is back on
        self.vp.deactivate("modelPanel4")
        self.assertEqual(values(self.cmds), OWN)
        self.assertFalse(self.cmds.modified)
        self.assertEqual(self.cmds.undo_queue, [])
        self.assertTrue(self.cmds.undo)

    def test_a_modified_scene_stays_modified(self):
        self.cmds.modified = True
        self.vp.activate(panel="modelPanel4")
        self.vp.deactivate("modelPanel4")
        self.assertTrue(self.cmds.modified)
        self.assertEqual(self.cmds.undo_queue, [])

    def test_undo_that_the_user_turned_off_stays_off(self):
        self.cmds.undo = False
        self.vp.activate(panel="modelPanel4")
        self.vp.deactivate("modelPanel4")
        self.assertFalse(self.cmds.undo)
        self.assertEqual(values(self.cmds), OWN)

    def test_undo_is_back_on_when_a_set_fails(self):
        plain = self.cmds.setAttr

        def failing(plug, value):
            if plug.endswith("textureMaxResolution"):
                raise RuntimeError("locked")
            plain(plug, value)

        self.cmds.setAttr = failing
        out = io.StringIO()
        with redirect_stdout(out):
            self.vp.activate(panel="modelPanel4")
        self.assertTrue(self.cmds.undo)
        self.assertIn("could not be set", out.getvalue())


class FakeMessages:
    """maya.api.OpenMaya's scene messages: addCallback records, removeCallback forgets."""

    def __init__(self):
        self.callbacks = {}
        self.next_id = 0
        self.removed = []

    def install(self):
        messages = self
        om = types.ModuleType("maya.api.OpenMaya")

        class MSceneMessage:
            kBeforeOpen, kAfterOpen, kBeforeNew, kAfterNew = "bo", "ao", "bn", "an"
            kBeforeSave, kAfterSave = "bs", "as"

            @staticmethod
            def addCallback(message, function):
                messages.next_id += 1
                messages.callbacks[messages.next_id] = (message, function)
                return messages.next_id

        class MMessage:
            @staticmethod
            def removeCallback(callback):
                messages.removed.append(callback)
                messages.callbacks.pop(callback, None)

        om.MSceneMessage, om.MMessage = MSceneMessage, MMessage
        api = types.SimpleNamespace(OpenMaya=om)
        return {"maya.api": api, "maya.api.OpenMaya": om}

    def fire(self, message):
        for kind, function in list(self.callbacks.values()):
            if kind == message:
                function()

    def count(self, message):
        return sum(1 for kind, _ in self.callbacks.values() if kind == message)


class SaveAndSceneChangeTests(Vp2Case):
    def setUp(self):
        super().setUp()
        self.watchers.stop()  # the real _install_watchers, on fake messages
        self.messages = FakeMessages()
        sys.modules.update(self.messages.install())  # the base class's patch.dict undoes this
        self.enterContext(mock.patch.object(self.vp, "_bind_globals"))

    def tearDown(self):
        self.vp.remove_watchers()
        self.watchers.start()  # the base class stops it
        super().tearDown()

    def test_save_callbacks_are_registered_once(self):
        self.vp._install_watchers()
        self.vp._install_watchers()
        self.vp.activate(panel="modelPanel4")
        self.assertEqual(self.messages.count("bs"), 1)
        self.assertEqual(self.messages.count("as"), 1)

    def test_the_saved_scene_has_its_own_values_and_silica_comes_back(self):
        self.vp.activate(panel="modelPanel4")
        self.messages.fire("bs")
        self.assertEqual(values(self.cmds), OWN)  # what the file gets
        self.messages.fire("as")
        self.assertEqual(values(self.cmds), (True, 1, 128))
        self.assertFalse(self.cmds.modified)
        self.assertEqual(self.cmds.undo_queue, [])
        self.vp.deactivate("modelPanel4")
        self.assertEqual(values(self.cmds), OWN)  # still the scene's own, remembered over the save

    def test_a_save_without_a_silica_panel_changes_nothing(self):
        self.messages.fire("bs")
        self.messages.fire("as")
        self.assertEqual(self.silica_sets(), [])

    def test_a_save_after_the_last_panel_left_does_not_apply_again(self):
        self.vp.activate(panel="modelPanel4")
        self.messages.fire("bs")
        self.cmds.panels["modelPanel4"] = ""  # the panel left while the save ran
        self.messages.fire("as")
        self.assertEqual(values(self.cmds), OWN)

    def test_a_save_error_does_not_raise_into_maya(self):
        self.vp.activate(panel="modelPanel4")
        self.cmds.file = mock.Mock(side_effect=RuntimeError("boom"))
        out = io.StringIO()
        with redirect_stdout(out):
            self.messages.fire("bs")
            self.messages.fire("as")
        self.assertIn("could not be", out.getvalue())

    def test_remove_watchers_unregisters_and_puts_the_values_back(self):
        self.vp.activate(panel="modelPanel4")
        self.vp.remove_watchers()
        self.assertEqual(self.messages.callbacks, {})
        self.assertEqual(values(self.cmds), OWN)

    def test_a_scene_change_forgets_the_values_and_applies_again_to_the_new_scene(self):
        self.vp.activate(panel="modelPanel4")
        self.vp._before_scene_change(new=False)
        self.assertEqual(values(self.cmds), OWN)  # the scene that stays open (a failed Open) is intact
        new_own = (False, 0, 512)  # the opened scene's own values
        self.cmds.attrs.update(enableTextureMaxRes=False, textureMaxResMode=0, textureMaxResolution=512)
        self.vp._restore_after_new()
        self.assertEqual(values(self.cmds), (True, 1, 128))
        self.vp.deactivate("modelPanel4")
        self.assertEqual(values(self.cmds), new_own)  # not the old scene's values

    def test_file_new_with_the_viewport2_round_trip_applies_again_when_the_viewport_is_back(self):
        self.cmds.mtoa = True  # File > New with MtoA: the panel is in Viewport 2.0 for the change
        self.vp.activate(panel="modelPanel4")
        self.vp._before_scene_change(new=True)
        self.assertEqual(self.cmds.panels["modelPanel4"], "")
        self.cmds.attrs.update(enableTextureMaxRes=True, textureMaxResMode=0, textureMaxResolution=2048)
        self.vp._restore_after_new()
        self.assertEqual(self.cmds.panels["modelPanel4"], OVERRIDE)
        self.assertEqual(values(self.cmds), (True, 1, 128))
        self.vp.deactivate("modelPanel4")
        self.assertEqual(values(self.cmds), OWN)

    def test_scene_change_without_a_silica_panel_applies_nothing(self):
        self.vp._before_scene_change(new=True)
        self.vp._restore_after_new()
        self.assertEqual(self.silica_sets(), [])


class FakeUiMessages(FakeMessages):
    """FakeMessages plus maya.api.OpenMayaUI's render-override-changed message per panel."""

    def install(self):
        modules = super().install()
        messages = self
        omui = types.ModuleType("maya.api.OpenMayaUI")

        class MUiMessage:
            @staticmethod
            def add3dViewRenderOverrideChangedCallback(panel, function):
                messages.next_id += 1
                messages.callbacks[messages.next_id] = ("override:" + panel, function)
                return messages.next_id

        omui.MUiMessage = MUiMessage
        modules["maya.api"].OpenMayaUI = omui
        modules["maya.api.OpenMayaUI"] = omui
        return modules


class RendererMenuTests(Vp2Case):
    """Leaving through the panel's own Renderer menu instead of Moldavite's toggle: Maya's
    render-override-changed message checks again at the next idle (found in a real Maya: the
    limit stayed at 128 px and the Viewport 2.0 panel showed blurred textures)."""

    def setUp(self):
        super().setUp()
        self.override_watch.stop()  # the real _watch_override, on fake messages
        self.messages = FakeUiMessages()
        sys.modules.update(self.messages.install())  # the base class's patch.dict undoes this

    def tearDown(self):
        self.override_watch.start()  # the base class stops it
        super().tearDown()

    def idle(self):
        while self.cmds.deferred:
            self.cmds.deferred.pop(0)()

    def menu_switch(self, panel, override=""):
        self.cmds.panels[panel] = override  # what the menu does, without Moldavite
        self.messages.fire("override:" + panel)
        self.idle()

    def test_one_watch_per_panel(self):
        self.vp.activate(panel="modelPanel4")
        self.vp.activate(panel="modelPanel4", again=True)
        self.assertEqual(self.messages.count("override:modelPanel4"), 1)

    def test_the_menu_switch_puts_the_values_back_and_drops_the_watch(self):
        self.vp.activate(panel="modelPanel4")
        self.idle()
        self.assertEqual(values(self.cmds), (True, 1, 128))
        self.menu_switch("modelPanel4", base.STORM)
        self.assertEqual(values(self.cmds), OWN)
        self.assertEqual(self.messages.count("override:modelPanel4"), 0)
        self.vp.activate(panel="modelPanel4")  # Moldavite's viewport again: limit and watch back
        self.assertEqual(values(self.cmds), (True, 1, 128))
        self.assertEqual(self.messages.count("override:modelPanel4"), 1)

    def test_another_silica_panel_keeps_the_limit(self):
        self.vp.activate(panel="modelPanel4")
        self.vp.activate(panel="modelPanel5")
        self.idle()
        self.menu_switch("modelPanel4")
        self.assertEqual(values(self.cmds), (True, 1, 128))
        self.menu_switch("modelPanel5")
        self.assertEqual(values(self.cmds), OWN)

    def test_silicas_own_switch_and_unload_drop_the_watch(self):
        self.vp.activate(panel="modelPanel4")
        self.vp.deactivate("modelPanel4")
        self.assertEqual(self.messages.count("override:modelPanel4"), 0)
        self.vp.activate(panel="modelPanel4")
        self.vp.remove_watchers()
        self.assertEqual(self.messages.count("override:modelPanel4"), 0)
        self.assertEqual(values(self.cmds), OWN)


class ModuleSourceTests(unittest.TestCase):
    def test_the_isolation_checks_know_the_variable(self):
        for name in ("final_isolation_check.py", "test_r1_foundation.py"):
            self.assertIn(ENV, (PROJECT / "tests" / name).read_text(), name)


if __name__ == "__main__":
    unittest.main()
