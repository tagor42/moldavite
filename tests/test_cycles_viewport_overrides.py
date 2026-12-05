"""Moldavite's light, material and camera values for the Cycles viewport (silica_viewport_overrides,
viewport V2 phases 1-3), without Maya: MayaHydra prim paths, the override is the final-frame
export's light, the camera's lens values in scene units with the final frame's depth of field
rule, only changed overrides go to the scene index library.

tests/verify_cycles_viewport_registration.py loads the real library in mayapy; the GUI check
(tests/run-cycles-viewport-gui.zsh) measures the viewport against the final frame.
"""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
import maya_usd_lights  # noqa: E402
import silica_viewport_overrides as ov  # noqa: E402
from test_maya_usd_lights import FakeLightStage, LightCmds  # noqa: E402


class FakeLib:
    def __init__(self):
        self.calls = []

    def silica_hd_redraw_stats(self, which):
        return (12, 9, 0, 1)[which]

    def silica_hd_set_light(self, path, text):
        self.calls.append(("set", path.decode(), json.loads(text.decode())))
        return 0

    def silica_hd_set_camera(self, path, text):
        self.calls.append(("camera", path.decode(), json.loads(text.decode())))
        return 0

    def silica_hd_set_object(self, path, text):
        self.calls.append(("object", path.decode(), json.loads(text.decode())))
        return 0

    def silica_hd_remove(self, path):
        self.calls.append(("remove", path.decode()))

    def silica_hd_clear(self):
        self.calls.append(("clear",))

    def silica_hd_apply_stage(self):
        self.calls.append(("apply_stage",))
        return 0

    def silica_hd_prune_native_domes(self, enabled):
        self.calls.append(("prune_domes", enabled))


class PathTests(unittest.TestCase):
    def test_dag_path_to_mayahydra_prim(self):
        # Seen in GUI Maya: |areaLight1|Key -> /MayaHydraViewportRenderer/sprims/areaLight1/Key
        self.assertEqual(ov.hydra_light_path("|areaLight1|Key"), "/MayaHydraViewportRenderer/sprims/areaLight1/Key")
        self.assertEqual(ov.hydra_light_path("|grp|Key|KeyShape"), "/MayaHydraViewportRenderer/sprims/grp/Key/KeyShape")

    def test_names_usd_does_not_allow(self):
        self.assertEqual(ov.hydra_light_path("|ns:Key|ns:KeyShape"), "/MayaHydraViewportRenderer/sprims/ns_Key/ns_KeyShape")


class LinkOverrideTests(unittest.TestCase):
    key = "|Key|KeyShape"
    fill = "|Fill|FillShape"
    a = "|A|AShape"
    b = "|B|BShape"
    c = "|C|CShape"
    lights = {light: ov.hydra_light_path(light) for light in (key, fill)}
    receivers = {shape: ov.hydra_rprim_path(shape) for shape in (a, b, c)}

    def test_illumination_uses_a_distinct_token_even_for_a_light_with_no_receivers(self):
        lights, objects, ranking = ov.link_overrides(
            {self.key: {self.a}, self.fill: set()}, {}, self.receivers, set(), self.lights)
        key = lights[self.lights[self.key]]["lightLink"]
        fill = lights[self.lights[self.fill]]["lightLink"]
        self.assertNotEqual(key, fill)
        self.assertEqual(objects, {self.receivers[self.a]: {"categories": [key]}})
        self.assertEqual(ranking["lightLink"][0][self.lights[self.fill]], set())

    def test_shadow_compares_to_casting_shapes_only(self):
        lights, objects, _ = ov.link_overrides(
            {}, {self.key: {self.b}, self.fill: {self.a, self.b}},
            self.receivers, {self.a, self.b}, self.lights)
        token = lights[self.lights[self.key]]["shadowLink"]
        self.assertEqual(lights, {self.lights[self.key]: {"shadowLink": token}})
        self.assertEqual(objects, {self.receivers[self.b]: {"categories": [token]}})

    def test_illumination_and_shadow_categories_coexist(self):
        lights, objects, _ = ov.link_overrides(
            {self.key: {self.a, self.b}}, {self.key: {self.a}}, self.receivers, {self.a, self.b}, self.lights)
        key = lights[self.lights[self.key]]
        self.assertNotEqual(key["lightLink"], key["shadowLink"])
        self.assertEqual(objects, {self.receivers[self.a]: {"categories": [key["lightLink"], key["shadowLink"]]},
                                   self.receivers[self.b]: {"categories": [key["lightLink"]]}})

    def test_unrestricted_scene_has_no_overrides(self):
        full = set(self.receivers)
        self.assertEqual(ov.link_overrides(dict.fromkeys(self.lights, full), dict.fromkeys(self.lights, {self.b}),
                                           self.receivers, {self.b}, self.lights),
                         ({}, {}, {}))

    def test_lifted_restrictions_clear_previous_overlays(self):
        restricted, restricted_objects, _ = ov.link_overrides(
            {self.key: {self.a}}, {self.key: {self.a}}, self.receivers, {self.a, self.b}, self.lights)
        lights, objects, _ = ov.link_overrides(
            {self.key: set(self.receivers)}, {self.key: {self.a, self.b}},
            self.receivers, {self.a, self.b}, self.lights)
        path = self.lights[self.key]
        base = {"params": {"intensity": 1.0}}
        lib = FakeLib()
        with mock.patch.dict(ov._STATE, lib=lib, pushed={}, pushed_objects={}):
            ov.push({path: base | restricted[path]})
            ov.push(restricted_objects, "object")
            self.assertEqual(ov.push({path: base | lights.get(path, {})}), {"set": [path], "removed": []})
            self.assertEqual(ov.push(objects, "object"), {"set": [], "removed": [self.receivers[self.a]]})
            self.assertEqual(lib.calls[-2:], [("set", path, base), ("remove", self.receivers[self.a])])

    def test_mesh_emitters_use_expressions_for_native_items_and_exact_stage_targets(self):
        emitter = "|MeshLight|MeshLightShape"
        path = "/SilicaViewport/meshLights/MeshLight"
        copy = "/SilicaViewport/displaced/meshes/B"
        receivers = self.receivers | {self.b: copy}
        lights, objects, _ = ov.link_overrides(
            {emitter: {self.a, self.b}}, {emitter: {self.b}}, receivers, {self.a, self.b},
            {emitter: path}, {emitter})
        a = self.receivers[self.a]
        self.assertEqual(lights, {})
        self.assertEqual(objects, {path: {"collections": {
            "lightLink": f"{a} + {a}/* + {copy}", "shadowLink": f"~({a} + {a}/*)"}}})
        _, empty, _ = ov.link_overrides({emitter: set()}, {}, receivers, set(), {emitter: path}, {emitter})
        self.assertEqual(empty[path]["collections"], {"lightLink": ""})

    def test_overflow_uses_export_ranking_on_render_items(self):
        import cycles_render

        # 64 different nonempty combinations. The last shape gets two Hydra render items,
        # so its group moves before the other 63 and the next-to-last shape overflows.
        shapes = {f"|S{i:02}": f"/S{i:02}" for i in range(64)}
        lights = {f"|L{i}": f"/L{i}" for i in range(7)}
        closure = {light: {shape for mask, shape in enumerate(shapes, 1) if mask & (1 << bit)}
                   for bit, light in enumerate(lights)}
        _, _, ranking = ov.link_overrides(closure, {}, shapes, set(), lights)
        with mock.patch.object(cycles_render, "_light_link_overflow", wraps=cycles_render._light_link_overflow) as rank:
            self.assertEqual(ov._overflow_notes(ranking),
                             ["Cycles light linking exceeds 63 receiver sets. All lights illuminate: /S63"])
            notes = ov._overflow_notes(ranking, lambda path: [f"{path}/item", f"{path}/item2"]
                                       if path == "/S63" else [f"{path}/item"])
            self.assertEqual(notes, ["Cycles light linking exceeds 63 receiver sets. All lights illuminate: /S62/item"])
            self.assertEqual(rank.call_count, 2)

    def test_live_sync_uses_the_shadow_closure_and_pushes_only_changes(self):
        shapes = set(self.receivers)
        blockers = {self.a, self.b}
        render = SimpleNamespace(
            _DagIndex=lambda cmds: SimpleNamespace(_sets={}),
            _visible_maya_scene_paths=lambda cmds: (shapes, set(), {"mesh"}),
            _MAYA_LINKABLE_SHAPES=("mesh",),
            link_closure=mock.Mock(return_value={self.key: {self.a}}),
            _shadow_blockers=mock.Mock(return_value=blockers),
            shadow_link_closure=mock.Mock(return_value={self.key: frozenset(blockers)}),  # unrestricted
        )
        cmds = SimpleNamespace(nodeType=lambda shape: "mesh")
        maya = SimpleNamespace(cmds=cmds)
        lib = FakeLib()
        path = self.lights[self.key]
        with mock.patch.dict(sys.modules, {"maya": maya, "cycles_render": render}), \
                mock.patch.dict(ov._STATE, lib=lib, pushed={}, pushed_objects={}, rendered_lights={self.key: path},
                                light_overrides={path: {"params": {"intensity": 2.0}}}), \
                mock.patch.object(ov, "_watch_link_inputs"), mock.patch.object(ov, "_refresh_viewports"), \
                mock.patch.object(ov, "_render_setting", return_value=True):
            ov.sync(("links",))
            self.assertNotIn("shadowLink", json.loads(ov._STATE["pushed"][path]))
            self.assertEqual(render.link_closure.call_args.args, (cmds, {self.key}, shapes))
            render.shadow_link_closure = mock.Mock(return_value={self.key: {self.b}})
            updates = ov.sync(("links",))
            self.assertEqual(render.shadow_link_closure.call_args.args, (cmds, {self.key}, shapes))
            self.assertEqual(updates["lights"], {"set": [path], "removed": []})
            self.assertEqual(updates["objects"], {"set": [self.receivers[self.b]], "removed": []})
            self.assertEqual(json.loads(ov._STATE["pushed"][path])["params"], {"intensity": 2.0})
            sent = len(lib.calls)
            ov.sync(("links",))
            self.assertEqual(len(lib.calls), sent)


class MaterialPathTests(unittest.TestCase):
    def test_shading_group_to_mayahydra_material(self):
        # Seen in GUI Maya: GlassMtlSG -> /MayaHydraViewportRenderer/materials/GlassMtlSG
        self.assertEqual(ov.hydra_material_path("GlassMtlSG"), "/MayaHydraViewportRenderer/materials/GlassMtlSG")
        self.assertEqual(ov.hydra_material_path("rig:SkinSG"), "/MayaHydraViewportRenderer/materials/rig_SkinSG")

    def test_signature_follows_every_value_of_the_material(self):
        import cycles_materials

        a = cycles_materials.CyclesMaterial(params={"base_color": (1.0, 0.0, 0.0)})
        b = cycles_materials.CyclesMaterial(params={"base_color": (1.0, 0.0, 0.0)})
        self.assertEqual(ov.material_signature(a), ov.material_signature(b))
        b.textures["base_color"] = cycles_materials.TextureInput("/tex/a.png", repeat=(2.0, 1.0))
        self.assertNotEqual(ov.material_signature(a), ov.material_signature(b))
        c = cycles_materials.CyclesMaterial(params={"base_color": (1.0, 0.0, 0.0)}, textures=dict(b.textures))
        c.textures["base_color"] = cycles_materials.TextureInput("/tex/a.png", repeat=(3.0, 1.0))
        self.assertNotEqual(ov.material_signature(b), ov.material_signature(c))

    def test_signature_visits_shared_nodes_once_and_stays_compact(self):
        from dataclasses import replace

        import cycles_graph as graph
        import cycles_materials as materials

        visits = []

        class CountingInputs(tuple):
            def __iter__(self):
                visits.append(self)
                return super().__iter__()

        def build(*, value=.5, node_id="cycles:value", socket="value", shared=True):
            signal = graph.Output(graph.Node("Constant", node_id, CountingInputs((("value", value),))),
                                  "value", "float")
            for _ in range(12):
                inputs = CountingInputs((("math_type", "add"), ("value1", signal), ("value2", signal)))
                signal = graph.Output(graph.Node("Shared", "cycles:math", inputs), "value", "float")
            second = signal if shared else replace(signal, node=replace(signal.node))
            inputs = CountingInputs((("math_type", "multiply"), ("value1", signal), ("value2", second)))
            result = graph.Output(graph.Node("Root", "cycles:math", inputs), socket, "float")
            return materials.CyclesMaterial(params={}, textures={
                "roughness": materials.TextureInput("", signal=result),
                "alpha": materials.TextureInput("", signal=signal),
            })

        original = ov.material_signature(build())
        self.assertEqual(len(original), 64)
        self.assertEqual(len(visits), 14)
        self.assertEqual(len({id(inputs) for inputs in visits}), 14)
        self.assertEqual(original, ov.material_signature(build()))
        for changed in ({"value": .75}, {"node_id": "cycles:rgb"}, {"socket": "other"}, {"shared": False}):
            with self.subTest(changed=changed):
                self.assertNotEqual(original, ov.material_signature(build(**changed)))

    def test_idle_checks_only_source_revisions_once_a_second_and_resyncs_dependents(self):
        from dataclasses import replace

        import cycles_graph as graph
        import cycles_materials as materials

        source = "/textures/paint.png"
        node = graph.node("Image", "image_texture", filename=Path("/cache/copy.tif"))
        def material_at(mtime):
            watched = graph.TextureSource(source, ((source, mtime, 10),))
            signal = graph.Output(replace(node, filtered_source=watched), "color", "color")
            return materials.CyclesMaterial(params={}, textures={"base_color": materials.TextureInput("", signal=signal)})

        state = {"source_revisions": {}, "material_assets": {}, "last_source_check": float("-inf"), "active": True}
        with mock.patch.dict(ov._STATE, state), mock.patch.object(ov, "_schedule") as schedule, \
                mock.patch.object(ov.time, "monotonic", side_effect=(0., .75, 1., 1.5, 2.)) as clock, \
                mock.patch.object(ov.os, "stat") as stat:
            stat.return_value = SimpleNamespace(st_mtime_ns=1, st_size=10)
            ov._watch_material_sources("SurfaceSG", material_at(1))
            ov._watch_material_sources("DisplacedSG", material_at(1), displaced=True)
            stat.assert_not_called()
            ov._check_material_sources()
            stat.assert_called_once_with(source)
            schedule.assert_not_called()
            stat.return_value = SimpleNamespace(st_mtime_ns=2, st_size=10)
            ov._check_material_sources()
            self.assertEqual(stat.call_count, 1)
            schedule.assert_not_called()
            ov._check_material_sources()
            self.assertEqual(stat.call_count, 2)
            self.assertEqual(schedule.call_args_list, [mock.call("material:SurfaceSG"), mock.call("material:DisplacedSG")])
            ov._watch_material_sources("SurfaceSG", material_at(2))
            ov._watch_material_sources("DisplacedSG", None, displaced=True)
            schedule.reset_mock()
            ov._check_material_sources()
            ov._check_material_sources()
            schedule.assert_not_called()
            self.assertEqual(clock.call_count, 5)
            self.assertTrue(all(call == mock.call(source) for call in stat.call_args_list))


class OverrideTests(unittest.TestCase):
    def test_is_the_export_light(self):
        for kind, attrs in (("areaLight", {"intensity": 5.0, "color": (1.0, 0.5, 0.25)}),
                            ("spotLight", {"intensity": 50.0, "coneAngle": 60, "penumbraAngle": -15, "dropoff": 6}),
                            ("pointLight", {"intensity": 20.0, "aiRadius": 1.0}),
                            ("directionalLight", {"intensity": 2.0})):
            with self.subTest(kind=kind):
                light = maya_usd_lights.usdlux_for_maya_light(kind, attrs)
                override = ov.light_override(kind, attrs)
                for key, value in light.inputs.items():
                    expected = list(value) if isinstance(value, tuple) else value
                    self.assertEqual(override["params"][key], expected, key)
                self.assertEqual(override["strip_scale"], light.strip_scale)
                self.assertEqual(override["primvars"], dict(light.primvars))
                json.dumps(override)  # what the library parses

    def test_what_mayahydra_misses(self):
        area = ov.light_override("areaLight", {"intensity": 1.0})
        self.assertEqual((area["params"]["width"], area["params"]["height"]), (2.0, 2.0))  # MayaHydra: none
        own = ov.light_override("areaLight", {"intensity": 1.0, "exposure": 3.0})  # Moldavite's own attribute
        self.assertEqual(own["params"]["exposure"], 3.0)
        warm = ov.light_override("areaLight", {"aiUseColorTemperature": True, "aiColorTemperature": 3000.0})
        self.assertTrue(warm["params"]["enableColorTemperature"])
        spot = ov.light_override("spotLight", {"coneAngle": 40, "penumbraAngle": 5})
        self.assertIn("shaping:cone:angle", spot["params"])
        self.assertTrue(spot["strip_scale"])
        self.assertTrue(ov.light_override("pointLight", {})["params"]["treatAsPoint"])

    def test_disk_bakes_mean_xy_scale_and_strips_it(self):
        # Scale (2, 1, 1): the final frame is a circle of radius 1.5, not a 2x1 ellipse.
        matrix = [2, 0, 0, 0,
                  0, 1, 0, 0,
                  0, 0, 1, 0,
                  0, 0, 0, 1]
        baked = maya_usd_lights.disk_world_radius(1.0, matrix)
        self.assertAlmostEqual(baked, 1.5)
        override = ov.light_override("aiAreaLight", {"aiTranslator": "disk"}, matrix)
        self.assertTrue(override["strip_scale"])
        self.assertAlmostEqual(override["params"]["radius"], baked)
        quad = ov.light_override("aiAreaLight", {"aiTranslator": "quad"}, matrix)
        self.assertFalse(quad["strip_scale"])
        self.assertNotIn("radius", quad["params"])
        entry = {"kind": "aiAreaLight", "shape": "|disk|diskShape",
                 "attrs": {"aiTranslator": "disk"}, "matrix": matrix}
        plumbed = ov.overrides_for([entry])["/MayaHydraViewportRenderer/sprims/disk/diskShape"]
        self.assertTrue(plumbed["strip_scale"])
        self.assertAlmostEqual(plumbed["params"]["radius"], baked)

    def test_lights_silica_does_not_render_are_left_alone(self):
        lights = [{"kind": "ambientLight", "shape": "|amb|ambShape", "attrs": {}},
                  {"kind": "areaLight", "shape": "|a|aShape", "attrs": None},
                  {"kind": "areaLight", "shape": "|b|bShape", "attrs": {"intensity": 2.0}}]
        self.assertEqual(list(ov.overrides_for(lights)), ["/MayaHydraViewportRenderer/sprims/b/bShape"])

    def test_ies_overlay_keeps_the_spot_cone_and_existing_camera_behavior(self):
        spot = ov.light_override("spotLight", {"ies_profile": "/workspace/aim.ies", "aiCamera": 1.0})["params"]
        self.assertEqual(spot["shaping:ies:file"], "/workspace/aim.ies")
        self.assertIn("shaping:cone:angle", spot)
        self.assertNotIn("visibleInPrimaryRay", spot)
        self.assertIsNone(ov.light_override("aiPhotometricLight", {"ies_profile": "/workspace/aim.ies"}))


class DomeTests(FakeLightStage, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.lib = FakeLib()
        self.enterContext(mock.patch.dict(ov._STATE, {"lib": self.lib, "dome": None, "extra_domes": []}))
        self.enterContext(mock.patch.object(ov, "_material_stage", return_value=self.stage))

    def values(self):
        return {name: attr.Get() for name, (attr, _custom) in self.attributes[ov.DOME_PATH].items()}

    def test_stage_dome_uses_export_inputs_and_updates_in_place(self):
        shape = "|rig|sky|skyShape"
        cmds = LightCmds("ambientLight", {"intensity": 1.5, "exposure": 0.5, "cameraVisibility": 1.0,
                                         "fileTextureName": "sourceimages/sky.hdr", "colorSpace": "Raw",
                                         "uvTilingMode": 0},
                         root=Path("/workspace"), connections={f"{shape}.color": ["file1"]})
        cmds.nodeType = lambda node: "file" if node == "file1" else "ambientLight"
        attrs = maya_usd_lights.read_maya_light(cmds, shape, "ambientLight")
        rows = [(0, 2, 0, 0), (-3, 0, 0, 0), (0, 1, 4, 0), (4, 5, 6, 1)]
        sky = self.entry("ambientLight", "sky", attrs, matrix=[value for row in rows for value in row])
        self.assertEqual(ov.sync_dome([sky], self.lib), {"set": [ov.DOME_PATH], "removed": []})
        self.assertEqual(self.lib.calls, [("apply_stage",), ("prune_domes", 1)])
        values = self.values()
        self.assertEqual(values["inputs:texture:file"].path, "/workspace/sourceimages/sky.hdr")
        self.assertEqual(self.attributes[ov.DOME_PATH]["inputs:texture:file"][0].GetTypeName(), "Asset")
        self.assertEqual(values["inputs:texture:format"], "latlong")
        self.assertEqual(values["inputs:color"], (1.0, 1.0, 1.0))
        self.assertAlmostEqual(values["inputs:intensity"] * 2 ** values["inputs:exposure"], 2.1213203436)
        self.assertEqual(self.matrix.call_args.args, (*map(list, rows[:3]), [0, 0, 0, 1]))
        self.transform.Set.assert_called_once_with(self.matrix.return_value.RemoveScaleShear.return_value)
        self.assertIs(values["visibleInPrimaryRay"], True)
        camera = self.primvars.CreatePrimvar
        camera.assert_called_with("visibleInPrimaryRay", "Bool", "constant")
        camera.return_value.Set.assert_called_with(True)

        prim = self.prims[ov.DOME_PATH]
        self.xform.GetOrderedXformOps.return_value = [self.transform]
        self.assertEqual(ov.sync_dome([sky], self.lib), {"set": [], "removed": []})
        self.assertEqual(self.lib.calls.count(("apply_stage",)), 1)
        attrs.update(intensity=2.0, exposure=1.25, texture="/workspace/alternate.hdr", cameraVisibility=0.0)
        self.assertEqual(ov.sync_dome([sky], self.lib)["set"], [ov.DOME_PATH])
        self.assertIs(self.prims[ov.DOME_PATH], prim)
        self.assertEqual(self.values()["inputs:texture:file"].path, "/workspace/alternate.hdr")
        self.assertEqual(self.values()["inputs:intensity"], 2.0)
        self.assertEqual(self.values()["inputs:exposure"], 1.25)
        camera.return_value.Set.assert_called_with(False)
        # Rotate through a parent, and then disable the global camera switch with the light on.
        sky["matrix"] = self.entry("ambientLight", "sky")["matrix"]
        rotation = object()
        self.matrix.return_value.RemoveScaleShear.return_value = rotation
        attrs["cameraVisibility"] = 1.0
        sky["camera_enabled"] = False
        ov.sync_dome([sky], self.lib)
        self.transform.Set.assert_called_with(rotation)
        self.xform.AddTransformOp.assert_called_once()
        camera.return_value.Set.assert_called_with(False)
        sky["camera_enabled"] = True
        ov.sync_dome([sky], self.lib)
        camera.return_value.Set.assert_called_with(True)

    def test_first_visible_dome_wins_and_a_hidden_or_deleted_winner_is_replaced(self):
        silica = self.entry("ambientLight", "A", {"texture": "/workspace/sky.exr"})
        arnold = self.entry("aiSkyDomeLight", "B", {"color": (0.25, 0.5, 0.75)})
        extra = self.entry("ambientLight", "C", {"texture": "/workspace/other.exr"})
        plain = self.entry("ambientLight", "plain")
        domes = [plain, silica, arnold, extra]
        ov.sync_dome(domes, self.lib)
        self.assertEqual(ov._STATE["dome"][0], silica["shape"])
        self.assertEqual(len(ov._STATE["extra_domes"]), 2)
        self.assertTrue(all(silica["shape"] in note for note in ov._STATE["extra_domes"]))
        self.assertEqual(ov.overrides_for(domes), {})  # no extra MayaHydra sprims from Python

        silica["visible"] = False  # final-frame DAG visibility, including hidden parents
        ov.sync_dome(domes, self.lib)
        self.assertEqual(ov._STATE["dome"][0], arnold["shape"])
        self.assertEqual(self.values()["inputs:color"], (0.25, 0.5, 0.75))
        self.assertNotIn("inputs:texture:file", self.values())
        self.assertNotIn("inputs:texture:format", self.values())
        domes.remove(arnold)
        ov.sync_dome(domes, self.lib)
        self.assertEqual(ov._STATE["dome"][0], extra["shape"])
        self.assertEqual(ov.sync_dome([plain, silica], self.lib)["removed"], [ov.DOME_PATH])
        self.assertIsNone(ov._STATE["dome"])
        self.assertNotIn(ov.DOME_PATH, self.prims)
        self.assertEqual(ov.sync_dome([extra], self.lib)["set"], [ov.DOME_PATH])

    def test_dome_callbacks_defer_shape_file_parent_and_camera_switch_edits(self):
        message = SimpleNamespace(kAttributeSet=1, kConnectionMade=2, kConnectionBroken=4,
                                  kAttributeAdded=8, kAttributeRemoved=16)
        maya_api = SimpleNamespace(OpenMaya=SimpleNamespace(MNodeMessage=message))
        utilities = SimpleNamespace(executeDeferred=mock.Mock())
        maya = SimpleNamespace(api=maya_api, utils=utilities)
        with mock.patch.dict(sys.modules, {"maya": maya, "maya.api": maya_api, "maya.utils": utilities,
                                           "maya.api.OpenMaya": maya_api.OpenMaya}), \
                mock.patch.dict(ov._STATE, {"dirty": set(), "pending": False}):
            plug = mock.Mock()
            plug.partialName.return_value = "translateY"
            ov._on_dome_attribute(message.kAttributeSet, plug, None, None)
            utilities.executeDeferred.assert_not_called()
            for name in ("intensity", "exposure", "cameraVisibility", "silicaHdriTexture", "color",
                         "visibility", "lodVisibility", "renderLayerInfo[0]", "fileTextureName", "colorSpace"):
                plug.partialName.return_value = name
                ov._on_dome_attribute(message.kAttributeSet, plug, None, None)
                self.assertEqual(ov._STATE["dirty"], {"lights"})
                ov._STATE["dirty"].clear()
            plug.partialName.return_value = "lightsVisibleInCamera"
            ov._on_globals_attribute(message.kAttributeSet, plug, None, None)
            self.assertEqual(ov._STATE["dirty"], {"lights"})
            utilities.executeDeferred.assert_called_once_with(ov._flush)

    def test_dome_watches_replace_old_file_callbacks_and_keep_hidden_ancestors(self):
        sky = self.entry("ambientLight", "sky", {"texture_node": "file1"}, visible=False)
        selection = mock.Mock()
        selection.add.side_effect = lambda name: setattr(selection, "path", name)
        selection.getDependNode.side_effect = lambda _: selection.path
        selection.getDagPath.side_effect = lambda _: selection.path
        node_messages = mock.Mock()
        dag_messages = mock.Mock()
        messages = mock.Mock()
        maya_api = SimpleNamespace(OpenMaya=SimpleNamespace(
            MSelectionList=lambda: selection, MNodeMessage=node_messages, MDagMessage=dag_messages,
            MMessage=messages,
            MObjectHandle=lambda node: SimpleNamespace(hashCode=lambda: hash(node), isValid=lambda: True)))
        with mock.patch.dict(sys.modules, {"maya": SimpleNamespace(api=maya_api), "maya.api": maya_api,
                                           "maya.api.OpenMaya": maya_api.OpenMaya}), \
                mock.patch.dict(ov._STATE, {"dome_callbacks": {}}):
            ov._watch_domes([sky])
            dag_messages.addWorldMatrixModifiedCallback.assert_called_once_with(sky["transform"], ov._schedule)
            watched = {"|rig", sky["transform"], sky["shape"], "file1"}
            self.assertEqual({call.args[0] for call in node_messages.addAttributeChangedCallback.call_args_list}, watched)
            self.assertEqual({call.args[0] for call in node_messages.addNodeDirtyPlugCallback.call_args_list}, watched)
            sky["attrs"]["texture_node"] = "file2"
            ov._watch_domes([sky])
            self.assertEqual(messages.removeCallback.call_count, 2)
            node_messages.addAttributeChangedCallback.assert_called_with("file2", ov._on_dome_attribute)
            self.assertEqual(node_messages.addAttributeChangedCallback.call_count, 5)
            ov._watch_domes([])
            self.assertFalse(ov._STATE["dome_callbacks"])


class CameraTests(unittest.TestCase):
    # A 35 mm lens on a 36 x 24 mm film (1.417 x 0.945 in), at the film's aspect: the window's
    # half width is 18 / 35 at unit distance.
    WINDOW = (-18 / 35, 18 / 35, -12 / 35, 12 / 35)

    def test_lens_values_in_scene_units(self):
        # MayaHydra gives 35 and 36 (millimetres) where hdCycles reads centimetres; the final
        # frame's USD camera (MayaUSD: 35 tenths of a centimetre) gives hdCycles 3.5.
        params = ov.camera_override(35.0, self.WINDOW, 1.4, 8.0, True)["params"]
        self.assertAlmostEqual(params["focalLength"], 3.5)
        self.assertAlmostEqual(params["horizontalAperture"], 3.6)
        self.assertAlmostEqual(params["verticalAperture"], 2.4)
        self.assertEqual((params["horizontalApertureOffset"], params["verticalApertureOffset"]), (0.0, 0.0))
        self.assertEqual((params["fStop"], params["focusDistance"]), (1.4, 8.0))
        # hdCycles' aperture: focalLength / (2 fStop) = 1.25 cm, as in the final frame (12.5 before).
        self.assertAlmostEqual(params["focalLength"] / (2 * params["fStop"]), 1.25)

    def test_off_centre_window_is_an_aperture_offset(self):
        params = ov.camera_override(50.0, (-0.1, 0.3, -0.2, 0.1), 2.8, 100.0, True)["params"]
        self.assertAlmostEqual(params["horizontalAperture"], 0.4 * 5.0)
        self.assertAlmostEqual(params["horizontalApertureOffset"], 0.1 * 5.0)
        self.assertAlmostEqual(params["verticalApertureOffset"], -0.05 * 5.0)

    def test_depth_of_field_rule(self):
        # MayaUSD writes fStop only with the camera's depth of field on; Render Settings' switch off
        # (passed in as depth_of_field False) also gives none.
        self.assertEqual(ov.camera_override(35.0, self.WINDOW, 1.4, 8.0, False)["params"]["fStop"], 0.0)
        self.assertEqual(ov.camera_override(35.0, self.WINDOW, 0.0, 8.0, True)["params"]["fStop"], 0.0)
        json.dumps(ov.camera_override(35.0, self.WINDOW, 1.4, 8.0, True), allow_nan=False)

    def test_cameras_and_lights_share_mayahydra_paths(self):
        self.assertIs(ov.hydra_light_path, ov.hydra_sprim_path)
        self.assertEqual(ov.hydra_sprim_path("|cam1|camShape1"), "/MayaHydraViewportRenderer/sprims/cam1/camShape1")

    def test_only_lens_attributes_resync(self):
        class Plug:
            def __init__(self, name):
                self.name = name

            def partialName(self, useLongNames=False):
                return self.name

        with mock.patch.object(ov, "_schedule") as schedule:
            ov._on_camera_attribute(0, Plug("centerOfInterest"), None, None)  # tumbling
            schedule.assert_not_called()
            for name in ("focalLength", "fStop", "overscan", "horizontalPan", "filmFit", "filmTranslateH"):
                ov._on_camera_attribute(0, Plug(name), None, None)
            self.assertEqual(schedule.call_count, 6)
            ov._on_globals_attribute(0, Plug("enableDof"), None, None)
            ov._on_globals_attribute(0, Plug("pixelSamplesSqrt"), None, None)
            self.assertEqual(schedule.call_count, 7)


class CameraWorldMatrixTests(unittest.TestCase):
    """A camera's world scale is baked into its override, so scale and shear resync the cameras;
    tumbling (rotation, translation) must not: it doubled the viewport's CPU (24 Nov 2026)."""

    def run_callback(self, flags):
        import types

        fake_om = types.SimpleNamespace(MDagMessage=types.SimpleNamespace(
            kScale=0x1C0, kShear=0xE00, kAll=0xFFF, kRotation=0x38, kTranslation=0x7))
        modules = {"maya": types.SimpleNamespace(api=types.SimpleNamespace(OpenMaya=fake_om)),
                   "maya.api": types.SimpleNamespace(OpenMaya=fake_om), "maya.api.OpenMaya": fake_om}
        with mock.patch.object(ov, "_schedule") as schedule, mock.patch.dict(sys.modules, modules):
            ov._on_camera_world_matrix(None, flags(fake_om.MDagMessage), None)
        return schedule.call_args_list

    def test_tumbling_does_not_resync(self):
        self.assertEqual(self.run_callback(lambda m: m.kRotation | m.kTranslation), [])

    def test_scale_shear_and_unitemised_changes_resync(self):
        for flags in (lambda m: m.kScale, lambda m: m.kShear, lambda m: m.kAll):
            self.assertEqual(self.run_callback(flags), [mock.call("cameras")])


class TimeTests(unittest.TestCase):
    def test_time_slider_resyncs_keyed_values_only(self):
        with mock.patch.object(ov, "_schedule") as schedule, \
                mock.patch.dict(ov._STATE, {"animated_materials": {"PulseSG"}, "animated_curves": set()}):
            ov._on_time_changed()
        self.assertEqual(sorted(c.args[0] for c in schedule.call_args_list), ["cameras", "lights", "material:PulseSG"])

    def test_animated_networks(self):
        class Cmds:
            types = {"Pulse": "openPBRSurface", "PulseSG": "shadingEngine", "pulse_baseColor": "animCurveTU",
                     "Calm": "openPBRSurface", "CalmSG": "shadingEngine", "file1": "file"}

            def objExists(self, n):
                return n in self.types

            def objectType(self, n, isAType=None):
                return self.types[n].startswith(isAType) if isAType else self.types[n]

        networks = {"PulseSG": ("Pulse", ["PulseSG", "Pulse", "pulse_baseColor"]),
                    "CalmSG": ("Calm", ["CalmSG", "Calm", "file1"])}
        self.assertEqual(ov.animated_networks(Cmds(), networks), {"PulseSG"})


class CurveTests(unittest.TestCase):
    def test_one_prim_per_dag_instance(self):
        a = ov.curve_prim_path("|Strand0|curveShape1")
        self.assertTrue(a.startswith("/SilicaViewport/curves/curveShape1_"))
        self.assertEqual(a, ov.curve_prim_path("|Strand0|curveShape1"))  # stable between syncs
        # Instances and same-named shapes under other parents get their own prims.
        self.assertNotEqual(a, ov.curve_prim_path("|grp|Strand0|curveShape1"))
        self.assertNotEqual(a, ov.curve_prim_path("|Strand1|curveShape1"))
        self.assertEqual(ov.curve_prim_path("|rig:Hair|rig:hairShape").split("/")[-1][:14], "rig_hairShape_")

    def test_animated_curves_follow_their_parents(self):
        class Cmds:
            types = {"|grp": "transform", "|grp|Strand0": "transform", "|grp|Strand0|curveShape1": "nurbsCurve",
                     "|Still": "transform", "|Still|stillShape": "nurbsCurve", "grp_visibility": "animCurveTU",
                     "|Bent": "transform", "|Bent|bentShape": "nurbsCurve", "bend1": "nonLinear"}
            # As Maya: the group's keys come through its connections, not its history.
            history = {"|Bent|bentShape": ["|Bent|bentShape", "bend1"]}
            sources = {"|grp": ["grp_visibility"]}

            def listHistory(self, node, pruneDagObjects=True):
                return self.history.get(node, [node])

            def listConnections(self, node, **_kw):
                return list(self.sources.get(node, []))

            def objExists(self, n):
                return n in self.types

            def objectType(self, n, isAType=None):
                kind = self.types[n]
                if isAType == "geometryFilter":
                    return kind in ("nonLinear", "skinCluster", "cluster")
                return kind.startswith(isAType) if isAType else kind

        paths = ["|grp|Strand0|curveShape1", "|Still|stillShape", "|Bent|bentShape"]
        self.assertEqual(ov.animated_curves(Cmds(), paths), {"curveShape1", "bentShape"})

    def test_time_slider_resyncs_animated_curves_only(self):
        with mock.patch.object(ov, "_schedule") as schedule, \
                mock.patch.dict(ov._STATE, {"animated_materials": set(), "animated_curves": {"bentShape"}}):
            ov._on_time_changed()
        self.assertEqual(sorted(c.args[0] for c in schedule.call_args_list), ["cameras", "curve:bentShape", "lights"])

    def test_time_slider_resyncs_mesh_lights_or_keyed_flags(self):
        for state, expected in (({"animated_mesh_lights": True}, "meshlights"), ({"animated_objects": True}, "flags")):
            with self.subTest(state=state), mock.patch.object(ov, "_schedule") as schedule, \
                    mock.patch.dict(ov._STATE, {"animated_materials": set(), "animated_curves": set(),
                                                "animated_mesh_lights": False, "animated_objects": False, **state}):
                ov._on_time_changed()
                self.assertIn(expected, [c.args[0] for c in schedule.call_args_list])

    def test_still_mesh_lights_do_not_resync_each_frame(self):
        with mock.patch.object(ov, "_schedule") as schedule, \
                mock.patch.dict(ov._STATE, {"animated_materials": set(), "animated_curves": set(),
                                            "animated_mesh_lights": False, "animated_objects": False,
                                            "mesh_light_count": 3}):
            ov._on_time_changed()
        self.assertEqual(sorted(c.args[0] for c in schedule.call_args_list), ["cameras", "lights"])

    def test_curve_kinds_are_scheduled(self):
        with mock.patch.dict(ov._STATE, {"dirty": set(), "pending": True}):
            for kind in ("curves", "curve:curveShape1", "curvexform:|Strand0|curveShape1"):
                ov._schedule(kind)
            self.assertEqual(ov._STATE["dirty"], {"curves", "curve:curveShape1", "curvexform:|Strand0|curveShape1"})


class ObjectTests(unittest.TestCase):
    def test_render_items_parent(self):
        # Seen in GUI Maya: |TreeInst5|TreeShape -> .../rprims/TreeInst5/TreeShape/StandardShadedItem_296
        self.assertEqual(ov.hydra_rprim_path("|TreeInst5|TreeShape"), "/MayaHydraViewportRenderer/rprims/TreeInst5/TreeShape")
        self.assertEqual(ov.hydra_rprim_path("|rig:Body|rig:BodyShape"), "/MayaHydraViewportRenderer/rprims/rig_Body/rig_BodyShape")

    def test_only_flag_and_mesh_light_attributes_resync(self):
        class Node:
            def __init__(self, mesh):
                self.mesh = mesh

            def hasFn(self, fn):
                return self.mesh

        class Plug:
            def __init__(self, name, mesh=True):
                self.name, self._node = name, Node(mesh)

            def partialName(self, useLongNames=False):
                return self.name

            def node(self):
                return self._node

        import types
        fake_om = types.SimpleNamespace(MNodeMessage=types.SimpleNamespace(kAttributeAdded=1 << 20),
                                        MFn=types.SimpleNamespace(kMesh=1, kTransform=2))
        with mock.patch.object(ov, "_schedule") as schedule, \
                mock.patch.dict(sys.modules, {"maya": types.SimpleNamespace(api=types.SimpleNamespace(OpenMaya=fake_om)),
                                              "maya.api": types.SimpleNamespace(OpenMaya=fake_om),
                                              "maya.api.OpenMaya": fake_om}):
            ov._on_object_attribute(0, Plug("translateX"), None, None)  # a move: MayaHydra's
            ov._on_object_attribute(0, Plug("outMesh"), None, None)
            schedule.assert_not_called()
            for name in ("primaryVisibility", "castsShadows", "silicaHoldout", "silicaLightIntensity", "aiMatte"):
                ov._on_object_attribute(0, Plug(name), None, None)
            self.assertEqual(schedule.call_count, 5)
            ov._on_object_attribute(0, Plug("intensity", mesh=False), None, None)  # an aiMeshLight
            self.assertEqual(schedule.call_count, 6)

    def test_objects_are_pushed_as_their_own_kind(self):
        lib = FakeLib()
        with mock.patch.dict(ov._STATE, {"lib": lib, "lib_error": None, "pushed": {}, "pushed_cameras": {},
                                         "pushed_objects": {}}):
            path = ov.hydra_rprim_path("|Probe|ProbeShape")
            override = {"primvars": {"cycles:visibility:camera": False}, "material": ""}
            self.assertEqual(ov.push({path: override}, kind="object"), {"set": [path], "removed": []})
            self.assertEqual(lib.calls[-1], ("object", path, override))
            self.assertEqual(ov.push({}, kind="object"), {"set": [], "removed": [path]})


class TimeDependenceTests(unittest.TestCase):
    class Cmds:
        """A scene: a keyed group over Strand0, a still curve, a deformed curve, a constrained
        mesh light, a flag driven through a utility node."""
        types = {"|grp": "transform", "|grp|Strand0": "transform", "|grp|Strand0|curveShape1": "nurbsCurve",
                 "|Still": "transform", "|Still|stillShape": "nurbsCurve", "grp_visibility": "animCurveTU",
                 "|Bent": "transform", "|Bent|bentShape": "nurbsCurve", "bend1": "nonLinear",
                 "|Lamp": "transform", "|Lamp|LampShape": "mesh", "Lamp_parentConstraint1": "parentConstraint",
                 "|Box": "transform", "|Box|BoxShape": "mesh", "md1": "multiplyDivide"}
        # As Maya: a transform's history is its shape's (its own keys and constraints are not in it);
        # what drives its attributes comes from listConnections.
        history = {"|Bent|bentShape": ["|Bent|bentShape", "bend1"]}
        sources = {"|grp": ["grp_visibility"], "|Lamp": ["Lamp_parentConstraint1"]}
        connections = {"|Box|BoxShape": ["|Box|BoxShape.primaryVisibility", "md1.outputX"],
                       "|Box": ["|Box.translateX", "md1.outputY"]}

        def listHistory(self, node, pruneDagObjects=True):
            return self.history.get(node, [node])

        def objExists(self, n):
            return n in self.types

        def objectType(self, n, isAType=None):
            kind = self.types[n]
            if isAType == "geometryFilter":
                return kind in ("nonLinear", "skinCluster", "cluster")
            if isAType == "constraint":
                return kind.endswith("Constraint")
            return kind.startswith(isAType) if isAType else kind

        def ls(self, type=None, **_kw):
            return [n for n, t in self.types.items() if t == type and n.startswith("|")]

        def listConnections(self, node, connections=False, source=None, destination=None, **_kw):
            # Only what drives the node (its downstream would flag still meshes feeding a deformer).
            assert source is True and destination is False, (source, destination)
            if connections:  # (plug, source plug) pairs
                return list(self.connections.get(node, []))
            return list(self.sources.get(node, []))

    def test_animated_curves_through_parents_and_deformers(self):
        paths = ["|grp|Strand0|curveShape1", "|Still|stillShape", "|Bent|bentShape"]
        self.assertEqual(ov.animated_curves(self.Cmds(), paths), {"curveShape1", "bentShape"})

    def test_a_flag_driven_through_any_node_follows_time(self):
        self.assertTrue(ov.animated_objects(self.Cmds()))  # primaryVisibility from a multiplyDivide
        cmds = self.Cmds()
        cmds.connections = {"|Box": ["|Box.translateX", "md1.outputY"]}  # a moving box: MayaHydra's
        self.assertFalse(ov.animated_objects(cmds))

    def test_caches_and_time_driven_chains_follow_time(self):
        cmds = self.Cmds()
        cmds.types = {**cmds.types, "|Hair": "transform", "|Hair|hairShape": "nurbsCurve", "hair_abc": "AlembicNode",
                      "|Spin": "transform", "|Spin|spinShape": "nurbsCurve", "time1": "time", "md2": "multiplyDivide"}
        cmds.history = {**cmds.history, "|Hair|hairShape": ["|Hair|hairShape", "hair_abc"], "md2": ["md2", "time1"]}
        cmds.sources = {**cmds.sources, "|Spin": ["md2"]}
        self.assertEqual(ov.animated_curves(cmds, ["|Hair|hairShape", "|Spin|spinShape", "|Still|stillShape"]),
                         {"hairShape", "spinShape"})

    def test_a_keyed_transform_follows_time_though_its_history_is_its_shapes(self):
        # Maya's listHistory on a keyed transform lists only its shape's history.
        cmds = self.Cmds()
        cmds.types = {**cmds.types, "|Keyed": "transform", "|Keyed|KeyedShape": "mesh", "Keyed_translateX": "animCurveTL",
                      "polyPlane1": "polyPlane"}
        cmds.history = {**cmds.history, "|Keyed": ["polyPlane1"], "|Keyed|KeyedShape": ["polyPlane1"]}
        cmds.sources = {**cmds.sources, "|Keyed": ["Keyed_translateX"], "|Keyed|KeyedShape": ["polyPlane1"]}
        animated = ov.animated_displaced(cmds, ["|Keyed|KeyedShape"])
        self.assertEqual(animated, {"geometry": set(), "xform": {"|Keyed|KeyedShape"}, "full": False})
        self.assertEqual(ov.animated_curves(cmds, ["|Still|stillShape"]), set())

    def test_displaced_animation_is_geometry_matrix_or_a_full_check(self):
        cmds = self.Cmds()
        cmds.types = {**cmds.types, "|Def": "transform", "|Def|DefShape": "mesh", "bend2": "nonLinear",
                      "|Blink": "transform", "|Blink|BlinkShape": "mesh", "Blink_visibility": "animCurveTU"}
        cmds.history = {**cmds.history, "|Def|DefShape": ["|Def|DefShape", "bend2"], "|Def": ["|Def|DefShape", "bend2"]}
        cmds.sources = {**cmds.sources, "|Blink": ["Blink_visibility"]}
        cmds.connections = {**cmds.connections, "|Blink": ["|Blink.visibility", "Blink_visibility.output"]}
        animated = ov.animated_displaced(cmds, ["|Def|DefShape", "|Blink|BlinkShape", "|Box|BoxShape"])
        self.assertEqual(animated["geometry"], {"DefShape"})  # a deformer: the copy authored again
        self.assertEqual(animated["xform"], {"|Blink|BlinkShape"})
        self.assertTrue(animated["full"])  # keyed visibility: shown or hidden each frame
        # |Box|BoxShape's primaryVisibility is driven too (a flag): also a full check.
        self.assertTrue(ov.animated_displaced(cmds, ["|Box|BoxShape"])["full"])
        self.assertFalse(ov.animated_displaced(cmds, ["|Still|stillShape"])["full"])

    def test_time_slider_follows_the_displaced_classes(self):
        animated = {"geometry": {"DefShape"}, "xform": {"|Spin|SpinShape"}, "full": True}
        with mock.patch.object(ov, "_schedule") as schedule, \
                mock.patch.dict(ov._STATE, {"animated_materials": set(), "animated_curves": set(),
                                            "animated_displaced": animated, "animated_objects": False,
                                            "animated_mesh_lights": False}):
            ov._on_time_changed()
        kinds = {c.args[0] for c in schedule.call_args_list}
        self.assertTrue({"displaced", "displaced:DefShape", "displacedxform:|Spin|SpinShape"} <= kinds, kinds)

    def test_a_constrained_mesh_light_follows_time(self):
        lamp = {"kind": "mesh", "shape": "|Lamp|LampShape"}
        still = {"kind": "mesh", "shape": "|Box|BoxShape"}
        self.assertTrue(ov.animated_mesh_lights(self.Cmds(), [still, lamp]))
        self.assertFalse(ov.animated_mesh_lights(self.Cmds(), [still]))


class DisplacedTests(unittest.TestCase):
    def test_paths(self):
        a = ov.displaced_prim_path("|grp|Rock|RockShape")
        self.assertTrue(a.startswith("/SilicaViewport/displaced/meshes/RockShape_"))
        self.assertEqual(a, ov.displaced_prim_path("|grp|Rock|RockShape"))
        self.assertNotEqual(a, ov.displaced_prim_path("|grp|Rock1|RockShape"))  # an instance
        self.assertEqual(ov.displaced_material_path("rig:RockSG"), "/SilicaViewport/displaced/materials/rig_RockSG")

    def test_binding_key_follows_assignments_and_which_groups_are_displaced(self):
        base = ov._binding_key(["DispSG", "PlainSG"], [0, 0, 1, 1], {"DispSG": object()})
        self.assertEqual(base, ov._binding_key(["DispSG", "PlainSG"], [0, 0, 1, 1], {"DispSG": object()}))
        self.assertNotEqual(base, ov._binding_key(["DispSG", "PlainSG"], [0, 1, 1, 1], {"DispSG": object()}))
        self.assertNotEqual(base, ov._binding_key(["DispSG", "PlainSG"], [0, 0, 1, 1], {}))  # no longer displaced
        self.assertNotEqual(base, ov._binding_key(["OtherSG", "PlainSG"], [0, 0, 1, 1], {"DispSG": object()}))

    def test_mirrored_instances_hide_mayahydras_items_from_every_ray(self):
        with mock.patch.object(ov, "library", return_value=None):
            hidden = ov._hidden_primvars()
        self.assertEqual(set(hidden), {f"cycles:visibility:{ray}" for ray in
                                       ("camera", "shadow", "diffuse", "glossy", "transmission")})
        self.assertFalse(any(hidden.values()))

    def test_displacement_kinds_are_scheduled(self):
        with mock.patch.dict(ov._STATE, {"dirty": set(), "pending": True}):
            for kind in ("displaced", "displaced:RockShape", "displacedxform:|Rock|RockShape"):
                ov._schedule(kind)
            self.assertEqual(ov._STATE["dirty"], {"displaced", "displaced:RockShape", "displacedxform:|Rock|RockShape"})


class PanelTests(unittest.TestCase):
    def test_a_resized_panel_resyncs_the_cameras(self):
        import types

        size = [1000, 500]

        class View:
            def portWidth(self):
                return size[0]

            def portHeight(self):
                return size[1]

        omui = types.SimpleNamespace(M3dView=types.SimpleNamespace(getM3dViewFromModelPanel=lambda panel: View()))
        modules = {"maya": types.SimpleNamespace(api=types.SimpleNamespace(OpenMayaUI=omui)),
                   "maya.api": types.SimpleNamespace(OpenMayaUI=omui), "maya.api.OpenMayaUI": omui}
        with mock.patch.object(ov, "_schedule") as schedule, mock.patch.dict(sys.modules, modules), \
                mock.patch.dict(ov._STATE, {"panel_sizes": {}}):
            ov._on_panel_drawn("modelPanel4")  # the first draw records the size
            ov._on_panel_drawn("modelPanel4")
            schedule.assert_not_called()
            size[0] = 700
            ov._on_panel_drawn("modelPanel4")
            schedule.assert_called_once_with("cameras")


class MeshLightParentTests(unittest.TestCase):
    def _plug(self, name):
        plug = mock.Mock()
        plug.partialName.return_value = name
        return plug

    def test_parents_hiding_or_leaving_the_layer_resync_mesh_lights(self):
        import types

        fake_om = types.SimpleNamespace(MNodeMessage=types.SimpleNamespace(kConnectionMade=1, kConnectionBroken=2))
        modules = {"maya": types.SimpleNamespace(api=types.SimpleNamespace(OpenMaya=fake_om)),
                   "maya.api": types.SimpleNamespace(OpenMaya=fake_om), "maya.api.OpenMaya": fake_om}
        with mock.patch.object(ov, "_schedule") as schedule, mock.patch.dict(sys.modules, modules):
            ov._on_mesh_light_parent(0, self._plug("translateX"), None, None)
            schedule.assert_not_called()
            for name in ("visibility", "lodVisibility", "template", "renderLayerInfo[0]"):
                ov._on_mesh_light_parent(0, self._plug(name), None, None)
            # A group that holds a mesh light can also hold link receivers: their categories follow it too.
            self.assertEqual([c.args[0] for c in schedule.call_args_list], ["meshlights", "links"] * 4)


class FilmBackTests(unittest.TestCase):
    def test_film_back_window(self):
        import cycles_render

        window = (-0.5, 0.5, -0.25, 0.25)
        self.assertEqual(cycles_render.apply_film_back(window, 1.0, 1.0, 0.0, 0.0), window)
        left, right, bottom, top = cycles_render.apply_film_back(window, 2.0, 1.25, 0.4, -0.2)
        self.assertAlmostEqual(right - left, 1.0 / 2.5)
        self.assertAlmostEqual(top - bottom, 0.5 / 2.5)
        self.assertAlmostEqual((left + right) / 2, 0.4 * 0.5 / 2.0)  # translate * half width / preScale
        self.assertAlmostEqual((bottom + top) / 2, -0.2 * 0.5 / 2.0)
        # Maya's viewport shifts by the window fitted to the panel (vertical fit: wider than the film's).
        left, right, *_ = cycles_render.apply_film_back(window, 2.0, 1.0, 0.4, 0.0, translate_half_width=0.9)
        self.assertAlmostEqual((left + right) / 2, 0.4 * 0.9 / 2.0)
        self.assertAlmostEqual(right - left, 0.5)


class PushTests(unittest.TestCase):
    def setUp(self):
        self.lib = FakeLib()
        self.state = mock.patch.dict(ov._STATE, {"lib": self.lib, "lib_error": None, "pushed": {}, "pushed_cameras": {}})
        self.state.start()

    def tearDown(self):
        self.state.stop()

    def test_redraw_stats_names_the_library_counters(self):
        self.assertEqual(ov.redraw_stats(), {"images": 12, "refreshes": 9, "state": 0, "enabled": 1})
        with mock.patch.dict(ov._STATE, {"lib": None, "lib_error": "not built"}):
            self.assertEqual(ov.redraw_stats(), {})

    def test_only_changes_reach_the_library(self):
        a, b = "/MayaHydraViewportRenderer/sprims/a/aShape", "/MayaHydraViewportRenderer/sprims/b/bShape"
        first = {a: ov.light_override("areaLight", {"intensity": 1.0}), b: ov.light_override("pointLight", {})}
        self.assertEqual(sorted(ov.push(first)["set"]), [a, b])
        self.assertEqual(ov.push(first), {"set": [], "removed": []})
        second = {a: ov.light_override("areaLight", {"intensity": 2.0})}
        self.assertEqual(ov.push(second), {"set": [a], "removed": [b]})
        self.assertEqual(self.lib.calls[-1], ("remove", b))

    def test_clear_forgets_what_was_pushed(self):
        a = "/MayaHydraViewportRenderer/sprims/a/aShape"
        ov.push({a: ov.light_override("areaLight", {})})
        ov.clear()
        self.assertEqual(ov.push({a: ov.light_override("areaLight", {})})["set"], [a])

    def test_a_bad_light_does_not_stop_the_others(self):
        good = "/MayaHydraViewportRenderer/sprims/a/aShape"
        bad = "/MayaHydraViewportRenderer/sprims/b/bShape"
        result = ov.push({bad: {"params": {"intensity": float("nan")}, "primvars": {}, "strip_scale": False},
                          good: ov.light_override("areaLight", {})})
        self.assertEqual(result["set"], [good])

    def test_cameras_and_lights_are_pushed_apart(self):
        light, cam = "/MayaHydraViewportRenderer/sprims/a/aShape", "/MayaHydraViewportRenderer/sprims/c/cShape"
        override = ov.camera_override(35.0, (-0.5, 0.5, -0.3, 0.3), 2.0, 10.0, True)
        ov.push({light: ov.light_override("areaLight", {})})
        self.assertEqual(ov.push({cam: override}, kind="camera"), {"set": [cam], "removed": []})
        self.assertEqual(self.lib.calls[-1][:2], ("camera", cam))
        # Pushing one kind as a whole leaves the other kind's overrides alone.
        self.assertEqual(ov.push({light: ov.light_override("areaLight", {})}), {"set": [], "removed": []})
        self.assertEqual(ov.push({}, kind="camera"), {"set": [], "removed": [cam]})
        self.assertIn(light, ov._STATE["pushed"])

    def test_without_the_library_nothing_happens(self):
        with mock.patch.dict(ov._STATE, {"lib": None, "lib_error": "not built"}):
            self.assertFalse(ov.available())
            self.assertEqual(ov.push({"/x": {}}), {"set": [], "removed": []})


if __name__ == "__main__":
    unittest.main()


class ViewportCallbackKindTests(unittest.TestCase):
    def test_source_check_uses_a_timer_not_the_idle_event(self):
        # An "idle" event callback starves evalDeferred(lowestPriority=True): the viewport restore after
        # File > Open never ran (GUI open step, 4ed5b3b). The source check runs on MTimerMessage instead.
        source = (Path(__file__).resolve().parents[1] / "maya_scripts" / "silica_viewport_overrides.py").read_text()
        self.assertNotIn('addEventCallback("idle"', source)
        self.assertIn("MTimerMessage.addTimerCallback(_SOURCE_CHECK_INTERVAL, _check_material_sources)", source)
