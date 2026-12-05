"""Unit tests for maya_scripts/maya_usd_lights.py and the comparison in calibrate_cycles_lights.py.

The expected Arnold values come from arnoldExportAss output of MtoA (Maya 2027); the UsdLux
factors were confirmed by tests/calibrate_cycles_lights.py renders (Arnold vs hdCycles).
"""

import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "maya_scripts")]

import maya_usd_lights as lights  # noqa: E402


class MtoAMappingTest(unittest.TestCase):
    def test_area_light_is_a_scaled_two_by_two_quad(self):
        a = lights.arnold_light("areaLight", {"intensity": 2.0, "aiExposure": 1.5, "aiNormalize": False,
                                              "decayRate": 2})
        self.assertEqual(a.node, "quad_light")
        self.assertEqual(a.params["vertices"], ((-1.0, -1.0), (1.0, 1.0)))
        self.assertEqual((a.params["intensity"], a.params["exposure"], a.params["normalize"]), (2.0, 1.5, False))
        self.assertEqual(a.params["camera"], 0.0)

    def test_ai_area_light_exposure_and_normalize(self):
        # Long names aiExposure / aiNormalize; Maya also answers to the aliases exposure / normalize.
        a = lights.arnold_light("aiAreaLight", {"intensity": 6.0, "aiExposure": 0.5, "aiNormalize": False})
        self.assertEqual((a.node, a.params["exposure"], a.params["normalize"]), ("quad_light", 0.5, False))
        alias = lights.arnold_light("aiAreaLight", {"exposure": 0.5, "normalize": False})
        self.assertEqual((alias.params["exposure"], alias.params["normalize"]), (0.5, False))
        disk = lights.arnold_light("aiAreaLight", {"aiTranslator": "disk"})
        self.assertEqual(disk.node, "disk_light")

    def test_spot_cone_and_penumbra(self):
        outer = lights.arnold_light("spotLight", {"coneAngle": 40, "penumbraAngle": 10, "dropoff": 5})
        self.assertEqual((outer.params["cone_angle"], outer.params["penumbra_angle"], outer.params["cosine_power"]),
                         (60.0, 10.0, 5.0))
        inner = lights.arnold_light("spotLight", {"coneAngle": 40, "penumbraAngle": -10})
        self.assertEqual((inner.params["cone_angle"], inner.params["penumbra_angle"]), (40.0, 10.0))

    def test_point_and_directional(self):
        p = lights.arnold_light("pointLight", {"intensity": 3.0, "aiRadius": 0.25, "decayRate": 0})
        self.assertEqual((p.node, p.params["radius"]), ("point_light", 0.25))
        d = lights.arnold_light("directionalLight", {"aiAngle": 2.0})
        self.assertEqual((d.node, d.params["angle"], d.params["normalize"]), ("distant_light", 2.0, True))

    def test_lights_arnold_ignores(self):
        self.assertIsNone(lights.arnold_light("ambientLight", {"intensity": 1.0}))
        self.assertIsNone(lights.usdlux_for_maya_light("volumeLight", {}))

    def test_ai_mesh_light(self):
        # MtoA's mesh_light: colour, intensity, aiExposure, aiNormalize; lightVisible is the camera
        # visibility (off by default). The geometry is the exporters' part, not a UsdLux shape.
        m = lights.arnold_light("aiMeshLight", {"intensity": 3.0, "aiExposure": 1.0, "aiNormalize": False,
                                                "color": (1.0, 0.5, 0.25), "decayRate": 2, "aiDiffuse": 0.5})
        self.assertEqual(m.node, "mesh_light")
        self.assertEqual((m.params["intensity"], m.params["exposure"], m.params["normalize"], m.params["camera"]),
                         (3.0, 1.0, False, 0.0))
        self.assertEqual(m.params["color"], (1.0, 0.5, 0.25))
        self.assertFalse(m.warnings)
        self.assertEqual(lights.arnold_light("aiMeshLight", {"lightVisible": True}).params["camera"], 1.0)
        self.assertEqual(lights.arnold_light("aiMeshLight", {"aiUseColorTemperature": True,
                                                             "aiColorTemperature": 3200.0}).params["color_temperature"],
                         3200.0)
        self.assertIn("aiMeshLight", lights.MESH_LIGHTS)
        self.assertNotIn("aiMeshLight", lights.NOT_YET)
        # Cycles warns about what an emission shader cannot do, but not about camera visibility.
        warnings = lights._hdcycles_warnings(lights.arnold_light("aiMeshLight", {"lightVisible": True,
                                                                                 "aiSpecular": 0.5}))
        self.assertTrue(any("specular" in w for w in warnings))
        self.assertFalse(any("camera" in w for w in warnings))

    def test_light_group_name(self):
        # silicaLightGroup on the shape, then on the transform, then Arnold's light AOV (aiAov).
        class Cmds:
            def __init__(self, values):
                self.values = values

            def attributeQuery(self, attr, node, exists):
                return f"{node}.{attr}" in self.values

            def getAttr(self, plug):
                return self.values[plug]

        group = lights.light_group_name
        self.assertEqual(group(Cmds({"S.aiAov": "default"}), "S", "T"), "")
        self.assertEqual(group(Cmds({"S.aiAov": "key light"}), "S", "T"), "key_light")
        self.assertEqual(group(Cmds({"S.aiAov": "key", "T.silicaLightGroup": "rim"}), "S", "T"), "rim")
        self.assertEqual(group(Cmds({"S.silicaLightGroup": "fill", "T.silicaLightGroup": "rim"}), "S", "T"), "fill")
        self.assertEqual(group(Cmds({"S.silicaLightGroup": " ", "S.aiAov": "bounce"}), "S"), "bounce")

    def test_decay_rate_is_ignored_with_a_warning_only_for_linear_and_cubic(self):
        self.assertFalse(lights.arnold_light("pointLight", {"decayRate": 0}).warnings)
        self.assertFalse(lights.arnold_light("pointLight", {"decayRate": 2}).warnings)
        self.assertTrue(any("decayRate" in w for w in lights.arnold_light("pointLight", {"decayRate": 1}).warnings))


class UsdLuxTest(unittest.TestCase):
    def test_rect_light(self):
        u = lights.usdlux_for_maya_light("areaLight", {"intensity": 5.0, "color": (1.0, 0.5, 0.25)})
        self.assertEqual(u.usd_type, "RectLight")
        self.assertEqual((u.inputs["width"], u.inputs["height"], u.inputs["normalize"]), (2.0, 2.0, True))
        self.assertEqual(u.inputs["color"], (1.0, 0.5, 0.25))
        self.assertNotIn("visibleInPrimaryRay", u.inputs)

    def test_sphere_normalization_matches_arnold(self):
        point = lights.usdlux_for_maya_light("pointLight", {"intensity": 20.0})
        self.assertEqual(point.inputs["intensity"], 20.0)
        self.assertTrue(point.attrs["treatAsPoint"])
        sphere = lights.usdlux_for_maya_light("pointLight", {"intensity": 20.0, "aiRadius": 1.0})
        self.assertEqual(sphere.inputs["intensity"], 80.0)  # UsdLux 4 pi r^2 vs Arnold pi r^2
        raw = lights.usdlux_for_maya_light("pointLight", {"intensity": 0.5, "aiRadius": 1.0, "aiNormalize": False})
        self.assertEqual(raw.inputs["intensity"], 0.5)

    def test_spot_shaping(self):
        u = lights.usdlux_for_maya_light("spotLight", {"intensity": 50.0, "coneAngle": 60, "penumbraAngle": -15,
                                                       "dropoff": 6})
        self.assertIn("ShapingAPI", u.api_schemas)
        self.assertEqual((u.inputs["shaping:cone:angle"], u.inputs["shaping:cone:softness"]), (30.0, 0.5))
        self.assertEqual(u.primvars["cycles:shaping:conePower"], 6.0)
        self.assertAlmostEqual(u.inputs["shaping:focus"], 59.5, delta=0.2)
        plain = lights.usdlux_for_maya_light("spotLight", {"coneAngle": 50, "penumbraAngle": 10})
        self.assertNotIn("shaping:focus", plain.inputs)
        self.assertFalse(plain.primvars)

    def test_distant_and_dome(self):
        d = lights.usdlux_for_maya_light("directionalLight", {"aiAngle": 10.0})
        self.assertEqual((d.usd_type, d.inputs["angle"], d.inputs["normalize"]), ("DistantLight", 10.0, True))
        dome = lights.usdlux_for_maya_light("aiSkyDomeLight", {"intensity": 0.5, "aiExposure": 1.0,
                                                               "texture": "/tmp/sky.exr"})
        self.assertEqual((dome.usd_type, dome.inputs["texture:file"], dome.inputs["texture:format"]),
                         ("DomeLight", "/tmp/sky.exr", "latlong"))
        self.assertEqual((dome.inputs["intensity"], dome.inputs["exposure"]), (0.5, 1.0))
        tinted = lights.usdlux_for_maya_light("aiSkyDomeLight", {"color": (0.2, 0.3, 0.5), "texture": "/tmp/sky.exr"})
        self.assertEqual(tinted.inputs["color"], (1.0, 1.0, 1.0))  # the texture replaces the colour
        driven = lights.usdlux_for_maya_light("spotLight", {"color_driver": "ramp", "texture": None})
        self.assertTrue(any("ramp" in w for w in driven.warnings))
        textured_area = lights.usdlux_for_maya_light("areaLight", {"texture": "/tmp/gobo.png"})
        self.assertTrue(any("only translated for dome" in w for w in textured_area.warnings))

    def test_scene_warnings(self):
        u = lights.usdlux_for_maya_light("spotLight", {"linked": False})
        self.assertTrue(any("linking" in w for w in u.warnings))

    def test_point_and_spot_ignore_transform_scale_like_arnold(self):
        self.assertTrue(lights.usdlux_for_maya_light("pointLight", {}).strip_scale)
        self.assertTrue(lights.usdlux_for_maya_light("spotLight", {}).strip_scale)
        self.assertFalse(lights.usdlux_for_maya_light("areaLight", {}).strip_scale)  # scale is the size

    def test_color_temperature_scaled_to_arnold(self):
        u = lights.usdlux_for_maya_light("areaLight", {"intensity": 5.0, "aiUseColorTemperature": True,
                                                       "aiColorTemperature": 3200.0})
        self.assertTrue(u.inputs["enableColorTemperature"])
        self.assertAlmostEqual(u.inputs["intensity"], 5.0 / 1.6794, places=3)
        aces = lights.usdlux_for_maya_light("areaLight", {"intensity": 5.0, "aiUseColorTemperature": True,
                                                          "aiColorTemperature": 3200.0,
                                                          "rendering_space": "ACEScg"})
        self.assertAlmostEqual(aces.inputs["intensity"], 5.0 / 1.3391, places=3)

    def test_dome_texture_colorspace_helper_and_primvar(self):
        self.assertIsNone(lights.dome_texture_colorspace("ACEScg", ocio_active=False))
        self.assertIsNone(lights.dome_texture_colorspace("", ocio_active=True))
        for raw in ("Raw", "Utility - Raw", "data", "Non-Color"):
            self.assertEqual(lights.dome_texture_colorspace(raw, ocio_active=True), "data")
        self.assertEqual(lights.dome_texture_colorspace("ACEScg", ocio_active=True), "ACEScg")
        self.assertEqual(lights.dome_texture_colorspace("scene-linear Rec.709-sRGB", ocio_active=True),
                         "scene-linear Rec.709-sRGB")

        for kind in ("aiSkyDomeLight", "ambientLight"):
            with self.subTest(kind=kind):
                dome = lights.usdlux_for_maya_light(kind, {"texture": "/tmp/sky.hdr",
                                                           "texture_colorspace": "scene-linear Rec.709-sRGB"})
                self.assertEqual(dome.primvars[lights.TEXTURE_COLORSPACE_PRIMVAR], "scene-linear Rec.709-sRGB")
                untagged = lights.usdlux_for_maya_light(kind, {"texture": "/tmp/sky.hdr"})
                self.assertNotIn(lights.TEXTURE_COLORSPACE_PRIMVAR, untagged.primvars)

    def test_unsupported_settings_warn(self):
        u = lights.usdlux_for_maya_light("areaLight", {"aiSpread": 0.5, "aiCamera": 1.0})
        self.assertTrue(any("aiSpread" in w for w in u.warnings))
        self.assertFalse(any("camera" in w for w in u.warnings))

    def test_camera_weight_and_master_switch(self):
        for kind, attrs, visible in (
            ("areaLight", {}, False),
            ("areaLight", {"aiCamera": 0.0}, False),
            ("aiAreaLight", {"aiTranslator": "disk"}, False),
            ("aiAreaLight", {"aiTranslator": "disk", "aiCamera": 1.0}, True),
            ("pointLight", {"lightRadius": 0.5}, False),
            ("pointLight", {"aiRadius": 0.5, "aiCamera": 1.0}, True),
            ("aiSkyDomeLight", {}, True),
            ("aiSkyDomeLight", {"camera": 0.0, "aiCamera": 1.0}, False),
        ):
            with self.subTest(kind=kind, attrs=attrs):
                for enabled in (True, False):
                    u = lights.usdlux_for_maya_light(kind, attrs, enabled)
                    self.assertIs(u.attrs["visibleInPrimaryRay"], visible and enabled)
                    self.assertEqual(u.warnings, [])

    def test_camera_weight_warning(self):
        for kind, plug in (("areaLight", "aiCamera"), ("aiSkyDomeLight", "camera")):
            for enabled in (True, False):
                u = lights.usdlux_for_maya_light(kind, {plug: 0.25}, enabled)
                self.assertIs(u.attrs["visibleInPrimaryRay"], enabled)
                self.assertIn(f"{plug}=0.25 is fractional", u.warnings[0])
        point = lights.usdlux_for_maya_light("pointLight", {"aiCamera": 1.0})
        self.assertTrue(point.attrs["treatAsPoint"])
        self.assertEqual(point.warnings, [])


class LightCmds:
    def __init__(self, kind, attrs, root=None, ies_rule=None, connections=None, rules=None,
                 scene="", search_path=None):
        self.kind, self.attrs, self.root, self.ies_rule = kind, attrs, root, ies_rule
        self.connections = connections or {}
        self.rules = rules or {}
        self.scene = scene
        self.search_path = search_path

    def nodeType(self, _shape):
        return self.kind

    def objExists(self, node):
        if node == "defaultArnoldRenderOptions":
            return self.search_path is not None
        return node == "silicaGlobals" and "lightsVisibleInCamera" in self.attrs

    def attributeQuery(self, name, *, node, exists):
        if node == "defaultArnoldRenderOptions":
            return name == "texture_searchpath" and self.search_path is not None
        return name in self.attrs

    def getAttr(self, plug):
        if plug == "defaultArnoldRenderOptions.texture_searchpath":
            return self.search_path
        return self.attrs[plug.split(".")[-1]]

    def listConnections(self, plug, **kwargs):
        return self.connections.get(plug)

    def file(self, query=True, sceneName=False, **_kwargs):
        return self.scene

    def workspace(self, *, expandName=None, fileRuleEntry=None):
        if fileRuleEntry == "IES":
            return self.ies_rule
        if fileRuleEntry:
            return self.rules.get(fileRuleEntry)
        return str(self.root / expandName)


class SilicaDomeTests(unittest.TestCase):
    def test_legacy_requires_an_existing_file_and_expands_workspace_paths(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            legacy = root / "sky.exr"
            legacy.touch()
            shape = "|dome|domeShape"
            for path, expected in (("sky.exr", True), ("missing.exr", False), ("", False)):
                with self.subTest(path=path):
                    cmds = LightCmds("ambientLight", {"silicaHdriTexture": path}, root)
                    attrs = lights.read_maya_light(cmds, shape)
                    self.assertIs(lights.is_silica_dome(cmds.kind, attrs), expected)
                    if expected:
                        self.assertEqual(attrs["texture"], str(legacy))
                    else:
                        self.assertIsNone(lights.usdlux_for_maya_light(cmds.kind, attrs))
                        self.assertIn(path or "Arnold does not render", lights._skip_reason(cmds.kind, attrs))

    def test_connected_file_wins_and_uses_the_arnold_texture_reader(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "legacy.exr").touch()
            shape = "|dome|domeShape"
            cmds = LightCmds("ambientLight", {"silicaHdriTexture": "legacy.exr", "fileTextureName": "missing.exr",
                                             "colorSpace": "sRGB", "uvTilingMode": 0, "exposure": 0.5,
                                             "intensity": 1.5, "cameraVisibility": True}, root,
                             connections={f"{shape}.color": ["skyFile"]})
            cmds.nodeType = lambda node: "file" if node == "skyFile" else cmds.kind
            attrs = lights.read_maya_light(cmds, shape)
            self.assertTrue(lights.is_silica_dome(cmds.kind, attrs))
            self.assertFalse(lights.is_silica_dome("areaLight", attrs))
            self.assertEqual(attrs["texture"], str(root / "missing.exr"))
            self.assertEqual((attrs["intensity"], attrs["exposure"], attrs["cameraVisibility"]), (1.5, 0.5, True))
            light = lights.usdlux_for_maya_light(cmds.kind, attrs)
            self.assertTrue(any("dome texture not found" in warning for warning in light.warnings))
            self.assertTrue(any("colour space" in warning for warning in light.warnings))
            # A file node without a path is not a dome (no untextured white dome); the skip names it.
            cmds.attrs["fileTextureName"] = ""
            attrs = lights.read_maya_light(cmds, shape)
            self.assertFalse(lights.is_silica_dome(cmds.kind, attrs))
            self.assertIsNone(lights.usdlux_for_maya_light(cmds.kind, attrs))
            self.assertIn("file node skyFile has no texture path", lights._skip_reason(cmds.kind, attrs))

    def test_dome_inputs_and_camera_master_switch(self):
        attrs = {"texture": "/workspace/sky.exr", "intensity": 1.5, "exposure": 0.5, "color": (0.2, 0.3, 0.4)}
        for enabled, camera, expected in ((True, {}, True), (True, {"cameraVisibility": False}, False),
                                          (False, {"cameraVisibility": True}, False)):
            with self.subTest(enabled=enabled, camera=camera):
                dome = lights.usdlux_for_maya_light("ambientLight", {**attrs, **camera}, enabled)
                self.assertEqual(dome.usd_type, "DomeLight")
                self.assertEqual(dome.inputs["texture:file"], attrs["texture"])
                self.assertEqual(dome.inputs["texture:format"], "latlong")
                self.assertEqual(dome.inputs["color"], (1.0, 1.0, 1.0))
                self.assertEqual(dome.inputs["intensity"], 1.5)
                self.assertEqual(dome.inputs["exposure"], 0.5)
                self.assertAlmostEqual(dome.inputs["intensity"] * 2 ** dome.inputs["exposure"], 2.1213203436)
                self.assertIs(dome.attrs[lights.CAMERA_VISIBILITY_ATTR], expected)


IES = """IESNA:LM-63-2002
[TEST] Moldavite unit fixture
TILT=NONE
1 1000 1 3 1 1 2 0 0 0 1 1 5
0 90 180
0
100 20 0
"""


class LightDiscoveryTest(unittest.TestCase):
    def test_registered_plugin_and_native_lights_are_discovered_per_instance(self):
        import cycles_render

        native, unknown, instance, photometric, mesh = (
            "|Area|Shape", "|Gaffer|Shape", "|Instance|Shape", "|Photometric|Shape", "|Mesh|Shape")
        kinds = {native: "areaLight", unknown: "customLocatorLight", instance: "customLocatorLight",
                 photometric: "aiPhotometricLight", mesh: "aiMeshLight"}

        def dag(path):
            return types.SimpleNamespace(fullPathName=lambda: path, isVisible=lambda: True,
                                         inclusiveMatrix=lambda: [1.0 if i % 5 == 0 else 0.0 for i in range(16)])

        class Selection:
            def add(self, shape):
                self.shape = shape

            def getDependNode(self, _index):
                return types.SimpleNamespace(shape=self.shape, hasFn=lambda _kind: True)

            def getDagPath(self, _index):
                return dag(self.shape)

        def all_paths(obj):
            return [dag(unknown), dag(instance)] if obj.shape in (unknown, instance) else [dag(obj.shape)]

        om = types.SimpleNamespace(MSelectionList=Selection, MDagPath=types.SimpleNamespace(getAllPathsTo=all_paths),
                                   MFn=types.SimpleNamespace(kDagNode=1))
        api = types.SimpleNamespace(OpenMaya=om)
        cmds = mock.Mock()
        cmds.allNodeTypes.return_value = list(set(kinds.values()))
        cmds.listNodeTypes.return_value = [kinds[unknown]]
        cmds.ls.side_effect = lambda **flags: ([s for s, k in kinds.items() if k in flags["type"]]
                                              if "type" in flags else [native, mesh])
        cmds.nodeType.side_effect = kinds.__getitem__
        cmds.objExists.return_value = False
        cmds.attributeQuery.return_value = False
        cmds.listConnections.return_value = []
        layer = {"|Photometric"}
        scene = types.SimpleNamespace(get_active_render_layer_members=lambda: layer,
                                      light_layer_members_for=mock.Mock(return_value=None),
                                      is_dag_visible=lambda d, m: d.fullPathName().rsplit("|", 1)[0] in m)
        with mock.patch.dict(sys.modules, {"maya": types.SimpleNamespace(api=api), "maya.api": api,
                                           "maya.api.OpenMaya": om, "maya_scene": scene}):
            entries = cycles_render._rendered_lights(cmds)
        self.assertCountEqual([e["shape"] for e in entries], [native, photometric, unknown, instance])
        self.assertEqual([e["shape"] for e in entries if e["visible"]], [photometric])
        self.assertTrue(all(e["camera_enabled"] for e in entries))
        scene.light_layer_members_for.assert_not_called()


class IesTest(unittest.TestCase):
    def test_sources_workspace_rule_and_spot_cone(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rule = root / "photometry"
            rule.mkdir()
            profile = rule / "test.ies"
            profile.write_text(IES)
            for kind, values in (
                ("aiPhotometricLight", {"aiFilename": "test.ies", "silicaIesProfile": "wrong.ies"}),
                ("pointLight", {"silicaIesProfile": "photometry/test.ies", "aiFilename": "wrong.ies"}),
                ("spotLight", {"silicaIesProfile": str(profile), "coneAngle": 50, "dropoff": 2.0}),
            ):
                with self.subTest(kind=kind):
                    cmds = LightCmds(kind, values, root, "photometry")
                    attrs = lights.read_maya_light(cmds, "|rig|light")
                    light = lights.usdlux_for_maya_light(kind, attrs)
                    self.assertEqual(light.usd_type, "SphereLight")
                    self.assertTrue(light.strip_scale)
                    self.assertTrue(light.attrs["treatAsPoint"])
                    self.assertEqual(light.api_schemas.count("ShapingAPI"), 1)
                    self.assertEqual(light.inputs["shaping:ies:file"], str(profile))
                    if kind == "aiPhotometricLight":
                        self.assertIs(light.inputs["shaping:ies:normalize"], False)
                    else:
                        self.assertNotIn("shaping:ies:normalize", light.inputs)
                    self.assertTrue(light.inputs["normalize"])
                    self.assertEqual(light.inputs.get("shaping:cone:angle"), 25 if kind == "spotLight" else None)
                    self.assertEqual(light.warnings, [])
            finite = lights.usdlux_for_maya_light("aiPhotometricLight", {"ies_profile": str(profile), "aiRadius": 0.5})
            self.assertEqual(finite.inputs["radius"], 0.5)
            self.assertFalse(finite.attrs["treatAsPoint"])

    def test_photometric_intensity_and_size_normalization(self):
        for radius, normalize, usd_intensity in ((0.0, True, 1.0), (0.25, True, 4.0), (0.25, False, 1.0)):
            with self.subTest(radius=radius, normalize=normalize):
                light = lights.usdlux_for_maya_light(
                    "aiPhotometricLight", {"ies_profile": "/fixture.ies", "intensity": 683.0,
                                          "aiExposure": 2.0, "aiRadius": radius, "aiNormalize": normalize})
                self.assertEqual(light.inputs["intensity"], usd_intensity)
                self.assertEqual(light.inputs["exposure"], 2.0)
                self.assertEqual(light.inputs["radius"], radius)
                self.assertIs(light.inputs["normalize"], normalize)

    def test_broken_custom_profile_falls_back_and_broken_photometric_is_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "malformed.ies").write_text(IES.replace("100 20 0", "100"))
            (root / "unreadable.ies").mkdir()
            for filename, reason in (("missing.ies", "not found"), ("malformed.ies", "incomplete"),
                                     ("unreadable.ies", "unreadable")):
                for kind, plug in (("spotLight", "silicaIesProfile"), ("aiPhotometricLight", "aiFilename")):
                    with self.subTest(kind=kind, filename=filename):
                        attrs = lights.read_maya_light(LightCmds(kind, {plug: filename}, root), "|rig|light")
                        self.assertIn(plug, attrs["ies_warning"])
                        self.assertIn(str(root / filename), attrs["ies_warning"])
                        self.assertIn(reason, attrs["ies_warning"])
                        light = lights.usdlux_for_maya_light(kind, attrs)
                        if kind == "spotLight":
                            self.assertNotIn("shaping:ies:file", light.inputs)
                            self.assertIn("shaping:cone:angle", light.inputs)
                            self.assertIn("renders without an IES profile", light.warnings[0])
                        else:
                            self.assertIsNone(light)
            for kind, plug in (("spotLight", "silicaIesProfile"), ("aiPhotometricLight", "aiFilename")):
                attrs = lights.read_maya_light(LightCmds(kind, {plug: " "}, root), "|rig|light")
                self.assertEqual("ies_warning" in attrs, kind == "aiPhotometricLight")

    def test_nonfinite_angles_and_external_tilt_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.ies"
            for profile in (IES.replace("0 90 180", "0 90 nan"), IES.replace("0 90 180", "0 90 90"),
                            IES.replace("TILT=NONE", "TILT=external.tlt"),
                            IES.replace("TILT=NONE", "  TILT=external.tlt")):
                path.write_text(profile)
                attrs = lights.read_maya_light(LightCmds("pointLight", {"silicaIesProfile": str(path)}), "light")
                self.assertIn("invalid or unsupported", attrs["ies_warning"])

    def test_tilt_line_may_be_first_and_padded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            numbers = "\n".join(IES.splitlines()[3:])
            for text in (f" TILT=NONE \n{numbers}\n", IES.replace("TILT=NONE", "\tTILT=NONE  ")):
                path = root / "lamp.ies"
                path.write_text(text)
                attrs = lights.read_maya_light(LightCmds("pointLight", {"silicaIesProfile": str(path)}), "light")
                self.assertEqual(attrs.get("ies_profile"), str(path))
                self.assertNotIn("ies_warning", attrs)
            path = root / "lamp.ies"
            path.write_text(numbers + "\n")
            attrs = lights.read_maya_light(LightCmds("pointLight", {"silicaIesProfile": str(path)}), "light")
            self.assertIn("missing LM-63 TILT header", attrs["ies_warning"])

    def test_relative_profile_uses_sourceimages_scene_and_texture_search(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sourceimages"
            scene_dir = root / "scenes"
            tex_a = root / "tex_a"
            tex_b = root / "tex_b"
            for folder in (source, scene_dir, tex_a, tex_b):
                folder.mkdir()
            (source / "lamp.ies").write_text(IES)
            cmds = LightCmds("spotLight", {"silicaIesProfile": "lamp.ies"}, root,
                             rules={"sourceImages": "sourceimages"}, scene=str(scene_dir / "shot.ma"),
                             search_path=f"{tex_a}:{tex_b}")
            attrs = lights.read_maya_light(cmds, "|rig|light")
            self.assertEqual(attrs["ies_profile"], str(source / "lamp.ies"))

            (source / "lamp.ies").unlink()
            (scene_dir / "lamp.ies").write_text(IES)
            (tex_b / "lamp.ies").write_text(IES)
            attrs = lights.read_maya_light(cmds, "|rig|light")
            self.assertEqual(attrs["ies_profile"], str(scene_dir / "lamp.ies"))

            (scene_dir / "lamp.ies").unlink()
            attrs = lights.read_maya_light(cmds, "|rig|light")
            self.assertEqual(attrs["ies_profile"], str(tex_b / "lamp.ies"))
            cmds.search_path = f"{tex_a};{tex_b}"
            attrs = lights.read_maya_light(cmds, "|rig|light")
            self.assertEqual(attrs["ies_profile"], str(tex_b / "lamp.ies"))

            (tex_b / "lamp.ies").unlink()
            warning = lights.read_maya_light(cmds, "|rig|light")["ies_warning"]
            self.assertIn("not found", warning)
            positions = [warning.index(str(path)) for path in (
                root / "lamp.ies", source / "lamp.ies", scene_dir / "lamp.ies",
                tex_a / "lamp.ies", tex_b / "lamp.ies")]
            self.assertEqual(positions, sorted(positions))

    def test_ies_file_rule_is_tried_before_sourceimages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ies_dir = root / "photometry"
            source = root / "sourceimages"
            ies_dir.mkdir()
            source.mkdir()
            (ies_dir / "lamp.ies").write_text(IES)
            (source / "lamp.ies").write_text(IES)
            for kind, plug in (("aiPhotometricLight", "aiFilename"), ("pointLight", "silicaIesProfile")):
                with self.subTest(kind=kind):
                    cmds = LightCmds(kind, {plug: "lamp.ies"}, root, "photometry",
                                     rules={"sourceImages": "sourceimages"})
                    attrs = lights.read_maya_light(cmds, "|rig|light")
                    self.assertEqual(attrs["ies_profile"], str(ies_dir / "lamp.ies"))


class FakeLightStage:
    def setUp(self):
        self.prims = {}
        self.schemas = {}
        self.attributes = {}
        self.stage = mock.Mock()
        self.stage.GetPrimAtPath.side_effect = self.prims.get
        self.stage.RemovePrim.side_effect = self.prims.pop

        class StagePath(str):
            def AppendChild(self, name):
                return f"{self}/{name}"

        class AssetPath:
            def __init__(self, path):
                self.path, self.resolvedPath = path, ""

        def define(stage, path):
            if path in self.prims:
                return self.prims[path]
            prim = self.prims[path] = mock.Mock()
            self.attributes[path] = {}
            self.schemas[path] = []

            def create_attr(name, type_name, custom=False):
                attr = mock.Mock()
                attr.GetTypeName.return_value = type_name
                attr.Set.side_effect = lambda value: setattr(attr.Get, "return_value", value)
                self.attributes[path][name] = (attr, custom)
                return attr

            prim.CreateAttribute.side_effect = create_attr
            prim.GetAttributes.side_effect = lambda: [attr for attr, _ in self.attributes[path].values()]
            prim.GetPrim.return_value = prim
            prim.RemoveProperty.side_effect = self.attributes[path].pop
            return prim

        def schema(name):
            def apply(prim):
                path = next(path for path, existing in self.prims.items() if existing is prim)
                self.schemas[path].append(name)
            return types.SimpleNamespace(Apply=apply)

        self.stage.Traverse.side_effect = lambda: self.prims.values()
        usd_geom = types.SimpleNamespace(Scope=types.SimpleNamespace(Define=define), Xformable=mock.Mock(),
                                         PrimvarsAPI=mock.Mock(), Tokens=types.SimpleNamespace(constant="constant"))
        self.transform = usd_geom.Xformable.return_value.AddTransformOp.return_value
        usd_geom.Xformable.return_value.GetOrderedXformOps.return_value = []
        self.xform = usd_geom.Xformable.return_value
        self.primvars = usd_geom.PrimvarsAPI.return_value
        usd_lux = types.SimpleNamespace(**{kind: types.SimpleNamespace(Define=define) for kind in
                                           ("RectLight", "DiskLight", "SphereLight", "DomeLight")},
                                         ShadowAPI=schema("ShadowAPI"), ShapingAPI=schema("ShapingAPI"))
        self.sdf = types.SimpleNamespace(Path=StagePath, AssetPath=AssetPath,
                                        ValueTypeNames=types.SimpleNamespace(**{n: n for n in
                                            ("Bool", "Int", "Asset", "Float", "Token", "Color3f", "String")}))
        pxr = types.SimpleNamespace(UsdGeom=usd_geom, UsdLux=usd_lux, Sdf=self.sdf,
                                    Gf=types.SimpleNamespace(Matrix4d=mock.Mock()))
        self.matrix = pxr.Gf.Matrix4d
        patcher = mock.patch.dict(sys.modules, {"pxr": pxr})
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def entry(kind, name, attrs=None, **kwargs):
        transform = f"|rig|{name}"
        return {"kind": kind, "shape": f"{transform}|{name}Shape", "transform": transform, "attrs": attrs or {},
                "matrix": [1.0 if i % 5 == 0 else 0.0 for i in range(16)], **kwargs}


class StageLightTests(FakeLightStage, unittest.TestCase):
    def test_camera_attribute_and_ies_asset_type_and_tracking(self):
        import cycles_render

        report = lights.author_lights(self.stage, [
            self.entry("spotLight", "key", {"ies_profile": "/workspace/aim.ies", "aiCamera": 0.3},
                       camera_enabled=False),
            self.entry("aiSkyDomeLight", "sky", {"texture": "/workspace/sky.exr"}),
        ])
        spot, dome = (self.attributes[record["prim"]] for record in report["authored"])
        for attributes, expected in ((spot, False), (dome, True)):
            attr, custom = attributes["visibleInPrimaryRay"]
            self.assertTrue(custom)
            self.assertIs(attr.Get(), expected)
            self.assertEqual(attr.GetTypeName(), "Bool")
            self.assertNotIn("inputs:visibleInPrimaryRay", attributes)
        attr, _ = spot["inputs:shaping:ies:file"]
        self.assertEqual(attr.GetTypeName(), "Asset")
        self.assertIsInstance(attr.Get(), self.sdf.AssetPath)
        self.assertIn("ShapingAPI", self.schemas["/Lights/key"])
        self.assertEqual(report["warnings"], {"|rig|key|keyShape": [
            "aiCamera=0.3 is fractional. Cycles uses on/off camera visibility"]})
        self.assertEqual(cycles_render._asset_paths(self.stage), ["/workspace/aim.ies", "/workspace/sky.exr"])

    def test_photometric_frame_inherits_rotation_and_position(self):
        rows = [(0, 2, 0, 0), (-3, 0, 0, 0), (0, 0, 4, 0), (4, 5, 6, 1)]
        matrix = [value for row in rows for value in row]
        lights.author_lights(self.stage, [
            self.entry("aiPhotometricLight", "photometric", {"ies_profile": "/fixture.ies"}, matrix=matrix),
            self.entry("pointLight", "point", {"ies_profile": "/fixture.ies"}, matrix=matrix),
        ])
        photometric, point = (call.args for call in self.matrix.call_args_list)
        self.assertEqual(photometric, ([0, -1, 0, 0], [0, 0, 1, 0], [-1, 0, 0, 0], [4, 5, 6, 1]))
        self.assertEqual(point, ([0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [4, 5, 6, 1]))

    def test_dome_transform_keeps_rotation_and_matches_arnold(self):
        rows = [(0, 2, 0, 0), (0, 1, 3, 0), (4, 0, 0, 0), (4, 5, 6, 1)]
        matrix = [value for row in rows for value in row]
        texture = {"texture": "/workspace/sky.exr"}
        for kind in ("ambientLight", "aiSkyDomeLight"):
            lights.author_lights(self.stage, [self.entry(kind, kind, texture, matrix=matrix)])
        silica, arnold = (call.args for call in self.matrix.call_args_list)
        self.assertEqual(silica, arnold)
        self.assertEqual(silica, ([0, 2, 0, 0], [0, 1, 3, 0], [4, 0, 0, 0], [0, 0, 0, 1]))
        matrix = self.matrix.return_value
        self.assertEqual(matrix.RemoveScaleShear.call_count, 2)
        rotation = matrix.RemoveScaleShear.return_value
        self.assertEqual(self.transform.Set.call_args_list, [mock.call(rotation), mock.call(rotation)])

    def test_first_active_dome_wins_in_both_orders(self):
        import cycles_render

        silica = self.entry("ambientLight", "silica", {"texture": "/workspace/sky.exr"}, light_group="sky")
        arnold = self.entry("aiSkyDomeLight", "arnold", light_group="arnold")
        for winner, extra in ((silica, arnold), (arnold, silica)):
            with self.subTest(winner=winner["kind"]):
                stage_root = f"/Lights_{winner['kind']}"
                report = lights.author_lights(self.stage, [winner, extra], root=stage_root)
                self.assertEqual([(item["shape"], item["type"], item["light_group"]) for item in report["authored"]],
                                 [(winner["shape"], "DomeLight", winner["light_group"])])
                self.assertEqual(len(report["skipped"]), 1)
                self.assertEqual(report["skipped"][0]["shape"], extra["shape"])
                self.assertIn(f"extra active dome and uses {winner['shape']}", report["warnings"][extra["shape"]][0])
        self.assertEqual(cycles_render._asset_paths(self.stage), ["/workspace/sky.exr"])

    def test_disk_bakes_average_xy_scale_into_radius(self):
        rows = [(0, 1.25, 0, 0), (-0.85, 0, 0, 0), (0, 0, 7, 0), (4, 5, 6, 1)]
        matrix = [value for row in rows for value in row]
        lights.author_lights(self.stage, [
            self.entry("aiAreaLight", "disk", {"aiTranslator": "disk"}, matrix=matrix),
            self.entry("aiAreaLight", "quad", {"aiTranslator": "quad"}, matrix=matrix),
        ])
        attr, _ = self.attributes["/Lights/disk"]["inputs:radius"]
        self.assertAlmostEqual(lights.disk_world_radius(1.0, matrix), 1.05)
        self.assertAlmostEqual(attr.Get(), 1.05)
        disk, quad = (call.args for call in self.matrix.call_args_list)
        self.assertEqual(disk, ([0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [4, 5, 6, 1]))
        self.assertEqual(quad, tuple(map(list, rows)))

    def test_skip_warnings_are_named_and_skipped_groups_are_excluded(self):
        skipped = [
            (self.entry("ambientLight", "amb"), "Arnold does not render"),
            (self.entry("ambientLight", "hdri", {"silicaHdriTexture": "/sky.exr"}), "/sky.exr"),
            (self.entry("volumeLight", "vol"), "Arnold does not render"),
            (self.entry("aiLightPortal", "portal"), "dome light sampling"),
            (self.entry("aiAreaLight", "cyl", {"aiTranslator": "cylinder"}, light_group="cylinder"), "cylinder"),
            (self.entry("unknownPluginLight", "custom"), "unknownPluginLight"),
            (self.entry("aiPhotometricLight", "noIes", {"ies_warning": "aiFilename='lost.ies': IES profile not found"},
                        light_group="missing"), "lost.ies"),
            (self.entry("aiSkyDomeLight", "extra"), "|rig|sky|skyShape"),
        ]
        ordinary = self.entry("areaLight", "ordinary", {"silicaLightShape": "rect"}, light_group="valid")
        sky = self.entry("aiSkyDomeLight", "sky")
        hidden = [self.entry(entry["kind"], f"hidden{i}", entry["attrs"], visible=False)
                  for i, (entry, _) in enumerate(skipped)]
        report = lights.author_lights(self.stage, [ordinary, sky, *hidden, *(entry for entry, _ in skipped)])
        self.assertEqual([record["shape"] for record in report["authored"]], [ordinary["shape"], sky["shape"]])
        self.assertEqual([record["light_group"] for record in report["authored"]], ["valid", ""])
        self.assertEqual(set(report["warnings"]), {entry["shape"] for entry, _ in skipped})
        for entry, message in skipped:
            self.assertIn(message, " ".join(report["warnings"][entry["shape"]]))
        self.assertNotIn("silicaHdriTexture", " ".join(report["warnings"]["|rig|amb|ambShape"]))
        self.assertEqual([e["reason"] for e in report["skipped"][:len(hidden)]], ["hidden"] * len(hidden))

    def test_named_light_controls_and_shape_intent(self):
        path = "|rig|key|keyShape"
        defaults = {"aiShadowDensity": 1, "aiShadowColor": [(0, 0, 0)], "aiIndirect": 1, "aiSss": 1, "aiVolume": 1}
        values = {"aiShadowDensity": 0.5, "aiShadowColor": [(0.1, 0, 0)], "aiIndirect": 0.5,
                  "aiSss": 0.5, "aiVolume": 0.5, "aiFilters": None, "silicaLightShape": "disk"}
        cmds = LightCmds("areaLight", values, connections={f"{path}.aiFilters": ["blocker.out", "gobo.out"]})
        attrs = lights.read_maya_light(cmds, path)
        report = lights.author_lights(self.stage, [self.entry("areaLight", "key", attrs),
                                                  self.entry("areaLight", "normal", defaults),
                                                  self.entry("aiAreaLight", "disk", {"aiTranslator": "disk",
                                                                                    "silicaLightShape": "disk"})])
        self.assertEqual(set(report["warnings"]), {path})
        warnings = report["warnings"][path]
        self.assertEqual(len(warnings), 7)
        for name in (*defaults, "aiFilters", "blocker.out", "gobo.out", "silicaLightShape", "rect"):
            self.assertIn(name, " ".join(warnings))

    def test_master_switch_default_and_explicit_off(self):
        self.assertTrue(lights.lights_visible_in_camera(LightCmds("areaLight", {})))
        self.assertFalse(lights.lights_visible_in_camera(LightCmds("areaLight", {"lightsVisibleInCamera": 0})))

    def test_dome_colorspace_primvar_is_authored_as_string(self):
        lights.author_lights(self.stage, [
            self.entry("aiSkyDomeLight", "sky", {
                "texture": "/workspace/sky.hdr",
                "texture_colorspace": "scene-linear Rec.709-sRGB",
            }),
        ])
        self.primvars.CreatePrimvar.assert_any_call(
            lights.TEXTURE_COLORSPACE_PRIMVAR, "String", "constant"
        )
        self.primvars.CreatePrimvar.return_value.Set.assert_any_call("scene-linear Rec.709-sRGB")

    def test_read_maya_light_under_ocio_sets_dome_colorspace_and_rendering_space(self):
        import cycles_render

        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            hdr = root / "sky.hdr"
            hdr.touch()
            with mock.patch.object(cycles_render, "resolve_maya_ocio_config", return_value=("/tmp/config.ocio", None)), \
                 mock.patch.object(cycles_render, "read_maya_color_management", return_value=(True, "/tmp/config.ocio", "ACEScg")):
                for kind in ("aiSkyDomeLight", "ambientLight"):
                    shape = f"|{kind}|shape"
                    cmds = LightCmds(kind, {
                        "fileTextureName": "sky.hdr",
                        "colorSpace": "scene-linear Rec.709-sRGB",
                        "uvTilingMode": 0,
                        "intensity": 1.0,
                    }, root, connections={f"{shape}.color": ["skyFile"]})
                    cmds.nodeType = lambda node, k=kind: "file" if node == "skyFile" else k
                    attrs = lights.read_maya_light(cmds, shape)
                    self.assertEqual(attrs["texture_colorspace"], "scene-linear Rec.709-sRGB")
                    self.assertFalse(any("colour space" in w for w in attrs.get("texture_warnings", [])))
                area_cmds = LightCmds("areaLight", {"intensity": 5.0, "aiUseColorTemperature": True,
                                                    "aiColorTemperature": 3200.0}, root)
                area_attrs = lights.read_maya_light(area_cmds, "|area|areaShape")
                self.assertEqual(area_attrs["rendering_space"], "ACEScg")

    def test_verify_lights_colorspace_ratio_helpers(self):
        import verify_cycles_lights_colorspace as vlc

        ratios = vlc.channel_ratios([1.02, 0.50, 0.24], [1.00, 0.50, 0.25])
        self.assertAlmostEqual(ratios[0], 1.02, places=6)
        self.assertAlmostEqual(ratios[1], 1.00, places=6)
        self.assertAlmostEqual(ratios[2], 0.96, places=6)
        line = vlc.format_case("dome_hdr_rec709", [1.0, 0.5, 0.25], [1.0, 0.5, 0.25],
                               note="file.colorSpace=scene-linear Rec.709-sRGB")
        self.assertIn("dome_hdr_rec709", line)
        self.assertIn("ratio R/G/B=(1.0000, 1.0000, 1.0000)", line)
        self.assertIn("file.colorSpace=scene-linear Rec.709-sRGB", line)


class LightExportComparisonTest(unittest.TestCase):
    def test_receiver_brightness_uses_absolute_values_even_with_matching_lobes(self):
        from verify_cycles_light_export import compare_metrics

        expected = {"wall": {"mean_linear_rgb": 0.0001, "lobe_direction": [1, 0, 0]},
                    "floor": {"mean_linear_rgb": 0.0004, "lobe_direction": [0, 1, 0]}}
        actual = {surface: {**metrics, "mean_linear_rgb": metrics["mean_linear_rgb"] * 1.05}
                  for surface, metrics in expected.items()}
        notes = compare_metrics("ies_point", actual, expected)
        self.assertEqual(notes, [
            "wall brightness 1.05", "wall lobe 0.00°",
            "floor brightness 1.05", "floor lobe 0.00°",
        ])
        actual["wall"]["mean_linear_rgb"] *= 1000
        with self.assertRaisesRegex(AssertionError, "wall receiver brightness"):
            compare_metrics("ies_point", actual, expected)

        area = {"wall": {"mean_linear_rgb": 0.01}, "floor": {"mean_linear_rgb": 0.02}}
        dim = {**area, "floor": {"mean_linear_rgb": 0.016}}
        with self.assertRaisesRegex(AssertionError, "floor receiver brightness"):
            compare_metrics("area_disk_receiver", dim, area, lobe=False)

    def test_receiver_tolerance_is_eight_percent_and_lobe_limit_is_three_degrees(self):
        from verify_cycles_light_export import LOBE_LIMIT_DEG, RECEIVER_REL_TOL, compare_metrics

        self.assertEqual((RECEIVER_REL_TOL, LOBE_LIMIT_DEG), (0.08, 3.0))
        base = {"wall": {"mean_linear_rgb": 1.0, "lobe_direction": [1.0, 0.0, 0.0]},
                "floor": {"mean_linear_rgb": 1.0, "lobe_direction": [0.0, 1.0, 0.0]}}

        def direction(degrees):
            radians = math.radians(degrees)
            return [math.cos(radians), math.sin(radians), 0.0]

        within = {"wall": {"mean_linear_rgb": 1.07, "lobe_direction": direction(2)},
                  "floor": {"mean_linear_rgb": 0.93, "lobe_direction": [0.0, 1.0, 0.0]}}
        compare_metrics("ies_point", within, base)
        bright = {"wall": {"mean_linear_rgb": 1.09, "lobe_direction": [1.0, 0.0, 0.0]},
                  "floor": {"mean_linear_rgb": 1.0, "lobe_direction": [0.0, 1.0, 0.0]}}
        with self.assertRaisesRegex(AssertionError, "wall receiver brightness"):
            compare_metrics("ies_point", bright, base)
        wide = {"wall": {"mean_linear_rgb": 1.0, "lobe_direction": direction(4)},
                "floor": {"mean_linear_rgb": 1.0, "lobe_direction": [0.0, 1.0, 0.0]}}
        with self.assertRaisesRegex(AssertionError, r"wall lobe error"):
            compare_metrics("ies_point", wide, base)


class MathTest(unittest.TestCase):
    def test_blackbody_has_unit_luminance(self):
        for kelvin in (1500, 3200, 5000, 6500, 10000, 15000):
            r, g, b = lights.blackbody_rec709(kelvin)
            self.assertAlmostEqual(0.2126 * r + 0.7152 * g + 0.0722 * b, 1.0, delta=0.02, msg=kelvin)

    def test_focus_matches_arnold_falloff_energy(self):
        for power, half in ((0.5, 10), (2, 20), (6, 30), (20, 60)):
            n = lights._cone_falloff_power(power, half)
            h = math.radians(half)
            steps = 4000
            arnold = sum(math.cos(math.radians(min(math.degrees((k + 0.5) * h / steps) * 90 / half, 90))) ** power
                         * math.sin((k + 0.5) * h / steps) for k in range(steps)) * h / steps
            usd = (1 - math.cos(h) ** (n + 1)) / (n + 1)
            self.assertAlmostEqual(usd / arnold, 1.0, delta=0.002, msg=(power, half))
        self.assertEqual(lights._cone_falloff_power(3.0, 95.0), 3.0)
        self.assertEqual(lights._cone_falloff_power(0.0, 30.0), 0.0)


class CompareTest(unittest.TestCase):
    def setUp(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not available")
        import calibrate_cycles_lights as calib
        self.calib = calib

    def test_ratio_shape_and_colour(self):
        import numpy as np

        ref = np.zeros((64, 64, 3), np.float32)
        ref[16:48, 16:48] = (0.5, 0.25, 0.125)
        same = self.calib.compare(ref, ref)
        self.assertEqual((same["ratio"], same["p10"], same["p90"]), (1.0, 1.0, 1.0))
        self.assertTrue(self.calib.passes(same))
        double = self.calib.compare(ref, ref * np.array([2.0, 2.0, 1.0], np.float32))
        self.assertGreater(double["ratio"], 1.5)
        self.assertEqual(double["channels"][2], 1.0)
        self.assertFalse(self.calib.passes(double))

    def test_colour_only_error_fails(self):
        import numpy as np

        ref = np.zeros((64, 64, 3), np.float32)
        ref[16:48, 16:48] = (0.5, 0.25, 0.125)
        swapped = ref[..., ::-1].copy()  # same channel mean, wrong hue
        result = self.calib.compare(ref, swapped)
        self.assertAlmostEqual(result["ratio"], 1.0, places=4)
        self.assertFalse(self.calib.passes(result))

    def test_light_outside_the_reference_fails(self):
        import numpy as np

        ref = np.zeros((64, 64, 3), np.float32)
        ref[16:48, 16:48] = 0.5
        wide = ref.copy()
        wide[0:16, :] = 0.2  # light where the reference is dark
        result = self.calib.compare(ref, wide)
        self.assertEqual(result["ratio"], 1.0)
        self.assertGreater(result["spill"], 0.1)
        self.assertFalse(self.calib.passes(result))

    def test_black_reference(self):
        import numpy as np

        dark = np.zeros((32, 32, 3), np.float32)
        result = self.calib.compare(dark, dark)
        self.assertIsNone(result["ratio"])
        self.assertFalse(self.calib.passes(result))


class FilterCmds:
    """Multi-node Maya cmds fake supporting aiFilters multi-index connections, enums, and file nodes."""

    def __init__(self, node_types, attrs, connections=None, enum_strings=None, root=None):
        self.node_types = dict(node_types)
        self.attrs = dict(attrs)
        self.connections = dict(connections or {})
        self.enum_strings = dict(enum_strings or {})
        self.root = Path(root) if root is not None else Path("/workspace")

    def nodeType(self, node):
        return self.node_types[node]

    def objExists(self, node):
        return node in self.node_types

    def attributeQuery(self, name, *, node, exists):
        return f"{node}.{name}" in self.attrs

    def getAttr(self, plug, *, asString=False):
        if asString and plug in self.enum_strings:
            return self.enum_strings[plug]
        return self.attrs[plug]

    def listConnections(self, plug, *, source=True, destination=False, plugs=False, connections=False):
        entries = self.connections.get(plug)
        if not entries:
            return None
        if connections:
            return list(entries)
        if plugs:
            return list(entries)
        return [item.split(".", 1)[0] for item in entries]

    def workspace(self, *, expandName=None, fileRuleEntry=None):
        if fileRuleEntry:
            return None
        return str(self.root / expandName)


class GoboRotateTest(unittest.TestCase):
    """aiGobo.rotate is a multi attribute (Arnold FLOAT[]): Maya writes it at rotate[0]."""

    class MultiCmds(FilterCmds):
        def getAttr(self, plug, *, asString=False, multiIndices=False):
            if multiIndices:
                return self.attrs.get(plug + "#indices", [])
            return super().getAttr(plug, asString=asString)

    def test_first_element_of_the_multi(self):
        cmds = self.MultiCmds({"Gobo": "aiGobo"}, {"Gobo.rotate": [()], "Gobo.rotate#indices": [0],
                                                   "Gobo.rotate[0]": 35.0})
        self.assertEqual(lights._read_gobo_rotate(cmds, "Gobo"), 35.0)

    def test_empty_multi_is_zero(self):
        cmds = self.MultiCmds({"Gobo": "aiGobo"}, {"Gobo.rotate": [()]})
        self.assertEqual(lights._read_gobo_rotate(cmds, "Gobo"), 0.0)

    def test_nested_value_without_multi_indices(self):
        cmds = FilterCmds({"Gobo": "aiGobo"}, {"Gobo.rotate": [(35.0,)]})
        self.assertEqual(lights._read_gobo_rotate(cmds, "Gobo"), 35.0)


class LightFiltersTest(FakeLightStage, unittest.TestCase):
    def _record_primvars(self):
        recorded = {}

        def make_primvar_api(prim):
            path = next(p for p, existing in self.prims.items() if existing is prim)
            recorded.setdefault(path, {})

            def create_pv(name, type_name, interpolation):
                pv = mock.Mock()
                pv.GetTypeName.return_value = type_name

                def setter(value):
                    pv.Get.return_value = value
                    recorded[path][name] = (type_name, interpolation, value)
                    self.attributes[path][f"primvars:{name}"] = (pv, False)

                pv.Set.side_effect = setter
                return pv

            return types.SimpleNamespace(CreatePrimvar=create_pv)

        sys.modules["pxr"].UsdGeom.PrimvarsAPI.side_effect = make_primvar_api
        return recorded

    def test_reads_filters_in_multi_index_order_and_authors_primvars(self):
        import cycles_render

        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            gobo_png = root / "blinds.png"
            gobo_png.write_bytes(b"png")
            shape = "|rig|spot|spotShape"
            cmds = FilterCmds(
                node_types={
                    shape: "spotLight",
                    "decay0": "aiLightDecay",
                    "bd1": "aiBarndoor",
                    "gobo2": "aiGobo",
                    "goboFile": "file",
                    "decay3": "aiLightDecay",
                },
                attrs={
                    f"{shape}.coneAngle": 50.0,
                    f"{shape}.aiFilters": None,
                    "decay0.useNearAtten": True,
                    "decay0.nearStart": 2.0,
                    "decay0.nearEnd": 6.0,
                    "decay0.useFarAtten": False,
                    "bd1.barndoorTopLeft": 0.2,
                    "bd1.barndoorTopRight": 0.3,
                    "bd1.barndoorTopEdge": 0.1,
                    "bd1.barndoorBottomLeft": 0.8,
                    "bd1.barndoorBottomRight": 0.8,
                    "gobo2.slidemap": [(1.0, 1.0, 1.0)],
                    "gobo2.rotate": 35.0,
                    "gobo2.offset": [(0.15, -0.1)],
                    "gobo2.sscale": 1.5,
                    "gobo2.tscale": 0.75,
                    "gobo2.swrap": 2,
                    "gobo2.twrap": 0,
                    "gobo2.density": 0.0,
                    "gobo2.filterMode": 0,
                    "goboFile.fileTextureName": "blinds.png",
                    "goboFile.uvTilingMode": 0,
                    "goboFile.colorSpace": "sRGB",
                    "decay3.use_far_atten": True,
                    "decay3.far_start": 10.0,
                    "decay3.far_end": 18.0,
                },
                enum_strings={
                    "gobo2.swrap": "clamp",
                    "gobo2.twrap": "periodic",
                    "gobo2.filterMode": "blend",
                },
                connections={
                    # Deliberately out of index order to verify sorting by aiFilters[i].
                    f"{shape}.aiFilters": [
                        f"{shape}.aiFilters[5]", "decay3.message",
                        f"{shape}.aiFilters[1]", "bd1.message",
                        f"{shape}.aiFilters[0]", "decay0.message",
                        f"{shape}.aiFilters[3]", "gobo2.message",
                    ],
                    "gobo2.slidemap": ["goboFile"],
                },
                root=root,
            )
            with mock.patch.object(cycles_render, "resolve_maya_ocio_config", return_value=("/tmp/config.ocio", None)), \
                 mock.patch.object(cycles_render, "read_maya_color_management", return_value=(True, "/tmp/config.ocio", "ACEScg")):
                attrs = lights.read_maya_light(cmds, shape)

            self.assertEqual([f["node"] for f in attrs["light_filters"]], ["decay0", "bd1", "gobo2", "decay3"])
            self.assertEqual([f["kind"] for f in attrs["light_filters"]], ["light_decay", "barndoor", "gobo", "light_decay"])
            gobo_params = attrs["light_filters"][2]["params"]
            self.assertEqual(gobo_params["slidemap_texture"], str(gobo_png))
            self.assertEqual(gobo_params["slidemap_colorspace"], "sRGB")
            self.assertEqual(gobo_params["swrap"], "clamp")
            self.assertEqual(gobo_params["twrap"], "periodic")
            self.assertEqual(gobo_params["offset"], (0.15, -0.1))

            recorded = self._record_primvars()
            report = lights.author_lights(self.stage, [self.entry("spotLight", "spot", attrs)])
            self.assertEqual(report["warnings"], {})
            pv = recorded["/Lights/spot"]
            self.assertEqual(pv["cycles:silica:filter:count"], ("Int", "constant", 4))
            self.assertEqual(pv["cycles:silica:filter0:type"], ("String", "constant", "decay"))
            self.assertEqual(pv["cycles:silica:filter0:decay:use_near"], ("Bool", "constant", True))
            self.assertEqual(pv["cycles:silica:filter0:decay:near_start"], ("Float", "constant", 2.0))
            self.assertEqual(pv["cycles:silica:filter0:decay:near_end"], ("Float", "constant", 6.0))
            self.assertEqual(pv["cycles:silica:filter0:decay:use_far"], ("Bool", "constant", False))

            self.assertEqual(pv["cycles:silica:filter1:type"], ("String", "constant", "barndoor"))
            self.assertEqual(pv["cycles:silica:filter1:barndoor:top_left"], ("Float", "constant", 0.2))
            self.assertEqual(pv["cycles:silica:filter1:barndoor:top_right"], ("Float", "constant", 0.3))
            self.assertEqual(pv["cycles:silica:filter1:barndoor:top_edge"], ("Float", "constant", 0.1))
            self.assertEqual(pv["cycles:silica:filter1:barndoor:bottom_left"], ("Float", "constant", 0.8))
            self.assertEqual(pv["cycles:silica:filter1:barndoor:right_top"], ("Float", "constant", 1.0))

            self.assertEqual(pv["cycles:silica:filter2:type"], ("String", "constant", "gobo"))
            slidemap_type, slidemap_interp, slidemap_val = pv["cycles:silica:filter2:gobo:slidemap"]
            self.assertEqual((slidemap_type, slidemap_interp), ("Asset", "constant"))
            self.assertIsInstance(slidemap_val, self.sdf.AssetPath)
            self.assertEqual(slidemap_val.path, str(gobo_png))
            self.assertEqual(pv["cycles:silica:filter2:gobo:colorspace"], ("String", "constant", "sRGB"))
            self.assertEqual(pv["cycles:silica:filter2:gobo:rotate"], ("Float", "constant", 35.0))
            self.assertEqual(pv["cycles:silica:filter2:gobo:offset_s"], ("Float", "constant", 0.15))
            self.assertEqual(pv["cycles:silica:filter2:gobo:offset_t"], ("Float", "constant", -0.1))
            self.assertEqual(pv["cycles:silica:filter2:gobo:sscale"], ("Float", "constant", 1.5))
            self.assertEqual(pv["cycles:silica:filter2:gobo:tscale"], ("Float", "constant", 0.75))
            self.assertEqual(pv["cycles:silica:filter2:gobo:swrap"], ("String", "constant", "clamp"))
            self.assertEqual(pv["cycles:silica:filter2:gobo:twrap"], ("String", "constant", "periodic"))

            self.assertEqual(pv["cycles:silica:filter3:type"], ("String", "constant", "decay"))
            self.assertEqual(pv["cycles:silica:filter3:decay:use_far"], ("Bool", "constant", True))
            self.assertEqual(pv["cycles:silica:filter3:decay:far_start"], ("Float", "constant", 10.0))
            self.assertEqual(pv["cycles:silica:filter3:decay:far_end"], ("Float", "constant", 18.0))

            # Asset primvar is automatically picked up by cycles_render._asset_paths.
            self.assertEqual(cycles_render._asset_paths(self.stage), [str(gobo_png)])

    def test_decay_supported_on_local_lights_and_warned_on_infinite_or_mesh(self):
        decay_filter = [{
            "kind": "light_decay", "node_type": "aiLightDecay", "node": "decay1", "plug": "decay1.message",
            "params": {"use_near_atten": True, "near_start": 1.0, "near_end": 5.0,
                       "use_far_atten": False, "far_start": 0.0, "far_end": 0.0},
            "warnings": [],
        }]
        for kind, extra in (
            ("pointLight", {}),
            ("spotLight", {"coneAngle": 40.0}),
            ("areaLight", {}),
            ("aiAreaLight", {"aiTranslator": "quad"}),
            ("aiAreaLight", {"aiTranslator": "disk"}),
            ("aiPhotometricLight", {"ies_profile": "/fixture.ies"}),
        ):
            with self.subTest(kind=kind, extra=extra):
                u = lights.usdlux_for_maya_light(kind, {**extra, "aiFilters": ["decay1.message"],
                                                        "light_filters": decay_filter})
                self.assertEqual(u.warnings, [])
                self.assertEqual(u.primvars[lights.FILTER_COUNT_PRIMVAR], 1)
                self.assertEqual(u.primvars["cycles:silica:filter0:type"], "decay")

        for kind in ("directionalLight", "aiSkyDomeLight"):
            with self.subTest(unsupported_kind=kind):
                u = lights.usdlux_for_maya_light(kind, {"aiFilters": ["decay1.message"],
                                                        "light_filters": decay_filter})
                self.assertNotIn(lights.FILTER_COUNT_PRIMVAR, u.primvars)
                self.assertTrue(any("aiLightDecay" in w and "decay1" in w for w in u.warnings), u.warnings)

        # Standalone light_control_warnings (e.g. aiMeshLight) still warns about aiFilters.
        mesh_warnings = lights.light_control_warnings({"aiFilters": ["decay1.message"],
                                                       "light_filters": decay_filter})
        self.assertTrue(any("aiFilters" in w and "decay1" in w for w in mesh_warnings), mesh_warnings)

    def test_barndoor_and_gobo_warnings_on_non_spot_and_unsupported_modes_and_blocker(self):
        bd = {"kind": "barndoor", "node_type": "aiBarndoor", "node": "bd1", "plug": "bd1.message",
              "params": {"top_left": 0.3, "top_right": 0.3}, "warnings": []}
        gobo_ok = {"kind": "gobo", "node_type": "aiGobo", "node": "gobo1", "plug": "gobo1.message",
                   "params": {"slidemap_texture": "/tmp/g.png", "filter_mode": "blend", "density": 0.0,
                              "swrap": "clamp", "twrap": "clamp"}, "warnings": []}
        gobo_add = {"kind": "gobo", "node_type": "aiGobo", "node": "goboAdd", "plug": "goboAdd.message",
                    "params": {"slidemap_texture": "/tmp/g.png", "filter_mode": "add", "density": 0.0}, "warnings": []}
        gobo_dense = {"kind": "gobo", "node_type": "aiGobo", "node": "goboDense", "plug": "goboDense.message",
                      "params": {"slidemap_texture": "/tmp/g.png", "filter_mode": "blend", "density": 0.5}, "warnings": []}
        blocker = {"kind": "light_blocker", "node_type": "aiLightBlocker", "node": "NamedBlocker",
                   "plug": "NamedBlocker.message", "params": {}, "warnings": []}

        # Barndoor and gobo on non-spot lights warn and emit no filter primvars.
        for kind in ("areaLight", "pointLight"):
            u = lights.usdlux_for_maya_light(kind, {"aiFilters": ["bd1.message", "gobo1.message"],
                                                    "light_filters": [bd, gobo_ok]})
            self.assertNotIn(lights.FILTER_COUNT_PRIMVAR, u.primvars)
            joined = "\n".join(u.warnings)
            self.assertIn("aiBarndoor", joined)
            self.assertIn("bd1", joined)
            self.assertIn("aiGobo", joined)
            self.assertIn("gobo1", joined)

        # Unsupported gobo mode is skipped with a warning; non-zero density warns; blocker warns with aiFilters + name.
        spot = lights.usdlux_for_maya_light("spotLight", {
            "coneAngle": 40.0,
            "aiFilters": ["goboAdd.message", "goboDense.message", "NamedBlocker.message"],
            "light_filters": [gobo_add, gobo_dense, blocker],
        })
        self.assertEqual(spot.primvars[lights.FILTER_COUNT_PRIMVAR], 1)
        self.assertEqual(spot.primvars["cycles:silica:filter0:type"], "gobo")
        joined = "\n".join(spot.warnings)
        self.assertIn("filter_mode='add'", joined)
        self.assertIn("density=0.5", joined)
        self.assertIn("aiFilters", joined)
        self.assertIn("NamedBlocker", joined)

    def test_constant_color_gobo_and_inert_default_filters(self):
        recorded = self._record_primvars()
        shape = "|rig|spot|spotShape"
        cmds = FilterCmds(
            node_types={shape: "spotLight", "goboTint": "aiGobo", "decayOff": "aiLightDecay", "bdOpen": "aiBarndoor"},
            attrs={
                f"{shape}.coneAngle": 40.0,
                f"{shape}.aiFilters": None,
                "goboTint.slidemap": [(0.2, 0.5, 0.8)],
                "decayOff.useNearAtten": False,
                "decayOff.useFarAtten": False,
                "bdOpen.barndoorTopLeft": 0.0,
                "bdOpen.barndoorBottomRight": 1.0,
            },
            connections={
                f"{shape}.aiFilters": [
                    f"{shape}.aiFilters[0]", "decayOff.message",
                    f"{shape}.aiFilters[1]", "bdOpen.message",
                    f"{shape}.aiFilters[2]", "goboTint.message",
                ],
            },
        )
        attrs = lights.read_maya_light(cmds, shape)
        report = lights.author_lights(self.stage, [self.entry("spotLight", "spot", attrs)])
        self.assertEqual(report["warnings"], {})
        pv = recorded["/Lights/spot"]
        # Disabled decay and open barndoor produce no primvars; constant-color gobo is index 0.
        self.assertEqual(pv["cycles:silica:filter:count"], ("Int", "constant", 1))
        self.assertEqual(pv["cycles:silica:filter0:type"], ("String", "constant", "gobo"))
        self.assertEqual(pv["cycles:silica:filter0:gobo:color"], ("Color3f", "constant", (0.2, 0.5, 0.8)))
        self.assertNotIn("cycles:silica:filter0:gobo:slidemap", pv)

    def test_viewport_keeps_ai_filters_out_of_scope_and_warns(self):
        import silica_viewport_overrides as ov

        decay_filter = [{
            "kind": "light_decay", "node_type": "aiLightDecay", "node": "decay1", "plug": "decay1.message",
            "params": {"use_near_atten": True, "near_start": 1.0, "near_end": 5.0},
            "warnings": [],
        }]
        attrs = {"coneAngle": 40.0, "aiFilters": ["decay1.message"], "light_filters": decay_filter}
        vp = lights.usdlux_for_maya_light("spotLight", attrs, viewport=True)
        self.assertFalse(any(k.startswith(lights.FILTER_PRIMVAR_PREFIX) for k in vp.primvars))
        self.assertTrue(any("aiFilters" in w and "viewport" in w and "decay1" in w for w in vp.warnings), vp.warnings)

        override = ov.light_override("spotLight", attrs)
        self.assertFalse(any(k.startswith(lights.FILTER_PRIMVAR_PREFIX) for k in override["primvars"]))

    def test_verify_light_filters_measure_case(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not available")
        import verify_light_filters as vlf

        kick = np.zeros((64, 64, 3), dtype=np.float64)
        kick[20:56, 16:48] = (0.4, 0.4, 0.4)
        cycles = kick * 1.05
        metrics = vlf.measure_case(cycles, kick)
        self.assertEqual(metrics["lit_pixels"], 36 * 32)
        self.assertAlmostEqual(metrics["mean_luma_ratio"], 1.05, places=4)
        self.assertEqual(len(metrics["ground_row_profile_cycles"]), vlf.PROFILE_BINS)
        self.assertEqual(len(metrics["center_col_profile_kick"]), vlf.PROFILE_BINS)


if __name__ == "__main__":
    unittest.main()
