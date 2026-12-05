"""Displacement for the Cycles final frame without Maya or USD: reading a shading group's Maya
displacementShader (including Arnold zero value and auto bump) and finding the
meshes it is assigned to (cycles_render.displaced_shapes).

tests/verify_cycles_displacement.py checks the rendered displacement in Maya.
"""

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
import cycles_materials  # noqa: E402
import cycles_render  # noqa: E402


class FakeCmds:
    """A shading group MapSG with displacementShader Disp; Disp.displacement (or vectorDisplacement)
    fed by the file node Height (an image without alpha)."""

    def __init__(self, attrs=None, plug="displacement", source="Height.outAlpha", kind="displacementShader"):
        # Maya's defaults: vectorSpace Object (World:Object:Tangent), absolute encoding, yIsUp on
        self.attrs = {"scale": 1.0, "vectorSpace": 1, "vectorEncoding": 0, "yIsUp": True, **(attrs or {})}
        self.plug, self.source, self.kind = plug, source, kind
        # MapSG: a mesh shape, faces of Box, the transform Grp (its mesh child) and a NURBS surface.
        self.members = {"MapSG": ["|Plane|PlaneShape", "|Box.f[0:3]", "|Grp", "|Nurbs|NurbsShape"],
                        "PlainSG": ["|Other|OtherShape"], "EmptySG": []}

    def listConnections(self, plug, source=True, destination=False, plugs=False, skipConversionNodes=False,
                        type=None, connections=False):
        if type == "shadingEngine":
            return self.listConnections_shading(plug)
        if connections:
            if plug == "MapSG":
                return ["MapSG.displacementShader", "Disp.displacement"]
            if plug == "Disp" and self.source:
                return [f"Disp.{self.plug}", self.source]
            return []
        if plug == "MapSG.displacementShader":
            return [f"Disp.{'displacement'}"] if plugs else ["Disp"]
        if plug == f"Disp.{self.plug}" and self.source:
            return [self.source] if plugs else [self.source.split(".")[0]]
        return []

    def nodeType(self, node):
        if node == "Disp":
            return self.kind
        if node == "Height":
            return "file"
        if node.endswith("NurbsShape"):
            return "nurbsSurface"
        return "mesh" if node.endswith("Shape") else "transform"

    def objectType(self, node, isAType=None):
        return self.nodeType(node) == isAType

    shape_attrs: dict = {}  # MtoA settings per mesh shape (none: MtoA not loaded)

    def attributeQuery(self, attr, node, exists=True, listParent=False):
        if listParent:
            return None
        if node == "Disp":
            return attr in self.attrs or attr in ("displacement", "vectorDisplacement")
        if node in self.shape_attrs:
            return attr in self.shape_attrs[node]
        return attr == "fileHasAlpha"

    def getAttr(self, plug):
        node, attr = plug.split(".", 1)
        if node == "Height":
            return False  # fileHasAlpha
        if node in self.shape_attrs:
            return self.shape_attrs[node][attr]
        return self.attrs[attr]

    def ls(self, *nodes, **kwargs):
        if nodes and isinstance(nodes[0], list) and not nodes[0]:
            raise AssertionError("cmds.ls([]) lists the whole scene")
        if kwargs.get("type") == "shadingEngine":
            return ["MapSG", "PlainSG", "EmptySG"]
        if kwargs.get("uuid"):
            items = nodes[0] if isinstance(nodes[0], list) else [nodes[0]]
            return [f"uuid{node}" for node in items]
        if kwargs.get("objectsOnly"):
            return [n.split(".")[0] if "." not in n else "|Box|BoxShape" for n in nodes[0]]
        return list(nodes)

    def sets(self, sg, q=True):
        return self.members[sg]

    def listRelatives(self, node, **kwargs):
        assert node == "|Grp", node  # only transforms are asked for their mesh shapes
        return ["|Grp|GrpShape", "|Grp|OwnShape"]

    def listConnections_shading(self, node):
        # GrpShape has no assignment of its own (the group's); OwnShape has another material.
        return {"|Grp|OwnShape": ["OtherSG"]}.get(node, [])


def fake_resolver(path="/maps/height.exr"):
    module = types.ModuleType("cycles_textures")
    module._find_connected_tex_info = lambda shader, attr, **kwargs: {
        "path": path, "repeat": (2.0, 2.0), "offset": (0.0, 0.0), "is_srgb": False}
    return module


class ReadDisplacementTests(unittest.TestCase):
    def read(self, cmds):
        warnings = []
        with mock.patch.dict(sys.modules, {"cycles_textures": fake_resolver()}):
            disp = cycles_materials.read_displacement(cmds, "MapSG", warnings)
        return disp, warnings

    def test_height_map_and_default_zero(self):
        # Height comes from the map, multiplied by scale. The default zero value is 0.
        disp, warnings = self.read(FakeCmds({"scale": 0.4}))
        self.assertEqual(warnings, [])
        self.assertFalse(disp.vector)
        self.assertEqual((disp.scale, disp.midlevel, disp.space, disp.method), (0.4, 0.0, "object", "true"))
        # An image without alpha on outAlpha: its grey value (the colour output), read as data.
        self.assertEqual((disp.texture.path, disp.texture.output, disp.texture.colorspace),
                         ("/maps/height.exr", "color", cycles_materials.DATA))
        self.assertEqual(disp.texture.repeat, (2.0, 2.0))

    def test_arnold_zero_value_and_auto_bump(self):
        disp, _ = self.read(FakeCmds({"aiDisplacementZeroValue": 0.5, "aiDisplacementAutoBump": True}))
        self.assertEqual((disp.midlevel, disp.method), (0.5, "both"))
        # MtoA loaded, Auto Bump switched off on the shader: true displacement only.
        disp, _ = self.read(FakeCmds({"aiDisplacementAutoBump": False}))
        self.assertEqual(disp.method, "true")

    def test_aiscale_fallback(self):
        cmds = FakeCmds({"aiScale": 3.0})
        del cmds.attrs["scale"]
        disp, _ = self.read(cmds)
        self.assertEqual(disp.scale, 3.0)

    def test_vector_map_in_tangent_object_and_world_space(self):
        for space_index, space in ((2, "tangent"), (1, "object"), (0, "world")):
            disp, _ = self.read(FakeCmds({"scale": 2.0, "vectorSpace": space_index}, plug="vectorDisplacement",
                                         source="Height.outColor"))
            self.assertTrue(disp.vector)
            self.assertEqual((disp.space, disp.scale, disp.midlevel), (space, 2.0, 0.0))
            self.assertEqual(disp.texture.output, "color")

    def test_vector_map_defaults_to_object_space(self):
        cmds = FakeCmds(plug="vectorDisplacement", source="Height.outColor")
        disp, _ = self.read(cmds)
        self.assertEqual(disp.space, "object")

    def test_y_is_up_is_ignored_as_arnold_ignores_it(self):
        # kick: tangent space is X tangent, Y normal, Z bitangent whatever yIsUp says, and object
        # or world maps are used as they are (Cycles' conventions too).
        read = [self.read(FakeCmds({"vectorSpace": space, "yIsUp": up}, plug="vectorDisplacement",
                                   source="Height.outColor"))[0] for space in (0, 1, 2) for up in (True, False)]
        for space in range(3):
            self.assertEqual(read[2 * space], read[2 * space + 1])

    def test_arnolds_zero_value_is_for_height_maps_only(self):
        disp, _ = self.read(FakeCmds({"aiDisplacementZeroValue": 0.5}, plug="vectorDisplacement",
                                     source="Height.outColor"))
        self.assertEqual(disp.midlevel, 0.0)

    def test_signed_vector_encoding(self):
        # Signed: 0..1 in the map stands for -1..1: (2v - 1) * s = (v - 0.5) * 2s.
        disp, _ = self.read(FakeCmds({"scale": 2.0, "vectorEncoding": 1}, plug="vectorDisplacement",
                                     source="Height.outColor"))
        self.assertEqual((disp.midlevel, disp.scale), (0.5, 4.0))

    def test_nothing_connected_or_another_node_warns(self):
        disp, warnings = self.read(FakeCmds(source=None))
        self.assertIsNone(disp)
        self.assertIn("no texture", warnings[0])
        disp, warnings = self.read(FakeCmds(kind="aiVectorMap"))
        self.assertIsNone(disp)
        self.assertIn("aiVectorMap", warnings[0])

    def test_no_displacement_shader(self):
        cmds = FakeCmds()
        self.assertIsNone(cycles_materials.read_displacement(cmds, "PlainSG", []))


class DisplacedShapesTests(unittest.TestCase):
    def displaced(self):
        material = cycles_materials.CyclesMaterial(params={})
        material.displacement = cycles_materials.DisplacementInput(texture=cycles_materials.TextureInput("/m.exr"))
        return material

    def test_whole_objects_face_assignments_and_transforms(self):
        plain = cycles_materials.CyclesMaterial(params={})
        shapes = cycles_render.displaced_shapes(FakeCmds(), {"MapSG": self.displaced(), "PlainSG": plain})
        # The NURBS surface is skipped without listing the whole scene (cmds.ls([])).
        self.assertEqual(shapes, {"uuid|Plane|PlaneShape", "uuid|Box|BoxShape", "uuid|Grp|GrpShape"})

    def test_a_displaced_shading_group_without_members(self):
        self.assertEqual(cycles_render.displaced_shapes(FakeCmds(), {"EmptySG": self.displaced()}), set())

    def test_no_displaced_material(self):
        self.assertEqual(cycles_render.displaced_shapes(FakeCmds(), {}), set())


def _shape_cmds(attrs):
    return types.SimpleNamespace(
        attributeQuery=lambda attr, node, exists=True: attr in attrs,
        getAttr=lambda plug: attrs[plug.split(".", 1)[1]],
    )


class ArnoldSubdivisionTests(unittest.TestCase):
    """MtoA's aiSubdivType none:catclark:linear and aiSubdivIterations, as Arnold renders them."""

    def test_none_or_no_mtoa_leaves_silicas_rules(self):
        for attrs in ({}, {"aiSubdivType": 0, "aiSubdivIterations": 3}):
            self.assertIsNone(cycles_render.arnold_subdivision(_shape_cmds(attrs), "|P|PShape"))

    def test_catclark_and_linear_with_their_iterations(self):
        for kind, scheme in ((1, "catmullClark"), (2, "bilinear")):
            for iterations in (0, 1, 3):
                got = cycles_render.arnold_subdivision(
                    _shape_cmds({"aiSubdivType": kind, "aiSubdivIterations": iterations}), "|P|PShape")
                self.assertEqual(got, (scheme, iterations))

    def test_adaptive_and_uv_smoothing_are_named(self):
        # Supported aiSubdivUvSmoothing values (0..3) are forwarded to USD/Cycles with no warning;
        # aiSubdivPixelError > 0 and unknown aiSubdivUvSmoothing values still warn.
        for mode in (0, 1, 2, 3):
            self.assertEqual(cycles_render.arnold_subdivision_warnings(
                _shape_cmds({"aiSubdivPixelError": 0.0, "aiSubdivUvSmoothing": mode}), "|P|PShape", 2), [])
        attrs = {"aiSubdivPixelError": 0.5, "aiSubdivUvSmoothing": 3}
        notes = cycles_render.arnold_subdivision_warnings(_shape_cmds(attrs), "|P|PShape", 3)
        self.assertEqual(len(notes), 1)
        self.assertIn("aiSubdivPixelError 0.5", notes[0])
        self.assertIn("into 8", notes[0])
        unknown = cycles_render.arnold_subdivision_warnings(
            _shape_cmds({"aiSubdivPixelError": 0.0, "aiSubdivUvSmoothing": 9}), "|P|PShape", 2)
        self.assertEqual(len(unknown), 1)
        self.assertIn("'9'", unknown[0])


class ArnoldShapeDisplacementTests(unittest.TestCase):
    """MtoA's aiDispHeight / aiDispZeroValue / aiDispAutobump, as Arnold displaces (kick)."""

    def test_defaults_without_mtoa(self):
        self.assertEqual(cycles_render.arnold_shape_displacement(_shape_cmds({}), "|P|PShape"), (1.0, 0.0, False))

    def test_height_constants_fold_arnolds_formula(self):
        # ((map - m) * s - z) * h == (map - midlevel) * scale for every map value.
        disp = cycles_materials.DisplacementInput(texture=cycles_materials.TextureInput("/m.exr"), scale=0.5,
                                                  midlevel=0.2, shape_height=2.0, shape_zero=0.3)
        midlevel, scale = cycles_materials.height_constants(disp)
        for value in (0.0, 0.4, 1.0):
            self.assertAlmostEqual((value - midlevel) * scale, ((value - 0.2) * 0.5 - 0.3) * 2.0)
        # Shader scale 0: Arnold still moves the surface by -zero * height, a constant.
        disp.scale = 0.0
        self.assertAlmostEqual(cycles_materials.constant_height(disp), -0.6)
        midlevel, scale = cycles_materials.height_constants(disp)
        self.assertAlmostEqual((cycles_materials.constant_height(disp) - midlevel) * scale, (0.0 - 0.3) * 2.0)
        disp.scale = 0.5
        self.assertIsNone(cycles_materials.constant_height(disp))

    def apply(self, shape_attrs, vector=False, method="true"):
        cmds = FakeCmds()
        cmds.shape_attrs = shape_attrs
        material = cycles_materials.CyclesMaterial(params={})
        material.displacement = cycles_materials.DisplacementInput(
            texture=cycles_materials.TextureInput("/m.exr"), vector=vector, method=method)
        per_mesh, warnings = cycles_render.apply_arnold_shape_displacement(cmds, {"MapSG": material})
        return material.displacement, per_mesh, warnings

    MESHES = ("|Plane|PlaneShape", "|Box|BoxShape", "|Grp|GrpShape")  # MapSG's meshes

    def settings(self, *values):
        return {shape: {"aiDispHeight": h, "aiDispZeroValue": z, "aiDispAutobump": bump}
                for shape, (h, z, bump) in zip(self.MESHES, values)}

    def test_one_setting_on_all_meshes_is_folded_into_the_material(self):
        disp, per_mesh, warnings = self.apply(self.settings(*[(2.0, 0.3, False)] * 3))
        self.assertEqual((disp.shape_height, disp.shape_zero, disp.per_shape, disp.method), (2.0, 0.3, False, "true"))
        self.assertEqual((per_mesh, warnings), ([], []))

    def test_different_meshes_read_their_own(self):
        disp, per_mesh, _warnings = self.apply(self.settings((1.0, 0.0, False), (2.0, 0.0, False), (1.0, 0.1, False)))
        self.assertTrue(disp.per_shape)
        self.assertEqual(sorted(per_mesh), sorted([("|Plane|PlaneShape", 1.0, 0.0), ("|Box|BoxShape", 2.0, 0.0),
                                                   ("|Grp|GrpShape", 1.0, 0.1)]))

    def test_auto_bump_from_any_mesh_and_a_warning_when_they_differ(self):
        disp, _per_mesh, warnings = self.apply(self.settings(*[(1.0, 0.0, True)] * 3))
        self.assertEqual((disp.method, warnings), ("both", []))
        disp, _per_mesh, warnings = self.apply(self.settings((1.0, 0.0, True), (1.0, 0.0, False), (1.0, 0.0, False)))
        self.assertEqual(disp.method, "both")
        self.assertEqual(len(warnings), 1)
        self.assertIn("some of its meshes", warnings[0])

    def test_vector_maps_ignore_height_and_zero(self):
        disp, per_mesh, _warnings = self.apply(self.settings((2.0, 0.3, False), (3.0, 0.0, False), (1.0, 0.0, False)),
                                               vector=True)
        self.assertEqual((disp.shape_height, disp.shape_zero, disp.per_shape, per_mesh), (1.0, 0.0, False, []))


class SceneMaterialsTests(unittest.TestCase):
    """A displaced shading group whose surface Moldavite leaves to MayaUSD, or without a surface."""

    def cmds(self):
        connections = {"PreviewSG.surfaceShader": ["Preview.outColor"], "PreviewSG.displacementShader": ["Disp.displacement"],
                       "BareSG.surfaceShader": [], "BareSG.displacementShader": ["Disp.displacement"],
                       "QuietSG.surfaceShader": [], "QuietSG.displacementShader": []}
        return types.SimpleNamespace(
            ls=lambda type=None: ["PreviewSG", "BareSG", "QuietSG"],
            listConnections=lambda plug, **kwargs: connections[plug],
            nodeType=lambda node: {"Preview": "usdPreviewSurface", "Disp": "displacementShader"}[node],
            sets=lambda *_args, **_kwargs: ["|Cube"],
        )

    def test_displacement_that_cannot_be_carried_is_named(self):
        with mock.patch.object(cycles_materials, "read_material", lambda cmds, shader: None):
            materials, warnings = cycles_materials.scene_materials(self.cmds())
        self.assertEqual(materials, {})
        self.assertEqual(set(warnings), {"PreviewSG", "BareSG"})
        self.assertIn("UsdPreviewSurface", warnings["PreviewSG"][0])
        self.assertIn("no surface shader", warnings["BareSG"][0])


class LevelRuleTests(unittest.TestCase):
    def test_arnold_levels_above_four_pass_through(self):
        # subdivision_level caps the smooth preview at 4; displaced_level only raises to 2.
        self.assertEqual(cycles_render.displaced_level(7), 7)
        self.assertEqual(cycles_render.displaced_level(cycles_render.subdivision_level(2, 7)), 4)


class DriverPatchTests(unittest.TestCase):
    def test_hdcycles_sets_the_displacement_method(self):
        patch = (PROJECT / "spike" / "cycles" / "cycles-final-driver.patch").read_text()
        added = {line[1:].strip() for line in patch.splitlines() if line.startswith("+")}
        for code in ("static DisplacementMethod GetDisplacementMethod(HdMaterialNetworkSchema network)",
                     'TfToken("silica:displacement_method"));',
                     "_shader->set_displacement_method(method);",
                     "_shader->set_displacement_method(network ? GetDisplacementMethod(network) : DISPLACE_BUMP);",
                     "graph->compute_displacement_hash();",
                     "graph->displacement_hash = changed ? string() : savedHash;",
                     "if (mesh->get_subdivision_type() == Mesh::SUBDIVISION_NONE ||",
                     "mesh->tag_subd_dicing_rate_modified();",
                     'if (TfStringStartsWith(paramName.GetString(), "silica:")) {'):
            self.assertTrue(code in added, f"cycles-final-driver.patch does not add: {code}")


if __name__ == "__main__":
    unittest.main()
