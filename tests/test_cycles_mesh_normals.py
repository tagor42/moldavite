"""Mesh normals and subdivision for silica-cycles-render without Maya or USD: the smooth mesh preview rule, the stage
edit that makes smooth-preview meshes Catmull-Clark (_author_subdivision) and the MayaUSD export
option that writes Maya's normals (export_stage).

tests/verify_cycles_mesh_normals.py renders them in Maya.
"""

import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
import cycles_render  # noqa: E402

LEVEL = cycles_render.SUBDIVISION_LEVEL_PRIMVAR
UNIFORM = cycles_render.SUBDIVISION_UNIFORM_PRIMVAR


class SubdivisionRuleTests(unittest.TestCase):
    def test_polygon_mesh_unless_the_smooth_preview_is_on(self):
        for display_smooth in (0, 0.0, 0.5, None, False):
            self.assertEqual(cycles_render.subdivision_level(display_smooth, 2), 0, display_smooth)
        # displaySmoothMesh 1 (cage + smooth) and 2 (smooth) both render smooth.
        self.assertEqual(cycles_render.subdivision_level(1, 2), 2)
        self.assertEqual(cycles_render.subdivision_level(2, 2), 2)

    def test_levels_follow_maya_smooth_mesh_preview(self):
        # Expect at least two segments per edge and cap the preview level at four.
        # the segments per edge; Cycles splits every edge into 2**level.
        for smooth_level in range(0, 8):
            expected_segments = max(2.0, float(2 ** min(4, max(1, int(smooth_level)))))
            self.assertEqual(2 ** cycles_render.subdivision_level(2, smooth_level), expected_segments, smooth_level)
        self.assertEqual(cycles_render.subdivision_level(2, 2.7), 2)  # Maya's int attribute read as a float
        self.assertEqual(cycles_render.subdivision_level(2, None), 2)  # Maya's default smoothLevel

    def test_driver_reads_the_primvar_and_face_varying_normals(self):
        # The patch that builds silica-cycles-render's hdCycles (spike/cycles) reads the level primvar
        # and turns face-varying normals into Cycles corner normals.
        patch = (PROJECT / "spike" / "cycles" / "cycles-final-driver.patch").read_text()
        self.assertTrue(f'"{LEVEL}"' in patch, f"{LEVEL} is not read by hdCycles (cycles-final-driver.patch)")
        self.assertTrue("ATTR_STD_CORNER_NORMAL" in patch, "hdCycles ignores face-varying normals")


# ---------------------------------------------------------------------------
# Stand-ins for pxr, the stage and maya.cmds
# ---------------------------------------------------------------------------

class FakeAttr:
    def __init__(self, store, name):
        self.store, self.name = store, name

    def Set(self, value):
        self.store[self.name] = value

    def GetNumTimeSamples(self):
        return 0


class FakePrim:
    def __init__(self, path, kind="Mesh", holes=()):
        self.path, self.kind, self.holes = path, kind, list(holes)
        self.properties = {"normals": "faceVarying normals", "points": "points"}
        self.primvars = {}
        self.topology = {}

    def IsA(self, kind):
        return self.kind == ("Mesh" if kind is FakeMesh else kind)

    def RemoveProperty(self, name):
        return self.properties.pop(name, None) is not None

    def GetChild(self, name):
        return None


class FakeMesh:
    def __init__(self, prim):
        self.prim = prim

    def GetPrim(self):
        return self.prim

    def CreateSubdivisionSchemeAttr(self):
        return FakeAttr(self.prim.properties, "subdivisionScheme")

    def CreateInterpolateBoundaryAttr(self):
        return FakeAttr(self.prim.properties, "interpolateBoundary")

    def CreateFaceVaryingLinearInterpolationAttr(self):
        return FakeAttr(self.prim.properties, "faceVaryingLinearInterpolation")

    def CreateCreaseIndicesAttr(self):
        return FakeAttr(self.prim.properties, "creaseIndices")

    def CreateCreaseLengthsAttr(self):
        return FakeAttr(self.prim.properties, "creaseLengths")

    def CreateCreaseSharpnessesAttr(self):
        return FakeAttr(self.prim.properties, "creaseSharpnesses")

    def CreateCornerIndicesAttr(self):
        return FakeAttr(self.prim.properties, "cornerIndices")

    def CreateCornerSharpnessesAttr(self):
        return FakeAttr(self.prim.properties, "cornerSharpnesses")

    def GetHoleIndicesAttr(self):
        if "holes" in self.prim.topology:
            return self.prim.topology["holes"]
        return types.SimpleNamespace(Get=lambda: self.prim.holes or None, GetNumTimeSamples=lambda: 0)

    def GetFaceVertexCountsAttr(self):
        return self.prim.topology["counts"]

    def GetFaceVertexIndicesAttr(self):
        return self.prim.topology["indices"]


class FakePrimvarsAPI:
    def __init__(self, prim):
        self.prim = prim

    def CreatePrimvar(self, name, type_name, interpolation):
        record = self.prim.primvars.setdefault(name, {"type": type_name, "interpolation": interpolation})
        return FakeAttr(record, "value")


class FakeStage:
    def __init__(self, *prims):
        self.prims = {p.path: p for p in prims}

    def GetPrimAtPath(self, path):
        return self.prims.get(path)


def fake_pxr():
    pxr = types.ModuleType("pxr")
    pxr.Sdf = types.SimpleNamespace(ValueTypeNames=types.SimpleNamespace(Int="int"))
    pxr.Vt = types.SimpleNamespace(IntArray=lambda v: list(v), FloatArray=lambda v: list(v))
    pxr.UsdGeom = types.SimpleNamespace(
        Mesh=FakeMesh,
        PrimvarsAPI=FakePrimvarsAPI,
        Tokens=types.SimpleNamespace(
            constant="constant", catmullClark="catmullClark", bilinear="bilinear",
            none="none", edgeOnly="edgeOnly", edgeAndCorner="edgeAndCorner",
            cornersOnly="cornersOnly", cornersPlus1="cornersPlus1", cornersPlus2="cornersPlus2",
            boundaries="boundaries", all="all",
        ),
    )
    return pxr


class SubdivisionAuthoringTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(sys.modules, {"pxr": fake_pxr()})
        patcher.start()
        self.addCleanup(patcher.stop)

    def author(self, displaced=(), query=None, get=None):
        """Maya meshes: Hard (no preview), Preview (displaySmoothMesh 1, level 1), Smooth (2, level 7),
        Holed (preview on, a polyHole face), Gone (preview on, not in the stage), Curve (a stage
        prim that is not a mesh) and Flat (no preview, a polyHole face). displaced: names of the
        meshes with a displaced material (their UUID is "uuid-<name>")."""
        attrs = {"Hard": (0, 2), "Preview": (1, 1), "Smooth": (2, 7), "Holed": (2, 2), "Gone": (2, 2),
                 "Curve": (2, 2), "Flat": (0, 2)}
        shapes = {name: f"|{name}|{name}Shape" for name in attrs}

        def ls(*nodes, **kwargs):
            if kwargs.get("uuid"):
                return [f"uuid-{node.split('|')[1]}" for node in nodes]
            return list(shapes.values()) if kwargs.get("type") == "mesh" else []

        cmds = types.SimpleNamespace(
            ls=ls, getAttr=get or (lambda plug: attrs[plug.split("|")[1]][plug.endswith(".smoothLevel")]),
            attributeQuery=query or (lambda attr, node, exists=True: False),  # no MtoA shape settings
        )
        prims = [FakePrim("/Hard"), FakePrim("/Preview"), FakePrim("/Smooth"), FakePrim("/Holed", holes=[3]),
                 FakePrim("/Curve", "BasisCurves"), FakePrim("/Flat", holes=[1])]
        stage = FakeStage(*prims)
        with mock.patch.object(cycles_render, "_usd_path_of", lambda _cmds, s: "/" + s.split("|")[1]):
            count, warnings = cycles_render._author_subdivision(cmds, stage, None,
                                                                {f"uuid-{name}" for name in displaced})
        return count, stage.prims, warnings

    def test_smooth_preview_meshes_become_catmull_clark_without_normals(self):
        count, prims, warnings = self.author()
        self.assertEqual(count, 3)
        self.assertEqual(warnings, [])
        for path, level in (("/Preview", 1), ("/Smooth", 4), ("/Holed", 2)):
            prim = prims[path]
            self.assertEqual(prim.properties, {
                "points": "points", "subdivisionScheme": "catmullClark",
                "interpolateBoundary": "edgeAndCorner",
                "faceVaryingLinearInterpolation": "cornersPlus1",
            }, path)
            self.assertEqual(prim.primvars, {
                LEVEL: {"type": "int", "interpolation": "constant", "value": level},
                UNIFORM: {"type": "int", "interpolation": "constant", "value": 1},
            })

    def test_displaced_meshes_get_at_least_four_segments(self):
        # A displaced mesh gets at least four segments per edge, so
        # Cycles level 2 at least; a polygon mesh keeps its shape (bilinear).
        # Holed meshes now subdivide cleanly without falling back to polygons.
        count, prims, warnings = self.author(displaced=("Hard", "Preview", "Smooth", "Flat", "Holed"))
        self.assertEqual(count, 5)
        self.assertEqual(warnings, [])
        expected = {
            "/Hard": ("bilinear", 2), "/Flat": ("bilinear", 2),
            "/Preview": ("catmullClark", 2), "/Smooth": ("catmullClark", 4), "/Holed": ("catmullClark", 2),
        }
        for path, (scheme, level) in expected.items():
            prim = prims[path]
            if scheme == "catmullClark":
                self.assertEqual(prim.properties, {
                    "points": "points", "subdivisionScheme": scheme,
                    "interpolateBoundary": "edgeAndCorner",
                    "faceVaryingLinearInterpolation": "cornersPlus1",
                }, path)
            else:
                self.assertEqual(prim.properties, {"points": "points", "subdivisionScheme": scheme}, path)
            self.assertEqual(prim.primvars[LEVEL]["value"], level, path)
            self.assertNotIn(UNIFORM, prim.primvars, path)

    def test_arnolds_subdivision_replaces_silicas_rules(self):
        # MtoA's aiSubdivType / aiSubdivIterations win over the smooth preview and displacement
        # rules, as Arnold renders them; iterations 0 keeps the polygons.
        settings = {"Hard": (2, 3), "Preview": (1, 1), "Smooth": (2, 0), "Flat": (1, 2)}

        def query(attr, node, exists=True):
            return node.split("|")[1] in settings and attr in ("aiSubdivType", "aiSubdivIterations")

        def get(plug):
            name, attr = plug.split("|")[1], plug.rsplit(".", 1)[1]
            if attr in ("aiSubdivType", "aiSubdivIterations"):
                return settings[name][attr == "aiSubdivIterations"]
            return {"Hard": (0, 2), "Preview": (1, 1), "Smooth": (2, 7), "Holed": (2, 2), "Gone": (2, 2),
                    "Curve": (2, 2), "Flat": (0, 2)}[name][attr == "smoothLevel"]

        count, prims, warnings = self.author(displaced=("Preview",), query=query, get=get)
        expected = {"/Hard": ("bilinear", 3), "/Preview": ("catmullClark", 1), "/Flat": ("catmullClark", 2),
                    "/Holed": ("catmullClark", 2)}
        for path, (scheme, level) in expected.items():
            self.assertEqual(prims[path].properties.get("subdivisionScheme"), scheme, path)
            self.assertEqual(prims[path].primvars[LEVEL]["value"], level, path)
        for path in ("/Hard", "/Preview", "/Flat"):
            self.assertNotIn(UNIFORM, prims[path].primvars, path)
        self.assertEqual(prims["/Holed"].primvars[UNIFORM]["value"], 1)
        self.assertNotIn("subdivisionScheme", prims["/Smooth"].properties)  # iterations 0
        self.assertEqual(warnings, [])
        self.assertEqual(count, 4)

    def test_arnolds_adaptive_subdivision_on_an_instanced_mesh_is_named_once(self):
        # Two instance paths of one mesh node (one UUID): one warning.
        paths = ["|A|InstShape", "|B|InstShape"]
        attrs = {"displaySmoothMesh": 0, "smoothLevel": 2, "aiSubdivType": 1, "aiSubdivIterations": 2,
                 "aiSubdivPixelError": 0.3}
        cmds = types.SimpleNamespace(
            ls=lambda *nodes, **kwargs: ["uuid-Inst"] if kwargs.get("uuid") else paths,
            getAttr=lambda plug: attrs[plug.split(".")[-1]],
            attributeQuery=lambda attr, node, exists=True: attr in attrs,
        )
        stage = FakeStage(FakePrim("/A/InstShape"), FakePrim("/B/InstShape"))
        with mock.patch.object(cycles_render, "_usd_path_of", lambda _cmds, s: s.replace("|", "/")):
            count, warnings = cycles_render._author_subdivision(cmds, stage, None, set())
        self.assertEqual(count, 2)
        self.assertEqual(len(warnings), 1, warnings)
        self.assertIn("aiSubdivPixelError 0.3", warnings[0])

    def test_displaced_level_rule(self):
        self.assertEqual([cycles_render.displaced_level(level) for level in (0, None, 1, 2, 3, 4)], [2, 2, 2, 2, 3, 4])

    def test_polygon_meshes_keep_mayas_normals(self):
        _count, prims, warnings = self.author()
        for path in ("/Hard", "/Curve", "/Flat"):
            self.assertEqual(prims[path].properties, {"normals": "faceVarying normals", "points": "points"})
            self.assertEqual(prims[path].primvars, {})
        self.assertEqual(warnings, [])


class ExportOptionTests(unittest.TestCase):
    def export_options(self, **options):
        seen = {}

        class Stop(Exception):
            pass

        def export(**kwargs):
            seen.update(kwargs)
            raise Stop

        cmds = types.SimpleNamespace(
            loadPlugin=lambda *a, **k: None, objectType=lambda node, **kwargs: True,
            ls=lambda node, long=False: [f"|{node}|{node}Shape"], listRelatives=lambda *a, **k: ["|Cam"],
            mayaUSDExport=export, currentTime=lambda query=False: 12.125,
        )
        modules = {"pxr": types.SimpleNamespace(Usd=None, UsdGeom=None), "cycles_materials": types.ModuleType("cycles_materials"),
                   "maya_usd_lights": types.ModuleType("maya_usd_lights")}
        with TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, modules), self.assertRaises(Stop):
            cycles_render.export_stage(cmds, Path(tmp) / "stage.usd", camera="Cam", width=8, height=8, spp=1,
                                       **options)
        return seen

    def test_mayausd_writes_polygon_meshes_with_normals(self):
        """export_stage asks MayaUSD for subdivisionScheme none, the only scheme it writes normals for."""
        seen = self.export_options()
        self.assertEqual(seen.get("defaultMeshScheme"), "none")
        for option in ("frameRange", "frameStride", "frameSample"):
            self.assertNotIn(option, seen)

    def test_mayausd_uses_a_top_level_material_scope_and_writes_defaults(self):
        seen = self.export_options()
        self.assertEqual(seen["materialsScopeName"], "Materials")
        self.assertFalse(seen["legacyMaterialScope"])
        self.assertEqual(seen["defaultPrim"], "None")
        self.assertTrue(seen["writeDefaults"])

    def test_motion_blur_exports_the_shutters_start_middle_and_end(self):
        self.assertEqual(self.export_options(shutter=0.5)["frameSample"], [0.0, 0.25, 0.5])
        for position, samples in (("start", [0.0, 0.25, 0.5]), ("center", [-0.25, 0.0, 0.25]),
                                  ("end", [-0.5, -0.25, 0.0])):
            with self.subTest(position=position):
                offset, shutter = cycles_render.motion_window(
                    {"enable_motion_blur": True, "shutter": 0.5, "shutter_position": position})
                seen = self.export_options(shutter=shutter, shutter_offset=offset)
                self.assertEqual(seen["frameRange"], (12.125, 12.125))
                self.assertEqual(seen["frameSample"], samples)
                self.assertNotIn("frameStride", seen)

    def test_a_one_frame_shutter_anchors_its_samples_with_a_wider_stride(self):
        # MayaUSD warns when a sample offset reaches the stride (it still writes the sample): Start and End at
        # shutter 1.0 sample one frame away; Center does not reach it.
        for position, samples, stride in (("start", [0.0, 0.5, 1.0], 2.0), ("center", [-0.5, 0.0, 0.5], None),
                                          ("end", [-1.0, -0.5, 0.0], 2.0)):
            with self.subTest(position=position):
                offset, shutter = cycles_render.motion_window(
                    {"enable_motion_blur": True, "shutter": 1.0, "shutter_position": position})
                seen = self.export_options(shutter=shutter, shutter_offset=offset)
                self.assertEqual(seen["frameSample"], samples)
                self.assertEqual(seen.get("frameStride"), stride)

    def test_motion_vectors_export_one_sample_at_each_of_three_frames(self):
        seen = self.export_options(motion_pass=True)
        self.assertEqual(seen["frameRange"], (12.125, 12.125))
        self.assertEqual(seen["frameSample"], [-1.0, 0.0, 1.0])
        self.assertEqual(seen["frameStride"], 2.0)


class StaticValueTests(unittest.TestCase):
    def test_silicas_values_replace_mayausds_time_samples(self):
        calls = []

        class Attr:
            def __init__(self, samples):
                self.samples = samples

            def GetNumTimeSamples(self):
                return self.samples

            def Clear(self):
                calls.append("clear")

            def Set(self, value):
                calls.append(("set", value))

        cycles_render._set_static(Attr(3), 1.5)
        cycles_render._set_static(Attr(0), 2.5)
        self.assertEqual(calls, ["clear", ("set", 1.5), ("set", 2.5)])


class MeshMaterialBindingTests(unittest.TestCase):
    def setUp(self):
        self.pxr = fake_pxr()

        class FakePath(str):
            def AppendChild(self, name):
                return FakePath(f"{self}/{name}")

        class FakeTimeCode(float):
            @staticmethod
            def Default():
                return None

        self.pxr.Sdf.Path = FakePath
        self.pxr.Usd = types.SimpleNamespace(TimeCode=FakeTimeCode, ResolveInfoSourceDefault="default")
        self.pxr.UsdGeom.Tokens.partition = "partition"
        self.pxr.UsdGeom.Tokens.nonOverlapping = "nonOverlapping"
        self.pxr.UsdGeom.Scope = mock.Mock()
        self.binding = mock.Mock()
        self.previous = mock.Mock()
        self.binding.GetMaterialBindSubsets.return_value = [self.previous]
        self.previous.GetPath.return_value = "/Character/StaleSubset"
        self.mesh = FakePrim("/Character")
        self.stage = FakeStage(self.mesh)
        self.stage.RemovePrim = mock.Mock()
        self.material = mock.Mock()
        self.material.Get.side_effect = lambda _stage, path: None if path.endswith("/HeadSG") else path
        self.material.Define.side_effect = lambda _stage, path: path
        self.subsets = {}

        def create_subset(name, indices):
            subset = mock.Mock()
            subset.GetPrim.return_value = subset
            self.subsets[name] = (indices, subset)
            return subset

        self.binding.CreateMaterialBindSubset.side_effect = create_subset
        self.pxr.UsdShade = types.SimpleNamespace(Material=self.material, MaterialBindingAPI=mock.Mock())
        self.pxr.UsdShade.MaterialBindingAPI.Apply.side_effect = (
            lambda prim: self.binding if prim is self.mesh else prim)
        self.shape = "|Character|DeformedShape"
        self.fn = mock.Mock()
        self.faces = [0, 1, 2, 3, 1]
        self.counts = [3, 4, 3, 3, 4]
        self.indices = list(range(sum(self.counts)))
        self.fn.getVertices.return_value = self.counts, self.indices

        def maya_mesh(dag):
            self.assertIs(dag, self.dag)
            return self.fn

        self.fn.getConnectedShaders.return_value = ["HeadSG", "SuitSG", "HandSG", "ShoeSG"], self.faces
        self.dag = types.SimpleNamespace(instanceNumber=lambda: 3)
        self.selection = mock.Mock()
        self.selection.getDagPath.return_value = self.dag
        om = types.ModuleType("maya.api.OpenMaya")
        om.MSelectionList = lambda: self.selection
        om.MFnMesh = maya_mesh
        om.MFnDependencyNode = lambda group: types.SimpleNamespace(name=lambda: group)
        modules = {"pxr": self.pxr, "maya": types.ModuleType("maya"), "maya.api": types.ModuleType("maya.api"),
                   "maya.api.OpenMaya": om}
        modules["maya"].api = modules["maya.api"]
        modules["maya.api"].OpenMaya = om
        self.enterContext(mock.patch.dict(sys.modules, modules))
        self.enterContext(mock.patch.dict(cycles_render.os.environ, {"MAYAUSD_MATERIALS_SCOPE_NAME": ""}))
        self.enterContext(mock.patch.object(cycles_render, "_usd_path_of", return_value=self.mesh.path))
        self.cmds = types.SimpleNamespace(ls=mock.Mock(return_value=[self.shape]))

    def attr(self, value=None, samples=None):
        attr = mock.Mock()
        samples = samples or {}
        values = {None: value, **samples}
        attr.Get.side_effect = lambda time=None: values.get(time, values[None])
        attr.Set.side_effect = lambda val, time=None: values.__setitem__(time, val)
        attr.GetNumTimeSamples.return_value = len(samples)
        attr.GetTimeSamples.return_value = list(samples)
        attr.GetResolveInfo.return_value.GetSource.return_value = "fallback" if value is None else "default"
        return attr

    def author(self, time=None):
        self.assertEqual(cycles_render._author_mesh_material_bindings(
            self.cmds, self.stage, {"HeadSG": {}}, time), [])
        self.cmds.ls.assert_called_once_with(type="mesh", long=True, allPaths=True, noIntermediate=True)
        self.selection.add.assert_called_once_with(self.shape)
        self.fn.getConnectedShaders.assert_called_once_with(3)

    def test_four_groups_replace_an_incorrect_whole_mesh_binding(self):
        self.binding.GetMaterialBindSubsets.return_value = []
        self.mesh.topology = {"counts": self.attr(self.counts), "indices": self.attr(self.indices)}
        self.author()
        self.binding.UnbindDirectBinding.assert_called_once_with()
        self.binding.SetMaterialBindSubsetsFamilyType.assert_called_once_with("partition")
        self.material.Define.assert_called_once_with(self.stage, "/Materials/HeadSG")
        self.assertEqual({name: data[0] for name, data in self.subsets.items()},
                         {"material_0": [0], "material_1": [1, 4], "material_2": [2], "material_3": [3]})
        for index, group in enumerate(("Head", "Suit", "Hand", "Shoe")):
            self.subsets[f"material_{index}"][1].Bind.assert_called_once_with(f"/Materials/{group}SG")

    def test_sampled_skinned_topology_gets_defaults_and_subsets_follow_face_order(self):
        # Reorder polygons and reverse the winding at the second sample.
        shuffled = self.indices[7:10][::-1] + self.indices[:7] + self.indices[10:]
        self.mesh.topology = {
            "counts": self.attr(samples={10: self.counts, 10.5: [3, 3, 4, 3, 4]}),
            "indices": self.attr(samples={10: self.indices, 10.5: shuffled}),
            "holes": self.attr(samples={10: [0], 10.5: [1]}),
        }
        self.author(10)
        self.stage.RemovePrim.assert_called_once_with("/Character/StaleSubset")
        for name, expected in (("counts", self.counts), ("indices", self.indices), ("holes", [0])):
            self.mesh.topology[name].Set.assert_called_once_with(expected)
            self.assertEqual(self.mesh.topology[name].GetNumTimeSamples(), 2)
        self.assertEqual(self.mesh.topology["indices"].Get(10.5), shuffled)
        indices, subset = self.subsets["material_2"]
        self.assertEqual(indices, [2])
        self.assertEqual(subset.GetIndicesAttr().Set.call_args_list, [mock.call([2], 10), mock.call([0], 10.5)])

    def test_single_material_keeps_its_existing_binding(self):
        self.fn.getConnectedShaders.return_value = ["SuitSG"], [0] * len(self.faces)
        self.mesh.topology = {"counts": self.attr(self.counts), "indices": self.attr(self.indices)}
        self.author()
        self.pxr.UsdShade.MaterialBindingAPI.Apply.assert_not_called()
        self.stage.RemovePrim.assert_not_called()

    def test_faces_without_assignments_are_left_outside_the_material_subsets(self):
        self.faces[-1] = -1
        self.mesh.topology = {"counts": self.attr(self.counts), "indices": self.attr(self.indices)}
        self.author()
        self.binding.SetMaterialBindSubsetsFamilyType.assert_called_once_with("nonOverlapping")
        self.assertEqual([face for members, _ in self.subsets.values() for face in members], [0, 1, 2, 3])

    def test_unmatched_topology_keeps_the_existing_bindings_and_reports_it(self):
        self.mesh.topology = {"counts": self.attr(self.counts),
                              "indices": self.attr([*self.indices[:-1], 20])}
        warnings = cycles_render._author_mesh_material_bindings(self.cmds, self.stage, {})
        self.assertIn("could not match USD faces to Maya polygons", warnings[0])
        self.pxr.UsdShade.MaterialBindingAPI.Apply.assert_not_called()
        self.stage.RemovePrim.assert_not_called()

    def test_triangulated_faces_use_their_sources_shading_group(self):
        self.fn.getTriangles.return_value = [2, 1], [0, 1, 2, 0, 2, 3, 4, 5, 6]
        self.assertEqual(cycles_render._usd_face_assignments(
            self.fn, [0, 1], ([4, 3], list(range(7))), ([3, 3, 3], [4, 5, 6, 0, 3, 2, 0, 1, 2])),
            [1, 0, 0])


class CreaseTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(sys.modules, {"pxr": fake_pxr()})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_usd_creases_edges_only(self):
        self.assertEqual(
            cycles_render.usd_creases([(0, 1), (2, 3)], [2.0, 10.0], [], []),
            ([0, 1, 2, 3], [2, 2], [2.0, 10.0], [], []),
        )

    def test_usd_creases_corners_only(self):
        self.assertEqual(
            cycles_render.usd_creases([], [], [4, 7], [3.0, 0.5]),
            ([], [], [], [4, 7], [3.0, 0.5]),
        )

    def test_usd_creases_both(self):
        self.assertEqual(
            cycles_render.usd_creases([(1, 2)], [4.0], [5], [3.0]),
            ([1, 2], [2], [4.0], [5], [3.0]),
        )

    def test_usd_creases_empty(self):
        self.assertEqual(cycles_render.usd_creases([], [], [], []), ([], [], [], [], []))

    def test_usd_creases_drops_zero_negative_and_nan(self):
        self.assertEqual(
            cycles_render.usd_creases(
                [(0, 1), (1, 2), (2, 3), (3, 0)],
                [0.0, -1.0, float("nan"), 2.5],
                [0, 1, 2, 3],
                [0.0, -0.5, float("nan"), 3.0],
            ),
            ([3, 0], [2], [2.5], [3], [3.0]),
        )

    def _run_author(self, meshes, creases_by_shape, displaced=frozenset()):
        """meshes: {name: (displaySmoothMesh, smoothLevel, aiSubdivType, aiSubdivIterations)}."""
        shapes = {name: f"|{name}|{name}Shape" for name in meshes}

        def ls(*nodes, **kwargs):
            if kwargs.get("uuid"):
                return [f"uuid-{node.split('|')[1]}" for node in nodes]
            return list(shapes.values()) if kwargs.get("type") == "mesh" else []

        def query(attr, node, exists=True):
            name = node.split("|")[1]
            return meshes[name][2] is not None and attr in ("aiSubdivType", "aiSubdivIterations")

        def get(plug):
            name, attr = plug.split("|")[1], plug.rsplit(".", 1)[1]
            disp_smooth, smooth_lvl, ai_type, ai_iter = meshes[name]
            return {"displaySmoothMesh": disp_smooth, "smoothLevel": smooth_lvl,
                    "aiSubdivType": ai_type, "aiSubdivIterations": ai_iter}[attr]

        cmds = types.SimpleNamespace(ls=ls, getAttr=get, attributeQuery=query)
        stage = FakeStage(*(FakePrim(f"/{name}") for name in meshes))
        empty = ([], [], [], [], [])
        with mock.patch.object(cycles_render, "_usd_path_of", lambda _cmds, s: "/" + s.split("|")[1]), \
                mock.patch.object(cycles_render, "mesh_creases",
                                  side_effect=lambda s: creases_by_shape.get(s, empty)) as reader:
            count, warnings = cycles_render._author_subdivision(
                cmds, stage, None, {f"uuid-{name}" for name in displaced})
        return count, stage.prims, warnings, reader

    def test_catmull_clark_authors_edges_and_corners_without_warnings(self):
        creases = {
            "|Both|BothShape": ([0, 1, 2, 3], [2, 2], [2.0, 4.0], [5], [3.0]),
            "|CornerOnly|CornerOnlyShape": ([], [], [], [7], [3.0]),
            "|EdgeOnly|EdgeOnlyShape": ([1, 2], [2], [0.5], [], []),
        }
        meshes = {
            "Both": (0, 2, 1, 2),       # MtoA catclark
            "CornerOnly": (2, 2, None, None),  # smooth preview
            "EdgeOnly": (0, 2, 1, 3),   # MtoA catclark
        }
        count, prims, warnings, _reader = self._run_author(meshes, creases)
        self.assertEqual(count, 3)
        self.assertEqual(warnings, [])
        self.assertEqual(prims["/Both"].properties, {
            "points": "points", "subdivisionScheme": "catmullClark",
            "interpolateBoundary": "edgeAndCorner", "faceVaryingLinearInterpolation": "cornersPlus1",
            # Level 2: sharpness above it is written infinite (uniform_level_sharpness).
            "creaseIndices": [0, 1, 2, 3], "creaseLengths": [2, 2], "creaseSharpnesses": [2.0, 10.0],
            "cornerIndices": [5], "cornerSharpnesses": [10.0],
        })
        self.assertEqual(prims["/CornerOnly"].properties, {
            "points": "points", "subdivisionScheme": "catmullClark",
            "interpolateBoundary": "edgeAndCorner", "faceVaryingLinearInterpolation": "cornersPlus1",
            "cornerIndices": [7], "cornerSharpnesses": [10.0],
        })
        self.assertEqual(prims["/CornerOnly"].primvars[UNIFORM], {"type": "int", "interpolation": "constant", "value": 1})
        self.assertEqual(prims["/EdgeOnly"].properties, {
            "points": "points", "subdivisionScheme": "catmullClark",
            "interpolateBoundary": "edgeAndCorner", "faceVaryingLinearInterpolation": "cornersPlus1",
            "creaseIndices": [1, 2], "creaseLengths": [2], "creaseSharpnesses": [0.5],
        })
        self.assertNotIn(UNIFORM, prims["/Both"].primvars)
        self.assertNotIn(UNIFORM, prims["/EdgeOnly"].primvars)

    def test_sharpness_above_the_level_is_infinite(self):
        self.assertEqual(cycles_render.uniform_level_sharpness([0.5, 1.0, 2.0, 2.5, 4.0], 2), [0.5, 1.0, 2.0, 10.0, 10.0])
        self.assertEqual(cycles_render.uniform_level_sharpness([0.5, 3.0], 0), [0.5, 3.0])

    def test_bilinear_and_polygon_meshes_get_no_creases_and_no_warnings(self):
        creases = {
            "|Bilinear|BilinearShape": ([0, 1], [2], [2.0], [0], [3.0]),
            "|DisplacedPoly|DisplacedPolyShape": ([0, 1], [2], [2.0], [0], [3.0]),
            "|Polygon|PolygonShape": ([0, 1], [2], [2.0], [0], [3.0]),
            "|ZeroIter|ZeroIterShape": ([0, 1], [2], [2.0], [0], [3.0]),
        }
        meshes = {
            "Bilinear": (0, 2, 2, 2),          # MtoA linear -> bilinear
            "DisplacedPoly": (0, 2, None, None),  # displaced without preview -> bilinear
            "Polygon": (0, 2, None, None),     # level 0 polygon
            "ZeroIter": (0, 2, 1, 0),          # MtoA catclark with 0 iterations -> polygon
        }
        count, prims, warnings, reader = self._run_author(meshes, creases, displaced={"DisplacedPoly"})
        self.assertEqual(count, 2)
        self.assertEqual(warnings, [])
        reader.assert_not_called()
        for name in ("Bilinear", "DisplacedPoly"):
            self.assertEqual(prims[f"/{name}"].properties,
                             {"points": "points", "subdivisionScheme": "bilinear"}, name)
        for name in ("Polygon", "ZeroIter"):
            self.assertEqual(prims[f"/{name}"].properties,
                             {"normals": "faceVarying normals", "points": "points"}, name)


class SubdivisionRulesMappingTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(sys.modules, {"pxr": fake_pxr()})
        patcher.start()
        self.addCleanup(patcher.stop)

    def _shape_cmds(self, attrs):
        return types.SimpleNamespace(
            attributeQuery=lambda attr, node, exists=True: attr in attrs,
            getAttr=lambda plug: attrs[plug.rsplit(".", 1)[1]],
        )

    def test_boundary_rule_maps_osd_vert_boundary_and_arnold_default(self):
        for raw, expected in ((0, "none"), (1, "edgeAndCorner"), (2, "edgeOnly")):
            self.assertEqual(
                cycles_render.subdivision_boundary_rule(self._shape_cmds({"osdVertBoundary": raw}), "|M|MShape"),
                expected,
            )
            # Arnold polymesh has no vertex boundary rule; always edgeAndCorner.
            self.assertEqual(
                cycles_render.subdivision_boundary_rule(
                    self._shape_cmds({"osdVertBoundary": raw}), "|M|MShape", arnold=True,
                ),
                "edgeAndCorner",
            )
        # Missing or unknown attribute falls back to edgeAndCorner.
        self.assertEqual(cycles_render.subdivision_boundary_rule(self._shape_cmds({}), "|M|MShape"), "edgeAndCorner")
        self.assertEqual(
            cycles_render.subdivision_boundary_rule(self._shape_cmds({"osdVertBoundary": 99}), "|M|MShape"),
            "edgeAndCorner",
        )

    def test_fvar_rule_maps_arnold_uv_smoothing_and_maya_osd_fvar_boundary(self):
        for raw, expected in ((0, "cornersPlus1"), (1, "boundaries"), (2, "all"), (3, "none")):
            self.assertEqual(
                cycles_render.subdivision_fvar_rule(
                    self._shape_cmds({"aiSubdivUvSmoothing": raw}), "|M|MShape", arnold=True,
                ),
                expected,
            )
        # Arnold default when attribute is absent: pin_corners -> cornersPlus1.
        self.assertEqual(
            cycles_render.subdivision_fvar_rule(self._shape_cmds({}), "|M|MShape", arnold=True),
            "cornersPlus1",
        )
        # Smooth preview maps Maya's osdFvarBoundary (and osdFvarPropagateCorners for mode 1).
        for raw, expected in ((0, "all"), (1, "cornersPlus1"), (2, "none"), (3, "boundaries")):
            self.assertEqual(
                cycles_render.subdivision_fvar_rule(
                    self._shape_cmds({"osdFvarBoundary": raw}), "|M|MShape", arnold=False,
                ),
                expected,
            )
        self.assertEqual(
            cycles_render.subdivision_fvar_rule(
                self._shape_cmds({"osdFvarBoundary": 1, "osdFvarPropagateCorners": True}), "|M|MShape", arnold=False,
            ),
            "cornersPlus2",
        )
        self.assertEqual(
            cycles_render.subdivision_fvar_rule(
                self._shape_cmds({"osdFvarBoundary": 2, "osdFvarPropagateCorners": True}), "|M|MShape", arnold=False,
            ),
            "none",
        )
        # Missing attribute falls back to Maya's default cornersPlus1.
        self.assertEqual(cycles_render.subdivision_fvar_rule(self._shape_cmds({}), "|M|MShape"), "cornersPlus1")

    def test_author_subdivision_writes_boundary_and_fvar_rules_and_keeps_holes(self):
        mesh_attrs = {
            "SmoothEdgeOnly": {"displaySmoothMesh": 2, "smoothLevel": 2, "osdVertBoundary": 2,
                               "osdFvarBoundary": 3},
            "SmoothPropagate": {"displaySmoothMesh": 2, "smoothLevel": 2, "osdVertBoundary": 0,
                                "osdFvarBoundary": 1, "osdFvarPropagateCorners": True},
            "ArnoldSmoothUV": {"displaySmoothMesh": 0, "smoothLevel": 2, "aiSubdivType": 1,
                               "aiSubdivIterations": 2, "aiSubdivUvSmoothing": 3, "osdVertBoundary": 2},
            "ArnoldBorders": {"displaySmoothMesh": 0, "smoothLevel": 2, "aiSubdivType": 1,
                              "aiSubdivIterations": 2, "aiSubdivUvSmoothing": 1},
            "HoledArnold": {"displaySmoothMesh": 0, "smoothLevel": 2, "aiSubdivType": 1,
                            "aiSubdivIterations": 2, "aiSubdivUvSmoothing": 2},
        }
        shapes = {name: f"|{name}|{name}Shape" for name in mesh_attrs}

        def ls(*nodes, **kwargs):
            if kwargs.get("uuid"):
                return [f"uuid-{node.split('|')[1]}" for node in nodes]
            return list(shapes.values()) if kwargs.get("type") == "mesh" else []

        def query(attr, node, exists=True):
            return attr in mesh_attrs[node.split("|")[1]]

        def get(plug):
            name, attr = plug.split("|")[1], plug.rsplit(".", 1)[1]
            return mesh_attrs[name][attr]

        cmds = types.SimpleNamespace(ls=ls, getAttr=get, attributeQuery=query)
        prims = [
            FakePrim("/SmoothEdgeOnly"), FakePrim("/SmoothPropagate"),
            FakePrim("/ArnoldSmoothUV"), FakePrim("/ArnoldBorders"),
            FakePrim("/HoledArnold", holes=[4]),
        ]
        stage = FakeStage(*prims)
        with mock.patch.object(cycles_render, "_usd_path_of", lambda _cmds, s: "/" + s.split("|")[1]), \
                mock.patch.object(cycles_render, "mesh_creases", return_value=([], [], [], [], [])):
            count, warnings = cycles_render._author_subdivision(cmds, stage, None, set())
        self.assertEqual(count, 5)
        self.assertEqual(warnings, [])
        self.assertEqual(stage.prims["/SmoothEdgeOnly"].properties["interpolateBoundary"], "edgeOnly")
        self.assertEqual(stage.prims["/SmoothEdgeOnly"].properties["faceVaryingLinearInterpolation"], "boundaries")
        self.assertEqual(stage.prims["/SmoothPropagate"].properties["interpolateBoundary"], "none")
        self.assertEqual(stage.prims["/SmoothPropagate"].properties["faceVaryingLinearInterpolation"], "cornersPlus2")
        # Arnold ignores Maya's osdVertBoundary (edgeOnly) and uses edgeAndCorner + aiSubdivUvSmoothing.
        self.assertEqual(stage.prims["/ArnoldSmoothUV"].properties["interpolateBoundary"], "edgeAndCorner")
        self.assertEqual(stage.prims["/ArnoldSmoothUV"].properties["faceVaryingLinearInterpolation"], "none")
        self.assertEqual(stage.prims["/ArnoldBorders"].properties["faceVaryingLinearInterpolation"], "boundaries")
        # Holed Arnold mesh subdivides cleanly and keeps its holes.
        self.assertEqual(stage.prims["/HoledArnold"].properties["subdivisionScheme"], "catmullClark")
        self.assertEqual(stage.prims["/HoledArnold"].properties["faceVaryingLinearInterpolation"], "all")
        self.assertEqual(stage.prims["/HoledArnold"].holes, [4])


if __name__ == "__main__":
    unittest.main()
