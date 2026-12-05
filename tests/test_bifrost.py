"""Pure-Python unit tests for Bifrost export guard, USD/VDB authoring, and MtoA parity."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "maya_scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import arnold_reference
import cycles_bifrost
import cycles_render
import production_scene_check as psc

try:
    from pxr import Sdf, Usd, UsdGeom, UsdShade, UsdVol
    HAS_PXR = True
except ImportError:
    HAS_PXR = False


class OptionVars:
    def __init__(self, initial=None):
        self.values = {} if initial is None else {"BifrostExportPluginOptionVar": initial}

    def optionVar(self, *, exists=None, query=None, stringValue=None, remove=None):
        if exists is not None:
            return exists in self.values
        if query is not None:
            return self.values[query]
        if stringValue is not None:
            self.values[stringValue[0]] = stringValue[1]
        if remove is not None:
            del self.values[remove]


class FakeBifrostCmds:
    """Minimal Maya cmds fake for testing cycles_bifrost without a live Maya session."""

    def __init__(self, shapes, *, registered=None, ports=None, shading_groups=None,
                 node_types=None, attrs=None):
        self.shapes = list(shapes)
        self.registered = list(registered if registered is not None else ["bifrostGraphShape", "bifShape"])
        self.ports = ports or {}
        self.shading_groups = shading_groups or {}
        self.node_types = node_types or {}
        self.attrs = attrs or {}

    def allNodeTypes(self):
        return list(self.registered)

    def ls(self, *args, type=None, long=False, defaultNodes=False, **kwargs):
        if defaultNodes:
            return []
        if args:
            target = args[0]
            if isinstance(target, (list, tuple)):
                return list(target)
            return [target]
        if type is not None:
            types = (type,) if isinstance(type, str) else tuple(type)
            if "shadingEngine" in types:
                return sorted(set(self.shading_groups.values()))
            return [s for s in self.shapes if self.nodeType(s) in types]
        return list(self.shapes)

    def nodeType(self, node):
        if node in self.node_types:
            return self.node_types[node]
        if node in self.shading_groups.values():
            return "shadingEngine"
        if node in self.shapes:
            return "bifrostGraphShape"
        return "transform"

    def objectType(self, node, isAType=None):
        if isAType == "transform":
            return self.nodeType(node) == "transform"
        return self.nodeType(node) == isAType

    def listRelatives(self, node, shapes=False, children=False, noIntermediate=False, fullPath=False, **kwargs):
        prefix = node + "|"
        direct = [s for s in self.shapes if s.startswith(prefix) and "|" not in s[len(prefix):]]
        return direct

    def attributeQuery(self, attr, node=None, exists=False):
        return (node, attr) in self.attrs

    def getAttr(self, plug):
        node, _, attr = plug.partition(".")
        return self.attrs.get((node, attr), True)

    def vnnCompound(self, shape, path, *, listPorts=False, outputPort=False, queryPortDataType=None):
        info = self.ports.get(shape, {})
        if listPorts and outputPort:
            return [f"output.{name}" for name in info]
        if queryPortDataType is not None:
            return info[queryPortDataType]
        return []

    def listSets(self, type=None, object=None):
        sg = self.shading_groups.get(object)
        return [sg] if sg else []

    def listConnections(self, target, type=None, source=True, destination=True, **kwargs):
        if type == "shadingEngine":
            sg = self.shading_groups.get(target)
            return [sg] if sg else []
        return []

    def sets(self, sg, query=False):
        return [k for k, v in self.shading_groups.items() if v == sg]


class BifrostGuardTest(unittest.TestCase):
    def test_missing_option_var_is_removed_after_export(self):
        cmds = OptionVars()
        with cycles_render._bifrost_export_guard(cmds, True):
            data = json.loads(cmds.values["BifrostExportPluginOptionVar"])
            self.assertEqual(data["mode"][0], "Arnold Procedural")
        self.assertEqual(cmds.values, {})

    def test_existing_option_var_is_restored_after_failure(self):
        original = '{"mode": ["Bifrost Dynamic Payload"], "custom": 17}'
        cmds = OptionVars(original)
        with self.assertRaisesRegex(RuntimeError, "export failed"):
            with cycles_render._bifrost_export_guard(cmds, True):
                self.assertEqual(json.loads(cmds.values["BifrostExportPluginOptionVar"])["custom"], 17)
                raise RuntimeError("export failed")
        self.assertEqual(cmds.values["BifrostExportPluginOptionVar"], original)

    def test_no_board_does_not_touch_option_var(self):
        cmds = OptionVars("invalid JSON")
        with cycles_render._bifrost_export_guard(cmds, False):
            pass
        self.assertEqual(cmds.values["BifrostExportPluginOptionVar"], "invalid JSON")

    def test_kick_receives_bifrost_plugin_directory(self):
        with patch.object(arnold_reference, "run_kick") as run:
            arnold_reference.render_ass("kick", Path("scene.ass"), Path("out.exr"),
                                        320, 180, 3, plugin_path=Path("/bifrost/arnold-7.5"))
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("-l") + 1], "/bifrost/arnold-7.5")


class BifrostDiscoveryAndAssTest(unittest.TestCase):
    def test_list_bifrost_shapes_filters_by_registered_types(self):
        cmds = FakeBifrostCmds(
            ["|bifrostGraph1|bifrostGraphShape1"],
            registered=["bifrostGraphShape"],
        )
        self.assertEqual(cycles_bifrost.list_bifrost_shapes(cmds), ["|bifrostGraph1|bifrostGraphShape1"])

    def test_board_geometry_output_ports_keeps_only_objects(self):
        cmds = FakeBifrostCmds(
            ["|bifrostGraph1|bifrostGraphShape1"],
            ports={"|bifrostGraph1|bifrostGraphShape1": {
                "mesh": "Object",
                "geo_array": "array<Object>",
                "count": "int",
                "label": "string",
            }},
        )
        self.assertEqual(
            cycles_bifrost.board_geometry_output_ports(cmds, "|bifrostGraph1|bifrostGraphShape1"),
            [("mesh", "Object"), ("geo_array", "array<Object>")],
        )

    def test_vdb_grid_names_from_file_skips_tile_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            vdb = Path(tmp) / "test.vdb"
            vdb.write_bytes(b"\x00voxel_tile_tree\x00voxel_fog_density\x00voxel_temperature\x00")
            self.assertEqual(
                cycles_bifrost._vdb_grid_names_from_file(vdb),
                ["voxel_fog_density", "voxel_temperature"],
            )

    def test_parse_ass_lines_recognizes_bifrost_graph_shape(self):
        ass_lines = [
            "bifrost_graph",
            "{",
            ' name bifrostGraphShape1',
            ' declare maya_full_name constant STRING',
            ' maya_full_name "|bifrostGraph1|bifrostGraphShape1"',
            " visibility 255",
            "}",
        ]
        parsed = psc.parse_ass_lines(ass_lines)
        self.assertEqual(len(parsed["shapes"]), 1)
        self.assertEqual(parsed["shapes"][0]["dag_path"], "|bifrostGraph1|bifrostGraphShape1")
        self.assertEqual(parsed["shapes"][0]["type"], "bifrost_graph")


@unittest.skipUnless(HAS_PXR, "pxr USD bindings required")
class BifrostAuthoringTest(unittest.TestCase):
    def _make_stage_with_procedural(self, path="/bifrostGraph1"):
        stage = Usd.Stage.CreateInMemory()
        prim = stage.DefinePrim(path, "ArnoldProceduralCustom")
        prim.CreateAttribute("arnold:node_entry", Sdf.ValueTypeNames.String).Set("bifrost_graph")
        return stage

    def test_authors_mesh_points_strands_and_converts_procedural_to_xform(self):
        usda = """#usda 1.0
def Xform "root" {
    def Scope "geo" {
        def Mesh "mesh" {
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
            texCoord2f[] primvars:st = [(0, 0), (1, 0), (0, 1)] (interpolation = "faceVarying")
            token subdivisionScheme = "none"
        }
        def Points "points" {
            point3f[] points = [(0, 0, 0), (1, 1, 1)]
        }
        def BasisCurves "curves" {
            int[] curveVertexCounts = [2]
            point3f[] points = [(0, 0, 0), (0, 1, 0)]
            token type = "linear"
            float[] widths = [0.04, 0.02]
        }
    }
}
"""
        shape = "|bifrostGraph1|bifrostGraphShape1"
        cmds = FakeBifrostCmds(
            [shape],
            ports={shape: {"out": "Object"}},
            shading_groups={shape: "bfSG"},
        )
        stage = self._make_stage_with_procedural("/bifrostGraph1")
        with tempfile.TemporaryDirectory() as tmp:
            usd_path = Path(tmp) / "scene.usd"
            with patch.object(cycles_bifrost, "eval_port_to_usda", return_value={None: usda}):
                warnings = cycles_bifrost.author_bifrost_shapes(cmds, stage, usd_path=usd_path)
        self.assertEqual(warnings, [])
        board = stage.GetPrimAtPath("/bifrostGraph1")
        self.assertEqual(board.GetTypeName(), "Xform")
        self.assertFalse(board.HasProperty("arnold:node_entry"))

        mesh_prim = stage.GetPrimAtPath("/bifrostGraph1/out_0")
        self.assertEqual(mesh_prim.GetTypeName(), "Mesh")
        self.assertEqual(UsdGeom.Mesh(mesh_prim).GetSubdivisionSchemeAttr().Get(), "none")

        pts_prim = stage.GetPrimAtPath("/bifrostGraph1/out_1")
        self.assertEqual(pts_prim.GetTypeName(), "Points")
        pts = UsdGeom.Points(pts_prim)
        self.assertEqual(len(pts.GetWidthsAttr().Get()), 1)
        self.assertAlmostEqual(pts.GetWidthsAttr().Get()[0], cycles_bifrost.DEFAULT_POINT_WIDTH, places=5)
        self.assertEqual(pts.GetWidthsInterpolation(), UsdGeom.Tokens.constant)

        curves_prim = stage.GetPrimAtPath("/bifrostGraph1/out_2")
        self.assertEqual(curves_prim.GetTypeName(), "BasisCurves")
        curves = UsdGeom.BasisCurves(curves_prim)
        self.assertEqual(curves.GetWidthsInterpolation(), UsdGeom.Tokens.vertex)
        self.assertAlmostEqual(curves.GetWidthsAttr().Get()[0], 0.04, places=5)

    def test_authors_volume_with_openvdb_asset_and_object_space_false(self):
        empty_usda = '#usda 1.0\ndef Xform "root" {\n    def Scope "geo" {\n    }\n}\n'
        shape = "|bifrostGraph1|bifrostGraphShape1"
        cmds = FakeBifrostCmds(
            [shape],
            ports={shape: {"volume": "Object"}},
            shading_groups={shape: "bfVolSG"},
        )
        stage = self._make_stage_with_procedural("/bifrostGraph1")
        with tempfile.TemporaryDirectory() as tmp:
            usd_path = Path(tmp) / "scene.usd"
            fake_vdb = Path(tmp) / "scene_bifrost_bifrostGraphShape1_volume.vdb"
            fake_vdb.write_bytes(b"VDB\x00voxel_fog_density\x00")
            with patch.object(cycles_bifrost, "eval_port_to_usda", return_value={None: empty_usda}), \
                 patch.object(cycles_bifrost, "eval_port_to_vdb", return_value=(True, ["voxel_fog_density"])):
                warnings = cycles_bifrost.author_bifrost_shapes(cmds, stage, usd_path=usd_path)
        self.assertEqual(warnings, [])
        vol_prim = stage.GetPrimAtPath("/bifrostGraph1/volume")
        self.assertEqual(vol_prim.GetTypeName(), "Volume")
        self.assertFalse(
            UsdGeom.PrimvarsAPI(vol_prim).GetPrimvar(cycles_render.VOLUME_OBJECT_SPACE_PRIMVAR).Get()
        )
        field_prim = stage.GetPrimAtPath("/bifrostGraph1/volume/Fields/voxel_fog_density")
        self.assertEqual(field_prim.GetTypeName(), "OpenVDBAsset")
        self.assertEqual(UsdVol.OpenVDBAsset(field_prim).GetFieldNameAttr().Get(), "voxel_fog_density")

    def test_legacy_bifrost_shape_warns_without_crashing(self):
        shape = "|bifrostLiquid1|bifrostShape1"
        cmds = FakeBifrostCmds(
            [shape],
            registered=["bifrostShape"],
            node_types={shape: "bifrostShape"},
        )
        stage = self._make_stage_with_procedural("/bifrostLiquid1")
        with tempfile.TemporaryDirectory() as tmp:
            warnings = cycles_bifrost.author_bifrost_shapes(cmds, stage, usd_path=Path(tmp) / "scene.usd")
        self.assertEqual(len(warnings), 1)
        self.assertIn("legacy Bifrost shape", warnings[0])

    def test_unauthored_point_size_replaces_synthetic_one_widths_on_strands_and_points(self):
        usda = """#usda 1.0
def Xform "root" {
    def Scope "geo" {
        def BasisCurves "curves" {
            int[] curveVertexCounts = [2]
            point3f[] points = [(0, 0, 0), (0, 1, 0)]
            token type = "linear"
            float[] widths = [1, 1]
        }
        def Points "points" {
            point3f[] points = [(0, 0, 0), (1, 0, 0)]
            float[] widths = [1, 1]
        }
    }
}
"""
        shape = "|bifrostGraph1|bifrostGraphShape1"
        cmds = FakeBifrostCmds(
            [shape],
            ports={shape: {"out": "Object"}},
            shading_groups={shape: "bfSG"},
        )
        stage = self._make_stage_with_procedural("/bifrostGraph1")
        with tempfile.TemporaryDirectory() as tmp:
            usd_path = Path(tmp) / "scene.usd"
            with patch.object(cycles_bifrost, "eval_port_to_usda", return_value={None: usda}), \
                 patch.object(cycles_bifrost, "port_has_point_size", return_value=False):
                warnings = cycles_bifrost.author_bifrost_shapes(cmds, stage, usd_path=usd_path)
        self.assertEqual(warnings, [])
        curves = UsdGeom.BasisCurves(stage.GetPrimAtPath("/bifrostGraph1/out_0"))
        self.assertEqual(curves.GetWidthsInterpolation(), UsdGeom.Tokens.constant)
        self.assertAlmostEqual(curves.GetWidthsAttr().Get()[0], cycles_bifrost.DEFAULT_STRAND_WIDTH, places=5)
        pts = UsdGeom.Points(stage.GetPrimAtPath("/bifrostGraph1/out_1"))
        self.assertEqual(pts.GetWidthsInterpolation(), UsdGeom.Tokens.constant)
        self.assertAlmostEqual(pts.GetWidthsAttr().Get()[0], cycles_bifrost.DEFAULT_POINT_WIDTH, places=5)


if __name__ == "__main__":
    unittest.main()
