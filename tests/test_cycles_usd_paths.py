"""MayaUSD mergeTransformAndShape parity with stand-ins for Maya DAG queries."""

import errno
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))
import cycles_render
import cycles_texture_cache as cache

try:
    from pxr import Sdf, Usd, UsdShade
except ImportError:
    Usd = None


class KeptTextureTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.filtered = cache.owned_directory(self.root / "cache")
        self.usd = self.root / "shot.cycles.usda"
        self.destination = self.root / "shot.cycles_textures"
        self.lease = self.enterContext(cache.TextureLease())

    def texture(self, name, *, tiles=(), oversize=False):
        paths = [self.filtered / name.replace("<UDIM>", str(tile)) for tile in tiles or (None,)]
        for path in paths:
            path.write_bytes(path.name.encode())
        with cache.locked(self.filtered) as directory:
            self.lease.pin(self.filtered, directory, name, name, oversize=oversize)
        return paths

    def fake_stage(self, *paths):
        def asset(path):
            return SimpleNamespace(path=str(path), resolvedPath="")

        sdf = SimpleNamespace(AssetPath=asset, ValueTypeNames=SimpleNamespace(Asset="asset"))
        self.enterContext(mock.patch.dict(sys.modules, {"pxr": SimpleNamespace(Sdf=sdf)}))
        attrs = []
        for path in paths:
            attr = mock.Mock()
            attr.GetTypeName.return_value = "asset"
            attr.Get.return_value = asset(path)
            attr.Set.side_effect = lambda value, attr=attr: setattr(attr.Get, "return_value", value)
            attrs.append(attr)
        prim = SimpleNamespace(GetAttributes=lambda: attrs)
        prim.GetAttribute = mock.Mock(return_value=None)
        for attr in attrs:
            attr.GetPrim.return_value = prim
        return SimpleNamespace(Traverse=lambda: [prim]), attrs

    def test_udim_package_keeps_relative_template_and_survives_cache_eviction(self):
        name = f"gamma_{'a' * 64}.<UDIM>.exr"
        sources = self.texture(name, tiles=(1001, 1003), oversize=True)
        stage, (texture,) = self.fake_stage(self.filtered / name)
        self.assertEqual(cycles_render._keep_filtered_textures(stage, self.usd, self.lease), [])
        self.assertEqual(texture.Get().path, f"./{self.destination.name}/{name}")
        self.assertIn(str(self.destination / name), cycles_render._asset_paths(stage, self.usd))
        for source in sources:
            self.assertTrue(os.path.samefile(source, self.destination / source.name))
        self.lease.close()
        for source in sources:
            self.assertFalse(source.exists())
            self.assertEqual((self.destination / source.name).read_bytes(), source.name.encode())

    def test_cross_device_texture_is_copied_and_path_is_relative(self):
        name = f"associated_{'b' * 64}.tif"
        source, = self.texture(name)
        stage, (texture, other) = self.fake_stage(source, self.root / "sky.exr")
        with mock.patch.object(cache.os, "link", side_effect=OSError(errno.EXDEV, "Cross-device link")):
            self.assertEqual(cycles_render._keep_filtered_textures(stage, self.usd, self.lease), [])
            texture.Get.return_value.path = str(source)  # a new export references the cache again
            self.assertEqual(cycles_render._keep_filtered_textures(stage, self.usd, self.lease), [])
        target = self.destination / name
        self.assertEqual(texture.Get().path, f"./{self.destination.name}/{name}")
        other.Set.assert_not_called()
        self.assertEqual(target.read_bytes(), source.read_bytes())
        self.assertFalse(os.path.samefile(source, target))

    def test_failed_preservation_keeps_the_stage_path_and_oversize_cache_copy(self):
        name = f"associated_{'c' * 64}.tif"
        source, = self.texture(name, oversize=True)
        stage, (texture,) = self.fake_stage(source)
        with mock.patch.object(cache, "link_or_copy", side_effect=PermissionError("read-only destination")):
            warnings = cycles_render._keep_filtered_textures(stage, self.usd, self.lease)
        self.assertIn("could not preserve filtered texture", warnings[0])
        self.assertIn("read-only destination", warnings[0])
        texture.Set.assert_not_called()
        self.lease.update_assets(cycles_render._asset_paths(stage, self.usd))
        self.lease.close()
        self.assertEqual(source.read_bytes(), name.encode())

    def test_incomplete_udim_package_leaves_the_original_template(self):
        name = f"gamma_{'c' * 64}.<UDIM>.exr"
        unchanged, replaced, created = self.texture(name, tiles=(1001, 1002, 1003))
        self.destination.mkdir()
        (self.destination / unchanged.name).write_bytes(unchanged.read_bytes())
        old_tile = self.destination / replaced.name
        old_tile.write_bytes(b"old tile")
        old_inode = old_tile.stat().st_ino
        unrelated = self.destination / "unrelated.exr"
        unrelated.write_bytes(b"unrelated")
        stage, (texture,) = self.fake_stage(self.filtered / name)
        texture.GetPrim().GetAttribute.return_value = SimpleNamespace(Get=lambda: [1001, 1002, 1003, 1004])
        warnings = cycles_render._keep_filtered_textures(stage, self.usd, self.lease)
        self.assertIn("Missing filtered texture", warnings[0])
        self.assertIn(".1004.exr", warnings[0])
        self.assertIn("the kept USD still uses the texture cache path and breaks when the cache is cleared", warnings[0])
        texture.Set.assert_not_called()
        self.assertEqual({path.name for path in self.destination.iterdir()}, {unchanged.name, replaced.name, unrelated.name})
        self.assertEqual((self.destination / unchanged.name).read_bytes(), unchanged.read_bytes())
        self.assertEqual((old_tile.read_bytes(), old_tile.stat().st_ino), (b"old tile", old_inode))
        self.assertEqual(unrelated.read_bytes(), b"unrelated")
        self.assertTrue(replaced.is_file() and created.is_file())

    def test_udim_enospc_leaves_existing_sidecar_files_in_place(self):
        name = f"gamma_{'d' * 64}.<UDIM>.exr"
        sources = self.texture(name, tiles=(1001, 1002, 1003))
        self.destination.mkdir()
        contents = (b"first old tile", b"second old tile", sources[2].read_bytes(), b"unrelated")
        for filename, data in zip([*(p.name for p in sources), "unrelated.exr"], contents):
            (self.destination / filename).write_bytes(data)

        def snapshot():
            return {p.name: (p.read_bytes(), p.stat().st_ino) for p in self.destination.iterdir()}

        before = snapshot()
        copy = cache.shutil.copyfileobj

        def copy_until_full(source, target):
            if source.read() == sources[1].read_bytes():
                target.write(b"partial data")
                raise OSError(errno.ENOSPC, "No space left on device")
            source.seek(0)
            copy(source, target)

        with mock.patch.object(cache.os, "link", side_effect=OSError(errno.EXDEV, "Cross-device link")), \
                mock.patch.object(cache.shutil, "copyfileobj", side_effect=copy_until_full):
            with self.assertRaises(OSError) as failure:
                self.lease.copy_asset(self.filtered / name, self.destination, (1001, 1002, 1003))
            self.assertEqual(failure.exception.errno, errno.ENOSPC)
        self.assertEqual(snapshot(), before)

    def test_udim_stage_publishes_new_and_differing_tiles_and_keeps_identical_tiles(self):
        name = f"gamma_{'e' * 64}.<UDIM>.exr"
        sources = self.texture(name, tiles=(1001, 1002, 1003))
        self.destination.mkdir()
        replaced, identical, new = [self.destination / p.name for p in sources]
        replaced.write_bytes(b"x" * sources[0].stat().st_size)
        identical.write_bytes(sources[1].read_bytes())
        kept_inode = identical.stat().st_ino
        self.lease.copy_asset(self.filtered / name, self.destination, (1001, 1002, 1003))
        self.assertEqual(set(self.destination.iterdir()), {replaced, identical, new})
        self.assertEqual(identical.stat().st_ino, kept_inode)
        for source, target in zip(sources, (replaced, identical, new)):
            self.assertEqual(target.read_bytes(), source.read_bytes())
        self.assertTrue(os.path.samefile(sources[0], replaced))

    def test_regenerated_texture_replaces_existing_sidecar(self):
        name = f"associated_{'f' * 64}.tif"
        source, = self.texture(name)
        target = self.destination / name
        self.lease.copy_asset(source, self.destination, ())
        source.unlink()
        source.write_bytes(b"regenerated")
        self.lease.copy_asset(source, self.destination, ())
        self.assertEqual(target.read_bytes(), b"regenerated")
        self.assertTrue(os.path.samefile(source, target))
        self.assertEqual(list(self.destination.iterdir()), [target])

    def test_failed_rename_keeps_the_original_sidecar_and_cleans_the_temporary(self):
        name = f"associated_{'f' * 64}.tif"
        source, = self.texture(name)
        self.destination.mkdir()
        target = self.destination / name
        target.write_bytes(b"previous")
        with mock.patch.object(cache.os, "rename", side_effect=PermissionError("rename failed")):
            with self.assertRaisesRegex(PermissionError, "rename failed"):
                self.lease.copy_asset(source, self.destination, ())
        self.assertEqual(target.read_bytes(), b"previous")
        self.assertEqual(list(self.destination.iterdir()), [target])

    def test_nonregular_sidecar_entries_are_rejected(self):
        name = f"associated_{'b' * 64}.tif"
        source, = self.texture(name)
        self.destination.mkdir()
        for kind in ("symlink", "directory", "fifo"):
            with self.subTest(kind=kind):
                destination = self.destination / kind
                destination.mkdir()
                target = destination / name
                if kind == "symlink":
                    target.symlink_to(source)
                elif kind == "directory":
                    target.mkdir()
                else:
                    os.mkfifo(target)
                with self.assertRaisesRegex(OSError, "Foreign entry"):
                    self.lease.copy_asset(source, destination, ())
                self.assertEqual(list(destination.iterdir()), [target])
                self.assertEqual(source.read_bytes(), name.encode())

    @unittest.skipUnless(Usd, "pxr unavailable")
    def test_saved_usd_resolves_relative_udim_after_lease_closes(self):
        name = f"gamma_{'d' * 64}.<UDIM>.exr"
        self.texture(name, tiles=(1001,), oversize=True)
        stage = Usd.Stage.CreateNew(str(self.usd))
        shader = UsdShade.Shader.Define(stage, "/Image")
        filename = shader.CreateInput("filename", Sdf.ValueTypeNames.Asset)
        filename.Set(Sdf.AssetPath(str(self.filtered / name)))
        shader.CreateInput("tiles", Sdf.ValueTypeNames.IntArray).Set([1001])
        self.assertEqual(cycles_render._keep_filtered_textures(stage, self.usd, self.lease), [])
        stage.GetRootLayer().Save()
        self.lease.close()
        del stage, shader, filename
        moved = self.root / "moved"
        moved.mkdir()
        self.usd.rename(moved / self.usd.name)
        self.destination.rename(moved / self.destination.name)
        stage = Usd.Stage.Open(str(moved / self.usd.name))
        value = UsdShade.Shader(stage.GetPrimAtPath("/Image")).GetInput("filename").Get()
        self.assertEqual(value.path, f"./{self.destination.name}/{name}")
        self.assertEqual(UsdShade.UdimUtils.ResolveUdimPath(value.path, stage.GetRootLayer()),
                         str(moved / self.destination.name / name))


class FakeDag:
    def __init__(self, nodes, *, intermediate=(), default_nodes=()):
        self.nodes = nodes
        self.intermediate = set(intermediate)
        self.default_nodes = list(default_nodes)

    def ls(self, node=None, *, defaultNodes=False, **_):
        if defaultNodes:
            return self.default_nodes
        return [path for path in self.nodes if node in (path, path.rsplit("|", 1)[-1])]

    def objectType(self, path, *, isAType):
        kind = self.nodes[path]
        return kind in ("transform", "parentConstraint") if isAType == "transform" else kind == isAType

    def listRelatives(self, path, *, shapes=False, noIntermediate=False, parent=False, type=None, **_):
        if parent:
            return [path.rsplit("|", 1)[0]]
        return [child for child, kind in self.nodes.items() if child.rsplit("|", 1)[0] == path
                and (not shapes or not self.objectType(child, isAType="transform"))
                and (not noIntermediate or child not in self.intermediate)
                and (type is None or kind == type)]

    def nodeType(self, path):
        return self.nodes[path]

    def attributeQuery(self, attr, *, node, exists):
        return attr == "intermediateObject" and node in self.intermediate

    def getAttr(self, plug):
        node, _, attr = plug.rpartition(".")
        return attr == "intermediateObject" and node in self.intermediate


class UsdPathTests(unittest.TestCase):
    def test_merge_decision_table(self):
        cases = (
            ("plain", {}, (), (), True),
            ("skinned", {"BodyShapeOrig": "mesh"}, ("BodyShapeOrig",), (), True),
            ("child mesh", {"Child": "transform", "Child|ChildShape": "mesh"}, (), (), False),
            ("empty group", {"Child": "transform"}, (), (), False),
            ("locator", {"Child": "transform", "Child|LocatorShape": "locator"}, (), (), False),
            ("constraint", {"Constraint": "parentConstraint"}, (), (), False),
            ("light", {"Child": "transform", "Child|LightShape": "pointLight"}, (), (), True),
            ("camera", {"Child": "transform", "Child|CamShape": "camera"}, (), (), False),
            ("two shapes", {"OtherShape": "mesh"}, (), (), False),
            ("two shapes including a light", {"LightShape": "pointLight"}, (), (), False),
            ("non-writable default child", {"Child": "transform"}, (), ("Child",), True),
            ("failed extend-to-shape", {"Child": "transform", "Child|Key": "spotLight",
                                        "Child|Fill": "pointLight"}, (), (), False),
            ("primless writer", {"Child": "transform", "Child|Emitter": "PxrMeshLight"}, (), (), True),
        )
        for label, children, intermediate, default_nodes, merged in cases:
            with self.subTest(case=label):
                cmds = FakeDag({"|Body": "transform", "|Body|BodyShape": "mesh",
                                **{f"|Body|{name}": kind for name, kind in children.items()}},
                               intermediate=[f"|Body|{name}" for name in intermediate],
                               default_nodes=[f"|Body|{name}" for name in default_nodes])
                self.assertEqual(cycles_render._usd_path_of(cmds, "|Body|BodyShape"),
                                 "/Body" if merged else "/Body/BodyShape")

    def test_namespaces_and_explicit_instance_path(self):
        cmds = FakeDag({"|rig:A": "transform", "|rig:A|asset:BodyShape": "mesh",
                        "|rig:B": "transform", "|rig:B|asset:BodyShape": "mesh",
                        "|rig:B|asset:Constraint": "parentConstraint"})
        self.assertEqual(cycles_render._usd_path_of(cmds, "|rig:A|asset:BodyShape"), "/rig_A")
        self.assertEqual(cycles_render._usd_path_of(cmds, "|rig:B|asset:BodyShape"), "/rig_B/asset_BodyShape")

    def test_openmaya_skips_a_child_that_cannot_be_written(self):
        shape, sibling = mock.Mock(), mock.Mock()
        shape.hasFn.return_value, sibling.hasFn.return_value = True, False
        dag, parent, child_dag = mock.Mock(), mock.Mock(), mock.Mock()
        dag.hasFn.return_value, dag.length.return_value = False, 2
        parent.hasFn.return_value, parent.childCount.return_value = True, 2
        parent.numberOfShapesDirectlyBelow.return_value = 1
        parent.child.side_effect = [shape, sibling]
        child_dag.node.return_value = shape
        mesh = SimpleNamespace(typeName="mesh", isDefaultNode=False, canBeWritten=lambda: True)
        non_writable = SimpleNamespace(isDefaultNode=False, canBeWritten=lambda: False)
        om2 = SimpleNamespace(MFn=SimpleNamespace(kTransform=1, kShape=2),
                              MDagPath=mock.Mock(side_effect=[parent, child_dag]),
                              MFnDagNode=lambda _: SimpleNamespace(isIntermediateObject=False),
                              MFnDependencyNode={shape: mesh, sibling: non_writable}.__getitem__)
        self.assertTrue(cycles_render._mayausd_merges_dag(om2, dag))
        child_dag.push.assert_called_once_with(shape)


class CameraExportTests(unittest.TestCase):
    def setUp(self):
        self.shape = "|Cam|CamShape"
        self.path = "/Cam/CamShape"
        self.cmds = FakeDag({"|Cam": "transform", self.shape: "camera",
                             "|Cam|Cam_parentConstraint1": "parentConstraint"})
        self.cmds.loadPlugin = mock.Mock()
        self.cmds.mayaUSDExport = mock.Mock()
        self.stage = mock.Mock()
        self.camera_type = object()
        pxr = SimpleNamespace(Usd=SimpleNamespace(Stage=SimpleNamespace(Open=lambda _: self.stage)),
                              UsdGeom=SimpleNamespace(Camera=self.camera_type))
        self.enterContext(mock.patch.dict(sys.modules, {"pxr": pxr}))

    def export(self):
        cycles_render.export_stage(self.cmds, Path(__file__).parent / "unused.usda",
                                   camera="|Cam", width=16, height=16, spp=1)

    def test_rejects_a_non_camera_at_the_correct_path(self):
        prim = self.stage.GetPrimAtPath.return_value
        prim.IsA.return_value = False
        prim.GetTypeName.return_value = "Xform"
        with self.assertRaisesRegex(RuntimeError, r"expected a UsdGeom.Camera.*at /Cam/CamShape, found Xform"):
            self.export()
        self.stage.GetPrimAtPath.assert_called_once_with(self.path)
        prim.IsA.assert_called_once_with(self.camera_type)

    def test_reports_a_missing_camera_at_the_correct_path(self):
        self.stage.GetPrimAtPath.return_value = None
        with self.assertRaisesRegex(RuntimeError, r"MayaUSD did not export camera .*expected /Cam/CamShape"):
            self.export()
        self.stage.GetPrimAtPath.assert_called_once_with(self.path)

    def test_passes_the_constrained_camera_prim_path_to_fitting(self):
        class FitCalled(Exception):
            pass

        with mock.patch.object(cycles_render, "_fit_camera", side_effect=FitCalled) as fit:
            with self.assertRaises(FitCalled):
                self.export()
        fit.assert_called_once_with(self.cmds, self.stage, self.shape, self.path, 16, 16, True, None, ())
