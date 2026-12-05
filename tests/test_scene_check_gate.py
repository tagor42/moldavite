"""P1.2 Scene Check pre-render gate unit tests (block/warn/info, v1 dropped cases, quick-fixes)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT / "maya_scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT / "maya_scripts"))

import silica_pipeline as pipeline
import silica_scene_support as ss


class _FakeCmds:
    def __init__(self, *, cameras=None, shapes=None, types=None, attrs=None,
                 connections=None, sets_map=None, mtoa_loaded=True, linear_unit="cm", up_axis="y"):
        self.cameras = list(cameras if cameras is not None else ["|persp|perspShape"])
        self.shapes = list(shapes if shapes is not None else ["|pCube1|pCubeShape1"])
        self.types = dict(types or {})
        self.types.setdefault("|persp|perspShape", "camera")
        self.types.setdefault("|pCube1|pCubeShape1", "mesh")
        self.attrs = dict(attrs or {})
        self.attrs.setdefault("|persp|perspShape.renderable", True)
        self.connections = dict(connections or {})
        self.sets_map = dict(sets_map or {})
        self.mtoa_loaded = mtoa_loaded
        self.linear_unit = linear_unit
        self.up_axis = up_axis

    def allNodeTypes(self):
        return sorted(set(self.types.values()) | {"mesh", "camera", "file", "shadingEngine"})

    def objExists(self, name):
        return name in self.types or name in self.cameras or name in self.shapes or any(
            k.split(".")[0] == name for k in self.attrs
        )

    def nodeType(self, node):
        return self.types.get(node, "transform")

    def ls(self, *args, **kwargs):
        t = kwargs.get("type")
        if t == "camera":
            return list(self.cameras)
        if t == "file":
            return [n for n, k in self.types.items() if k == "file"]
        if t == "shadingEngine":
            return list(self.sets_map.keys())
        if kwargs.get("dag") and kwargs.get("shapes"):
            return list(self.shapes) + list(self.cameras)
        if args and isinstance(args[0], str) and args[0].startswith("*."):
            return []
        if args:
            return list(args)
        return list(self.shapes)

    def listRelatives(self, node, **kwargs):
        if kwargs.get("shapes") and kwargs.get("type") == "camera":
            for c in self.cameras:
                if c.startswith(node + "|") or c == node:
                    return [c]
        return []

    def attributeQuery(self, attr, node="", exists=False):
        return f"{node}.{attr}" in self.attrs

    def getAttr(self, plug):
        return self.attrs[plug]

    def setAttr(self, plug, val, **kwargs):
        self.attrs[plug] = val

    def listConnections(self, target, **kwargs):
        return list(self.connections.get(target, ()))

    def sets(self, name, query=False):
        return list(self.sets_map.get(name, ()))

    def pluginInfo(self, plugin, q=False, loaded=False):
        if plugin == "mtoa":
            return self.mtoa_loaded
        return False

    def currentUnit(self, q=False, linear=False):
        return self.linear_unit

    def upAxis(self, q=False, axis=False):
        return self.up_axis


class SceneCheckGateTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _run_check(self, cmds, **kwargs):
        import cycles_render as cr
        from unittest import mock

        with mock.patch.object(cr, "_visible_scene_paths", side_effect=lambda paths: list(paths)):
            return ss.pre_render_scene_check(cmds, **kwargs)

    def test_clean_scene_has_no_blocks_and_has_info(self):
        cmds = _FakeCmds()
        res = self._run_check(cmds, camera="|persp|perspShape", output_path=self.root / "out.exr", mode="final")
        self.assertTrue(res["ok"])
        self.assertEqual(res["blocks"], [])
        self.assertEqual(res["warns"], [])
        self.assertTrue(len(res["infos"]) >= 1)

    def test_missing_camera_blocks_with_pick_camera_fix(self):
        cmds = _FakeCmds()
        res = self._run_check(cmds, camera="missingCam", output_path=self.root / "out.exr", mode="batch")
        self.assertFalse(res["ok"])
        codes = [b["code"] for b in res["blocks"]]
        self.assertIn("missing_camera", codes)
        block = next(b for b in res["blocks"] if b["code"] == "missing_camera")
        self.assertEqual(block["fix"]["action"], "pick_render_camera")

        import cycles_render as cr
        from unittest import mock

        with mock.patch.object(cr, "_visible_scene_paths", side_effect=lambda paths: list(paths)):
            with self.assertRaises(ss.SceneCheckBlockedError):
                ss.gate_before_render(cmds, camera="missingCam", output_path=self.root / "out.exr", print_warnings=False)

    def test_unwritable_output_blocks(self):
        ro_dir = self.root / "readonly"
        ro_dir.mkdir()
        ro_dir.chmod(0o500)
        self.addCleanup(lambda: ro_dir.chmod(0o700))
        cmds = _FakeCmds()
        res = self._run_check(cmds, camera="|persp|perspShape", output_path=ro_dir / "shot.exr", mode="playblast")
        self.assertFalse(res["ok"])
        self.assertTrue(any(b["code"] == "unwritable_output" for b in res["blocks"]))

    def test_warnings_for_missing_texture_budget_mtoa_units_and_up_axis(self):
        big_png = self.root / "big.png"
        pipeline.write_png8(big_png, bytes(64 * 64 * 3), 64, 64)
        cmds = _FakeCmds(
            types={"fileMissing": "file", "fileBig": "file"},
            attrs={
                "fileMissing.fileTextureName": str(self.root / "does_not_exist.png"),
                "fileBig.fileTextureName": str(big_png),
            },
            mtoa_loaded=False,
            linear_unit="m",
            up_axis="z",
        )
        res = self._run_check(
            cmds,
            camera="|persp|perspShape",
            output_path=self.root / "out.exr",
            gpu_texture_budget_mb=0.001,  # tiny budget to trigger GPU budget warning
        )
        self.assertTrue(res["ok"], "warnings must not block render")
        warn_by_code = {w["code"]: w for w in res["warns"]}
        for expected in ("missing_texture", "texture_gpu_budget", "mtoa_not_loaded", "unit_surprise", "up_axis_surprise"):
            self.assertIn(expected, warn_by_code, warn_by_code)
            self.assertTrue(warn_by_code[expected]["node"])
            self.assertTrue(warn_by_code[expected]["instead"])
        self.assertEqual(warn_by_code["missing_texture"]["fix"]["action"], "retarget_texture")

    def test_every_v1_nothing_silently_dropped_case_is_warned(self):
        """Verify Bifrost, fluids, unhandled particles, unknown ai* shaders, proxies, and stand-ins all warn."""
        cmds = _FakeCmds(
            shapes=[
                "|pCube1|pCubeShape1",
                "|bif1|bifShape1",
                "|fluid1|fluidShape1",
                "|part1|nParticleShape1",
                "|proxy1|vrayProxy1",
                "|standin1|aiStandInShape1",
            ],
            types={
                "|pCube1|pCubeShape1": "mesh",
                "|bif1|bifShape1": "bifrostGraphShape",
                "|fluid1|fluidShape1": "fluidShape",
                "|part1|nParticleShape1": "nParticle",
                "|proxy1|vrayProxy1": "VRayProxy",
                "|standin1|aiStandInShape1": "aiStandIn",
                "aiMysteryShader1": "aiMysteryShader",
                "mysterySG": "shadingEngine",
            },
            attrs={
                "|part1|nParticleShape1.particleRenderType": 4,  # Spheres
                "|proxy1|vrayProxy1.fileName": "/tmp/proxy.vrmesh",
                "|standin1|aiStandInShape1.dso": "/tmp/tree.ass",
            },
            sets_map={"mysterySG": ["|pCube1|pCubeShape1"]},
            connections={"mysterySG.surfaceShader": ["aiMysteryShader1.outColor"]},
        )
        res = self._run_check(cmds, camera="|persp|perspShape", output_path=self.root / "out.exr")
        self.assertTrue(res["ok"])
        warn_text = "\n".join(f"{w['node']} | {w['message']} | {w['instead']}" for w in res["warns"])
        for needle in ("bifrostGraphShape", "fluidShape", "nParticle", "aiMysteryShader", "VRayProxy", "aiStandIn"):
            self.assertIn(needle, warn_text, f"Missing warning for {needle}:\n{warn_text}")

    def test_safe_reversible_quick_fixes(self):
        cmds = _FakeCmds(
            cameras=["|persp|perspShape", "|shotCam|shotCamShape"],
            types={"|persp|perspShape": "camera", "|shotCam|shotCamShape": "camera", "file1": "file"},
            attrs={
                "|persp|perspShape.renderable": True,
                "|shotCam|shotCamShape.renderable": False,
                "file1.fileTextureName": "/old/missing.png",
            },
        )
        cam_fix = ss.quick_fix_pick_camera(cmds, "|shotCam|shotCamShape")
        self.assertTrue(cmds.attrs["|shotCam|shotCamShape.renderable"])
        self.assertFalse(cmds.attrs["|persp|perspShape.renderable"])
        self.assertTrue(cam_fix["previous_renderable"]["|persp|perspShape"])

        tex_fix = ss.quick_fix_retarget_texture(cmds, "file1", "/new/found.png")
        self.assertEqual(cmds.attrs["file1.fileTextureName"], "/new/found.png")
        self.assertEqual(tex_fix["previous_path"], "/old/missing.png")

    def test_batch_mayapy_and_queue_never_raise_on_block(self):
        import cycles_render as cr
        from unittest import mock

        class _BatchCmds(_FakeCmds):
            def about(self, batch=False):
                return bool(batch)

        batch_cmds = _BatchCmds()
        with mock.patch.object(cr, "_visible_scene_paths", side_effect=lambda paths: list(paths)):
            res = ss.gate_before_render(
                batch_cmds, camera="missingCam", output_path=self.root / "out.exr",
                mode="batch", print_warnings=False,
            )
            self.assertFalse(res["ok"])
            self.assertEqual([b["code"] for b in res["blocks"]], ["missing_camera"])

            # Queue mode also never raises even on a non-batch cmds object.
            gui_cmds = _FakeCmds()
            res_q = ss.gate_before_render(
                gui_cmds, camera="missingCam", output_path=self.root / "out.exr",
                mode="queue", print_warnings=False,
            )
            self.assertFalse(res_q["ok"])

            with mock.patch.dict(os.environ, {"SILICA_QUEUE_LOCK_FD": "99"}):
                res_env = ss.gate_before_render(
                    gui_cmds, camera="missingCam", output_path=self.root / "out.exr",
                    mode="final", print_warnings=False,
                )
                self.assertFalse(res_env["ok"])

    def test_batch_and_queue_mode_never_raise_when_about_raises(self):
        import cycles_render as cr
        from unittest import mock

        class _BrokenAboutCmds(_FakeCmds):
            def about(self, **kwargs):
                raise RuntimeError("about() unavailable")

        cmds = _BrokenAboutCmds()
        with mock.patch.object(cr, "_visible_scene_paths", side_effect=lambda paths: list(paths)):
            for mode in ("batch", "queue"):
                res = ss.gate_before_render(
                    cmds, camera="missingCam", output_path=self.root / "out.exr",
                    mode=mode, print_warnings=False,
                )
                self.assertFalse(res["ok"], mode)
            with self.assertRaises(ss.SceneCheckBlockedError):
                ss.gate_before_render(
                    cmds, camera="missingCam", output_path=self.root / "out.exr",
                    mode="final", print_warnings=False,
                )

    def test_scene_check_opt_out_parameter_on_sequence_entry_points(self):
        import ast

        maya_cmds_stub = SimpleNamespace(__name__="maya.cmds")
        self.assertTrue(ss.should_run_gate(maya_cmds_stub, None))
        self.assertFalse(ss.should_run_gate(maya_cmds_stub, False))

        src = (PROJECT / "maya_scripts" / "silica_maya.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        funcs = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        for fn_name in ("render_frame", "render_sequence", "submit_background_sequence"):
            self.assertIn(fn_name, funcs)
            arg_names = [a.arg for a in funcs[fn_name].args.args]
            self.assertIn("scene_check", arg_names, f"{fn_name} missing scene_check opt-out parameter")


if __name__ == "__main__":
    unittest.main()
