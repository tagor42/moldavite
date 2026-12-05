"""Object primvars for silica-cycles-render without Maya or USD: ray visibility from Maya's render
stats and the Render Settings shadow switch, shadow catchers and holdouts
(cycles_render.object_primvars, _set_primvars, _author_object_flags), with the shared Maya scene
readers and Cycles visibility rules.

tests/verify_cycles_object_flags.py renders them in Maya.
"""

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
import cycles_render  # noqa: E402

ON = {"primaryVisibility": 1.0, "castsShadows": 1.0, "visibleInReflections": 1.0, "visibleInRefractions": 1.0}
CAMERA, SHADOW, DIFFUSE, GLOSSY, TRANSMISSION = (cycles_render.VISIBILITY_PRIMVAR.format(ray) for ray in
                                                 ("camera", "shadow", "diffuse", "glossy", "transmission"))
CATCHER, HOLDOUT = cycles_render.SHADOW_CATCHER_PRIMVAR, cycles_render.HOLDOUT_PRIMVAR


def primvars(stats=None, **kwargs):
    return cycles_render.object_primvars({**ON, **(stats or {})}, **kwargs)


class ObjectPrimvarRuleTests(unittest.TestCase):
    def test_defaults_author_nothing(self):
        self.assertEqual(primvars(), ({}, None))
        self.assertEqual(cycles_render.object_primvars({}), ({}, None))  # missing render stats are on

    def test_render_stats_map_to_cycles_rays(self):
        self.assertEqual(primvars({"primaryVisibility": 0.0})[0], {CAMERA: False})
        self.assertEqual(primvars({"castsShadows": False})[0], {SHADOW: False})
        # Reflection visibility covers diffuse and glossy rays.
        self.assertEqual(primvars({"visibleInReflections": 0})[0], {DIFFUSE: False, GLOSSY: False})
        # Refractions: every transmission ray.
        self.assertEqual(primvars({"visibleInRefractions": 0})[0], {TRANSMISSION: False})
        everything_off = primvars({k: 0 for k in ON})[0]
        self.assertEqual(everything_off, {CAMERA: False, SHADOW: False, DIFFUSE: False, GLOSSY: False,
                                          TRANSMISSION: False})

    def test_threshold_is_half(self):
        # An attribute below 0.5 is off.
        self.assertEqual(primvars({"primaryVisibility": 0.49})[0], {CAMERA: False})
        self.assertEqual(primvars({"primaryVisibility": 0.5})[0], {})

    def test_shadow_switch_hides_every_object_from_shadow_rays(self):
        self.assertEqual(primvars(enable_shadows=False)[0], {SHADOW: False})
        self.assertEqual(primvars({"primaryVisibility": 0}, enable_shadows=False)[0], {CAMERA: False, SHADOW: False})

    def test_shadow_catcher_needs_every_shader_to_be_one(self):
        self.assertEqual(primvars(catchers=[True]), ({CATCHER: True}, None))
        self.assertEqual(primvars(catchers=[True, True]), ({CATCHER: True}, None))
        self.assertEqual(primvars(catchers=[False]), ({}, None))
        mixed, warning = primvars(catchers=[True, False])
        self.assertEqual(mixed, {})
        self.assertIn("per object", warning)
        self.assertEqual(primvars(catchers=[]), ({}, None))

    def test_holdout_wins_and_clay_replaces_catchers(self):
        self.assertEqual(primvars(holdout=True), ({HOLDOUT: True}, None))
        self.assertEqual(primvars(holdout=True, catchers=[True]), ({HOLDOUT: True}, None))
        self.assertEqual(primvars(holdout=True, clay=True), ({HOLDOUT: True}, None))
        self.assertEqual(primvars(catchers=[True], clay=True), ({}, None))
        self.assertEqual(primvars(catchers=[True, False], clay=True), ({}, None))  # no catcher, no warning
        self.assertEqual(primvars({"castsShadows": 0}, holdout=True)[0], {SHADOW: False, HOLDOUT: True})

    def test_driver_reads_the_same_primvar_names(self):
        # The patch that builds silica-cycles-render (spike/cycles) names every primvar authored here.
        patch = (PROJECT / "spike" / "cycles" / "cycles-final-driver.patch").read_text()
        for name in (CAMERA, SHADOW, DIFFUSE, GLOSSY, TRANSMISSION, CATCHER, HOLDOUT):
            self.assertTrue(f'"{name}"' in patch, f"{name} is not read by the driver (cycles-final-driver.patch)")


# ---------------------------------------------------------------------------
# Stand-ins for pxr, the stage, maya.cmds and maya_scene
# ---------------------------------------------------------------------------

class FakePrim:
    def __init__(self, path, *kinds):
        self.path, self.kinds, self.primvars = path, set(kinds) | {"Gprim"}, {}

    def IsA(self, kind):
        return kind in self.kinds

    def GetPath(self):
        return types.SimpleNamespace(pathString=self.path)


class FakePrimvarsAPI:
    def __init__(self, prim):
        self.prim = prim

    def CreatePrimvar(self, name, type_name, interpolation):
        record = self.prim.primvars.setdefault(name, {"type": type_name, "interpolation": interpolation})
        return types.SimpleNamespace(Set=lambda value: record.__setitem__("value", value))


class FakeStage:
    def __init__(self, *prims):
        self.prims = {p.path: p for p in prims}

    def GetPrimAtPath(self, path):
        return self.prims.get(path)

    def Traverse(self):
        return iter(self.prims.values())


def fake_pxr():
    pxr = types.ModuleType("pxr")
    pxr.Sdf = types.SimpleNamespace(ValueTypeNames=types.SimpleNamespace(Bool="bool"))
    pxr.UsdGeom = types.SimpleNamespace(PrimvarsAPI=FakePrimvarsAPI, Tokens=types.SimpleNamespace(constant="constant"),
                                        Mesh="Mesh", Gprim="Gprim")
    return pxr


class PrimvarAuthoringTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(sys.modules, {"pxr": fake_pxr()})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_constant_bool_primvars(self):
        prim = FakePrim("/Probe", "Mesh")
        self.assertTrue(cycles_render._set_primvars(prim, {CAMERA: False, HOLDOUT: 1}))
        self.assertEqual(prim.primvars, {
            CAMERA: {"type": "bool", "interpolation": "constant", "value": False},
            HOLDOUT: {"type": "bool", "interpolation": "constant", "value": True},
        })
        self.assertFalse(cycles_render._set_primvars(prim, {}))

    def scene(self, *, enable_shadows=True, clay=False):
        """Maya meshes: Probe (camera off, castsShadows off), Catcher (shadow catcher shader),
        Mixed (catcher and ordinary shaders), Matte (holdout), Lamp (mesh light, every stat off)
        and Plain; the stage also has a curve, a USD proxy's mesh and the camera."""
        shapes = {name: f"|{name}|{name}Shape" for name in ("Probe", "Catcher", "Mixed", "Matte", "Lamp", "Plain")}
        stats = {shapes["Probe"]: {**ON, "primaryVisibility": 0.0, "castsShadows": 0.0},
                 shapes["Lamp"]: {k: 0.0 for k in ON}}
        shaders = {shapes["Catcher"]: ["CatcherMtl"], shapes["Mixed"]: ["CatcherMtl", "lambert1"]}
        scene = types.ModuleType("maya_scene")
        scene.is_mesh_light = lambda shape, transform: shape == shapes["Lamp"]
        scene.render_stats = lambda shape: dict(stats.get(shape, ON))
        scene.is_holdout = lambda shape, transform: transform == "|Matte"
        scene.is_shadow_catcher_shader = lambda shader: shader == "CatcherMtl"
        cmds = types.SimpleNamespace(ls=lambda **kwargs: list(shapes.values()) if kwargs.get("type") == "mesh" else [])
        prims = [FakePrim(f"/{name}", "Mesh") for name in shapes]
        prims += [FakePrim("/Hair", "BasisCurves"), FakePrim("/Proxy/Asset/Ball", "Mesh")]
        camera = FakePrim("/Cam")
        camera.kinds = {"Camera"}
        stage = FakeStage(*prims, camera)
        with mock.patch.dict(sys.modules, {"maya_scene": scene}), \
                mock.patch.object(cycles_render, "_usd_path_of", lambda _cmds, shape: "/" + shape.split("|")[1]), \
                mock.patch.object(cycles_render, "_face_shaders", lambda shape: shaders.get(shape, ["lambert1"])):
            count, warnings = cycles_render._author_object_flags(cmds, stage, enable_shadows=enable_shadows, clay=clay)
        authored = {path: {name: record["value"] for name, record in prim.primvars.items()}
                    for path, prim in stage.prims.items() if prim.primvars}
        return count, warnings, authored

    def test_meshes_get_their_flags(self):
        count, warnings, authored = self.scene()
        self.assertEqual(authored, {"/Probe": {CAMERA: False, SHADOW: False}, "/Catcher": {CATCHER: True},
                                    "/Matte": {HOLDOUT: True}})
        self.assertEqual(count, 3)
        self.assertEqual(len(warnings), 1)
        self.assertTrue(warnings[0].startswith("|Mixed|MixedShape: "), warnings)

    def test_shadow_switch_reaches_every_geometry_prim_but_mesh_lights(self):
        count, _warnings, authored = self.scene(enable_shadows=False)
        off = {SHADOW: False}
        self.assertEqual(authored, {
            "/Probe": {CAMERA: False, SHADOW: False}, "/Catcher": {SHADOW: False, CATCHER: True},
            "/Mixed": off, "/Matte": {SHADOW: False, HOLDOUT: True}, "/Plain": off,
            "/Hair": off, "/Proxy/Asset/Ball": off,
        })
        self.assertEqual(count, 7)
        self.assertNotIn("/Lamp", authored)  # a hidden mesh light would stop lighting in Cycles

    def test_clay_override_drops_catchers_keeps_holdouts(self):
        _count, warnings, authored = self.scene(clay=True)
        self.assertEqual(authored, {"/Probe": {CAMERA: False, SHADOW: False}, "/Matte": {HOLDOUT: True}})
        self.assertEqual(warnings, [])


if __name__ == "__main__":
    unittest.main()
