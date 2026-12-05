"""Pure-Python unit tests for task/usage-gaps translations and explicit warnings."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

PROJECT = Path(__file__).resolve().parents[1]
for _dir in (str(PROJECT / "maya_scripts"), str(PROJECT / "tests")):
    if _dir not in sys.path:
        sys.path.insert(0, _dir)

import arnold_lights
import cycles_graph
import cycles_graph_procedural
import cycles_graph_utility  # noqa: F401 - register handlers
import cycles_materials
import cycles_render
import legacy_shaders
import maya_usd_lights


class _FakeCmds:
    """Minimal Maya cmds test double for pure-Python material, graph, and warning tests."""

    def __init__(self, nodes: dict[str, tuple[str, dict]], connections: list[tuple[str, str]] = ()):
        self._nodes = {name: (kind, dict(attrs)) for name, (kind, attrs) in nodes.items()}
        self._connections = list(connections)

    def objExists(self, name: str) -> bool:
        return name in self._nodes

    def nodeType(self, name: str, isTypeName: bool = False):
        if isTypeName:
            return name in {kind for kind, _ in self._nodes.values()}
        return self._nodes[name][0]

    def attributeQuery(self, attr: str, node: str, exists: bool = False, listParent: bool = False,
                       listChildren: bool = False, listDefault: bool = False, listEnum: bool = False):
        kind, attrs = self._nodes[node]
        if exists:
            return attr in attrs
        if listParent or listChildren:
            return None
        if listDefault:
            return None
        if listEnum:
            return None
        return False

    def getAttr(self, plug: str, **kwargs):
        node, _, attr = plug.partition(".")
        val = self._nodes[node][1][attr]
        if isinstance(val, tuple):
            return [val]
        return val

    def listConnections(self, plug_or_node: str, source: bool = True, destination: bool = False,
                        plugs: bool = False, connections: bool = False, **kwargs):
        if not source:
            return []
        out = []
        if "." in plug_or_node:
            for src, dst in self._connections:
                if dst == plug_or_node:
                    if connections:
                        out.extend([dst, src])
                    else:
                        out.append(src if plugs else src.split(".", 1)[0])
        else:
            prefix = f"{plug_or_node}."
            for src, dst in self._connections:
                if dst.startswith(prefix):
                    if connections:
                        out.extend([dst, src])
                    else:
                        out.append(src if plugs else src.split(".", 1)[0])
        return out


class _StubResolver:
    def _find_connected_tex_info(self, *args, **kwargs):
        return None

    def _find_connected_normal_info(self, *args, **kwargs):
        return None


def _graph_ids(output: cycles_graph.Output) -> set[str]:
    ids: set[str] = set()
    pending = [output.node]
    seen = set()
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        ids.add(node.id)
        for _, val in node.inputs:
            if isinstance(val, cycles_graph.Output):
                pending.append(val.node)
    return ids


class TestUsageGapsShaders(unittest.TestCase):
    def test_anisotropic_legacy_shader(self):
        std = legacy_shaders.legacy_to_standard("anisotropic", {
            "color": (0.8, 0.4, 0.2),
            "diffuse": 0.9,
            "roughness": 0.25,
            "spreadX": 12.0,
            "spreadY": 3.0,
            "angle": 45.0,
            "specularColor": (1.0, 0.9, 0.8),
        })
        self.assertAlmostEqual(std["specular_roughness"], 0.25)
        self.assertGreater(std["specular_anisotropy"], 0.0)
        self.assertAlmostEqual(std["specular_rotation"], 45.0 / 360.0)
        pbr = legacy_shaders.legacy_openpbr_values(std)
        self.assertAlmostEqual(pbr["specularRoughnessAnisotropy"], std["specular_anisotropy"])

    def test_ai_standard_to_principled(self):
        attrs = {
            **cycles_materials.AI_STANDARD_DEFAULTS,
            "Kd": 0.8,
            "KdColor": (0.5, 0.25, 0.1),
            "diffuseRoughness": 0.5,
            "Ks": 0.6,
            "KsColor": (0.9, 0.8, 0.7),
            "specularRoughness": 0.3,
            "specularAnisotropy": 0.8,
            "specularRotation": 0.25,
            "Kt": 0.2,
            "KtColor": (1.0, 1.0, 1.0),
            "IOR": 1.45,
            "emission": 0.5,
            "emissionColor": (0.2, 0.4, 0.8),
            "opacity": (0.9, 0.9, 0.9),
        }
        p = cycles_materials.ai_standard_to_principled(attrs.__getitem__)
        self.assertAlmostEqual(p["diffuse_roughness"], -0.5)
        self.assertAlmostEqual(p["roughness"], 0.3)
        self.assertAlmostEqual(p["anisotropic"], 0.6)
        self.assertAlmostEqual(p["anisotropic_rotation"], 0.25)
        self.assertAlmostEqual(p["specular_ior_level"], 0.3)
        self.assertAlmostEqual(p["transmission_weight"], 0.2)
        self.assertAlmostEqual(p["ior"], 1.45)
        self.assertAlmostEqual(p["emission_strength"], 0.5)
        self.assertAlmostEqual(p["alpha"], 0.9)

    def test_standard_surface_specular_rotation_and_warnings(self):
        std_attrs = {
            "base": 1.0, "baseColor": (0.5, 0.5, 0.5), "metalness": 0.0,
            "diffuseRoughness": 0.0, "specular": 1.0, "specularColor": (1.0, 1.0, 1.0),
            "specularRoughness": 0.2, "specularAnisotropy": 0.5, "specularRotation": 0.35,
            "specularIOR": 1.5, "transmission": 0.5, "transmissionColor": (1.0, 1.0, 1.0),
            "transmissionDepth": 2.0,
            "subsurface": 0.0, "subsurfaceColor": (1.0, 1.0, 1.0), "subsurfaceRadius": (1.0, 1.0, 1.0),
            "subsurfaceScale": 1.0, "coat": 0.0, "coatColor": (1.0, 1.0, 1.0), "coatRoughness": 0.1,
            "coatIOR": 1.5, "sheen": 0.0, "sheenColor": (1.0, 1.0, 1.0), "sheenRoughness": 0.3,
            "thinFilmThickness": 0.0, "thinFilmIOR": 1.5, "emission": 0.0,
            "emissionColor": (1.0, 1.0, 1.0), "opacity": (1.0, 1.0, 1.0), "thinWalled": 0,
        }
        cmds = _FakeCmds({"mat1": ("aiStandardSurface", std_attrs)})
        tr = cycles_graph.Translator(cmds, _StubResolver())
        mat = cycles_materials.read_material(cmds, "mat1", translator=tr)
        self.assertAlmostEqual(mat.params["anisotropic_rotation"], 0.35)
        self.assertTrue(any("transmissionDepth" in w for w in mat.warnings))

    def test_openpbr_geometry_tangent_warning(self):
        attrs = {
            "baseWeight": 1.0, "baseColor": (0.5, 0.5, 0.5), "baseMetalness": 0.0,
            "baseDiffuseRoughness": 0.0, "specularWeight": 1.0, "specularColor": (1.0, 1.0, 1.0),
            "specularRoughness": 0.2, "specularRoughnessAnisotropy": 0.0, "specularIOR": 1.5,
            "transmissionWeight": 0.0, "transmissionColor": (1.0, 1.0, 1.0),
            "subsurfaceWeight": 0.0, "subsurfaceColor": (1.0, 1.0, 1.0),
            "subsurfaceRadius": 1.0, "subsurfaceRadiusScale": (1.0, 1.0, 1.0),
            "coatWeight": 0.0, "coatColor": (1.0, 1.0, 1.0), "coatRoughness": 0.1, "coatIOR": 1.5,
            "fuzzWeight": 0.0, "fuzzColor": (1.0, 1.0, 1.0), "fuzzRoughness": 0.5,
            "thinFilmWeight": 0.0, "thinFilmThickness": 0.5, "thinFilmIOR": 1.5,
            "emissionLuminance": 0.0, "emissionColor": (1.0, 1.0, 1.0),
            "geometryOpacity": 1.0, "geometryThinWalled": 0,
            "geometryTangent": (1.0, 0.0, 0.0),
        }
        cmds = _FakeCmds({"pbr1": ("openPBRSurface", attrs)})
        tr = cycles_graph.Translator(cmds, _StubResolver())
        mat = cycles_materials.read_material(cmds, "pbr1", translator=tr)
        self.assertTrue(any("geometryTangent" in w for w in mat.warnings))

    def test_ai_ray_switch_read_and_usd_authoring(self):
        try:
            from pxr import Usd, UsdShade
        except ImportError:
            self.skipTest("pxr unavailable")

        cmds = _FakeCmds(
            {
                "rs1": ("aiRaySwitch", {
                    "camera": (1.0, 0.0, 0.0),
                    "shadow": (0.0, 0.0, 0.0),
                    "diffuseReflection": (0.0, 1.0, 0.0),
                    "diffuseTransmission": (0.0, 0.0, 1.0),
                    "specularReflection": (1.0, 1.0, 0.0),
                    "specularTransmission": (0.0, 1.0, 1.0),
                    "volume": (0.5, 0.5, 0.5),
                }),
                "flatCam": ("aiFlat", {"color": (0.8, 0.2, 0.1)}),
            },
            connections=[("flatCam.outColor", "rs1.camera")],
        )
        tr = cycles_graph.Translator(cmds, _StubResolver())
        mat = cycles_materials.read_material(cmds, "rs1", translator=tr)
        self.assertIsNotNone(mat.ray_switch)
        self.assertIsNotNone(mat.ray_switch.slots["camera"].material)
        self.assertTrue(mat.ray_switch.slots["camera"].material.unlit)

        stage = Usd.Stage.CreateInMemory()
        prim = UsdShade.Material.Define(stage, "/Materials/rs1SG").GetPrim()
        done = cycles_materials.author_networks(stage, {"rs1SG": mat})
        self.assertIn("rs1SG", done)
        shader_ids = {
            UsdShade.Shader(p).GetIdAttr().Get()
            for p in stage.Traverse()
            if p.IsA(UsdShade.Shader)
        }
        self.assertIn("cycles:light_path", shader_ids)
        self.assertIn("cycles:mix_closure", shader_ids)
        self.assertIn("cycles:emission", shader_ids)


class TestUsageGapsUtilities(unittest.TestCase):
    def test_ai_state_float_variables(self):
        for var_idx, expected_id in (
            (8, "cycles:texture_coordinate"),  # u
            (9, "cycles:texture_coordinate"),  # v
            (6, "cycles:geometry"),            # bu
            (7, "cycles:geometry"),            # bv
            (5, "cycles:light_path"),          # Rl
        ):
            cmds = _FakeCmds({"sf": ("aiStateFloat", {"variable": var_idx})})
            tr = cycles_graph.Translator(cmds, _StubResolver())
            out = tr.translate_input("m.baseColor", "sf.outValue", is_data=True)
            self.assertIsNotNone(out, var_idx)
            self.assertIn(expected_id, _graph_ids(out))

        cmds = _FakeCmds({"sf": ("aiStateFloat", {"variable": 10})})  # area
        tr = cycles_graph.Translator(cmds, _StubResolver())
        out = tr.translate_input("m.baseColor", "sf.outValue", is_data=True)
        self.assertIsNone(out)
        reason = cycles_graph_utility.decline_reason(tr, "sf.outValue") or ""
        self.assertIn("area", reason)

    def test_ai_noise_graph(self):
        cmds = _FakeCmds({
            "n1": ("aiNoise", {
                "octaves": 4,
                "distortion": 0.25,
                "lacunarity": 2.0,
                "amplitude": 1.0,
                "scale": (2.0, 2.0, 2.0),
                "offset": (0.1, 0.2, 0.3),
                "coordSpace": 1,  # object
                "time": 0.0,
                "color1": (0.1, 0.2, 0.3),
                "color2": (0.9, 0.8, 0.7),
                "mode": 0,        # scalar
            }),
        })
        tr = cycles_graph.Translator(cmds, _StubResolver())
        out = tr.translate_input("m.baseColor", "n1.outColor", is_data=False)
        self.assertIsNotNone(out)
        ids = _graph_ids(out)
        self.assertIn("cycles:noise_texture", ids)
        self.assertIn("cycles:mix_color", ids)

    def test_ai_trigo_graph(self):
        for fn_idx in range(9):  # cos..tanh
            cmds = _FakeCmds(
                {
                    "sf": ("aiStateFloat", {"variable": 8}),
                    "t1": ("aiTrigo", {
                        "input": (0.5, 1.0, 1.5),
                        "function": fn_idx,
                        "units": 1,  # degrees
                        "frequency": 2.0,
                        "phase": 0.1,
                    }),
                },
                connections=[("sf.outValue", "t1.inputX")],
            )
            tr = cycles_graph.Translator(cmds, _StubResolver())
            out = tr.translate_input("m.baseColor", "t1.outColor", is_data=True)
            self.assertIsNotNone(out, fn_idx)
            self.assertIn("cycles:math", _graph_ids(out))

        # Constant-folded case produces a constant color node
        cmds = _FakeCmds({
            "t_const": ("aiTrigo", {
                "input": (0.0, 90.0, 180.0),
                "function": 1,  # sin
                "units": 1,     # degrees
                "frequency": 1.0,
                "phase": 0.0,
            }),
        })
        tr = cycles_graph.Translator(cmds, _StubResolver())
        out = tr.translate_input("m.baseColor", "t_const.outColor", is_data=True)
        self.assertIsNotNone(out)
        self.assertEqual(out.node.id, "cycles:color")


class TestUsageGapsWarnings(unittest.TestCase):
    def test_light_unsupported_controls_and_skydome_normalize(self):
        attrs = {
            "aiTransmission": 0.5,
            "aiCastVolumetricShadows": False,
            "aiMaxBounces": 3,
            "aiSamples": 4,
            "aiVolumeSamples": 4,
            "aiResolution": 512,
            "texture": "/tmp/sky.exr",
            "aiSamplingMode": 1,
            "aiAovIndirect": True,
            "aiPortalMode": 2,
        }
        w = maya_usd_lights.light_control_warnings(attrs)
        self.assertEqual(len(w), 6)

        area_defaults = maya_usd_lights.usdlux_for_maya_light(
            "aiAreaLight", {"aiTransmission": 0.0, "aiResolution": 512}
        )
        self.assertEqual(area_defaults.warnings, [])
        self.assertNotIn(maya_usd_lights.TRANSMISSION_VISIBILITY_PRIMVAR, area_defaults.primvars)
        area_trans_on = maya_usd_lights.usdlux_for_maya_light(
            "aiAreaLight", {"aiTransmission": 1.0, "aiResolution": 256}
        )
        self.assertEqual(area_trans_on.warnings, [])
        self.assertNotIn(maya_usd_lights.TRANSMISSION_VISIBILITY_PRIMVAR, area_trans_on.primvars)
        sky_defaults = maya_usd_lights.usdlux_for_maya_light(
            "aiSkyDomeLight", {"aiTransmission": 1.0, "aiResolution": 1000, "texture": "/tmp/sky.exr"}
        )
        self.assertEqual(sky_defaults.warnings, [])
        self.assertNotIn(maya_usd_lights.TRANSMISSION_VISIBILITY_PRIMVAR, sky_defaults.primvars)
        sky_trans_off = maya_usd_lights.usdlux_for_maya_light(
            "aiSkyDomeLight", {"transmission": 0.0}
        )
        self.assertTrue(any("transmission=0" in msg for msg in sky_trans_off.warnings))

        sky = arnold_lights.arnold_light("aiSkyDomeLight", {"aiNormalize": False})
        self.assertFalse(sky.params["normalize"])
        sky_w = maya_usd_lights._hdcycles_warnings(sky)
        self.assertTrue(any("normalize" in msg for msg in sky_w))

        quad = arnold_lights.arnold_light("areaLight", {"aiNormalize": False})
        quad_w = maya_usd_lights._hdcycles_warnings(quad)
        self.assertFalse(any("normalize" in msg for msg in quad_w))

    def test_shape_camera_and_options_warnings(self):
        cmds = _FakeCmds({
            "mesh1": ("mesh", {
                "aiAutobumpVisibility": 7,
                "aiDispPadding": 0.5,
                "aiSidedness": 127,
                "aiSmoothing": True,
                "aiStepSize": 0.2,
                "aiVolumePadding": 0.3,
            }),
            "cam1": ("camera", {
                "aiExposure": 1.0,
                "aiLensShift": (0.1, 0.0),
                "aiLensTiltAngle": (5.0, 0.0),
                "aiRollingShutter": 1,
                "aiRollingShutterDuration": 0.25,
                "aiShutterType": 1,
                "aiUvRemap": (0.5, 0.5, 0.0),
            }),
            "defaultArnoldRenderOptions": ("aiOptions", {
                "AASamples": 6,
                "GIDiffuseDepth": 3,
                "GISpecularDepth": 2,
                "GITotalDepth": 12,
                "GITransmissionDepth": 10,
                "GIVolumeDepth": 2,
                "GIDiffuseSamples": 4,
                "GISpecularSamples": 4,
                "GISssSamples": 4,
                "GITransmissionSamples": 4,
                "GIVolumeSamples": 4,
                "autoTransparencyDepth": 16,
                "asset_searchpath": "/some/path",
                "drivers": "defaultArnoldDriver",
                "ignoreImagers": True,
                "textureAutoGenerateTx": True,
                "textureAutomip": False,
                "textureAutotile": 32,
                "texturePerFileStats": True,
                "textureUseExistingTx": False,
            }),
        })
        self.assertEqual(len(cycles_render.arnold_shape_warnings(cmds, "mesh1")), 6)
        self.assertEqual(len(cycles_render.arnold_camera_warnings(cmds, "cam1")), 7)
        self.assertEqual(len(cycles_render.arnold_options_warnings(cmds)), 20)

    def test_default_shape_camera_options_emit_no_warnings(self):
        cmds = _FakeCmds({
            "mesh1": ("mesh", {k: v[0] for k, v in cycles_render.ARNOLD_SHAPE_UNSUPPORTED.items()}),
            "cam1": ("camera", {k: v[0] for k, v in cycles_render.ARNOLD_CAMERA_UNSUPPORTED.items()}),
            "defaultArnoldRenderOptions": ("aiOptions", {
                k: v[0] for k, v in cycles_render.ARNOLD_OPTIONS_UNSUPPORTED.items()
            }),
        })
        self.assertEqual(cycles_render.arnold_shape_warnings(cmds, "mesh1"), [])
        self.assertEqual(cycles_render.arnold_camera_warnings(cmds, "cam1"), [])
        self.assertEqual(cycles_render.arnold_options_warnings(cmds), [])


if __name__ == "__main__":
    unittest.main()
