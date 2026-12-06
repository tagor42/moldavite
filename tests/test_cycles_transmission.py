"""Transmission mapping: Arnold standard_surface / OpenPBR transmission -> Cycles (pure Python).

The relations (glass colour per surface, the Fresnel-like loss of Arnold's shadow rays) were measured against
kick; tests/verify_cycles_transmission.py checks them against kick itself. These tests pin the mapping values
and the authored node structure, including the weight texture and the materials that must stay as they were.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cycles_materials as cm
from test_cycles_material_warnings import DiffuseRoughnessTests, Graph, fake_resolver
from test_cycles_sheen import STANDARD_KINDS, evaluate, map_values, quiet

PRINCIPLED = "cycles:principled_bsdf"


def source_node(port):
    return port.source.owner if port.source is not None else None


class MappingTests(unittest.TestCase):
    def test_glass_colour_is_squared_for_solid_and_direct_for_thin(self):
        colour = (0.8, 0.5, 0.3)
        self.assertEqual(cm.transmission_glass_color(colour, False), tuple(c * c for c in colour))
        self.assertEqual(cm.transmission_glass_color(colour, True), colour)
        self.assertEqual(cm.transmission_glass_color((2.0, -1.0, 0.5), True), (1.0, 0.0, 0.5))

    def test_loss_is_zero_at_normal_incidence_and_grows_with_angle_and_ior(self):
        self.assertEqual(cm.transmission_pass((1.0, 1.0, 1.0), 1.5, 1.0), (1.0, 1.0, 1.0))
        at45 = cm.transmission_pass((1.0,) * 3, 1.5, 0.7071)[0]
        at60 = cm.transmission_pass((1.0,) * 3, 1.5, 0.5)[0]
        self.assertAlmostEqual(1.0 - at45, 0.04, delta=0.01)             # fitted on kick: 4 % at 45 degrees
        self.assertAlmostEqual(1.0 - at60, 0.09, delta=0.015)            # and 9 % at 60
        self.assertLess(at60, at45)
        self.assertLess(cm.transmission_pass((1.0,) * 3, 2.0, 0.5)[0], at60)      # stronger step, stronger loss
        self.assertEqual(cm.transmission_pass((1.0,) * 3, 1.0, 0.1), (1.0, 1.0, 1.0))   # no refractive step

    def test_loss_scale_reference_and_floor(self):
        self.assertAlmostEqual(cm.transmission_loss_scale(1.5), 1.0)
        self.assertEqual(cm.transmission_loss_scale(0.5), 0.0)
        self.assertLess(cm.transmission_loss_scale(1.376), 1.0)

    def test_pass_colour_multiplies_per_channel(self):
        got = cm.transmission_pass((0.8, 0.5, 0.3), 1.5, 0.5)
        keep = cm.transmission_pass((1.0,) * 3, 1.5, 0.5)[0]
        for g, c in zip(got, (0.8, 0.5, 0.3)):
            self.assertAlmostEqual(g, c * keep)

    def test_standard_surface_keeps_colour_and_leaves_the_base(self):
        for kind in STANDARD_KINDS:
            with self.subTest(kind=kind):
                p = map_values(kind, transmission=1.0, baseColor=(0.8, 0.1, 0.1),
                               transmissionColor=(0.1, 0.3, 0.9))
                self.assertEqual(p["_trans_color"], (0.1, 0.3, 0.9))
                self.assertEqual(p["base_color"], (0.8, 0.1, 0.1))        # not blended any more
                self.assertEqual(p["transmission_weight"], 1.0)

    def test_openpbr_has_a_colour(self):
        p = map_values("openPBRSurface", transmissionWeight=0.7, transmissionColor=(0.2, 0.4, 0.6),
                       baseColor=(0.9, 0.9, 0.9))
        self.assertEqual(p["_trans_color"], (0.2, 0.4, 0.6))
        self.assertEqual(p["base_color"], (0.9, 0.9, 0.9))

    def test_no_transmission_adds_nothing(self):
        for kind in ("aiStandardSurface", "standardSurface", "openPBRSurface"):
            with self.subTest(kind=kind):
                p = map_values(kind, transmissionColor=(0.2, 0.4, 0.6))
                self.assertEqual(p["transmission_weight"], 0.0)
                self.assertNotIn("_trans_color", p)

    def test_thin_wall_flag_is_read(self):
        self.assertEqual(map_values("aiStandardSurface", transmission=1.0, thinWalled=1)["thin_wall"], 1)
        self.assertEqual(map_values("openPBRSurface", transmissionWeight=1.0, geometryThinWalled=1)["thin_wall"], 1)
        self.assertEqual(map_values("aiStandardSurface", transmission=1.0, thinWalled=0)["thin_wall"], 0)

    def test_the_old_aistandard_shader_keeps_its_tint_blend(self):
        self.assertIn(("Kt", "KtColor"), cm.AI_STANDARD_TINTS)
        legacy = cm.CyclesMaterial(params={"transmission_weight": 0.5, "base_color": (0.5,) * 3})
        self.assertIsNone(cm._transmission_lobes(legacy))               # no _trans_color: stays one Principled


class LobeTests(unittest.TestCase):
    def setUp(self):
        self.graph = Graph()
        resolver = fake_resolver(self.graph)
        self.resolver = resolver.__enter__()
        self.addCleanup(resolver.__exit__, None, None, None)

    def material(self, kind, **attrs):
        self.graph.add("M", kind, **quiet(kind, **attrs))
        return cm.read_material(self.graph, "M")

    def test_materials_without_transmission_have_no_lobes(self):
        self.assertIsNone(cm._transmission_lobes(self.material("aiStandardSurface", transmission=0.0)))
        self.assertIsNone(cm._transmission_lobes(self.material("openPBRSurface", transmissionWeight=0.0)))

    def test_full_weight_is_a_single_glass_lobe(self):
        material = self.material("aiStandardSurface", transmission=1.0, baseColor=(0.9, 0.2, 0.1),
                                 transmissionColor=(0.8, 0.5, 0.3), subsurface=0.5, sheen=0.7)
        kind, glass = cm._transmission_lobes(material)
        self.assertEqual(kind, "single")
        self.assertEqual(glass.params["transmission_weight"], 1.0)
        for got, want in zip(glass.params["base_color"], (0.64, 0.25, 0.09)):        # colour^2: crossed twice
            self.assertAlmostEqual(got, want)
        self.assertEqual(glass.params["subsurface_weight"], 0.0)
        self.assertEqual(glass.params["sheen_weight"], 0.0)
        self.assertEqual(glass.params["_trans_glass"], (0.8, 0.5, 0.3))
        self.assertNotIn("_trans_color", glass.params)

    def test_thin_wall_uses_the_colour_itself(self):
        material = self.material("aiStandardSurface", transmission=1.0, transmissionColor=(0.8, 0.5, 0.3),
                                 thinWalled=1)
        _, glass = cm._transmission_lobes(material)
        self.assertEqual(glass.params["base_color"], (0.8, 0.5, 0.3))
        self.assertEqual(glass.params["thin_wall"], 1)

    def test_partial_weight_mixes_the_opaque_rest_and_the_glass(self):
        material = self.material("aiStandardSurface", transmission=0.4, baseColor=(0.9, 0.2, 0.1),
                                 transmissionColor=(0.1, 0.3, 0.9))
        kind, rest, glass, weight_texture, weight = cm._transmission_lobes(material)
        self.assertEqual(kind, "mix")
        self.assertIsNone(weight_texture)
        self.assertAlmostEqual(weight, 0.4)
        self.assertEqual(rest.params["transmission_weight"], 0.0)
        self.assertEqual(rest.params["base_color"], (0.9, 0.2, 0.1))          # the rest keeps its own colour
        self.assertEqual(glass.params["transmission_weight"], 1.0)
        self.assertEqual(glass.params["base_color"], (0.1 * 0.1, 0.3 * 0.3, 0.9 * 0.9))

    def test_glass_lobe_keeps_the_specular_stack(self):
        material = self.material("aiStandardSurface", transmission=1.0, specularRoughness=0.2, specularIOR=1.376,
                                 coat=0.5, coatRoughness=0.1)
        _, glass = cm._transmission_lobes(material)
        for key in ("roughness", "ior", "coat_weight", "coat_roughness"):
            self.assertEqual(glass.params[key], material.params[key], key)

    def test_extra_roughness_is_ignored_with_a_warning(self):
        material = self.material("aiStandardSurface", transmission=1.0, specularRoughness=0.1,
                                 transmissionExtraRoughness=0.3)
        self.assertTrue(any("transmissionExtraRoughness" in w for w in material.warnings))
        _, glass = cm._transmission_lobes(material)
        self.assertAlmostEqual(glass.params["roughness"], 0.1)
        clear = self.material("aiStandardSurface", transmission=1.0, specularRoughness=0.1,
                              transmissionExtraRoughness=0.0)
        self.assertFalse(any("transmissionExtraRoughness" in w for w in clear.warnings))

    def test_weight_texture_gives_a_mix_driven_by_the_texture(self):
        self.graph.file("TransMap", colorSpace="Raw")
        self.graph.add("T", "aiStandardSurface", **quiet("aiStandardSurface", transmission=0.0))
        self.graph.wire("TransMap.outAlpha", "T.transmission")
        material = cm.read_material(self.graph, "T")
        self.assertIn("_trans_color", material.params)                  # the zero constant does not hide the colour
        kind, rest, glass, weight_texture, _ = cm._transmission_lobes(material)
        self.assertEqual(kind, "mix")
        self.assertIsNotNone(weight_texture)
        self.assertNotIn("transmission_weight", rest.textures)
        self.assertNotIn("transmission_weight", glass.textures)


class AuthoringTests(unittest.TestCase):
    def setUp(self):
        self.graph = Graph()
        resolver = fake_resolver(self.graph)
        self.resolver = resolver.__enter__()
        self.addCleanup(resolver.__exit__, None, None, None)

    _author = DiffuseRoughnessTests._author

    def shaders(self, name, kind, **attrs):
        self.graph.add(name, kind, **quiet(kind, **attrs))
        material = cm.read_material(self.graph, name)
        prim, _ = self._author(f"{name}SG", material)
        return material, prim

    def test_no_transmission_authors_the_plain_principled(self):
        _, prim = self.shaders("Plain", "aiStandardSurface", transmission=0.0, baseColor=(0.4, 0.2, 0.1))
        self.assertIn("CyclesPrincipled", prim.shaders)
        self.assertFalse([name for name in prim.shaders if name.startswith(("Glass", "TransmissionMix"))])
        self.assertEqual(prim.shaders["CyclesPrincipled"].inputs["transmission_weight"].value, 0.0)

    def test_full_transmission_authors_the_glass_with_a_pass_through(self):
        _, prim = self.shaders("Glass", "aiStandardSurface", transmission=1.0, transmissionColor=(0.8, 0.5, 0.3))
        glass = prim.shaders["CyclesPrincipled_glass"]
        self.assertEqual(glass.inputs["transmission_weight"].value, 1.0)
        for got, want in zip(glass.inputs["base_color"].value, (0.64, 0.25, 0.09)):
            self.assertAlmostEqual(got, want)
        mix = prim.shaders["GlassMix"]
        self.assertEqual(mix.id, "cycles:mix_closure")
        sides = source_node(mix.inputs["closure1"])                                   # camera and glossy rays
        self.assertIs(sides, prim.shaders["GlassSides"])
        self.assertIs(source_node(sides.inputs["closure1"]), glass)                   # front face
        self.assertIs(source_node(sides.inputs["closure2"]), prim.shaders["CyclesPrincipled_glass_back"])
        self.assertEqual(source_node(mix.inputs["closure2"]).id, "cycles:transparent_bsdf")
        self.assertIs(prim.surface_outputs["cycles"].source.owner, mix)
        self.assertNotIn("TransmissionMix", prim.shaders)

    def test_back_face_is_a_smooth_copy_of_the_glass(self):
        # a ray inside the glass meets a roughness 0 lobe: a delta lobe is not light-sampled through the wall
        _, prim = self.shaders("Back", "aiStandardSurface", transmission=1.0, specularRoughness=0.3,
                               transmissionColor=(0.8, 0.5, 0.3), specularIOR=1.376, coat=0.4)
        front, back = prim.shaders["CyclesPrincipled_glass"], prim.shaders["CyclesPrincipled_glass_back"]
        self.assertAlmostEqual(front.inputs["roughness"].value, 0.3)
        self.assertEqual(back.inputs["roughness"].value, 0.0)
        for key, port in front.inputs.items():
            if key != "roughness" and port.source is None:
                self.assertEqual(back.inputs[key].value, port.value, key)
        # back face and not a camera ray (a camera sees the outside of a leaf or pane from behind)
        inside = prim.shaders["GlassSides"].inputs["fac"].source.owner
        self.assertEqual(inside.inputs["math_type"].value, "multiply")
        self.assertEqual(inside.inputs["value1"].source.name, "backfacing")
        self.assertEqual(inside.inputs["value1"].source.owner.id, "cycles:geometry")
        not_camera = inside.inputs["value2"].source.owner
        self.assertEqual((not_camera.inputs["math_type"].value, not_camera.inputs["value1"].value), ("subtract", 1.0))
        self.assertEqual(not_camera.inputs["value2"].source.name, "is_camera_ray")

    def test_back_face_drops_a_roughness_texture(self):
        g = self.graph
        g.file("RoughMapBack", colorSpace="Raw")
        g.add("TexRoughBack", "aiStandardSurface", **quiet("aiStandardSurface", transmission=1.0))
        g.wire("RoughMapBack.outAlpha", "TexRoughBack.specularRoughness")
        prim, _ = self._author("TexRoughBackSG", cm.read_material(g, "TexRoughBack"))
        self.assertIsNotNone(prim.shaders["CyclesPrincipled_glass"].inputs["roughness"].source)
        back = prim.shaders["CyclesPrincipled_glass_back"].inputs["roughness"]
        self.assertIsNone(back.source)
        self.assertEqual(back.value, 0.0)

    def test_switch_is_shadow_ray_or_after_a_diffuse_bounce(self):
        _, prim = self.shaders("Switch", "aiStandardSurface", transmission=1.0)
        switch = source_node(prim.shaders["GlassMix"].inputs["fac"])
        self.assertEqual(switch.inputs["math_type"].value, "maximum")
        path = prim.shaders["GlassLightPath"]
        self.assertEqual(path.id, "cycles:light_path")
        self.assertIs(source_node(switch.inputs["value1"]), path)
        self.assertEqual(switch.inputs["value1"].source.name, "is_shadow_ray")
        bounce = source_node(switch.inputs["value2"])
        self.assertEqual(bounce.inputs["math_type"].value, "greater_than")
        self.assertEqual(bounce.inputs["value1"].source.name, "diffuse_depth")

    def test_pass_through_colour_and_loss_match_the_python_model(self):
        _, prim = self.shaders("Pass", "aiStandardSurface", transmission=1.0, transmissionColor=(0.8, 0.5, 0.3),
                               specularIOR=1.5)
        colour_in = source_node(prim.shaders["GlassTransparent"].inputs["color"])
        self.assertEqual(colour_in.id, "cycles:combine_color")
        facing = prim.shaders["GlassLayerWeight"]
        self.assertEqual(facing.inputs["blend"].value, 0.5)
        for cos_theta in (1.0, 0.7071, 0.5, 0.2):
            x = 1.0 - cos_theta
            prim.shaders["GlassLossInner"].inputs["value1"].source = None
            prim.shaders["GlassLossInner"].inputs["value1"].value = x
            prim.shaders["GlassLoss"].inputs["value2"].source = None
            prim.shaders["GlassLoss"].inputs["value2"].value = x
            want = cm.transmission_pass((0.8, 0.5, 0.3), 1.5, cos_theta)
            for channel, expected in zip("rgb", want):
                self.assertAlmostEqual(evaluate(colour_in.inputs[channel]), expected, places=6)

    def test_glass_loss_scales_with_the_ior(self):
        _, prim = self.shaders("Ior", "aiStandardSurface", transmission=1.0, specularIOR=1.376)
        inner = prim.shaders["GlassLossInner"]
        scale = cm.transmission_loss_scale(1.376)
        self.assertAlmostEqual(inner.inputs["value2"].value, scale * cm.TRANSMISSION_LOSS[1])
        self.assertAlmostEqual(inner.inputs["value3"].value, scale * cm.TRANSMISSION_LOSS[0])

    def test_partial_transmission_mixes_two_principleds_by_the_weight(self):
        _, prim = self.shaders("Half", "aiStandardSurface", transmission=0.4, baseColor=(0.9, 0.2, 0.1))
        mix = prim.shaders["TransmissionMix"]
        self.assertAlmostEqual(mix.inputs["fac"].value, 0.4)
        self.assertIs(source_node(mix.inputs["closure1"]), prim.shaders["CyclesPrincipled_opaque"])
        self.assertIs(source_node(mix.inputs["closure2"]), prim.shaders["GlassMix"])
        rest = prim.shaders["CyclesPrincipled_opaque"]
        self.assertEqual(rest.inputs["transmission_weight"].value, 0.0)
        self.assertEqual(rest.inputs["base_color"].value, (0.9, 0.2, 0.1))
        self.assertEqual(prim.shaders["CyclesPrincipled_glass"].inputs["transmission_weight"].value, 1.0)

    def test_openpbr_authors_the_same_structure(self):
        _, prim = self.shaders("Pbr", "openPBRSurface", transmissionWeight=1.0, transmissionColor=(0.8, 0.5, 0.3),
                               geometryThinWalled=1)
        glass = prim.shaders["CyclesPrincipled_glass"]
        self.assertEqual(glass.inputs["base_color"].value, (0.8, 0.5, 0.3))         # thin: the colour itself
        self.assertEqual(glass.inputs["thin_wall"].value, 1)
        self.assertEqual(prim.shaders["GlassMix"].id, "cycles:mix_closure")

    def test_weight_texture_drives_the_mix_and_the_constant_path_gives_the_same_lobes(self):
        g = self.graph
        g.file("TransMap2", colorSpace="Raw")
        g.add("TexTrans", "aiStandardSurface", **quiet("aiStandardSurface", transmission=0.0,
                                                       transmissionColor=(0.8, 0.5, 0.3)))
        g.wire("TransMap2.outAlpha", "TexTrans.transmission")
        prim, _ = self._author("TexTransSG", cm.read_material(g, "TexTrans"))
        mix = prim.shaders["TransmissionMix"]
        self.assertIsNotNone(mix.inputs["fac"].source)
        self.assertIn("CyclesPrincipled_opaque", prim.shaders)
        # the same glass nodes as the constant path
        _, constant = self.shaders("ConstTrans", "aiStandardSurface", transmission=0.5,
                                   transmissionColor=(0.8, 0.5, 0.3))
        self.assertEqual(sorted(name for name in prim.shaders if name.startswith(("Glass", "CyclesPrincipled_"))),
                         sorted(name for name in constant.shaders if name.startswith(("Glass", "CyclesPrincipled_"))))
        for name in ("CyclesPrincipled_glass", "CyclesPrincipled_opaque"):
            for key, port in constant.shaders[name].inputs.items():
                if port.source is None:
                    self.assertEqual(prim.shaders[name].inputs[key].value, port.value, (name, key))

    def test_subsurface_and_sheen_do_not_reach_the_glass_lobe(self):
        _, prim = self.shaders("Mixed", "aiStandardSurface", transmission=0.5, subsurface=0.5, sheen=0.8,
                               sheenRoughness=0.5, baseColor=(0.4, 0.3, 0.3), subsurfaceColor=(0.9, 0.5, 0.4))
        glass = prim.shaders["CyclesPrincipled_glass"]
        self.assertEqual(glass.inputs["sheen_weight"].value, 0.0)
        self.assertEqual(glass.inputs["subsurface_weight"].value, 0.0)
        self.assertNotIn("CyclesPrincipled_opaque_subsurface", [n for n in prim.shaders if "glass" in n])
        opaque = [n for n in prim.shaders if n.startswith("CyclesPrincipled_opaque")]
        self.assertTrue(opaque)
        self.assertTrue(any(prim.shaders[n].inputs["sheen_weight"].value > 0 for n in opaque))


if __name__ == "__main__":
    unittest.main()
