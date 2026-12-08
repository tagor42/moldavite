"""Coat mapping: Arnold standard_surface / OpenPBR -> Cycles Principled BSDF (pure Python).

The relations (coat_affect_color power, coat_affect_roughness mix, coat colour exponent, OpenPBR coat
darkening) were measured against kick; tests/verify_cycles_coat.py checks them against kick itself. These
tests pin the mapping values and the authored node structure, including the textured paths and the
subsurface lobe.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cycles_materials as cm
from test_cycles_material_warnings import DiffuseRoughnessTests, Graph, fake_resolver

STANDARD_KINDS = ("standardSurface", "aiStandardSurface")


def quiet(kind, **attrs):
    """The mock Graph defaults every attribute to 0.5; switch off what the coat tests do not look at."""
    if kind == "openPBRSurface":
        return {"transmissionWeight": 0.0, "baseWeight": 1.0, "specularRoughnessAnisotropy": 0.0,
                "baseMetalness": 0.0, "coatWeight": 1.0, "coatDarkening": 0.0, "coatColor": (1.0, 1.0, 1.0),
                "coatIOR": 1.6, "fuzzWeight": 0.0, **attrs}
    return {"transmission": 0.0, "base": 1.0, "specularAnisotropy": 0.0, "metalness": 0.0, "coat": 1.0,
            "coatAffectColor": 0.0, "coatAffectRoughness": 0.0, "coatColor": (1.0, 1.0, 1.0), "coatIOR": 1.5,
            "sheen": 0.0, **attrs}


def map_values(kind, **attrs):
    graph = Graph()
    graph.add("S", kind, **quiet(kind, **attrs))
    get = cm._plain_get(graph, "S")
    return cm.standard_to_principled(get) if kind in STANDARD_KINDS else cm.openpbr_to_principled(get)


class AffectColorTests(unittest.TestCase):
    def test_base_colour_is_raised_to_one_plus_coat_times_affect(self):
        for kind in STANDARD_KINDS:
            with self.subTest(kind=kind):
                p = map_values(kind, coat=1.0, coatAffectColor=0.5, baseColor=(0.6, 0.3, 0.2), base=1.0)
                for got, want in zip(p["base_color"], (0.6, 0.3, 0.2)):
                    self.assertAlmostEqual(got, want ** 1.5)
                self.assertAlmostEqual(p["_coat_color_power"], 1.5)

    def test_power_uses_the_coat_weight_and_comes_before_the_base_weight(self):
        p = map_values("aiStandardSurface", coat=0.5, coatAffectColor=1.0, baseColor=(0.4, 0.4, 0.4), base=0.8)
        self.assertAlmostEqual(p["base_color"][0], 0.8 * 0.4 ** 1.5)

    def test_no_affect_leaves_the_colour_alone(self):
        p = map_values("aiStandardSurface", coat=1.0, coatAffectColor=0.0, baseColor=(0.6, 0.3, 0.2))
        self.assertEqual(p["base_color"], (0.6, 0.3, 0.2))
        self.assertNotIn("_coat_color_power", p)
        p = map_values("aiStandardSurface", coat=0.0, coatAffectColor=1.0, baseColor=(0.6, 0.3, 0.2))
        self.assertEqual(p["base_color"], (0.6, 0.3, 0.2))

    def test_subsurface_colour_is_raised_too(self):
        p = map_values("aiStandardSurface", coat=1.0, coatAffectColor=1.0, subsurface=1.0,
                       subsurfaceColor=(0.9, 0.5, 0.4))
        for got, want in zip(p["_subsurface_color"], (0.9, 0.5, 0.4)):
            self.assertAlmostEqual(got, want ** 2.0)


class AffectRoughnessTests(unittest.TestCase):
    def test_squared_roughness_is_mixed_towards_one(self):
        for kind in STANDARD_KINDS:
            with self.subTest(kind=kind):
                p = map_values(kind, coat=1.0, coatRoughness=0.6, coatAffectRoughness=1.0, specularRoughness=0.1)
                self.assertAlmostEqual(p["roughness"], math.sqrt(0.01 + 0.99 * 0.36))
                p = map_values(kind, coat=0.5, coatRoughness=0.6, coatAffectRoughness=1.0, specularRoughness=0.2)
                self.assertAlmostEqual(p["roughness"], math.sqrt(0.04 + 0.96 * 0.18))

    def test_off_cases(self):
        p = map_values("aiStandardSurface", coat=1.0, coatRoughness=0.6, coatAffectRoughness=0.0,
                       specularRoughness=0.1)
        self.assertEqual(p["roughness"], 0.1)
        self.assertNotIn("_coat_roughen", p)
        p = map_values("aiStandardSurface", coat=1.0, coatRoughness=0.0, coatAffectRoughness=1.0,
                       specularRoughness=0.1)
        self.assertEqual(p["roughness"], 0.1)
        p = map_values("aiStandardSurface", coat=0.0, coatRoughness=0.9, coatAffectRoughness=1.0,
                       specularRoughness=0.1)
        self.assertEqual(p["roughness"], 0.1)

    def test_diffuse_roughness_is_untouched(self):
        p = map_values("aiStandardSurface", coat=1.0, coatRoughness=0.6, coatAffectRoughness=1.0,
                       diffuseRoughness=0.4)
        self.assertEqual(p["diffuse_roughness"], -0.4)


class CoatDarkeningTests(unittest.TestCase):
    def test_internal_reflectance(self):
        self.assertAlmostEqual(cm.coat_internal_reflectance(1.6), 0.651, places=3)
        self.assertAlmostEqual(cm.coat_internal_reflectance(2.0), 0.790, places=3)
        self.assertEqual(cm.coat_internal_reflectance(1.0), 0.0)

    def test_grey_albedo_is_darkened(self):
        p = map_values("openPBRSurface", coatWeight=1.0, coatIOR=1.6, coatDarkening=1.0, baseColor=(0.5, 0.5, 0.5))
        ki = cm.coat_internal_reflectance(1.6)
        self.assertAlmostEqual(p["base_color"][0], 0.5 * (1 - ki) / (1 - ki * 0.5))
        self.assertAlmostEqual(p["base_color"][0], 0.2588, places=3)
        self.assertEqual(p["_coat_darkening"][0], 1.6)

    def test_strength_is_darkening_times_coat_weight_squared(self):
        ki = cm.coat_internal_reflectance(1.6)
        full = 0.5 * (1 - ki) / (1 - ki * 0.5)
        p = map_values("openPBRSurface", coatWeight=0.5, coatDarkening=0.5, baseColor=(0.5, 0.5, 0.5))
        s = 0.5 * 0.5 * 0.5
        self.assertAlmostEqual(p["base_color"][0], 0.5 * (1 - s) + s * full)

    def test_off_cases(self):
        for attrs in (dict(coatDarkening=0.0), dict(coatWeight=0.0), dict(baseMetalness=1.0)):
            with self.subTest(attrs=attrs):
                p = map_values("openPBRSurface", **{"baseColor": (0.5, 0.3, 0.8), "coatDarkening": 1.0, **attrs})
                self.assertEqual(p["base_color"], (0.5, 0.3, 0.8))
                self.assertNotIn("_coat_darkening", p)

    def test_base_weight_is_part_of_the_albedo(self):
        p = map_values("openPBRSurface", baseWeight=0.5, coatDarkening=1.0, baseColor=(1.0, 1.0, 1.0))
        ki = cm.coat_internal_reflectance(1.6)
        self.assertAlmostEqual(p["base_color"][0], 0.5 * (1 - ki) / (1 - ki * 0.5))

    def test_standard_surface_has_no_darkening(self):
        p = map_values("aiStandardSurface", baseColor=(0.5, 0.5, 0.5))
        self.assertEqual(p["base_color"], (0.5, 0.5, 0.5))

    def test_subsurface_colour_is_darkened_like_the_base(self):
        # Arnold darkens the OpenPBR subsurface albedo under the coat as well (audit 6 Dec 2026: a skin under
        # coat 1 was 1.57x too bright without it, 1.07x with it).
        skin = (0.9, 0.55, 0.45)
        p = map_values("openPBRSurface", coatWeight=1.0, coatIOR=1.6, coatDarkening=1.0, subsurfaceWeight=1.0,
                       subsurfaceColor=skin)
        ki = cm.coat_internal_reflectance(1.6)
        for got, c in zip(p["_subsurface_color"], skin):
            self.assertAlmostEqual(got, c * (1 - ki) / (1 - ki * c))
        off = map_values("openPBRSurface", coatWeight=1.0, coatDarkening=0.0, subsurfaceWeight=1.0,
                         subsurfaceColor=skin)
        self.assertEqual(off["_subsurface_color"], skin)


class StandardSpecularWeightTests(unittest.TestCase):
    """Standard Surface's specular weighs the whole dielectric lobe (kick: black sphere, specular 0.5 was 1.14x under a
    dome with the F0-only level); Moldavite's kernel reads a negative specular_ior_level as that weight."""

    def test_weight_is_a_negative_level_except_zero_and_one(self):
        self.assertEqual(cm.standard_specular_level(1.0), 0.5)
        self.assertEqual(cm.standard_specular_level(0.0), 0.0)
        self.assertEqual(cm.standard_specular_level(-0.3), 0.0)
        self.assertEqual(cm.standard_specular_level(0.5), -0.5)
        self.assertEqual(cm.standard_specular_level(1.5), -1.5)

    def test_f0_scale_reads_both_conventions(self):
        self.assertEqual(cm.specular_f0_scale(0.5), 1.0)
        self.assertEqual(cm.specular_f0_scale(0.25), 0.5)
        self.assertEqual(cm.specular_f0_scale(-0.6), 0.6)
        self.assertEqual(cm.specular_f0_scale(0.0), 0.0)

    def test_standard_surfaces_use_the_lobe_weight_openpbr_keeps_the_level(self):
        for kind in STANDARD_KINDS:
            with self.subTest(kind=kind):
                self.assertEqual(map_values(kind, coat=0.0, specular=0.5)["specular_ior_level"], -0.5)
                self.assertEqual(map_values(kind, coat=0.0, specular=1.0)["specular_ior_level"], 0.5)
        # OpenPBR's specular_weight scales F0 (the Cycles level); the legacy shaders render as standard_surface.
        p = map_values("openPBRSurface", coatWeight=0.0, specularWeight=0.5, specularIOR=1.5)
        self.assertAlmostEqual(p["specular_ior_level"], 0.25)
        legacy = cm.openpbr_to_principled(cm._plain_get(_openpbr_graph(specularWeight=0.5), "S"), standard_coat=True)
        self.assertEqual(legacy["specular_ior_level"], -0.5)


def _openpbr_graph(**attrs):
    graph = Graph()
    graph.add("S", "openPBRSurface", **quiet("openPBRSurface", coatWeight=0.0, **attrs))
    return graph


class SpecularUnderCoatTests(unittest.TestCase):
    def test_openpbr_specular_ior_is_relative_to_the_coat(self):
        f0 = lambda n: ((n - 1) / (n + 1)) ** 2
        self.assertAlmostEqual(cm.coat_specular_scale(1.5, 1.6, 1.0), f0(1.5 / 1.6) / f0(1.5))
        self.assertAlmostEqual(cm.coat_specular_scale(1.5, 1.6, 1.0), 0.026, places=3)
        self.assertAlmostEqual(cm.coat_specular_scale(1.5, 2.0, 1.0), 0.51, places=2)
        self.assertLess(cm.coat_specular_scale(1.5, 1.3, 1.0), 0.2)

    def test_no_change_without_coat_or_with_a_vacuum_coat(self):
        self.assertEqual(cm.coat_specular_scale(1.5, 1.6, 0.0), 1.0)
        self.assertEqual(cm.coat_specular_scale(1.5, 1.0, 1.0), 1.0)
        self.assertEqual(cm.coat_specular_scale(1.0, 1.6, 1.0), 1.0)

    def test_partial_coat_weight_is_between(self):
        full, half = cm.coat_specular_scale(1.5, 1.6, 1.0), cm.coat_specular_scale(1.5, 1.6, 0.5)
        self.assertLess(full, half)
        self.assertLess(half, 1.0)
        self.assertGreater(half, 0.5 * (1.0 + full) * 0.7)

    def test_mapping_scales_the_ior_level(self):
        p = map_values("openPBRSurface", coatWeight=1.0, specularWeight=1.0, specularIOR=1.5, coatIOR=1.6)
        self.assertAlmostEqual(p["specular_ior_level"], 0.5 * cm.coat_specular_scale(1.5, 1.6, 1.0))
        p = map_values("openPBRSurface", coatWeight=0.0, specularWeight=1.0, specularIOR=1.5)
        self.assertEqual(p["specular_ior_level"], 0.5)

    def test_standard_surface_is_unchanged(self):
        for kind in STANDARD_KINDS:
            p = map_values(kind, coat=1.0, specular=1.0, coatIOR=2.0)
            self.assertEqual(p["specular_ior_level"], 0.5)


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

    @staticmethod
    def ids(prim):
        return [shader.id for shader in prim.shaders.values()]

    def test_white_coat_colour_authors_no_tint_nodes(self):
        for kind in (*STANDARD_KINDS, "openPBRSurface"):
            with self.subTest(kind=kind):
                _, prim = self.shaders(f"{kind}White", kind)
                self.assertNotIn("cycles:layer_weight", self.ids(prim))
                self.assertEqual(prim.shaders["CyclesPrincipled"].inputs["coat_tint"].value, (1.0, 1.0, 1.0))

    def test_coloured_coat_authors_the_angle_compensation(self):
        for kind, angle in (("aiStandardSurface", 0.0), ("standardSurface", 0.0), ("openPBRSurface", 0.5)):
            with self.subTest(kind=kind):
                material, prim = self.shaders(f"{kind}Tint", kind, coatColor=(0.9, 0.5, 0.2))
                self.assertEqual(material.params["_coat_tint_angle"], angle)
                node = prim.shaders["CyclesPrincipled"]
                tint = node.inputs["coat_tint"].source.owner
                self.assertEqual(tint.id, "cycles:combine_color")
                self.assertEqual(self.ids(prim).count("cycles:layer_weight"), 1)
                powers = [s for name, s in prim.shaders.items() if name.startswith("CoatPow")]
                self.assertEqual([p.inputs["value1"].value for p in powers], [0.9, 0.5, 0.2])
                for p in powers:
                    self.assertEqual(p.inputs["math_type"].value, "power")
                    self.assertIsNotNone(p.inputs["value2"].source)
                exponent = prim.shaders["CoatExponent_coat"]
                ior = 1.6 if kind == "openPBRSurface" else 1.5
                self.assertAlmostEqual(exponent.inputs["value2"].value, (1.0 - angle) / ior)
                self.assertAlmostEqual(exponent.inputs["value3"].value, angle)
                self.assertAlmostEqual(prim.shaders["CoatInside_coat"].inputs["value3"].value, ior * ior - 1.0)

    def test_no_tint_nodes_without_a_coat(self):
        _, prim = self.shaders("NoCoat", "aiStandardSurface", coat=0.0, coatColor=(0.9, 0.5, 0.2))
        self.assertNotIn("cycles:layer_weight", self.ids(prim))

    def test_coat_colour_texture_gets_the_compensation(self):
        g = self.graph
        g.file("TintMap", colorSpace="sRGB")
        g.add("TexTint", "aiStandardSurface", **quiet("aiStandardSurface"))
        g.wire("TintMap.outColor", "TexTint.coatColor")
        material = cm.read_material(g, "TexTint")
        self.assertIn("coat_tint", material.textures)
        prim, _ = self._author("TexTintSG", material)
        node = prim.shaders["CyclesPrincipled"]
        self.assertEqual(node.inputs["coat_tint"].source.owner.id, "cycles:combine_color")
        self.assertIn("cycles:layer_weight", self.ids(prim))
        self.assertTrue(any(name.startswith("Pow") for name in prim.shaders))

    def test_textured_base_colour_gets_the_power_before_the_weight(self):
        g = self.graph
        g.file("BaseMap", colorSpace="sRGB")
        g.add("TexBase", "aiStandardSurface", **quiet("aiStandardSurface", coat=1.0, coatAffectColor=1.0, base=0.8))
        g.wire("BaseMap.outColor", "TexBase.baseColor")
        material = cm.read_material(g, "TexBase")
        self.assertEqual(material.base_chain[0], ("power", 2.0))
        self.assertEqual(material.base_chain[1][0], "multiply")
        prim, _ = self._author("TexBaseSG", material)
        node = prim.shaders["CyclesPrincipled"]
        mix = node.inputs["base_color"].source.owner
        self.assertEqual(mix.id, "cycles:mix_color")                      # the weight, after the power
        self.assertEqual(mix.inputs["a"].source.owner.id, "cycles:combine_color")
        powers = [s for name, s in prim.shaders.items() if name.startswith("Pow")]
        self.assertEqual(len(powers), 3)
        self.assertTrue(all(p.inputs["value2"].value == 2.0 for p in powers))

    def test_textured_base_colour_gets_the_darkening(self):
        g = self.graph
        g.file("BaseMap", colorSpace="sRGB")
        g.add("DarkTex", "openPBRSurface", **quiet("openPBRSurface", coatDarkening=1.0))
        g.wire("BaseMap.outColor", "DarkTex.baseColor")
        material = cm.read_material(g, "DarkTex")
        self.assertEqual(material.base_chain[-1][0], "darken")
        prim, _ = self._author("DarkTexSG", material)
        node = prim.shaders["CyclesPrincipled"]
        self.assertEqual(node.inputs["base_color"].source.owner.id, "cycles:combine_color")
        ki = cm.coat_internal_reflectance(1.6)
        gain = [s for name, s in prim.shaders.items() if name.startswith("DarkenF")]
        self.assertEqual(len(gain), 3)
        self.assertTrue(all(abs(s.inputs["value1"].value - (1.0 - ki)) < 1e-9 for s in gain))

    def test_textured_roughness_carries_the_roughening(self):
        g = self.graph
        g.file("RoughMap", colorSpace="Raw")
        g.add("TexRough", "aiStandardSurface", **quiet("aiStandardSurface", coat=1.0, coatRoughness=0.6,
                                                       coatAffectRoughness=1.0))
        g.wire("RoughMap.outAlpha", "TexRough.specularRoughness")
        material = cm.read_material(g, "TexRough")
        weight = 0.36
        self.assertIn(f"roughen:{weight!r}", material.textures["roughness"].scalar_operations)
        prim, _ = self._author("TexRoughSG", material)
        mix = prim.shaders["RoughenMix_roughness"]
        self.assertAlmostEqual(mix.inputs["value2"].value, 1.0 - weight)
        self.assertAlmostEqual(mix.inputs["value3"].value, weight)
        self.assertEqual(prim.shaders["Roughen_roughness"].inputs["math_type"].value, "sqrt")

    def test_subsurface_lobe_colour_is_raised_before_the_albedo_curve(self):
        # constant colours: the SSS lobe carries sss_albedo(colour ^ power)
        _, prim = self.shaders("SssConst", "aiStandardSurface", subsurface=0.5, coatAffectColor=1.0,
                               baseColor=(0.2, 0.3, 0.4), subsurfaceColor=(0.9, 0.5, 0.4))
        curve = cm.SSS_TYPES[1][2]
        sss = prim.shaders["CyclesPrincipled_subsurface"]
        self.assertEqual(sss.inputs["base_color"].value, cm.sss_albedo(tuple(c ** 2 for c in (0.9, 0.5, 0.4)), curve))
        diffuse = prim.shaders["CyclesPrincipled_diffuse"]
        for got, want in zip(diffuse.inputs["base_color"].value, (0.2, 0.3, 0.4)):
            self.assertAlmostEqual(got, want ** 2)

    def test_subsurface_colour_texture_gets_power_then_albedo_curve(self):
        g = self.graph
        g.file("SkinMap", colorSpace="sRGB")
        g.add("SssTex", "aiStandardSurface", **quiet("aiStandardSurface", subsurface=0.6, coatAffectColor=0.5))
        g.wire("SkinMap.outColor", "SssTex.subsurfaceColor")
        material = cm.read_material(g, "SssTex")
        operations = material.textures[cm.SSS_COLOR].scalar_operations
        self.assertEqual(operations, ())          # the lobe split adds the operations
        lobes = cm._subsurface_lobes(material)
        sss = lobes[2]
        ops = sss.textures["base_color"].scalar_operations
        self.assertEqual(ops[0], "pow:1.5")
        self.assertTrue(ops[1].startswith("sss_albedo:"))
        prim, _ = self._author("SssTexSG", material)
        self.assertEqual(prim.shaders["CyclesPrincipled_subsurface"].inputs["base_color"].source.owner.id,
                         "cycles:combine_color")

    def test_openpbr_subsurface_colour_texture_gets_darkening_then_albedo_curve(self):
        g = self.graph
        g.file("SkinMapPbr", colorSpace="sRGB")
        g.add("SssPbr", "openPBRSurface", **quiet("openPBRSurface", subsurfaceWeight=0.6, coatDarkening=1.0))
        g.wire("SkinMapPbr.outColor", "SssPbr.subsurfaceColor")
        material = cm.read_material(g, "SssPbr")
        ior, strength = material.params["_coat_darkening"]
        ops = cm._subsurface_lobes(material)[2].textures["base_color"].scalar_operations
        self.assertEqual(ops[0], f"darken:{ior!r},{strength!r}")
        self.assertTrue(ops[1].startswith("sss_albedo:"))
        prim, _ = self._author("SssPbrSG", material)
        ids = self.ids(prim)
        self.assertIn("cycles:separate_color", ids)
        self.assertTrue(any(name.startswith("Darken") for name in prim.shaders), sorted(prim.shaders))

    def test_both_subsurface_lobes_keep_the_coat_tint_compensation(self):
        _, prim = self.shaders("SssTint", "aiStandardSurface", subsurface=0.5, coatColor=(0.9, 0.5, 0.2))
        for name in ("CyclesPrincipled_diffuse", "CyclesPrincipled_subsurface"):
            self.assertEqual(prim.shaders[name].inputs["coat_tint"].source.owner.id, "cycles:combine_color")
        self.assertEqual(self.ids(prim).count("cycles:layer_weight"), 2)

    def test_connected_affect_is_a_texture_of_the_per_pixel_mapping(self):
        # coatAffectColor is read per pixel (tests/test_cycles_textured_layers.py checks the values)
        g = self.graph
        g.file("AffectMap", colorSpace="Raw")
        g.add("Wired", "aiStandardSurface", **quiet("aiStandardSurface", coat=1.0, coatAffectColor=0.5))
        g.wire("AffectMap.outAlpha", "Wired.coatAffectColor")
        material = cm.read_material(g, "Wired")
        self.assertEqual(material.warnings, [])
        self.assertIn("_coat_affect_color", material.textures)
        self.assertTrue(material.params["_coat_power_px"])
        self.assertNotIn("_coat_color_power", material.params)
        self.assertEqual(material.base_chain, [("power_px",)])


if __name__ == "__main__":
    unittest.main()
