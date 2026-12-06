"""Sheen mapping: Arnold standard_surface sheen / OpenPBR fuzz -> Cycles Principled BSDF (pure Python).

The relations (sheen roughness curve, weight gain, base colour factor for a sheen colour below white, sheen
fading with metalness) were measured against kick; tests/verify_cycles_sheen.py checks them against kick itself.
These tests pin the mapping values and the authored node structure, including the textured paths and the
subsurface lobes.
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

STANDARD_KINDS = ("standardSurface", "aiStandardSurface")
WHITE = (1.0, 1.0, 1.0)


def quiet(kind, **attrs):
    """The mock Graph defaults every attribute to 0.5; switch off what the sheen tests do not look at."""
    if kind == "openPBRSurface":
        return {"transmissionWeight": 0.0, "baseWeight": 1.0, "specularRoughnessAnisotropy": 0.0,
                "baseMetalness": 0.0, "coatWeight": 0.0, "coatColor": WHITE, "coatDarkening": 0.0,
                "fuzzWeight": 0.0, "fuzzColor": WHITE, "fuzzRoughness": 0.5, **attrs}
    return {"transmission": 0.0, "base": 1.0, "specularAnisotropy": 0.0, "metalness": 0.0, "coat": 0.0,
            "coatColor": WHITE, "coatAffectColor": 0.0, "coatAffectRoughness": 0.0,
            "sheen": 0.0, "sheenColor": WHITE, "sheenRoughness": 0.3, **attrs}


def map_values(kind, **attrs):
    graph = Graph()
    graph.add("S", kind, **quiet(kind, **attrs))
    get = cm._plain_get(graph, "S")
    return cm.standard_to_principled(get) if kind in STANDARD_KINDS else cm.openpbr_to_principled(get)


class RoughnessAndWeightTests(unittest.TestCase):
    def test_roughness_curve_values(self):
        # cubic fitted on the albedo of kick's sheen against Cycles' (6 Dec 2026): the end points and the middle
        self.assertAlmostEqual(cm.sheen_roughness_curve(0.0), 0.3235)
        self.assertAlmostEqual(cm.sheen_roughness_curve(0.5), 0.41 * 0.125 - 1.1196 * 0.25 + 1.1894 * 0.5 + 0.3235)
        self.assertAlmostEqual(cm.sheen_roughness_curve(1.0), 0.41 - 1.1196 + 1.1894 + 0.3235)
        self.assertAlmostEqual(cm.sheen_roughness_curve(1.0), 0.8033, places=3)

    def test_roughness_curve_is_monotonic_and_clamped(self):
        values = [cm.sheen_roughness_curve(i / 20) for i in range(21)]
        self.assertEqual(values, sorted(values))
        self.assertEqual(cm.sheen_roughness_curve(-1.0), cm.sheen_roughness_curve(0.0))
        self.assertEqual(cm.sheen_roughness_curve(3.0), cm.sheen_roughness_curve(1.0))
        self.assertTrue(all(0.0 <= v <= 1.0 for v in values))

    def test_standard_surface_maps_weight_and_roughness(self):
        for kind in STANDARD_KINDS:
            with self.subTest(kind=kind):
                p = map_values(kind, sheen=0.5, sheenRoughness=0.8)
                self.assertAlmostEqual(p["sheen_weight"], 0.5 * cm.SHEEN_GAIN)
                self.assertAlmostEqual(p["sheen_roughness"], cm.sheen_roughness_curve(0.8))
                self.assertEqual(p["sheen_tint"], WHITE)

    def test_no_sheen_stays_no_sheen(self):
        for kind in STANDARD_KINDS:
            with self.subTest(kind=kind):
                p = map_values(kind, sheen=0.0, sheenColor=(0.4, 0.3, 0.2))
                self.assertEqual(p["sheen_weight"], 0.0)
                self.assertNotIn("_sheen_base_gain", p)

    def test_openpbr_fuzz_is_a_direct_copy(self):
        # Arnold's OpenPBR fuzz is Zeltner's model like Cycles' sheen: same roughness, weight and colour
        p = map_values("openPBRSurface", fuzzWeight=0.7, fuzzRoughness=0.35, fuzzColor=(1.0, 1.0, 1.0))
        self.assertEqual((p["sheen_weight"], p["sheen_roughness"], p["sheen_tint"]), (0.7, 0.35, WHITE))
        self.assertNotIn("_sheen_base_gain", p)
        self.assertNotIn("_sheen_metal", p)
        self.assertTrue(p["_fuzz_unbumped"])        # authored negative: the fuzz follows no normal map

    def test_only_openpbr_fuzz_is_unbumped(self):
        # Arnold's Standard Surface sheen follows the base normal; no sheen, no marker
        for kind in STANDARD_KINDS:
            with self.subTest(kind=kind):
                self.assertNotIn("_fuzz_unbumped", map_values(kind, sheen=0.6))
        self.assertNotIn("_fuzz_unbumped", map_values("openPBRSurface", fuzzWeight=0.0))


class BaseGainTests(unittest.TestCase):
    """Arnold's sheen takes 1 - w E from the base whatever the sheen colour; Cycles takes 1 - w max(colour) E."""

    def test_albedo_polynomial_matches_the_measured_table(self):
        # mean Cycles sheen albedo (white, weight 1) over the lit sphere, measured on a grey diffuse base
        for roughness, measured in ((0.3, 0.0077), (0.5, 0.0724), (0.7, 0.1971), (0.9, 0.3443), (1.0, 0.4139)):
            self.assertAlmostEqual(cm.sheen_albedo(roughness), measured, delta=0.001)
        self.assertEqual(cm.sheen_albedo(0.1), cm.sheen_albedo(0.3))

    def test_white_black_and_no_weight_need_no_gain(self):
        self.assertEqual(cm.sheen_base_gain(1.0, WHITE, 0.8), 1.0)
        self.assertEqual(cm.sheen_base_gain(1.0, (0.0, 0.0, 0.0), 0.8), 1.0)       # Arnold: a black sheen is off
        self.assertEqual(cm.sheen_base_gain(0.0, (0.5, 0.5, 0.5), 0.8), 1.0)
        self.assertEqual(cm.sheen_base_gain(1.0, (1.0, 0.4, 0.2), 0.8), 1.0)       # the largest channel is 1

    def test_gain_is_the_ratio_of_the_two_attenuations(self):
        e = 0.8 * cm.sheen_albedo(0.7)
        self.assertAlmostEqual(cm.sheen_base_gain(0.8, (0.5, 0.3, 0.2), 0.7), (1.0 - e) / (1.0 - 0.5 * e))
        self.assertLess(cm.sheen_base_gain(0.8, (0.5, 0.3, 0.2), 0.7), 1.0)

    def test_darker_colour_and_rougher_sheen_darken_the_base_more(self):
        self.assertLess(cm.sheen_base_gain(1.0, (0.3,) * 3, 0.8), cm.sheen_base_gain(1.0, (0.6,) * 3, 0.8))
        self.assertLess(cm.sheen_base_gain(1.0, (0.5,) * 3, 1.0), cm.sheen_base_gain(1.0, (0.5,) * 3, 0.5))

    def test_colour_above_white_brightens_and_is_bounded(self):
        gain = cm.sheen_base_gain(1.0, (1.5, 1.5, 1.5), 1.0)
        self.assertGreater(gain, 1.0)
        self.assertLessEqual(gain, 2.0)

    def test_mappings_carry_the_gain(self):
        for kind, attrs, weight in (("aiStandardSurface", dict(sheen=1.0, sheenRoughness=0.6), None),
                                    ("openPBRSurface", dict(fuzzWeight=1.0, fuzzRoughness=0.6), None)):
            with self.subTest(kind=kind):
                tint = (0.5, 0.3, 0.2)
                key = "sheenColor" if kind in STANDARD_KINDS else "fuzzColor"
                p = map_values(kind, **attrs, **{key: tint})
                want = cm.sheen_base_gain(p["sheen_weight"], tint, p["sheen_roughness"])
                self.assertAlmostEqual(p["_sheen_base_gain"], want)
                self.assertLess(want, 1.0)

    def test_standard_surface_gain_uses_the_weight_left_by_metalness(self):
        p = map_values("aiStandardSurface", sheen=1.0, sheenRoughness=0.6, sheenColor=(0.5,) * 3, metalness=0.5)
        want = cm.sheen_base_gain(0.5 * cm.SHEEN_GAIN, (0.5,) * 3, p["sheen_roughness"])
        self.assertAlmostEqual(p["_sheen_base_gain"], want)
        self.assertTrue(p["_sheen_metal"])


def evaluate(port):
    """Numerically evaluate an authored scalar math chain (add, multiply, multiply_add, subtract, maximum)."""
    if port.source is None:
        return port.value
    node = port.source.owner
    assert node.id == "cycles:math", node.id
    values = [evaluate(node.inputs[f"value{i}"]) for i in (1, 2, 3) if f"value{i}" in node.inputs]
    kind = node.inputs["math_type"].value
    if kind == "add":
        result = values[0] + values[1]
    elif kind == "subtract":
        result = values[0] - values[1]
    elif kind == "multiply":
        result = values[0] * values[1]
    elif kind == "multiply_add":
        result = values[0] * values[1] + values[2]
    elif kind == "maximum":
        result = max(values[0], values[1])
    else:
        raise AssertionError(kind)
    clamp = node.inputs.get("use_clamp")
    return min(1.0, max(0.0, result)) if clamp is not None and clamp.value else result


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

    def test_legacy_shaders_have_no_sheen(self):
        self.graph.add("L", "lambert")
        material = cm.read_material(self.graph, "L")
        self.assertEqual(material.params.get("sheen_weight", 0.0), 0.0)
        self.assertNotIn("_sheen_base_gain", material.params)

    def test_constants_reach_the_principled_node(self):
        _, prim = self.shaders("Cloth", "aiStandardSurface", sheen=0.6, sheenRoughness=0.4, baseColor=(0.4, 0.2, 0.1))
        node = prim.shaders["CyclesPrincipled"]
        self.assertAlmostEqual(node.inputs["sheen_weight"].value, 0.6 * cm.SHEEN_GAIN)
        self.assertAlmostEqual(node.inputs["sheen_roughness"].value, cm.sheen_roughness_curve(0.4))
        self.assertEqual(node.inputs["base_color"].value, (0.4, 0.2, 0.1))          # white sheen: no gain

    def test_dark_sheen_colour_scales_the_base_colour(self):
        material, prim = self.shaders("Felt", "aiStandardSurface", sheen=1.0, sheenRoughness=0.8,
                                      sheenColor=(0.5, 0.5, 0.5), baseColor=(0.4, 0.2, 0.1))
        gain = material.params["_sheen_base_gain"]
        node = prim.shaders["CyclesPrincipled"]
        for got, want in zip(node.inputs["base_color"].value, (0.4, 0.2, 0.1)):
            self.assertAlmostEqual(got, want * gain)
        self.assertEqual(node.inputs["sheen_tint"].value, (0.5, 0.5, 0.5))           # the lobe keeps its colour

    def test_constant_metalness_folds_into_the_standard_surface_weight(self):
        _, prim = self.shaders("MetalCloth", "aiStandardSurface", sheen=1.0, sheenRoughness=0.5, metalness=0.25)
        self.assertAlmostEqual(prim.shaders["CyclesPrincipled"].inputs["sheen_weight"].value,
                               0.75 * cm.SHEEN_GAIN)
        _, prim = self.shaders("FullMetal", "aiStandardSurface", sheen=1.0, metalness=1.0)
        self.assertEqual(prim.shaders["CyclesPrincipled"].inputs["sheen_weight"].value, 0.0)

    def test_openpbr_fuzz_keeps_its_weight_on_metal(self):
        _, prim = self.shaders("PbrMetal", "openPBRSurface", fuzzWeight=0.7, baseMetalness=1.0)
        self.assertEqual(prim.shaders["CyclesPrincipled"].inputs["sheen_weight"].value, 0.7)

    def test_textured_weight_carries_the_gain(self):
        g = self.graph
        g.file("WeightMap", colorSpace="Raw")
        g.add("TexWeight", "aiStandardSurface", **quiet("aiStandardSurface", sheen=0.5))
        g.wire("WeightMap.outAlpha", "TexWeight.sheen")
        material = cm.read_material(g, "TexWeight")
        self.assertIn(f"scale:{cm.SHEEN_GAIN!r}", material.textures["sheen_weight"].scalar_operations)
        prim, _ = self._author("TexWeightSG", material)
        scale = [s for name, s in prim.shaders.items() if name.startswith("Scale_")]
        self.assertEqual([s.inputs["value2"].value for s in scale], [cm.SHEEN_GAIN])

    def test_textured_roughness_carries_the_curve(self):
        g = self.graph
        g.file("RoughMap", colorSpace="Raw")
        g.add("TexRough", "aiStandardSurface", **quiet("aiStandardSurface", sheen=1.0))
        g.wire("RoughMap.outAlpha", "TexRough.sheenRoughness")
        material = cm.read_material(g, "TexRough")
        operations = material.textures["sheen_roughness"].scalar_operations
        self.assertEqual(len(operations), 1)
        self.assertTrue(operations[0].startswith("poly:"))
        prim, _ = self._author("TexRoughSG", material)
        node = prim.shaders["CyclesPrincipled"]
        self.assertEqual(node.inputs["sheen_roughness"].source.owner.inputs["math_type"].value, "add")
        # feed a constant through the authored chain: it must give the constant mapping
        for roughness in (0.0, 0.2, 0.55, 1.0, 1.7):
            prim.shaders["PolyX_sheen_roughness"].inputs["value1"].source = None
            prim.shaders["PolyX_sheen_roughness"].inputs["value1"].value = roughness
            self.assertAlmostEqual(evaluate(node.inputs["sheen_roughness"]), cm.sheen_roughness_curve(roughness))

    def test_openpbr_fuzz_roughness_is_authored_negative(self):
        # Moldavite's Cycles reads a negative sheen_roughness as unbumped fuzz, roughness -value
        for roughness, want in ((0.35, -0.35), (1.0, -1.0), (0.0, -cm.FUZZ_UNBUMPED_FLOOR)):
            with self.subTest(roughness=roughness):
                _, prim = self.shaders(f"Fuzz{int(roughness * 100)}", "openPBRSurface", fuzzWeight=0.7,
                                       fuzzRoughness=roughness)
                self.assertAlmostEqual(prim.shaders["CyclesPrincipled"].inputs["sheen_roughness"].value, want)
        _, prim = self.shaders("StdSheen", "aiStandardSurface", sheen=0.6, sheenRoughness=0.4)
        self.assertGreater(prim.shaders["CyclesPrincipled"].inputs["sheen_roughness"].value, 0.0)

    def test_textured_openpbr_fuzz_roughness_is_authored_negative(self):
        g = self.graph
        g.file("FuzzRough", colorSpace="Raw")
        g.add("TexFuzzRough", "openPBRSurface", **quiet("openPBRSurface", fuzzWeight=0.6))
        g.wire("FuzzRough.outAlpha", "TexFuzzRough.fuzzRoughness")
        material = cm.read_material(g, "TexFuzzRough")
        self.assertEqual(material.textures["sheen_roughness"].scalar_operations, ())
        prim, _ = self._author("TexFuzzRoughSG", material)
        node = prim.shaders["CyclesPrincipled"]
        self.assertEqual(node.inputs["sheen_roughness"].source.owner.inputs["math_type"].value, "multiply")
        clamp = prim.shaders["FuzzRoughClamp"].inputs["value1"]
        for roughness in (-0.5, 0.0, 0.3, 1.0, 1.7):
            clamp.source, clamp.value = None, roughness
            self.assertAlmostEqual(evaluate(node.inputs["sheen_roughness"]),
                                   cm.fuzz_unbumped_roughness(max(0.0, roughness)))

    def test_subsurface_lobes_keep_the_fuzz_unbumped(self):
        _, prim = self.shaders("FuzzSkin", "openPBRSurface", fuzzWeight=0.5, fuzzRoughness=0.4, subsurfaceWeight=0.6)
        principled = [s for name, s in prim.shaders.items() if s.id == "cycles:principled_bsdf"]
        self.assertGreater(len(principled), 1)
        for node in principled:
            if node.inputs.get("sheen_weight") is not None and node.inputs["sheen_weight"].value:
                self.assertAlmostEqual(node.inputs["sheen_roughness"].value, -0.4)

    def test_openpbr_fuzz_textures_are_not_remapped(self):
        g = self.graph
        g.file("FuzzMap", colorSpace="Raw")
        g.add("TexFuzz", "openPBRSurface", **quiet("openPBRSurface", fuzzWeight=0.5))
        g.wire("FuzzMap.outAlpha", "TexFuzz.fuzzWeight")
        g.wire("FuzzMap.outAlpha", "TexFuzz.fuzzRoughness")
        material = cm.read_material(g, "TexFuzz")
        self.assertEqual(material.textures["sheen_weight"].scalar_operations, ())
        self.assertEqual(material.textures["sheen_roughness"].scalar_operations, ())

    def test_textured_sheen_colour_gets_the_gain_per_pixel(self):
        g = self.graph
        g.file("TintMap", colorSpace="sRGB")
        g.add("TexTint", "aiStandardSurface", **quiet("aiStandardSurface", sheen=1.0, sheenRoughness=0.8,
                                                      baseColor=(0.4, 0.2, 0.1)))
        g.wire("TintMap.outColor", "TexTint.sheenColor")
        material = cm.read_material(g, "TexTint")
        self.assertNotIn("_sheen_base_gain", material.params)      # not a constant: the colour is a texture
        self.assertTrue(material.params["_sheen_gain_px"])
        prim, _ = self._author("TexTintSG", material)
        mix = prim.shaders["CyclesPrincipled"].inputs["base_color"].source.owner
        self.assertEqual((mix.id, mix.inputs["blend_type"].value), ("cycles:mix_color", "multiply"))
        constant = mix.inputs["a"].source.owner                    # the constant base colour, from a constant source
        self.assertEqual((constant.id, [constant.inputs[c].value for c in "rgb"]), ("cycles:combine_color", [0.4, 0.2, 0.1]))
        self.assertIn("cycles:separate_color", [s.id for s in prim.shaders.values()])

    def test_metallic_texture_scales_the_sheen_weight(self):
        g = self.graph
        g.file("MetalMap", colorSpace="Raw")
        g.add("TexMetal", "aiStandardSurface", **quiet("aiStandardSurface", sheen=0.8, sheenRoughness=0.5))
        g.wire("MetalMap.outAlpha", "TexMetal.metalness")
        material = cm.read_material(g, "TexMetal")
        prim, _ = self._author("TexMetalSG", material)
        node = prim.shaders["CyclesPrincipled"]
        self.assertIn("metallic", [name for name in node.inputs if node.inputs[name].source is not None])
        product = node.inputs["sheen_weight"].source.owner
        self.assertEqual(product.inputs["math_type"].value, "multiply")
        self.assertAlmostEqual(product.inputs["value2"].value, 0.8 * cm.SHEEN_GAIN)
        inverse = product.inputs["value1"].source.owner
        self.assertEqual((inverse.inputs["math_type"].value, inverse.inputs["value1"].value), ("subtract", 1.0))

    def test_textured_weight_fades_with_constant_metalness(self):
        g = self.graph
        g.file("WeightMap3", colorSpace="Raw")
        g.add("TexWeightMetal", "aiStandardSurface", **quiet("aiStandardSurface", sheen=0.5, metalness=0.25))
        g.wire("WeightMap3.outAlpha", "TexWeightMetal.sheen")
        material = cm.read_material(g, "TexWeightMetal")
        prim, _ = self._author("TexWeightMetalSG", material)
        product = prim.shaders["CyclesPrincipled"].inputs["sheen_weight"].source.owner
        self.assertEqual(product.inputs["math_type"].value, "multiply")
        self.assertAlmostEqual(product.inputs["value2"].value, 0.75)
        self.assertTrue(product.inputs["value1"].source.owner.id.startswith("cycles:"))
        # no metalness: the texture goes straight in
        g.file("WeightMap4", colorSpace="Raw")
        g.add("TexWeightDiel", "aiStandardSurface", **quiet("aiStandardSurface", sheen=0.5))
        g.wire("WeightMap4.outAlpha", "TexWeightDiel.sheen")
        prim, _ = self._author("TexWeightDielSG", cm.read_material(g, "TexWeightDiel"))
        self.assertFalse(any(name.startswith("SheenMetal") for name in prim.shaders))

    def test_metallic_texture_without_sheen_authors_nothing_extra(self):
        g = self.graph
        g.file("MetalMap2", colorSpace="Raw")
        g.add("NoSheenMetal", "aiStandardSurface", **quiet("aiStandardSurface", sheen=0.0))
        g.wire("MetalMap2.outAlpha", "NoSheenMetal.metalness")
        material = cm.read_material(g, "NoSheenMetal")
        prim, _ = self._author("NoSheenMetalSG", material)
        self.assertFalse(any(name.startswith("SheenMetal") for name in prim.shaders))
        self.assertEqual(prim.shaders["CyclesPrincipled"].inputs["sheen_weight"].value, 0.0)

    def test_textured_base_colour_gets_the_gain(self):
        g = self.graph
        g.file("BaseMap", colorSpace="sRGB")
        g.add("TexBase", "aiStandardSurface", **quiet("aiStandardSurface", sheen=1.0, sheenRoughness=0.8,
                                                      sheenColor=(0.5, 0.5, 0.5)))
        g.wire("BaseMap.outColor", "TexBase.baseColor")
        material = cm.read_material(g, "TexBase")
        gain = material.params["_sheen_base_gain"]
        prim, _ = self._author("TexBaseSG", material)
        node = prim.shaders["CyclesPrincipled"]
        mix = node.inputs["base_color"].source.owner
        self.assertEqual(mix.id, "cycles:mix_color")
        self.assertEqual(mix.inputs["blend_type"].value, "multiply")
        self.assertEqual(mix.inputs["b"].value, (gain, gain, gain))

    def test_both_subsurface_lobes_get_the_gain(self):
        material, prim = self.shaders("SkinFuzz", "aiStandardSurface", sheen=1.0, sheenRoughness=0.8,
                                      sheenColor=(0.5, 0.5, 0.5), subsurface=0.5, baseColor=(0.4, 0.3, 0.3),
                                      subsurfaceColor=(0.9, 0.5, 0.4))
        gain = material.params["_sheen_base_gain"]
        curve = cm.SSS_TYPES[1][2]
        diffuse = prim.shaders["CyclesPrincipled_diffuse"]
        for got, want in zip(diffuse.inputs["base_color"].value, (0.4, 0.3, 0.3)):
            self.assertAlmostEqual(got, want * gain)
        sss = prim.shaders["CyclesPrincipled_subsurface"]
        for got, want in zip(sss.inputs["base_color"].value, cm.sss_albedo((0.9, 0.5, 0.4), curve)):
            self.assertAlmostEqual(got, want * gain)
        for node in (diffuse, sss):
            self.assertAlmostEqual(node.inputs["sheen_weight"].value, cm.SHEEN_GAIN)

    def test_openpbr_fuzz_tint_gets_the_gain(self):
        material, prim = self.shaders("PbrFuzz", "openPBRSurface", fuzzWeight=1.0, fuzzRoughness=1.0,
                                      fuzzColor=(0.5, 0.3, 0.2), baseColor=(0.5, 0.5, 0.5))
        gain = material.params["_sheen_base_gain"]
        self.assertLess(gain, 0.8)         # an OpenPBR fuzz at roughness 1 takes 0.41 of the base at the mean
        node = prim.shaders["CyclesPrincipled"]
        self.assertAlmostEqual(node.inputs["base_color"].value[0], 0.5 * gain)
        self.assertEqual(node.inputs["sheen_tint"].value, (0.5, 0.3, 0.2))


if __name__ == "__main__":
    unittest.main()
