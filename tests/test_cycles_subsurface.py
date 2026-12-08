"""Subsurface mapping: Arnold standard_surface / OpenPBR -> Cycles Principled BSDF (pure Python).

The constants (radius factors, albedo curve) are fitted against kick by tests/attribute_sweep.py;
tests/verify_cycles_subsurface.py checks them against kick itself. These tests pin the structure:
which Cycles method each Arnold subsurface type selects, that the diffuse and subsurface lobes keep
separate colours, and that a subsurface colour texture reaches the subsurface lobe as a texture.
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


def quiet(kind, **attrs):
    """The mock Graph defaults every attribute to 0.5: no transmission, no coat, no sheen, base weight 1."""
    if kind == "openPBRSurface":
        return {"transmissionWeight": 0.0, "baseWeight": 1.0, "specularRoughnessAnisotropy": 0.0, "coatWeight": 0.0,
                "fuzzWeight": 0.0, **attrs}
    return {"transmission": 0.0, "base": 1.0, "specularAnisotropy": 0.0, "coat": 0.0, "coatAffectColor": 0.0,
            "coatAffectRoughness": 0.0, "sheen": 0.0, **attrs}


def curve(kind):
    """The colour curve of the subsurface lobe for a shader kind (Maya's default type: randomwalk)."""
    return cm.OPENPBR_SSS[2] if kind == "openPBRSurface" else cm.SSS_TYPES[1][2]


def principled(prim):
    return sorted(name for name, shader in prim.shaders.items() if shader.id == "cycles:principled_bsdf")


class MappingTests(unittest.TestCase):
    def setUp(self):
        self.graph = Graph()

    def params(self, kind, **attrs):
        self.graph.add("Skin", kind, **quiet(kind, **attrs))
        return cm.standard_to_principled(cm._plain_get(self.graph, "Skin")) if kind in STANDARD_KINDS \
            else cm.openpbr_to_principled(cm._plain_get(self.graph, "Skin"))

    def test_type_selects_method_and_radius_factor(self):
        for sss_type, (method, factor, curve) in cm.SSS_TYPES.items():
            for kind in STANDARD_KINDS:
                with self.subTest(type=sss_type, kind=kind):
                    p = self.params(kind, subsurface=1.0, subsurfaceType=sss_type, subsurfaceScale=2.0)
                    self.assertEqual(p["subsurface_method"], method)
                    self.assertAlmostEqual(p["subsurface_scale"], 2.0 * factor)
        self.assertEqual(cm.SSS_TYPES[0][0], "burley")
        self.assertEqual(cm.SSS_TYPES[1][0], cm.SSS_TYPES[2][0])

    def test_type_selects_the_colour_curve(self):
        for sss_type, (method, factor, curve) in cm.SSS_TYPES.items():
            with self.subTest(type=sss_type):
                p = self.params("aiStandardSurface", subsurface=1.0, subsurfaceType=sss_type)
                self.assertEqual(p["_subsurface_curve"], curve)
        for got, want in zip(cm.sss_albedo((0.3, 0.5, 0.9), cm.SSS_TYPES[0][2]), (0.3, 0.5, 0.9)):
            self.assertLess(abs(got - want), 0.1)      # burley is close to the colour itself, unlike the random walk
        self.assertNotEqual(cm.SSS_TYPES[0][2], cm.SSS_TYPES[1][2])
        p = self.params("openPBRSurface", subsurfaceWeight=1.0)
        self.assertEqual(p["_subsurface_curve"], cm.OPENPBR_SSS[2])

    def test_unknown_or_missing_type_is_randomwalk(self):
        self.assertEqual(cm.subsurface_method(7), cm.SSS_TYPES[1])
        p = self.params("aiStandardSurface", subsurface=1.0, subsurfaceScale=1.0)  # no subsurfaceType attribute
        self.assertEqual(p["subsurface_method"], "random_walk")

    def test_standard_radius_and_anisotropy(self):
        p = self.params("aiStandardSurface", subsurface=1.0, subsurfaceType=1, subsurfaceScale=1.0,
                        subsurfaceRadius=(1.0, 0.2, 0.1), subsurfaceAnisotropy=-0.6)
        self.assertEqual(p["subsurface_radius"], (1.0, 0.2, 0.1))
        self.assertAlmostEqual(p["subsurface_anisotropy"], -0.6 * cm.SSS_ANISOTROPY_SCALE)
        p = self.params("aiStandardSurface", subsurface=1.0, subsurfaceType=1, subsurfaceAnisotropy=3.0)
        self.assertAlmostEqual(p["subsurface_anisotropy"], cm.SSS_ANISOTROPY_SCALE)   # clamped to 1, then scaled

    def test_openpbr_radius_and_anisotropy(self):
        p = self.params("openPBRSurface", subsurfaceWeight=1.0, subsurfaceRadius=2.0,
                        subsurfaceRadiusScale=(1.0, 0.5, 0.25), subsurfaceScatterAnisotropy=0.5)
        method, factor, curve = cm.OPENPBR_SSS
        self.assertEqual(p["subsurface_method"], method)
        self.assertAlmostEqual(p["subsurface_scale"], 2.0 * factor)
        self.assertEqual(p["subsurface_radius"], (1.0, 0.5, 0.25))
        self.assertAlmostEqual(p["subsurface_anisotropy"], 0.5 * cm.SSS_ANISOTROPY_SCALE)

    def test_anisotropy_is_scaled_for_cycles_random_walk(self):
        # Cycles keeps the mean free path, so its walk reacts to g about twice as strongly as Arnold's.
        self.assertAlmostEqual(cm.SSS_ANISOTROPY_SCALE, 0.7)
        self.assertAlmostEqual(cm.sss_anisotropy(0.0), 0.0)
        self.assertAlmostEqual(cm.sss_anisotropy(0.8), 0.56)
        self.assertAlmostEqual(cm.sss_anisotropy(-2.0), -0.7)
        p = self.params("standardSurface", subsurface=1.0, subsurfaceAnisotropy=0.5)
        self.assertAlmostEqual(p["subsurface_anisotropy"], 0.35)

    def test_subsurface_colour_stays_out_of_base_colour(self):
        for kind, weight in (("aiStandardSurface", "subsurface"), ("standardSurface", "subsurface"),
                             ("openPBRSurface", "subsurfaceWeight")):
            with self.subTest(kind=kind):
                p = self.params(kind, **{weight: 0.5}, baseColor=(0.2, 0.4, 0.6), subsurfaceColor=(0.9, 0.1, 0.1))
                self.assertEqual(p["base_color"], (0.2, 0.4, 0.6))
                self.assertEqual(p["_subsurface_color"], (0.9, 0.1, 0.1))
                self.assertEqual(p["subsurface_weight"], 0.5)

    def test_no_subsurface_colour_without_weight(self):
        p = self.params("aiStandardSurface", subsurface=0.0)
        self.assertNotIn("_subsurface_color", p)

    def test_transmission_colour_no_longer_blends_into_base(self):
        p = self.params("aiStandardSurface", base=1.0, baseColor=(1.0, 1.0, 1.0), transmission=0.5,
                        transmissionColor=(0.0, 0.0, 0.0))
        self.assertEqual(p["base_color"], (1.0, 1.0, 1.0))        # Arnold keeps the two colours apart
        self.assertEqual(p["_trans_color"], (0.0, 0.0, 0.0))

    def test_albedo_curve(self):
        self.assertEqual(cm.sss_albedo((0.0, 0.0, 0.0)), (0.0, 0.0, 0.0))
        grey = [cm.sss_albedo((x / 20,) * 3)[0] for x in range(21)]
        self.assertEqual(grey, sorted(grey))                       # monotonic
        self.assertTrue(all(0.0 <= value <= 1.0 for value in grey))
        self.assertGreater(cm.sss_albedo((0.3, 0.3, 0.3))[0], 0.3)  # Cycles' random walk is too dark at mid albedo
        self.assertLessEqual(cm.sss_albedo((1.0, 1.0, 1.0))[0], 1.0)
        self.assertEqual(cm.sss_albedo((0.9, 0.5, 0.2)), tuple(cm.sss_albedo((c,) * 3)[0] for c in (0.9, 0.5, 0.2)))


class AuthoringTests(unittest.TestCase):
    def setUp(self):
        self.graph = Graph()
        resolver = fake_resolver(self.graph)
        self.resolver = resolver.__enter__()
        self.addCleanup(resolver.__exit__, None, None, None)

    _author = DiffuseRoughnessTests._author

    def shaders(self, name, kind, **attrs):
        g = self.graph
        g.add(name, kind, **quiet(kind, **attrs))
        material = cm.read_material(g, name)
        prim, _ = self._author(f"{name}SG", material)
        return material, prim

    def weight(self, kind):
        return "subsurfaceWeight" if kind == "openPBRSurface" else "subsurface"

    def test_zero_weight_is_one_diffuse_principled(self):
        for kind in (*STANDARD_KINDS, "openPBRSurface"):
            with self.subTest(kind=kind):
                _, prim = self.shaders(f"{kind}Off", kind, **{self.weight(kind): 0.0})
                self.assertEqual(principled(prim), ["CyclesPrincipled"])
                self.assertEqual(prim.shaders["CyclesPrincipled"].inputs["subsurface_weight"].value, 0.0)

    def test_full_weight_is_one_principled_with_the_subsurface_colour(self):
        for kind in (*STANDARD_KINDS, "openPBRSurface"):
            with self.subTest(kind=kind):
                _, prim = self.shaders(f"{kind}Full", kind, **{self.weight(kind): 1.0},
                                       baseColor=(0.1, 0.1, 0.1), subsurfaceColor=(0.8, 0.5, 0.4))
                self.assertEqual(principled(prim), ["CyclesPrincipled"])
                node = prim.shaders["CyclesPrincipled"]
                self.assertEqual(node.inputs["subsurface_weight"].value, 1.0)
                self.assertEqual(node.inputs["base_color"].value, cm.sss_albedo((0.8, 0.5, 0.4), curve(kind)))
                self.assertEqual(node.inputs["subsurface_method"].value, "random_walk")
                self.assertNotIn("_subsurface_color", node.inputs)
                self.assertNotIn("subsurface_color", node.inputs)

    def test_partial_weight_mixes_a_diffuse_and_a_subsurface_principled(self):
        for kind in (*STANDARD_KINDS, "openPBRSurface"):
            with self.subTest(kind=kind):
                _, prim = self.shaders(f"{kind}Half", kind, **{self.weight(kind): 0.3},
                                       baseColor=(0.1, 0.2, 0.3), subsurfaceColor=(0.8, 0.5, 0.4))
                diffuse = prim.shaders["CyclesPrincipled_diffuse"]
                sss = prim.shaders["CyclesPrincipled_subsurface"]
                mix = prim.shaders["SubsurfaceMix"]
                self.assertEqual(diffuse.inputs["subsurface_weight"].value, 0.0)
                self.assertEqual(sss.inputs["subsurface_weight"].value, 1.0)
                self.assertEqual(diffuse.inputs["base_color"].value, (0.1, 0.2, 0.3))
                self.assertEqual(sss.inputs["base_color"].value, cm.sss_albedo((0.8, 0.5, 0.4), curve(kind)))
                self.assertAlmostEqual(mix.inputs["fac"].value, 0.3)
                self.assertEqual(mix.id, "cycles:mix_closure")
                self.assertIs(mix.inputs["closure1"].source, diffuse.outputs["BSDF"])
                self.assertIs(mix.inputs["closure2"].source, sss.outputs["BSDF"])
                self.assertIs(prim.surface_outputs["cycles"].source, mix.outputs["Closure"])
                # everything but the base colour and the subsurface lobe is shared
                for name in ("roughness", "ior", "specular_ior_level", "coat_weight", "metallic"):
                    self.assertEqual(diffuse.inputs[name].value, sss.inputs[name].value, name)

    def test_subsurface_colour_texture_reaches_the_subsurface_lobe(self):
        g = self.graph
        g.file("SkinMap", colorSpace="sRGB")
        for kind in (*STANDARD_KINDS, "openPBRSurface"):
            with self.subTest(kind=kind):
                name = f"{kind}Tex"
                g.add(name, kind, **quiet(kind, **{self.weight(kind): 0.6}))
                g.wire("SkinMap.outColor", f"{name}.subsurfaceColor")
                material = cm.read_material(g, name)
                self.assertIn(cm.SSS_COLOR, material.textures)
                self.assertTrue(material.textures[cm.SSS_COLOR].path.endswith("SkinMap.exr")
                                or material.textures[cm.SSS_COLOR].signal is not None)
                self.assertEqual(material.warnings, [])   # no longer reduced to a constant
                prim, _ = self._author(f"{name}SG", material)
                diffuse = prim.shaders["CyclesPrincipled_diffuse"]
                sss = prim.shaders["CyclesPrincipled_subsurface"]
                self.assertEqual(diffuse.inputs["base_color"].value, (0.5, 0.5, 0.5))  # the shader's own base colour
                source = sss.inputs["base_color"].source
                self.assertIsNotNone(source)
                self.assertEqual(source.owner.id, "cycles:combine_color")     # the albedo curve, per channel
                self.assertTrue(any(shader.id == "cycles:image_texture" for shader in prim.shaders.values()))

    def test_subsurface_weight_texture_drives_the_mix_factor(self):
        g = self.graph
        g.file("SssMask", colorSpace="Raw")
        name = "MaskedSkin"
        g.add(name, "aiStandardSurface", **quiet("aiStandardSurface", subsurface=0.0))
        g.wire("SssMask.outAlpha", f"{name}.subsurface")
        material = cm.read_material(g, name)
        self.assertIn("subsurface_weight", material.textures)
        prim, _ = self._author(f"{name}SG", material)
        mix = prim.shaders["SubsurfaceMix"]
        self.assertIsNotNone(mix.inputs["fac"].source)
        self.assertIn("CyclesPrincipled_diffuse", prim.shaders)

    def test_textured_scale_carries_the_radius_factor(self):
        g = self.graph
        g.file("ScaleMap", colorSpace="Raw")
        g.add("ScaledSkin", "aiStandardSurface", **quiet("aiStandardSurface", subsurface=1.0, subsurfaceType=0))
        g.wire("ScaleMap.outAlpha", "ScaledSkin.subsurfaceScale")
        material = cm.read_material(g, "ScaledSkin")
        factor = cm.SSS_TYPES[0][1]
        self.assertIn(f"scale:{factor!r}", material.textures["subsurface_scale"].scalar_operations)


if __name__ == "__main__":
    unittest.main()
