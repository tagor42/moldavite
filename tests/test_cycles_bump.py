"""Bump and normal mapping of Silica-Maya's Cycles materials against Arnold (kick 7.5.4), the unit-level contract.

The renders are checked by tests/verify_cycles_bump.py; these tests pin the graph the translator authors:
  * a height bump is a Cycles bump in object space (Arnold's bump2d / bump_map displaces along the object-space
    normal: ``use_object_space``), strength 1, distance = bumpDepth (a connected depth stays live, a held one keeps
    the evaluated value and says so);
  * the normal strength is not clamped (Arnold blends the normal with the unperturbed one, also past 1), and a
    strength above 1 is the multiply-add of procedural.strength_affine in front of the normal map;
  * aiNormalMap order / invert flags, bump2d aiFlipR / aiFlipG / aiSwapTangents, bumpInterp 2 (object space);
  * the coat normal of standardSurface, aiStandardSurface and openPBRSurface follows its own network, and a
    material without a coat normal is unchanged.
"""

from __future__ import annotations

import math
import unittest
from pathlib import Path

from test_cycles_graph_procedural import Usd, evaluate
from test_cycles_material_warnings import Graph, cm, fake_resolver

import cycles_graph_procedural as procedural

try:
    from pxr import UsdShade
except ImportError:
    UsdShade = None


class BumpGraphTests(unittest.TestCase):
    def setUp(self):
        g = self.graph = Graph()
        g.add("Surface", "aiStandardSurface", coat=1.)
        g.file("Height", alphaIsLuminance=True)
        g.add("Bump", "bump2d", bumpInterp=0, bumpDepth=.25)
        g.wire("Height.outAlpha", "Bump.bumpValue")
        g.wire("Bump.outNormal", "Surface.normalCamera")
        self.resolver = self.enterContext(fake_resolver(g))

    def read(self, shader="Surface"):
        return cm.read_material(self.graph, shader)

    def inputs(self, material=None):
        return dict((material or self.read()).normal_map.signal.node.inputs)

    def test_height_bump_displaces_along_the_object_space_normal(self):
        inputs = self.inputs()
        self.assertTrue(inputs["use_object_space"])
        self.assertEqual((inputs["strength"], inputs["distance"]), (1., .25))

    def test_connected_bump_depth_stays_live_and_a_held_one_says_so(self):
        g = self.graph
        g.add("Depth", "multDoubleLinear", input1=.5, input2=.5)
        g.wire("Depth.output", "Bump.bumpDepth")
        material = self.read()
        distance = self.inputs(material)["distance"]
        self.assertTrue(isinstance(distance, float) or distance.node.id.startswith("cycles:"), distance)
        g.add("Odd", "unknown")
        g.wire("Odd.out", "Bump.bumpDepth")
        material = self.read()
        self.assertEqual(self.inputs(material)["distance"], .25)
        self.assertTrue(any("Bump.bumpDepth" in warning and "constant" in warning for warning in material.warnings),
                        material.warnings)

    def test_materials_without_bump_or_normal_map_are_unchanged(self):
        g = self.graph
        del g.edges["Surface.normalCamera"]
        material = self.read()
        self.assertIsNone(material.normal_map)
        self.assertIsNone(material.coat_normal_map)
        self.assertEqual((material.normal_strength, material.coat_normal_strength), (1., 1.))
        self.assertEqual(material.warnings, [])

    def test_normal_strength_is_not_clamped(self):
        g = self.graph
        g.add("Map", "aiNormalMap", strength=3.)
        g.file("Normal")
        g.wire("Normal.outColor", "Map.input")
        g.wire("Map.outValue", "Surface.normalCamera")
        material = self.read()
        self.assertEqual(material.normal_strength, 3.)
        self.assertEqual(material.warnings, [])

    def test_strength_affine_is_arnolds_blend_with_the_unperturbed_normal(self):
        # kick: n' = (s nx, s ny, 1 + s (nz - 1)) for any s >= 0, then normalised by the shading code.
        n = (.48, -.36, .8)
        for strength in (1., 1.7, 3.):
            with self.subTest(strength=strength):
                scale, offset = procedural.strength_affine(strength)
                decoded = [2. * (c * s + o) - 1. for c, s, o in zip((.5 * (v + 1.) for v in n), scale, offset)]
                want = (strength * n[0], strength * n[1], 1. + strength * (n[2] - 1.))
                for got, expected in zip(decoded, want):
                    self.assertAlmostEqual(got, expected)
        scale, offset = procedural.strength_affine(1.)
        self.assertEqual((tuple(scale), tuple(offset)), ((1., 1., 1.), (0., 0., 0.)))

    def test_ai_normal_map_channel_order_and_flips(self):
        g = self.graph
        g.add("Map", "aiNormalMap", invertY=True, order=2)  # YXZ: x reads G, y reads R
        g.file("Normal")
        g.wire("Normal.outColor", "Map.input")
        g.wire("Map.outValue", "Surface.normalCamera")
        material = self.read()
        self.assertEqual(material.warnings, [])
        inputs = self.inputs(material)
        self.assertEqual(inputs["space"], "tangent")
        got = evaluate(inputs["color"], (.5, .5), lambda path: (.2, .7, .9, 1.))
        for value, expected in zip(got, (.7, .8, .9)):
            self.assertAlmostEqual(value, expected)

    def test_tangent_invert_z_faces_the_viewer_like_kick(self):
        g = self.graph
        g.add("Map", "aiNormalMap", invertZ=True)
        g.file("Normal")
        g.wire("Normal.outColor", "Map.input")
        g.wire("Map.outValue", "Surface.normalCamera")
        got = evaluate(self.inputs()["color"], (.5, .5), lambda path: (.2, .7, .9, 1.))
        for value, expected in zip(got, (.8, .3, .9)):  # x and y inverted, z kept
            self.assertAlmostEqual(value, expected)

    def test_coat_normal_has_its_own_map_and_strength_for_every_shader(self):
        for kind, attr in (("standardSurface", "coatNormal"), ("aiStandardSurface", "coatNormal"),
                           ("openPBRSurface", "geometryCoatNormal")):
            with self.subTest(kind=kind):
                g = self.graph
                shader = g.add(f"Coated_{kind}", kind)
                g.add(f"Coat_{kind}", "aiNormalMap", strength=2.5)
                g.file(f"Weave_{kind}")
                g.wire(f"Weave_{kind}.outColor", f"Coat_{kind}.input")
                g.wire(f"Coat_{kind}.outValue", f"{shader}.{attr}")
                g.wire("Bump.outNormal", f"{shader}.normalCamera")
                material = self.read(shader)
                self.assertIsNotNone(material.coat_normal_map)
                self.assertEqual(material.coat_normal_strength, 2.5)
                self.assertEqual(material.normal_map.signal.node.id, "cycles:bump")  # the base normal is its own
                self.assertEqual(material.warnings, [])

    @unittest.skipUnless(Usd and UsdShade, "pxr unavailable")
    def test_authored_coat_normal_feeds_the_coat_socket_with_strength_blend(self):
        g = self.graph
        g.add("Coat", "aiNormalMap", strength=2.)
        g.file("Weave")
        g.wire("Weave.outColor", "Coat.input")
        g.wire("Coat.outValue", "Surface.coatNormal")
        stage = Usd.Stage.CreateInMemory()
        root = UsdShade.Material.Define(stage, "/Material").GetPrim()
        cm.author_networks(stage, {"Material": self.read()}, prims=[root])
        shaders = [UsdShade.Shader(prim) for prim in root.GetChildren()]
        principled = [shader for shader in shaders if shader.GetIdAttr().Get() == "cycles:principled_bsdf"
                      and shader.GetInput("coat_normal") and shader.GetInput("coat_normal").HasConnectedSource()]
        self.assertTrue(principled, [shader.GetPath() for shader in shaders])
        shader = principled[0]
        source, socket, _ = shader.GetInput("coat_normal").GetConnectedSource()
        normal_map = UsdShade.Shader(source.GetPrim())
        self.assertEqual((normal_map.GetIdAttr().Get(), str(socket)), ("cycles:normal_map", "normal"))
        self.assertEqual(normal_map.GetInput("strength").Get(), 1.)  # the blend is a multiply-add in front
        encode = UsdShade.Shader(normal_map.GetInput("color").GetConnectedSource()[0].GetPrim())
        self.assertEqual(encode.GetInput("math_type").Get(), "multiply_add")
        base = UsdShade.Shader(shader.GetInput("normal").GetConnectedSource()[0].GetPrim())
        self.assertEqual(base.GetIdAttr().Get(), "cycles:bump")
        self.assertTrue(base.GetInput("use_object_space").Get())

    def _network(self, shader):
        stage = self.stage = Usd.Stage.CreateInMemory()  # the shaders need it alive
        root = UsdShade.Material.Define(stage, "/Material").GetPrim()
        cm.author_networks(stage, {"Material": self.read(shader)}, prims=[root])
        return {prim.GetName(): UsdShade.Shader(prim) for prim in root.GetChildren()}

    @staticmethod
    def _kinds(shaders, kind):
        return {name: shader for name, shader in shaders.items() if shader.GetIdAttr().Get() == f"cycles:{kind}"}

    @unittest.skipUnless(Usd and UsdShade, "pxr unavailable")
    def test_subsurface_lobe_ignores_the_bump_but_its_specular_does_not(self):
        # kick: a subsurface 1, specular 0 sphere shows no bump at all; the specular on top does. The Principled keeps
        # the subsurface and the Fresnel rise (black tint: F = s) on the unperturbed normal; a multi-GGX Glossy BSDF of
        # colour f0 adds the normal-incidence reflection on the bumped normal; the base loses the constant 1 - f0.
        g = self.graph
        g.add("Skin", "aiStandardSurface", base=1., subsurface=1., coat=0., sheen=0., metalness=0., transmission=0.,
              specular=.6, subsurfaceType=1, specularAnisotropy=0., specularColor=(1., 1., 1.), thinFilmThickness=0.,
              specularIOR=1.4)
        g.wire("Bump.outNormal", "Skin.normalCamera")
        has_normal = lambda shader: bool(shader.GetInput("normal")) and shader.GetInput("normal").HasConnectedSource()  # noqa: E731
        skin = self._network("Skin")
        principled, glossy = self._kinds(skin, "principled_bsdf"), self._kinds(skin, "glossy_bsdf")
        self.assertEqual((len(principled), len(glossy)), (1, 1), list(skin))
        flat, gloss = next(iter(principled.values())), next(iter(glossy.values()))
        self.assertFalse(has_normal(flat))
        self.assertTrue(has_normal(gloss))
        self.assertEqual(tuple(flat.GetInput("specular_tint").Get()), (0., 0., 0.))
        self.assertAlmostEqual(flat.GetInput("specular_ior_level").Get(), self.read("Skin").params["specular_ior_level"], places=6)
        params = self.read("Skin").params
        # specular 0.6 is a lobe weight (negative level): the Glossy takes 0.6 f0 and the base loses 0.6 f0
        self.assertAlmostEqual(params["specular_ior_level"], -.6, places=6)
        f0 = ((params["ior"] - 1) / (params["ior"] + 1)) ** 2 * .6
        self.assertTrue(all(abs(c - f0) < 1e-6 for c in gloss.GetInput("color").Get()))
        self.assertEqual(gloss.GetInput("distribution").Get(), "multi_ggx")
        self.assertAlmostEqual(gloss.GetInput("roughness").Get(), self.read("Skin").params["roughness"], places=6)
        base = cm._subsurface_lobes(self.read("Skin"))[1].params["base_color"]  # the subsurface lobe's albedo
        self.assertTrue(all(abs(a - b * (1 - f0)) < 1e-6 for a, b in zip(flat.GetInput("base_color").Get(), base)))
        # Without a bump the single Principled BSDF is unchanged; with no subsurface the bump stays on it; a coloured
        # specular is not split (the black-tinted rise would be white).
        del g.edges["Skin.normalCamera"]
        self.assertEqual(list(self._kinds(self._network("Skin"), "principled_bsdf")), ["CyclesPrincipled"])
        g.wire("Bump.outNormal", "Skin.normalCamera")
        g.attrs["Skin.specularColor"] = (1., .8, .8)
        self.assertEqual(self._kinds(self._network("Skin"), "glossy_bsdf"), {})
        g.attrs["Skin.specularColor"] = (1., 1., 1.)
        g.attrs["Skin.subsurface"] = 0.
        plain = self._kinds(self._network("Skin"), "principled_bsdf")
        self.assertEqual(list(plain), ["CyclesPrincipled"])
        self.assertTrue(has_normal(plain["CyclesPrincipled"]))

    @unittest.skipUnless(Usd and UsdShade, "pxr unavailable")
    def test_split_subsurface_lobe_keeps_one_opacity_and_one_emission(self):
        # Opacity applies once, to the sum (a Principled alpha is its own transparent mix), the emission is the
        # Principled's, and a roughness texture feeds both closures.
        g = self.graph
        g.add("Skin", "aiStandardSurface", base=1., subsurface=1., coat=0., sheen=0., metalness=0., transmission=0.,
              specular=.6, subsurfaceType=1, specularAnisotropy=0., specularColor=(1., 1., 1.), thinFilmThickness=0.,
              opacity=(.4, .4, .4), emission=.5)
        g.file("Rough", alphaIsLuminance=True)
        g.wire("Rough.outAlpha", "Skin.specularRoughness")
        g.wire("Bump.outNormal", "Skin.normalCamera")
        skin = self._network("Skin")
        flat = next(iter(self._kinds(skin, "principled_bsdf").values()))
        gloss = next(iter(self._kinds(skin, "glossy_bsdf").values()))
        self.assertEqual(flat.GetInput("alpha").Get(), 1.)
        self.assertGreater(flat.GetInput("emission_strength").Get(), 0.)
        self.assertTrue(flat.GetInput("roughness").HasConnectedSource())
        self.assertTrue(gloss.GetInput("roughness").HasConnectedSource())
        opacity = {name: shader for name, shader in self._kinds(skin, "mix_closure").items()
                   if name.startswith("SubsurfaceOpacity")}
        self.assertEqual(len(opacity), 1, list(skin))
        self.assertAlmostEqual(next(iter(opacity.values())).GetInput("fac").Get(), .4, places=5)
        self.assertEqual(len(self._kinds(skin, "transparent_bsdf")), 1, list(skin))

    def test_object_space_and_tangent_maps_of_bump2d(self):
        g = self.graph
        g.attrs.update({"Bump.bumpInterp": 2, "Bump.bumpDepth": 1.})
        inputs = self.inputs()
        self.assertEqual(inputs["space"], "object")
        got = evaluate(inputs["color"], (.5, .5), lambda path: (.2, .7, .9, 1.))
        for value, expected in zip(got, (.6, .85, .95)):  # colour is the signed normal itself: (c + 1) / 2 decoded
            self.assertAlmostEqual(value, expected)
        g.attrs.update({"Bump.bumpInterp": 1, "Bump.aiFlipR": True})
        inputs = self.inputs()
        self.assertEqual((inputs["space"], inputs["strength"]), ("tangent", 1.))
        got = evaluate(inputs["color"], (.5, .5), lambda path: (.2, .7, .9, 1.))
        for value, expected in zip(got, (.8, .7, .9)):
            self.assertAlmostEqual(value, expected)

    def test_sobel_fallback_is_only_the_last_resort(self):
        # The native height bump does not need the 8-bit Sobel conversion (fixed strength 1.5); a height file
        # that the native path takes never reaches it.
        material = self.read()
        self.assertEqual(material.normal_map.signal.node.id, "cycles:bump")
        self.resolver._height_to_normal.assert_not_called()

    def test_sobel_fallback_says_that_it_ignores_depth_and_scale(self):
        g = self.graph
        g.add("Unknown", "unknown")
        g.wire("Unknown.out", "Height.uvCoord")  # the native translation declines this file
        self.resolver._height_to_normal.return_value = "/cache/sobel.png"
        material = self.read()
        self.assertIsNone(material.normal_map.signal)
        self.resolver._height_to_normal.assert_called_once()
        self.assertTrue(any("Sobel" in warning and "bumpDepth" in warning for warning in material.warnings),
                        material.warnings)


if __name__ == "__main__":
    unittest.main()
