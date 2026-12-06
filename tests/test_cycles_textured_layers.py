"""Coat and sheen mappings with textured inputs (pure Python): the derived values are built per pixel.

The constant mappings of cycles_materials (OpenPBR coat darkening, the specular level under the coat, Standard
Surface coat_affect_color / coat_affect_roughness, the sheen colour factor) are folded into the sockets from the
shader's values. A plug that carries a texture has no value to fold (Maya's getAttr returns one arbitrary texel), so
these tests wire constant-valued textures, author the material and evaluate the authored node network numerically: it
has to give what the constant mapping gives for the same value, whatever the plug's own (wrong) evaluated value is. They
also pin that a material without such a texture is authored as before: no per-pixel node.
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

WHITE = (1.0, 1.0, 1.0)
STANDARD = "aiStandardSurface"
OPENPBR = "openPBRSurface"
STALE = 0.9      # what the mock getAttr says for a textured plug: not the texture's value


def quiet(kind, **attrs):
    """The mock Graph defaults every attribute to 0.5; switch off what these tests do not look at."""
    if kind == OPENPBR:
        return {"transmissionWeight": 0.0, "baseWeight": 1.0, "specularRoughnessAnisotropy": 0.0, "specularWeight": 1.0,
                "baseMetalness": 0.0, "coatWeight": 0.0, "coatColor": WHITE, "coatDarkening": 1.0, "coatIOR": 1.6,
                "specularIOR": 1.5, "fuzzWeight": 0.0, "fuzzColor": WHITE, "fuzzRoughness": 0.5, **attrs}
    return {"transmission": 0.0, "base": 1.0, "specularAnisotropy": 0.0, "metalness": 0.0, "coat": 0.0,
            "coatColor": WHITE, "coatAffectColor": 0.0, "coatAffectRoughness": 0.0, "coatRoughness": 0.3,
            "coatIOR": 1.5, "specularIOR": 1.5, "sheen": 0.0, "sheenColor": WHITE, "sheenRoughness": 0.5, **attrs}


def scalar(value):
    return value if not isinstance(value, tuple) else sum(value) / len(value)


def _binary(kind, a, b=0.0, c=0.0):
    return {
        "add": a + b, "subtract": a - b, "multiply": a * b, "divide": a / b if b else 0.0, "multiply_add": a * b + c,
        "power": 0.0 if a < 0.0 and b != int(b) else math.pow(a, b), "sqrt": math.sqrt(a) if a > 0.0 else 0.0,
        "minimum": min(a, b), "maximum": max(a, b), "greater_than": 1.0 if a > b else 0.0,
    }[kind]


def evaluate(port, textures):
    """Numerically evaluate the authored network behind a port. textures: file name -> (r, g, b, alpha)."""
    if port.source is None:
        return port.value
    node, out = port.source.owner, port.source.name
    ins = node.inputs

    def arg(name):
        return evaluate(ins[name], textures) if name in ins else None

    kind = node.id.split(":")[-1]
    if kind == "image_texture":
        r, g, b, a = textures[str(ins["filename"].value)]
        return a if out == "alpha" else (r, g, b)
    if kind == "separate_color":
        return arg("color")["rgb".index(out)]
    if kind == "combine_color":
        return tuple(scalar(arg(channel)) for channel in "rgb")
    if kind == "math":
        values = [scalar(arg(f"value{i}")) for i in (1, 2, 3) if f"value{i}" in ins]
        result = _binary(ins["math_type"].value, *values)
        clamp = ins.get("use_clamp")
        return min(1.0, max(0.0, result)) if clamp is not None and clamp.value else result
    if kind == "vector_math":
        mode = ins["math_type"].value
        a, b = arg("vector1"), arg("vector2")
        return tuple(_binary(mode, x, y) for x, y in zip(a, b))
    if kind == "mix_color":
        a, b = arg("a"), arg("b")
        if ins["blend_type"].value == "multiply":
            return tuple(x * y for x, y in zip(a, b))
        fac = scalar(arg("fac"))
        return tuple(x * (1 - fac) + y * fac for x, y in zip(a, b))
    raise AssertionError(f"cannot evaluate {node.id} ({node.path})")


class LayerCase(unittest.TestCase):
    """Builds a shader with some inputs textured by constant-valued images and authors it."""

    def setUp(self):
        self.graph = Graph()
        resolver = fake_resolver(self.graph)
        self.resolver = resolver.__enter__()
        self.addCleanup(resolver.__exit__, None, None, None)
        self.counter = 0

    _author = DiffuseRoughnessTests._author

    def authored(self, kind, constants=None, textured=None, *, colours=None):
        """(material, prim, textures): constants are the shader's own values; textured maps an attribute to the
        constant value of an image wired to it (a float for a scalar input, an RGB tuple for a colour input)."""
        g = self.graph
        self.counter += 1
        name = f"Surface{self.counter}"
        attrs = quiet(kind, **(constants or {}))
        for attr, value in (textured or {}).items():
            attrs[attr] = (STALE,) * 3 if isinstance(value, tuple) else STALE
        g.add(name, kind, **attrs)
        textures = {}
        for attr, value in (textured or {}).items():
            image = g.file(f"Image{self.counter}_{attr}", colorSpace="Raw", fileHasAlpha=True)
            if isinstance(value, tuple):
                g.wire(f"{image}.outColor", f"{name}.{attr}")
                textures[f"/maps/{image}.exr"] = (*value, 1.0)
            else:
                g.wire(f"{image}.outAlpha", f"{name}.{attr}")
                textures[f"/maps/{image}.exr"] = (value, value, value, value)
        material = cm.read_material(g, name)
        prim, _ = self._author(f"{name}SG", material)
        return material, prim, textures

    def socket(self, prim, textures, socket, shader="CyclesPrincipled"):
        port = prim.shaders[shader].inputs[socket]
        value = evaluate(port, textures)
        return value

    def assertColour(self, got, want, places=6):
        for a, b in zip(got, want):
            self.assertAlmostEqual(a, b, places=places)

    def same(self, kind, constants, textured, sockets=("base_color", "roughness", "specular_ior_level", "sheen_weight",
                                                     "sheen_roughness", "metallic"), shader="CyclesPrincipled",
             reference_shader=None):
        """The textured material evaluates to the material whose attributes hold the texture values."""
        tex_values = dict(textured)
        constant_attrs = {**(constants or {}), **tex_values}
        _, ref_prim, _ = self.authored(kind, constant_attrs)
        _, prim, textures = self.authored(kind, constants, textured)
        for socket in sockets:
            want = self.socket(ref_prim, {}, socket, reference_shader or shader)
            got = self.socket(prim, textures, socket, shader)
            if want is None and got is None:
                continue
            with self.subTest(socket=socket, textured=sorted(textured)):
                if isinstance(want, tuple):
                    self.assertColour(got, want)
                else:
                    self.assertAlmostEqual(scalar(got), scalar(want), places=6)
        return prim


class OpenPbrDarkeningTests(LayerCase):
    BASES = ((0.8, 0.5, 0.2), (0.15, 0.4, 0.9))

    def test_textured_coat_weight_darkens_a_constant_base(self):
        for weight in (0.25, 0.75):
            for metal in (0.0, 0.5):
                for base in self.BASES:
                    with self.subTest(weight=weight, metal=metal, base=base):
                        prim = self.same(OPENPBR, dict(baseColor=base, baseMetalness=metal, coatDarkening=0.8),
                                         {"coatWeight": weight})
                        self.assertTrue(any(name.startswith("DarkS") or name.startswith("DarkW") for name in prim.shaders))

    def test_textured_metalness_and_darkening_amount(self):
        for metal in (0.0, 0.4, 1.0):
            self.same(OPENPBR, dict(baseColor=(0.7, 0.4, 0.2), coatWeight=0.75, coatDarkening=0.8),
                      {"baseMetalness": metal})
        for amount in (0.0, 0.3, 1.0):
            self.same(OPENPBR, dict(baseColor=(0.7, 0.4, 0.2), coatWeight=0.75), {"coatDarkening": amount})

    def test_every_combination_of_textured_inputs_and_a_textured_base(self):
        base = (0.6, 0.35, 0.1)
        for keys in (("coatWeight",), ("coatWeight", "baseMetalness"), ("coatWeight", "coatDarkening"),
                     ("coatWeight", "baseMetalness", "coatDarkening"), ("baseMetalness",), ("coatDarkening",)):
            values = {"coatWeight": 0.75, "baseMetalness": 0.25, "coatDarkening": 0.6}
            constants = {key: value for key, value in values.items() if key not in keys}
            for textured_base in (False, True):
                with self.subTest(keys=keys, textured_base=textured_base):
                    textured = {key: values[key] for key in keys}
                    if textured_base:
                        textured["baseColor"] = base
                    else:
                        constants["baseColor"] = base
                    self.same(OPENPBR, constants, textured, sockets=("base_color",))

    def test_base_weight_comes_before_the_darkening(self):
        self.same(OPENPBR, dict(baseColor=(0.6, 0.4, 0.2), baseWeight=0.7), {"coatWeight": 0.75}, sockets=("base_color",))
        self.same(OPENPBR, dict(baseWeight=0.7), {"coatWeight": 0.75, "baseColor": (0.6, 0.4, 0.2)},
                  sockets=("base_color",))

    def test_subsurface_colour_is_darkened_per_pixel_before_the_albedo_curve(self):
        constants = dict(subsurfaceWeight=0.6, baseColor=(0.6, 0.4, 0.2), subsurfaceColor=(0.9, 0.5, 0.4),
                         baseMetalness=0.0)
        for shader in ("CyclesPrincipled_diffuse", "CyclesPrincipled_subsurface"):
            self.same(OPENPBR, constants, {"coatWeight": 0.75}, sockets=("base_color",), shader=shader)
            self.same(OPENPBR, {**constants, "coatWeight": 0.75}, {"baseMetalness": 0.3}, sockets=("base_color",),
                      shader=shader)
        self.same(OPENPBR, {k: v for k, v in constants.items() if k != "subsurfaceColor"},
                  {"coatWeight": 0.75, "subsurfaceColor": (0.9, 0.5, 0.4)}, sockets=("base_color",),
                  shader="CyclesPrincipled_subsurface")

    def test_no_darkening_nodes_without_a_texture_on_its_inputs(self):
        for constants in (dict(coatWeight=0.75, baseColor=(0.6, 0.4, 0.2)), dict(coatWeight=0.0)):
            _, prim, _ = self.authored(OPENPBR, constants, {"specularRoughness": 0.3})
            self.assertFalse([name for name in prim.shaders if name.startswith(("DarkS", "DarkW", "Base_", "SpecLevel"))])
        # a textured base colour with constant coat keeps the constant strength
        material, prim, _ = self.authored(OPENPBR, dict(coatWeight=0.75), {"baseColor": (0.6, 0.4, 0.2)})
        self.assertEqual(material.base_chain[-1][0], "darken")
        self.assertFalse([name for name in prim.shaders if name.startswith("DarkS")])

    def test_zero_darkening_or_zero_coat_authors_nothing(self):
        for constants in (dict(coatWeight=0.0), dict(coatDarkening=0.0, coatWeight=0.5)):
            material, prim, _ = self.authored(OPENPBR, constants, {"baseMetalness": 0.3})
            self.assertFalse([name for name in prim.shaders if name.startswith("Dark")])
            self.assertNotIn("_darken_px", material.params)

    def test_the_stale_plug_value_is_not_used(self):
        # the plug says 0.9 (an arbitrary texel); the constant mapping of that value is not what the texture gives
        material, _, _ = self.authored(OPENPBR, dict(baseColor=(0.6, 0.4, 0.2)), {"coatWeight": 0.25})
        self.assertNotIn("_coat_darkening", material.params)
        self.assertTrue(material.params["_darken_px"])
        self.assertEqual(material.params["base_color"], (0.6, 0.4, 0.2))


class OpenPbrSpecularTests(LayerCase):
    def test_textured_coat_weight_scales_the_specular_level(self):
        for weight in (0.25, 0.75):
            for specular in (1.0, 0.6):
                with self.subTest(weight=weight, specular=specular):
                    self.same(OPENPBR, dict(specularWeight=specular), {"coatWeight": weight},
                              sockets=("specular_ior_level",))

    def test_textured_specular_weight(self):
        for specular in (0.3, 1.0):
            for coat in (0.0, 0.5):
                with self.subTest(specular=specular, coat=coat):
                    self.same(OPENPBR, dict(coatWeight=coat), {"specularWeight": specular},
                              sockets=("specular_ior_level",))
        self.same(OPENPBR, {}, {"specularWeight": 0.4, "coatWeight": 0.75}, sockets=("specular_ior_level",))

    def test_coat_ior_other_than_default(self):
        self.same(OPENPBR, dict(coatIOR=2.0, specularIOR=1.4), {"coatWeight": 0.5}, sockets=("specular_ior_level",))

    def test_textured_ior_uses_the_default_and_warns(self):
        material, _, _ = self.authored(OPENPBR, dict(coatWeight=0.5, baseColor=(0.5, 0.5, 0.5)), {"coatIOR": 1.8})
        self.assertEqual(material.params["coat_ior"], 1.6)
        self.assertTrue(any("coatIOR" in warning and "constant IOR" in warning for warning in material.warnings),
                        material.warnings)
        # no coat, no warning
        material, _, _ = self.authored(OPENPBR, dict(coatWeight=0.0), {"coatIOR": 1.8})
        self.assertFalse(any("constant IOR" in warning for warning in material.warnings))

    def test_untextured_coat_keeps_the_constant_level(self):
        material, prim, _ = self.authored(OPENPBR, dict(coatWeight=0.5, specularWeight=0.8), {})
        want = 0.5 * 0.8 * cm.coat_specular_scale(1.5, 1.6, 0.5)
        self.assertAlmostEqual(prim.shaders["CyclesPrincipled"].inputs["specular_ior_level"].value, want)
        self.assertNotIn("_coat_specular_px", material.params)


class StandardCoatTests(LayerCase):
    BASES = ((0.8, 0.5, 0.2), (0.15, 0.4, 0.9))

    def test_textured_affect_color(self):
        for affect in (0.5, 1.0):
            for base in self.BASES:
                with self.subTest(affect=affect, base=base):
                    self.same(STANDARD, dict(coat=0.75, baseColor=base, base=0.8), {"coatAffectColor": affect},
                              sockets=("base_color",))

    def test_textured_coat_weight_raises_the_colour(self):
        for coat in (0.25, 0.75):
            for base in self.BASES:
                with self.subTest(coat=coat, base=base):
                    self.same(STANDARD, dict(coatAffectColor=1.0, baseColor=base, base=0.8), {"coat": coat},
                              sockets=("base_color",))

    def test_every_combination_with_a_textured_base(self):
        for keys in (("coat",), ("coatAffectColor",), ("coat", "coatAffectColor")):
            values = {"coat": 0.6, "coatAffectColor": 0.8}
            for textured_base in (False, True):
                with self.subTest(keys=keys, textured_base=textured_base):
                    textured = {key: values[key] for key in keys}
                    constants = {key: value for key, value in values.items() if key not in keys}
                    if textured_base:
                        textured["baseColor"] = (0.7, 0.3, 0.2)
                    else:
                        constants["baseColor"] = (0.7, 0.3, 0.2)
                    self.same(STANDARD, constants, textured, sockets=("base_color",))

    def test_textured_affect_roughness(self):
        for affect in (0.5, 1.0):
            for roughness in (0.2, 0.7):
                with self.subTest(affect=affect, roughness=roughness):
                    self.same(STANDARD, dict(coat=0.75, coatRoughness=0.6, specularRoughness=roughness),
                              {"coatAffectRoughness": affect}, sockets=("roughness",))

    def test_textured_coat_and_coat_roughness_roughen(self):
        self.same(STANDARD, dict(coatAffectRoughness=1.0, coatRoughness=0.6, specularRoughness=0.3), {"coat": 0.75},
                  sockets=("roughness",))
        self.same(STANDARD, dict(coat=0.75, coatAffectRoughness=1.0, specularRoughness=0.3), {"coatRoughness": 0.5},
                  sockets=("roughness",))
        self.same(STANDARD, dict(coatAffectRoughness=0.8), {"coat": 0.75, "coatRoughness": 0.5, "specularRoughness": 0.3},
                  sockets=("roughness",))

    def test_every_combination_with_a_textured_roughness(self):
        for keys in (("coat",), ("coatAffectRoughness",), ("coatRoughness",), ("coat", "coatAffectRoughness")):
            values = {"coat": 0.6, "coatAffectRoughness": 0.8, "coatRoughness": 0.7}
            constants = {key: value for key, value in values.items() if key not in keys}
            textured = {key: values[key] for key in keys}
            textured["specularRoughness"] = 0.25
            with self.subTest(keys=keys):
                self.same(STANDARD, constants, textured, sockets=("roughness",))

    def test_subsurface_colour_gets_the_per_pixel_power(self):
        base = dict(subsurface=0.6, subsurfaceColor=(0.9, 0.5, 0.4), baseColor=(0.2, 0.3, 0.4), coatAffectColor=1.0)
        for textured in ({"coat": 0.5}, {"coatAffectColor": 0.5}):
            constants = {**base, **({} if "coat" in textured else {"coat": 0.75})}
            if "coatAffectColor" in textured:
                constants.pop("coatAffectColor")
            with self.subTest(textured=textured):
                self.same(STANDARD, constants, textured, sockets=("base_color",), shader="CyclesPrincipled_subsurface")
                self.same(STANDARD, constants, textured, sockets=("base_color",), shader="CyclesPrincipled_diffuse")

    def test_textured_subsurface_colour_gets_the_per_pixel_power(self):
        constants = dict(subsurface=0.6, baseColor=(0.2, 0.3, 0.4), coatAffectColor=1.0)
        self.same(STANDARD, constants, {"coat": 0.5, "subsurfaceColor": (0.9, 0.5, 0.4)}, sockets=("base_color",),
                  shader="CyclesPrincipled_subsurface")

    def test_untextured_coat_keeps_the_constant_mapping(self):
        material, prim, _ = self.authored(STANDARD, dict(coat=0.75, coatAffectColor=1.0, coatAffectRoughness=1.0,
                                                          coatRoughness=0.5, baseColor=(0.5, 0.3, 0.2)),
                                          {"specularRoughness": 0.3})
        self.assertIn("_coat_color_power", material.params)
        self.assertNotIn("_coat_power_px", material.params)
        self.assertTrue(any(op.startswith("roughen:") for op in material.textures["roughness"].scalar_operations))
        self.assertFalse([name for name in prim.shaders if name.startswith(("CoatPower", "RoughWeight"))])

    def test_a_zero_affect_authors_nothing(self):
        material, prim, _ = self.authored(STANDARD, dict(coatAffectColor=0.0, coatAffectRoughness=0.0), {"coat": 0.5})
        self.assertFalse([name for name in prim.shaders if name.startswith(("CoatPower", "RoughWeight"))])
        self.assertNotIn("_coat_power_px", material.params)
        self.assertNotIn("_coat_roughen_px", material.params)


class SheenTests(LayerCase):
    def test_textured_weight_with_a_coloured_sheen(self):
        for kind, weight_attr, rough_attr, tint_attr in ((STANDARD, "sheen", "sheenRoughness", "sheenColor"),
                                                         (OPENPBR, "fuzzWeight", "fuzzRoughness", "fuzzColor")):
            for weight in (0.4, 1.0):
                for roughness in (0.3, 0.8):
                    with self.subTest(kind=kind, weight=weight, roughness=roughness):
                        self.same(kind, {rough_attr: roughness, tint_attr: (0.5, 0.3, 0.2), "baseColor": (0.4, 0.3, 0.2)},
                                  {weight_attr: weight}, sockets=("base_color", "sheen_weight", "sheen_roughness"))

    def test_textured_colour_roughness_and_metalness(self):
        constants = {"sheen": 0.8, "baseColor": (0.4, 0.3, 0.2), "sheenRoughness": 0.7, "sheenColor": (0.5, 0.3, 0.2)}
        self.same(STANDARD, {k: v for k, v in constants.items() if k != "sheenColor"}, {"sheenColor": (0.5, 0.3, 0.2)},
                  sockets=("base_color", "sheen_weight"))
        self.same(STANDARD, {k: v for k, v in constants.items() if k != "sheenRoughness"}, {"sheenRoughness": 0.7},
                  sockets=("base_color", "sheen_weight", "sheen_roughness"))
        for metal in (0.0, 0.4, 1.0):
            self.same(STANDARD, constants, {"metalness": metal}, sockets=("base_color", "sheen_weight", "metallic"))
        # a coloured sheen on metal, each of the four textured
        values = {"sheen": 0.8, "sheenRoughness": 0.7, "sheenColor": (0.5, 0.3, 0.2), "metalness": 0.3}
        self.same(STANDARD, {"baseColor": (0.4, 0.3, 0.2)}, values,
                  sockets=("base_color", "sheen_weight", "sheen_roughness"))

    def test_openpbr_fuzz_gain_with_textured_colour_and_roughness(self):
        constants = {"fuzzWeight": 1.0, "baseColor": (0.5, 0.5, 0.5), "fuzzRoughness": 1.0}
        self.same(OPENPBR, constants, {"fuzzColor": (0.5, 0.3, 0.2)}, sockets=("base_color", "sheen_weight"))
        self.same(OPENPBR, {"fuzzWeight": 1.0, "baseColor": (0.5, 0.5, 0.5), "fuzzColor": (0.5, 0.3, 0.2)},
                  {"fuzzRoughness": 0.6}, sockets=("base_color",))
        # metalness does not fade an OpenPBR fuzz
        self.same(OPENPBR, {**constants, "fuzzColor": (0.5, 0.3, 0.2)}, {"baseMetalness": 0.5},
                  sockets=("base_color", "sheen_weight"))

    def test_textured_weight_on_a_constant_zero_sheen(self):
        # the shader's own value is 0 (the mapping leaves a sheenless material alone): the texture is still a sheen
        for kind, weight_attr, tint_attr in ((STANDARD, "sheen", "sheenColor"), (OPENPBR, "fuzzWeight", "fuzzColor")):
            with self.subTest(kind=kind):
                self.same(kind, {tint_attr: (0.5, 0.3, 0.2), "baseColor": (0.4, 0.3, 0.2)}, {weight_attr: 0.6},
                          sockets=("base_color", "sheen_weight", "sheen_roughness"))

    def test_white_sheen_needs_no_gain_nodes(self):
        _, prim, _ = self.authored(STANDARD, {"baseColor": (0.4, 0.3, 0.2)}, {"sheen": 0.6})
        self.assertFalse([name for name in prim.shaders if name.startswith(("SheenR", "SheenE", "SheenBase"))])
        self.assertEqual(prim.shaders["CyclesPrincipled"].inputs["base_color"].value, (0.4, 0.3, 0.2))

    def test_both_subsurface_lobes_get_the_gain(self):
        constants = dict(subsurface=0.5, baseColor=(0.4, 0.3, 0.3), subsurfaceColor=(0.9, 0.5, 0.4), sheenRoughness=0.8,
                         sheenColor=(0.5, 0.5, 0.5))
        for shader in ("CyclesPrincipled_diffuse", "CyclesPrincipled_subsurface"):
            self.same(STANDARD, constants, {"sheen": 0.9}, sockets=("base_color", "sheen_weight"), shader=shader)

    def test_constant_sheen_keeps_the_constant_gain(self):
        material, prim, _ = self.authored(STANDARD, dict(sheen=1.0, sheenRoughness=0.8, sheenColor=(0.5, 0.5, 0.5),
                                                          baseColor=(0.4, 0.2, 0.1)), {"specularRoughness": 0.3})
        self.assertIn("_sheen_base_gain", material.params)
        self.assertNotIn("_sheen_gain_px", material.params)
        self.assertFalse([name for name in prim.shaders if name.startswith(("SheenR", "SheenE", "SheenBase"))])

    def test_the_gain_follows_the_constant_function_at_the_limits(self):
        # clamps: a large weight (e capped at 0.95) and a colour above white
        self.same(STANDARD, {"sheenRoughness": 1.0, "sheenColor": (0.6, 0.5, 0.2), "baseColor": (0.4, 0.3, 0.2)},
                  {"sheen": 1.0}, sockets=("base_color",))
        self.same(OPENPBR, {"fuzzRoughness": 1.0, "fuzzColor": (1.5, 1.2, 1.0), "baseColor": (0.4, 0.3, 0.2)},
                  {"fuzzWeight": 1.0}, sockets=("base_color",))
        # a black sheen colour takes nothing from the base
        self.same(OPENPBR, {"fuzzRoughness": 1.0, "fuzzColor": (0.0, 0.0, 0.0), "baseColor": (0.4, 0.3, 0.2)},
                  {"fuzzWeight": 1.0}, sockets=("base_color",))


if __name__ == "__main__":
    unittest.main()
