"""Native utility-node graphs (texture networks, batch B): formulas, inputs, declines and warnings.

The translated graphs are evaluated by a small Python model of the Cycles nodes they use, with fixed
analytic images, and compared with the Maya/MtoA formulas written out independently here.
"""

from __future__ import annotations

import colorsys
import math
import unittest
from unittest import mock

from test_cycles_material_warnings import Graph, cm, fake_resolver

import cycles_graph as graph
import cycles_graph_utility as utility

try:
    from pxr import Sdf, Usd, UsdShade
except ImportError:
    Usd = None

UVS = ((.1, .2), (.35, .8), (.5, .5), (.72, .15), (.9, .95))


def image(path, u, v):
    """Analytic stand-ins for the test files: RGB and alpha vary over UV."""
    if path.stem == "Alt":
        return (1. - u, .5 * v + .25, u * v), .8 - .5 * u
    return (u, v, .25 + .5 * u * v), .3 + .4 * v


def vec(value):
    return tuple(float(v) for v in value) if isinstance(value, tuple) else (float(value),) * 3


def safe_div(a, b):
    return a / b if b else 0.


def safe_pow(a, b):
    return 0. if a < 0. and b != int(b) else a ** b


MATH = {
    "add": lambda a, b, c: a + b, "subtract": lambda a, b, c: a - b, "multiply": lambda a, b, c: a * b,
    "divide": lambda a, b, c: safe_div(a, b), "power": lambda a, b, c: safe_pow(a, b),
    "minimum": lambda a, b, c: min(a, b), "maximum": lambda a, b, c: max(a, b),
    "multiply_add": lambda a, b, c: a * b + c, "less_than": lambda a, b, c: float(a < b),
    "greater_than": lambda a, b, c: float(a > b), "fraction": lambda a, b, c: a - math.floor(a),
    "absolute": lambda a, b, c: abs(a), "compare": lambda a, b, c: float(a == b or abs(a - b) <= max(c, 1e-7)),
    "floor": lambda a, b, c: math.floor(a),
}


def evaluate(output, uv, image=image):
    """Model of the Cycles shader nodes the handlers author."""
    memo = {}

    def value(v):
        return run(v) if isinstance(v, graph.Output) else v

    def run(out):
        key = (id(out.node), out.socket)
        if key not in memo:
            memo[key] = compute(out.node, out.socket)
        return memo[key]

    def compute(n, socket):
        kind = n.id.split(":", 1)[1]
        inputs = dict(n.inputs)

        def get(name, default=None):
            return value(inputs[name]) if name in inputs else default

        if kind == "texture_coordinate":
            return (*uv, 0.)
        if kind == "image_texture":
            u, v, _ = vec(get("vector", (*uv, 0.)))
            rgb, alpha = image(inputs["filename"], u, v)
            return alpha if socket == "alpha" else rgb
        if kind == "value":
            return float(get("value"))
        if kind == "color":
            return vec(get("value"))
        if kind == "math":
            a, b, c = (float(get(k, 0.)) for k in ("value1", "value2", "value3"))
            result = MATH[get("math_type")](a, b, c)
            return min(1., max(0., result)) if get("use_clamp", False) else result
        if kind == "vector_math":
            operation = get("math_type")
            a, b, c = (vec(get(k, 0.)) for k in ("vector1", "vector2", "vector3"))
            if operation == "dot_product":
                return sum(x * y for x, y in zip(a, b))
            if operation == "scale":
                return tuple(x * float(get("scale")) for x in a)
            return tuple(MATH[operation](x, y, z) for x, y, z in zip(a, b, c))
        if kind in ("mix_color", "mix_float"):
            fac = float(get("fac", .5))
            if get("use_clamp", True):
                fac = min(1., max(0., fac))
            a, b = get("a", 0.), get("b", 0.)
            if kind == "mix_float":
                return float(a) + (float(b) - float(a)) * fac
            return tuple(x + (y - x) * fac for x, y in zip(vec(a), vec(b)))
        if kind == "separate_color":
            color = vec(get("color"))
            if get("color_type", "rgb") == "hsv":
                color = colorsys.rgb_to_hsv(*color)
            return color["rgb".index(socket)]
        if kind == "combine_color":
            parts = tuple(float(get(k, 0.)) for k in "rgb")
            return colorsys.hsv_to_rgb(*parts) if get("color_type", "rgb") == "hsv" else parts
        if kind == "separate_xyz":
            return vec(get("vector"))["xyz".index(socket)]
        if kind == "combine_xyz":
            return tuple(float(get(k, 0.)) for k in "xyz")
        if kind == "mapping":
            return tuple(x * s + t for x, s, t in zip(vec(get("vector")), vec(get("scale")), vec(get("location"))))
        raise AssertionError(f"unmodelled node {n.id}")

    return run(output)


def lerp(a, b, f):
    return tuple(x + (y - x) * f for x, y in zip(vec(a), vec(b)))


def hard_light(base, layer):
    return 2. * base * layer if base < .5 else 1. - 2. * (1. - base) * (1. - layer)


def schlick_bias(t, bias):
    return t / (1 + (1 / bias - 2) * (1 - t))


def schlick_gain(t, gain):
    if t < .5:
        return schlick_bias(2 * t, 1 - gain) / 2
    return 1 - schlick_bias(2 - 2 * t, 1 - gain) / 2


def maya_ramp(x, points):
    """Reference Maya ramp: None/Linear/Smooth/Spline (uniform Catmull-Rom), ends hold."""
    points = sorted(points)
    if x <= points[0][0]:
        return points[0][1]
    for i, (p0, v0, mode) in enumerate(points[:-1]):
        p1, v1, _ = points[i + 1]
        if x >= p1:
            continue
        t = (x - p0) / (p1 - p0)
        if mode == 0:
            return v0
        if mode == 2:
            t = t * t * (3 - 2 * t)
        if mode == 3:
            vp = points[i - 1][1] if i else v0
            vn = points[i + 2][1] if i + 2 < len(points) else v1
            return .5 * (2 * v0 + (v1 - vp) * t + (2 * vp - 5 * v0 + 4 * v1 - vn) * t * t
                         + (-vp + 3 * v0 - 3 * v1 + vn) * t ** 3)
        return v0 + (v1 - v0) * t
    return points[-1][1]


class EnumGraph(Graph):
    """Graph with attributeQuery(listEnum=True), as MtoA's aiLayerRgba/aiClamp enums need."""

    def __init__(self):
        super().__init__()
        self.enums = {}

    def attributeQuery(self, attr, *, node, listEnum=False, **kwargs):
        if listEnum:
            if (node, attr) not in self.enums:
                raise RuntimeError(attr)
            return [":".join(self.enums[node, attr])]
        return super().attributeQuery(attr, node=node, **kwargs)


class UtilityGraphTests(unittest.TestCase):
    def setUp(self):
        g = self.graph = EnumGraph()
        g.file()
        g.file("Alt")
        self.resolver = self.enterContext(fake_resolver(g))

    def translate(self, plug, **kwargs):
        self.translator = graph.Translator(self.graph, self.resolver)
        return self.translator.translate(plug, **kwargs)

    def assertClose(self, actual, expected, places=6):
        actual, expected = (vec(v) if isinstance(v, tuple) else (float(v),) for v in (actual, expected))
        for a, e in zip(actual, expected, strict=True):
            self.assertAlmostEqual(a, e, places=places)

    def check(self, plug, reference, **kwargs):
        signal = self.translate(plug, **kwargs)
        self.assertIsNotNone(signal, utility.decline_reason(self.translator, plug))
        for u, v in UVS:
            with self.subTest(plug=plug, uv=(u, v)):
                self.assertClose(evaluate(signal, (u, v)), reference(u, v))
        return signal

    def test_blend_colors_with_a_textured_factor_and_components(self):
        g = self.graph
        g.add("Blend", "blendColors", **{utility._BLEND_FACTOR: .5, "color1": (1., 0., 0.), "color2": (.2, .4, .9)})
        g.wire("Image.outAlpha", f"Blend.{utility._BLEND_FACTOR}")
        g.wire("Image.outColor", "Blend.color1")
        self.check("Blend.output", lambda u, v: lerp((.2, .4, .9), image(graph.Path("Image"), u, v)[0],
                                                     image(graph.Path("Image"), u, v)[1]))
        signal = self.check("Blend.outputG", lambda u, v: .4 + (v - .4) * (.3 + .4 * v))
        self.assertEqual(signal.kind, "float")
        # A component input: color2B from Alt's green channel.
        g.wire("Alt.outColorG", "Blend.color2B")
        self.check("Blend.output", lambda u, v: lerp((.2, .4, .5 * v + .25), (u, v, .25 + .5 * u * v), .3 + .4 * v))

    def test_layered_texture_composites_bottom_up_with_modes_and_alpha(self):
        g = self.graph
        g.add("Layers", "layeredTexture", inputs=[0, 1, 2], **{
            "inputs[0].blendMode": 6, "inputs[0].alpha": 1., "inputs[0].isVisible": True, "inputs[0].color": (0, 0, 0),
            "inputs[1].blendMode": 1, "inputs[1].alpha": .6, "inputs[1].isVisible": True, "inputs[1].color": (.9, .1, .2),
            "inputs[2].blendMode": 1, "inputs[2].alpha": 1., "inputs[2].isVisible": True, "inputs[2].color": (0, 0, 0),
        })
        g.wire("Alt.outColor", "Layers.inputs[0].color")
        g.wire("Image.outAlpha", "Layers.inputs[0].alpha")
        g.wire("Image.outColor", "Layers.inputs[2].color")

        def reference(u, v):
            base, mask = image(graph.Path("Image"), u, v)
            top, top_alpha = image(graph.Path("Alt"), u, v)
            color, alpha = base, mask
            color, alpha = lerp(color, (.9, .1, .2), .6), alpha + .6 * (1. - alpha)
            color = lerp(color, tuple(c * t for c, t in zip(color, top)), mask)
            return color, alpha + mask * (alpha * top_alpha - alpha)

        self.check("Layers.outColor", lambda u, v: reference(u, v)[0])
        self.check("Layers.outAlpha", lambda u, v: reference(u, v)[1])
        g.attrs["Layers.inputs[1].isVisible"] = False
        g.attrs["Layers.inputs[0].blendMode"] = 10  # saturate

        def saturated(u, v):
            base, mix = image(graph.Path("Image"), u, v)
            layer, layer_alpha = image(graph.Path("Alt"), u, v)
            rgb = lerp(base, tuple(hard_light(b, f) for b, f in zip(base, layer)), mix)
            return rgb, (1. - mix) * mix + mix * hard_light(mix, layer_alpha)

        self.check("Layers.outColorR", lambda u, v: saturated(u, v)[0][0])
        self.check("Layers.outAlpha", lambda u, v: saturated(u, v)[1])
        g.attrs["Layers.alphaIsLuminance"] = True
        self.check("Layers.outAlpha", lambda u, v: sum(
            c * w for c, w in zip(saturated(u, v)[0], graph.LUMINANCE_WEIGHTS)))

    def test_layered_texture_mixes_input_alpha_with_the_color_operation(self):
        g = self.graph
        g.add("Layers", "layeredTexture", inputs=[0, 1], **{
            "inputs[0].alpha": .6, "inputs[0].color": (.2, .4, .1),
            "inputs[1].blendMode": 1, "inputs[1].alpha": .3,
        })
        g.wire("Image.outColor", "Layers.inputs[1].color")
        for mode, operation in {1: lambda a: 1., 4: lambda a: a + 1., 5: lambda a: a - 1.,
                                6: lambda a: a, 7: lambda a: abs(a - 1.),
                                8: lambda a: max(a, 1.), 9: lambda a: min(a, 1.)}.items():
            with self.subTest(mode=mode):
                g.attrs["Layers.inputs[0].blendMode"] = mode
                def reference(u, v):
                    alpha = .3 * (.3 + .4 * v)
                    return alpha + .6 * (operation(alpha) - alpha)
                self.check("Layers.outAlpha", reference)
        g.attrs["Layers.inputs[0].blendMode"] = 0
        self.check("Layers.outAlpha", lambda u, v: 1.)

    def test_layered_texture_measured_blends_on_color_and_alpha(self):
        g = self.graph
        base, base_alpha = (.12, .22, .32), .4
        solid, mix = (.2, .7, .9), .25
        g.add("Layers", "layeredTexture", inputs=[0, 1], **{
            "inputs[0].alpha": mix, "inputs[0].color": solid,
            "inputs[1].blendMode": 1, "inputs[1].alpha": base_alpha, "inputs[1].color": (.3, .55, .8),
        })
        operations = {
            2: lambda b, f, a: b * a,
            3: lambda b, f, a: b * (1. - a),
            10: lambda b, f, a: hard_light(b, f),
            11: lambda b, f, a: b + f - 2. * b * f,
            12: lambda b, f, a: safe_div(2. * b * f, b + f),
        }
        for input_color in ("constant", "file"):
            if input_color == "file":
                g.wire("Image.outColor", "Layers.inputs[0].color")
            for mode, operation in operations.items():
                with self.subTest(mode=mode, input_color=input_color):
                    g.attrs["Layers.inputs[0].blendMode"] = mode

                    def reference(u, v):
                        color, alpha = image(graph.Path("Image"), u, v) if input_color == "file" else (solid, 1.)
                        rgb = lerp(base, tuple(operation(b, f, alpha) for b, f in zip(base, color)), mix)
                        return rgb, (1. - mix) * base_alpha + mix * operation(base_alpha, alpha, alpha)

                    self.check("Layers.outColor", lambda u, v: reference(u, v)[0])
                    self.check("Layers.outAlpha", lambda u, v: reference(u, v)[1])

    def test_layered_texture_illuminate_with_zero_denominator(self):
        g = self.graph
        g.add("Layers", "layeredTexture", inputs=[0], **{"inputs[0].blendMode": 12, "inputs[0].alpha": .25})
        g.wire("Image.outColor", "Layers.inputs[0].color")
        for plug, expected in (("outColor", (0., 0., 0.)), ("outAlpha", 0.)):
            with self.subTest(plug=plug):
                signal = self.translate(f"Layers.{plug}")
                self.assertClose(evaluate(signal, UVS[0], image=lambda *_: ((0., 0., 0.), 0.)), expected)

    def test_layered_texture_memo_keeps_animation_for_other_outputs_and_materials(self):
        g = self.graph
        g.add("Layers", "layeredTexture", inputs=[0], **{"inputs[0].alpha": .6, "inputs[0].color": (.1, .2, .3)})
        g.add("Keys", "animCurveTU")
        g.wire("Keys.output", "Layers.inputs[0].alpha")
        translator = cm.material_translator(g)
        for _ in range(2):
            translator.begin_material()
            self.assertTrue(translator.translate("Layers.outColor").animated)
            self.assertTrue(translator.translate("Layers.outAlpha").animated)

    def test_layered_none_ignores_an_untranslatable_mix_wire(self):
        g = self.graph
        g.add("Unsupported", "noise")
        g.add("Layers", "layeredTexture", inputs=[0], **{"inputs[0].blendMode": 0})
        g.wire("Image.outColor", "Layers.inputs[0].color")
        g.wire("Unsupported.outAlpha", "Layers.inputs[0].alpha")
        self.check("Layers.outColor", lambda u, v: image(graph.Path("Image"), u, v)[0])
        self.check("Layers.outAlpha", lambda u, v: image(graph.Path("Image"), u, v)[1])
        g.attrs["Layers.inputs[0].blendMode"] = 1
        self.assertIsNone(self.translate("Layers.outColor"))

    def test_layers_use_the_correction_nodes_own_alpha(self):
        g = self.graph
        base, overlay = (.2, .4, .6), (.8, .6, .4)
        g.add("Layers", "layeredTexture", inputs=[0, 1], **{
            "inputs[0].blendMode": 2, "inputs[0].alpha": .25,
            "inputs[1].blendMode": 1, "inputs[1].alpha": .4, "inputs[1].color": base})
        g.add("LR", "aiLayerRgba", enable1=True, enable2=True, input2=overlay, mix2=.25)
        for index in (1, 2):
            g.enums["LR", f"operation{index}"] = ("over",)
        g.add("CC", "colorCorrect", alphaGain=.6)
        g.add("ACC", "aiColorCorrect", alphaMultiply=.6)
        for node, color, alpha in (("CC", "inColor", "inAlpha"), ("ACC", "input", "inputA")):
            with self.subTest(node=node):
                g.wire("Image.outColor", f"{node}.{color}")
                g.wire("Image.outAlpha", f"{node}.{alpha}")
                g.wire(f"{node}.outColor", "Layers.inputs[0].color")
                g.wire(f"{node}.outColor", "LR.input1")

                def in_factor(u, v):
                    return .75 + .25 * .6 * image(graph.Path("Image"), u, v)[1]

                def over(u, v):
                    rgb, a = image(graph.Path("Image"), u, v)
                    return tuple(c + .25 * (1. - .6 * a) * top for c, top in zip(rgb, overlay))

                self.check("Layers.outColor", lambda u, v: tuple(.4 * c * in_factor(u, v) for c in base))
                self.check("Layers.outAlpha", lambda u, v: .4 * in_factor(u, v))
                self.check("LR.outColor", over)

    def test_color_correct_order_and_alpha(self):
        g = self.graph
        g.add("CC", "colorCorrect", hueShift=36., satGain=.5, valGain=1.2, colGain=(1.5, 1., .5),
              colOffset=(.05, 0., -.05), colGamma=(2., 1., .5), colClamp=True, colClampMin=(0., 0., 0.),
              colClampMax=(.9, .9, .9), alphaGain=.5, alphaOffset=.1, alphaGamma=2., premultiplyResult=True,
              unpremultiplyInput=False, alphaClamp=True, alphaClampMax=.6)
        g.wire("Image.outColor", "CC.inColor")
        g.wire("Image.outAlpha", "CC.inAlpha")

        def reference(u, v):
            rgb, a = image(graph.Path("Image"), u, v)
            h, s, val = colorsys.rgb_to_hsv(*rgb)
            rgb = colorsys.hsv_to_rgb((h + .1) % 1., s * .5, val)
            rgb = [c * 1.2 * g_ + o for c, g_, o in zip(rgb, (1.5, 1., .5), (.05, 0., -.05))]
            rgb = [safe_pow(c, 1 / gm) for c, gm in zip(rgb, (2., 1., .5))]
            return tuple(min(.9, max(0., c)) for c in rgb), min(.6, (a * .5 + .1) ** .5)

        # With colClamp on, MtoA's premult divide has no divisor (kick 7.5.4): outColor is not divided.
        self.check("CC.outColor", lambda u, v: reference(u, v)[0])
        self.check("CC.outAlpha", lambda u, v: reference(u, v)[1])
        g.attrs["CC.colClamp"] = False

        def unclamped(u, v):
            rgb, a = image(graph.Path("Image"), u, v)
            h, s, val = colorsys.rgb_to_hsv(*rgb)
            rgb = colorsys.hsv_to_rgb((h + .1) % 1., s * .5, val)
            rgb = [c * 1.2 * g_ + o for c, g_, o in zip(rgb, (1.5, 1., .5), (.05, 0., -.05))]
            rgb = [safe_pow(c, 1 / gm) for c, gm in zip(rgb, (2., 1., .5))]
            return tuple(c / reference(u, v)[1] for c in rgb)

        self.check("CC.outColor", unclamped)
        g.attrs["CC.colClamp"] = True
        g.add("Noise", "noise")
        g.wire("Noise.outAlpha", "CC.inAlpha")
        signal = self.check("CC.outColor", lambda u, v: reference(u, v)[0])
        self.assertIn("premultiplyResult is ignored with colClamp on", signal.notes[0][2])
        self.assertIsNone(self.translate("CC.outAlpha"))
        g.attrs["CC.unpremultiplyInput"] = True
        self.assertIsNone(self.translate("CC.outColor"))
        g.attrs["CC.unpremultiplyInput"] = False
        g.attrs["CC.colClamp"] = False
        self.assertIsNone(self.translate("CC.outColor"))
        g.attrs["CC.colClamp"] = True
        g.attrs["CC.premultiplyResult"] = False
        self.check("CC.outColor", lambda u, v: reference(u, v)[0])
        g.add("Unpremult", "colorCorrect", unpremultiplyInput=True)
        g.wire("Image.outColor", "Unpremult.inColor")
        g.wire("Image.outAlpha", "Unpremult.inAlpha")
        self.check("Unpremult.outColor", lambda u, v: tuple(c * (.3 + .4 * v) for c in (u, v, .25 + .5 * u * v)))

    def test_color_correct_reads_the_evaluated_animated_premultiply_toggle(self):
        g = self.graph
        g.add("Keys", "animCurveTU", output=0.)
        g.add("Toggle", "multiplyDivide", operation=1, input1X=0., input2X=1.)
        g.wire("Keys.output", "Toggle.input1X")
        g.wire("Image.outAlpha", "Toggle.input1Z")
        g.add("CC", "colorCorrect", inColor=(.2, .3, .4), inAlpha=.5, premultiplyResult=False)
        g.wire("Toggle.outputX", "CC.premultiplyResult")
        for enabled in (False, True):
            g.attrs["CC.premultiplyResult"] = enabled
            signal = self.check("CC.outColor", lambda _u, _v: (.4, .6, .8) if enabled else (.2, .3, .4))
            self.assertTrue(signal.animated)
            self.assertIsNotNone(self.translate("Toggle.outputX"))

    def test_animation_driver_follows_only_the_connected_component(self):
        g = self.graph
        g.add("Keys", "animCurveTU")
        g.add("Unknown", "noise")
        g.add("Range", "setRange")
        g.add("Switch", "condition")
        g.add("Sum", "plusMinusAverage")
        g.add("Remap", "remapValue")
        g.add("Layers", "layeredTexture", inputs=[0], **{
            "inputs[0].blendMode": 1, "inputs[0].alpha": .4, "inputs[0].color": (0., .5, 1.)})
        g.wire("Keys.output", "Range.valueX")
        g.wire("Unknown.outAlpha", "Range.valueZ")
        g.wire("Range.outValueX", "Switch.colorIfTrueR")
        g.wire("Image.outAlpha", "Switch.colorIfTrueG")
        g.wire("Switch.outColorR", "Sum.input3D[0].input3Dx")
        g.wire("Image.outAlpha", "Sum.input3D[0].input3Dz")
        g.wire("Image.outAlpha", "Sum.input1D[1]")
        g.wire("Sum.output3Dx", "Remap.value[0].value_FloatValue")
        g.wire("Image.outAlpha", "Remap.color[0].color_ColorR")
        g.wire("Remap.outValue", "Layers.inputs[0].alpha")
        signal = self.check("Layers.outColor", lambda *_: (0., .2, .4))
        self.assertTrue(signal.animated)
        for plug in ("Range.outValueX", "Switch.outColorR", "Sum.output3Dx", "Remap.outValue"):
            self.assertTrue(self.translator.animation_driver(plug), plug)
        for plug in ("Range.outValue", "Range.outValueZ", "Switch.outColorG", "Sum.output3D",
                     "Sum.output1D", "Remap.outColorR", "Range.unknownOutput"):
            self.assertFalse(self.translator.animation_driver(plug), plug)
        self.assertEqual(self.translator.settings("Layers", {"inputs[0].alpha": .4}), ({"inputs[0].alpha": .4}, True))

    def test_color_correct_premultiply_uses_safe_divide_and_warns_once(self):
        g = self.graph
        g.add("CC", "colorCorrect", inAlpha=1., alphaGain=0., premultiplyResult=True)
        g.add("Surface", "openPBRSurface")
        g.wire("Image.outColor", "CC.inColor")
        g.wire("CC.outColor", "Surface.baseColor")
        g.wire("CC.outColorR", "Surface.specularRoughness")
        self.check("CC.outColor", lambda u, v: (0., 0., 0.))
        self.assertEqual(cm.read_material(g, "Surface").warnings, [
            "CC: follows MtoA's export: premultiplyResult divides, unpremultiplyInput multiplies"])
        g.attrs["CC.colClamp"] = True
        self.check("CC.outColor", lambda u, v: image(graph.Path("Image"), u, v)[0])
        self.assertEqual(cm.read_material(g, "Surface").warnings, [
            "CC: follows MtoA's export: premultiplyResult is ignored with colClamp on, unpremultiplyInput multiplies"])
        g.attrs["CC.colClamp"] = False
        g.attrs["CC.alphaGain"] = 1.
        self.assertEqual(cm.read_material(g, "Surface").warnings, [])
    def test_ai_color_correct(self):
        g = self.graph
        g.add("ACC", "aiColorCorrect", gamma=2., hueShift=.15, saturation=.6, contrast=1.6, contrastPivot=.4,
              exposure=.5, multiply=(1., .8, 1.2), add=(.02, 0., 0.), invert=True, mask=.8, inputA=1.,
              invertAlpha=True, alphaIsLuminance=False, alphaMultiply=.5, alphaAdd=.1)
        g.wire("Image.outColor", "ACC.input")
        g.wire("Image.outAlpha", "ACC.inputA")

        def reference(u, v):
            source, a = image(graph.Path("Image"), u, v)
            h, s, val = colorsys.rgb_to_hsv(*(math.sqrt(1 - c) for c in source))
            rgb = colorsys.hsv_to_rgb((h + .15) % 1., s * .6, val)
            rgb = [(c - .4) * 1.6 + .4 for c in rgb]
            rgb = [c * 2 ** .5 * m + ad for c, m, ad in zip(rgb, (1., .8, 1.2), (.02, 0., 0.))]
            return lerp(source, tuple(rgb), .8), .2 * a + .8 * ((1 - a) * .5 + .1)

        self.check("ACC.outColor", lambda u, v: reference(u, v)[0])
        self.check("ACC.outAlpha", lambda u, v: reference(u, v)[1])
        g.add("Signed", "aiColorCorrect", gamma=2., input=(-.25, .25, 4.))
        self.check("Signed.outColor", lambda u, v: (-.25, .5, 2.))

    def ramp(self, node, attr, points, kind="float"):
        g = self.graph
        g.attrs[f"{node}.{attr}"] = list(range(len(points)))
        for i, (position, value, interp) in enumerate(points):
            entry = f"{node}.{attr}[{i}].{attr}"
            g.attrs.update({f"{entry}_Position": position, f"{entry}_Interp": interp,
                            f"{entry}_{'FloatValue' if kind == 'float' else 'Color'}": value})

    def test_remap_value_curve_interpolations_and_ranges(self):
        g = self.graph
        g.add("Remap", "remapValue", inputMin=.1, inputMax=.9, outputMin=.2, outputMax=1.4)
        g.wire("Image.outColorR", "Remap.inputValue")
        for interps in ((1, 1, 1), (1, 2, 1), (0, 1, 1), (3, 3, 1), (2, 0, 3)):
            with self.subTest(interps=interps):
                # Unsorted entry indices: Maya sorts by position.
                points = [(1., .2, interps[2]), (0., 0., interps[0]), (.5, .9, interps[1])]
                self.ramp("Remap", "value", points)
                self.check("Remap.outValue", lambda u, v: .2 + 1.2 * maya_ramp((u - .1) / .8, points))
        self.ramp("Remap", "color", [(0., (1., 0., 0.), 1), (.6, (0., 1., 0.), 2), (1., (0., 0., 1.), 1)], "color")
        g.wire("Alt.outColor", "Remap.color[2].color_Color")

        def reference(u, v):
            t = (u - .1) / .8
            top = image(graph.Path("Alt"), u, v)[0]
            return tuple(.2 + 1.2 * maya_ramp(t, [(0., c0, 1), (.6, c1, 2), (1., c2, 1)])
                         for c0, c1, c2 in zip((1., 0., 0.), (0., 1., 0.), top))

        self.check("Remap.outColor", reference)

    def test_remap_color_and_hsv(self):
        g = self.graph
        g.add("RC", "remapColor")
        g.wire("Image.outColor", "RC.color")
        curves = {"red": [(0., .2, 1), (1., .8, 1)], "green": [(0., 1., 2), (1., 0., 1)],
                  "blue": [(0., 0., 0), (.5, 1., 1)]}
        for attr, points in curves.items():
            self.ramp("RC", attr, points)
        self.check("RC.outColor", lambda u, v: tuple(
            maya_ramp(c, curves[a]) for c, a in zip(image(graph.Path("Image"), u, v)[0], curves)))
        g.add("HSV", "remapHsv")
        g.wire("Image.outColor", "HSV.color")
        hsv = {"hue": [(0., .25, 1), (1., 1.25, 1)], "saturation": [(0., 0., 1), (1., .5, 1)],
               "value": [(0., 0., 1), (1., 1., 1)]}
        for attr, points in hsv.items():
            self.ramp("HSV", attr, points)

        def reference(u, v):
            h, s, val = colorsys.rgb_to_hsv(*image(graph.Path("Image"), u, v)[0])
            return colorsys.hsv_to_rgb((h + .25) % 1., s * .5, val)

        self.check("HSV.outColor", reference)

    def test_math_nodes(self):
        g = self.graph
        tex = lambda u, v: image(graph.Path("Image"), u, v)[0]  # noqa: E731
        alt = lambda u, v: image(graph.Path("Alt"), u, v)[0]  # noqa: E731
        g.add("MD", "multiplyDivide", operation=2, input1=(0., 0., 0.), input2=(2., 4., .5))
        g.wire("Image.outColor", "MD.input1")
        self.check("MD.output", lambda u, v: tuple(c / d for c, d in zip(tex(u, v), (2., 4., .5))))
        g.attrs["MD.operation"] = 3
        self.check("MD.outputZ", lambda u, v: tex(u, v)[2] ** .5)
        g.wire("Alt.outColorR", "MD.input2Y")
        g.attrs["MD.operation"] = 1
        self.check("MD.outputY", lambda u, v: v * (1 - u))

        g.add("PMA", "plusMinusAverage", operation=3, input3D=[0, 1, 4], **{"input3D[4]": (.3, .6, .9)})
        g.wire("Image.outColor", "PMA.input3D[0]")
        g.wire("Alt.outColor", "PMA.input3D[1]")
        self.check("PMA.output3D", lambda u, v: tuple((a + b + c) / 3 for a, b, c in zip(tex(u, v), alt(u, v), (.3, .6, .9))))
        g.attrs["PMA.operation"] = 2
        self.check("PMA.output3Dx", lambda u, v: u - (1 - u) - .3)
        g.attrs.update({"PMA.input1D": [0, 1], "PMA.input1D[1]": .25, "PMA.operation": 1})
        g.wire("Image.outAlpha", "PMA.input1D[0]")
        self.check("PMA.output1D", lambda u, v: .3 + .4 * v + .25)

        g.add("Rev", "reverse")
        g.wire("Image.outColor", "Rev.input")
        self.check("Rev.outputY", lambda u, v: 1 - v)
        g.add("Clamp", "clamp", min=(.2, .3, .4), max=(.6, .7, .5))
        g.wire("Image.outColor", "Clamp.input")
        self.check("Clamp.output", lambda u, v: tuple(min(h, max(lo, c)) for c, lo, h in
                                                       zip(tex(u, v), (.2, .3, .4), (.6, .7, .5))))
        g.add("SR", "setRange", min=(.1, 0., .2), max=(.9, 1., .6), oldMin=(.2, .2, .2), oldMax=(.8, .8, .8))
        g.wire("Image.outColor", "SR.value")
        self.check("SR.outValue", lambda u, v: tuple(lo + (c - .2) / .6 * (hi - lo) for c, lo, hi in
                                                      zip(tex(u, v), (.1, 0., .2), (.9, 1., .6))))
        g.add("Gamma", "gammaCorrect", gamma=(2.2, 1., .5))
        g.wire("Image.outColor", "Gamma.value")
        self.check("Gamma.outValue", lambda u, v: tuple(c ** (1 / gm) for c, gm in zip(tex(u, v), (2.2, 1., .5))))
        g.add("Lum", "luminance")
        g.wire("Alt.outColor", "Lum.value")
        self.check("Lum.outValue", lambda u, v: sum(c * w for c, w in zip(alt(u, v), utility.LUMINANCE_NODE_WEIGHTS)))
        g.add("Con", "contrast", contrast=(2., 1.5, 1.), bias=(.5, .3, .5))
        g.wire("Image.outColor", "Con.value")
        self.check("Con.outValue", lambda u, v: (
            schlick_gain(u, .75), schlick_gain(schlick_bias(v, .7), 1 - .5 ** 1.5), tex(u, v)[2]))
        g.wire("Alt.outColorG", "Con.contrastX")
        self.check("Con.outValueX", lambda u, v: schlick_gain(u, 1 - .5 ** (.5 * v + .25)))

    def test_condition_switches_two_textures(self):
        g = self.graph
        g.add("Cond", "condition", operation=2, secondTerm=.5)
        g.wire("Image.outColorR", "Cond.firstTerm")
        g.wire("Image.outColor", "Cond.colorIfTrue")
        g.wire("Alt.outColor", "Cond.colorIfFalse")
        tests = {0: lambda a, b: a == b, 1: lambda a, b: a != b, 2: lambda a, b: a > b, 3: lambda a, b: a >= b,
                 4: lambda a, b: a < b, 5: lambda a, b: a <= b}
        for operation, test in tests.items():
            g.attrs["Cond.operation"] = operation
            self.check("Cond.outColor", lambda u, v: image(graph.Path("Image" if test(u, .5) else "Alt"), u, v)[0])
        g.attrs["Cond.firstTerm"] = .7
        del g.edges["Cond.firstTerm"]
        g.attrs["Cond.operation"] = 2
        self.check("Cond.outColor", lambda u, v: image(graph.Path("Image"), u, v)[0])

    def test_hsv_conversions(self):
        g = self.graph
        g.add("ToHSV", "rgbToHsv")
        g.wire("Image.outColor", "ToHSV.inRgb")
        self.check("ToHSV.outHsvH", lambda u, v: colorsys.rgb_to_hsv(*image(graph.Path("Image"), u, v)[0])[0]
                   * utility.HSV_HUE_UNIT)
        g.add("ToRGB", "hsvToRgb", inHsv=(0., 1., 1.))
        g.wire("ToHSV.outHsv", "ToRGB.inHsv")
        self.check("ToRGB.outRgb", lambda u, v: image(graph.Path("Image"), u, v)[0])

    def test_mtoa_nodes(self):
        g = self.graph
        tex = lambda u, v: image(graph.Path("Image"), u, v)[0]  # noqa: E731
        alt = lambda u, v: image(graph.Path("Alt"), u, v)[0]  # noqa: E731
        g.add("Mul", "aiMultiply", input2=(1., 1., 1.))
        g.add("Add", "aiAdd", input2=(.1, .05, 0.))
        g.wire("Image.outColor", "Mul.input1")
        g.wire("Alt.outColor", "Mul.input2")
        g.wire("Mul.outColor", "Add.input1")
        self.check("Add.outColor", lambda u, v: tuple(a * b + c for a, b, c in zip(tex(u, v), alt(u, v), (.1, .05, 0.))))
        g.add("Div", "aiDivide", input2=(2., 2., 0.))
        g.add("Sub", "aiSubtract")
        g.wire("Alt.outColor", "Div.input1")
        g.wire("Image.outColor", "Sub.input1")
        g.wire("Div.outColor", "Sub.input2")
        self.check("Sub.outColor", lambda u, v: tuple(a - safe_div(b, d) for a, b, d in zip(tex(u, v), alt(u, v), (2., 2., 0.))))

        g.add("Range", "aiRange", inputMin=.1, inputMax=.9, outputMin=.2, outputMax=.8, contrast=1.5,
              contrastPivot=.4, bias=.3, gain=.6, smoothstep=True)
        g.wire("Image.outColor", "Range.input")

        def arnold_range(c):
            t = min(1., max(0., (c - .1) / .8))
            t = schlick_gain(schlick_bias(t * t * (3 - 2 * t), .3), .6)
            return .4 + (.2 + .6 * t - .4) * 1.5

        self.check("Range.outColor", lambda u, v: tuple(map(arnold_range, tex(u, v))))
        g.attrs.update({"Range.smoothstep": False, "Range.gain": .5, "Range.inputMin": .2})
        self.check("Range.outColorR", lambda u, v: .4 + (.2 + .6 * schlick_bias((u - .2) / .7, .3) - .4) * 1.5)

        g.add("AC", "aiClamp", mode=1, min=0., max=1., min_color=(.2, .2, .2), max_color=(.5, .6, .7))
        g.enums["AC", "mode"] = ("scalar", "color")
        g.wire("Image.outColor", "AC.input")
        self.check("AC.outColor", lambda u, v: tuple(min(h, max(.2, c)) for c, h in zip(tex(u, v), (.5, .6, .7))))

        ops = ("overwrite", "plus", "minus", "multiply", "screen")
        g.add("LR", "aiLayerRgba", enable1=True, enable2=True, enable3=False, operation1=0, operation2=3,
              mix1=1., mix2=.6, clamp=False, input3=(1., 1., 1.))
        for i in range(1, 9):
            g.enums["LR", f"operation{i}"] = ops
        g.wire("Image.outColor", "LR.input1")
        g.wire("Alt.outColor", "LR.input2")
        self.check("LR.outColor", lambda u, v: lerp(tex(u, v), tuple(a * b for a, b in zip(tex(u, v), alt(u, v))), .6))
        g.attrs["LR.operation2"] = 4
        self.check("LR.outColorB", lambda u, v: lerp(tex(u, v), tuple(a + b - a * b for a, b in zip(tex(u, v), alt(u, v))), .6)[2])
        self.assertIsNone(self.translate("LR.outAlpha"))

    def test_ai_layer_rgba_over_retains_accumulated_alpha(self):
        g = self.graph
        g.add("LR", "aiLayerRgba", enable1=True, enable2=True, enable3=True, mix2=.4, mix3=.5,
              input2=(.9, .9, .1), input3=(.2, .4, .8))
        for index in (1, 2, 3):
            g.enums["LR", f"operation{index}"] = ("over",)
        g.wire("Image.outColor", "LR.input1")

        def reference(u, v):
            rgb, alpha = image(graph.Path("Image"), u, v)
            return tuple(c + (1. - alpha) * (.4 * second + .6 * .5 * third)
                         for c, second, third in zip(rgb, (.9, .9, .1), (.2, .4, .8)))

        self.check("LR.outColor", reference)

    def test_ai_layer_rgba_distinguishes_minus_from_subtract_by_enum_label(self):
        g = self.graph
        g.add("LR", "aiLayerRgba", enable1=True, enable2=True, operation1=7, operation2=10,
              mix2=.4, input2=(.75, .85, .95))
        g.enums["LR", "operation1"] = ("overwrite=7",)
        g.enums["LR", "operation2"] = ("Minus=8", "Subtract=10")
        g.wire("Image.outColor", "LR.input1")
        self.check("LR.outColor", lambda u, v: tuple(c + .4 * (layer - 1.) for c, layer in
                                                     zip(image(graph.Path("Image"), u, v)[0], (.75, .85, .95))))
        g.attrs["LR.operation2"] = 8
        self.check("LR.outColor", lambda u, v: tuple(c - .4 * layer for c, layer in
                                                     zip(image(graph.Path("Image"), u, v)[0], (.75, .85, .95))))
    def test_animated_inputs_use_the_current_value_and_mark_the_graph(self):
        g = self.graph
        g.add("Blend", "blendColors", **{utility._BLEND_FACTOR: .25, "color1": (1., 0., 0.), "color2": (0., 0., 1.)})
        g.add("Curve", "animCurveTU")
        g.wire("Curve.output", f"Blend.{utility._BLEND_FACTOR}")
        g.wire("Image.outColor", "Blend.color1")
        signal = self.check("Blend.output", lambda u, v: lerp((0., 0., 1.), image(graph.Path("Image"), u, v)[0], .25))
        self.assertTrue(signal.animated)
        self.assertFalse(self.translate("Image.outColor").animated)

    def test_declines_record_precise_reasons(self):
        g = self.graph
        g.add("Layers", "layeredTexture", inputs=[0], **{"inputs[0].blendMode": 1, "inputs[0].color": (1., 0., 0.)})
        g.wire("Image.outColorR", "Layers.inputs[0].blendMode")
        self.assertIsNone(self.translate("Layers.outColor"))
        self.assertIn("drives a setting", utility.decline_reason(self.translator, "Layers.outColor"))
        self.assertIsNone(self.translate("Layers.outColorG"))
        self.assertIn("drives a setting", utility.decline_reason(self.translator, "Layers.outColorG"))

        g.add("Remap", "remapValue")
        self.ramp("Remap", "value", [(0., 0., 1), (1., 1., 1)])
        g.wire("Image.outAlpha", "Remap.value[1].value_Position")
        self.assertIsNone(self.translate("Remap.outValue"))
        self.assertIn("ramp positions", utility.decline_reason(self.translator, "Remap.outValue"))

        g.add("Noise", "noise")
        g.add("Blend", "blendColors")
        g.wire("Noise.outColor", "Blend.color1")
        self.assertIsNone(self.translate("Blend.output"))
        self.assertEqual(utility.decline_reason(self.translator, "Blend.output"),
                         "Blend.color1 <- Noise.outColor (noise) has no Cycles translation")
        # An enclosing node names the inner reason.
        g.add("Rev", "reverse")
        g.wire("Blend.output", "Rev.input")
        self.assertIsNone(self.translate("Rev.output"))
        self.assertIn("Blend.output (blendColors): Blend.color1 <- Noise.outColor",
                      utility.decline_reason(self.translator, "Rev.output"))

        g.add("LR", "aiLayerRgba", enable1=True, operation1=7)
        g.enums["LR", "operation1"] = ("overwrite",) * 7 + ("hard_light",)
        self.assertIsNone(self.translate("LR.outColor"))
        self.assertIn("'hard_light' is not translated", utility.decline_reason(self.translator, "LR.outColor"))


class FileBalanceTests(unittest.TestCase):
    """Item 5: file colorGain/colorOffset driven by a translatable plug."""

    def setUp(self):
        g = self.graph = Graph()
        g.file()
        g.file("Alt")
        self.resolver = self.enterContext(fake_resolver(g))

    def test_connected_gain_and_offset_channel(self):
        g = self.graph
        g.attrs.update({"Image.colorGain": (1., 1., 1.), "Image.colorOffset": (0., .1, 0.)})
        g.wire("Alt.outColor", "Image.colorGain")
        g.wire("Alt.outAlpha", "Image.colorOffsetB", parent="colorOffset")
        translator = graph.Translator(g, self.resolver)
        signal = translator.translate("Image.outColor")
        self.assertIsNotNone(signal)
        for u, v in UVS:
            rgb = image(graph.Path("Image"), u, v)[0]
            gain, alpha = image(graph.Path("Alt"), u, v)
            expected = (rgb[0] * gain[0], rgb[1] * gain[1] + .1, rgb[2] * gain[2] + alpha)
            for actual, wanted in zip(evaluate(signal, (u, v)), expected):
                self.assertAlmostEqual(actual, wanted)

    def test_untranslatable_gain_still_declines(self):
        g = self.graph
        g.add("Noise", "noise")
        g.wire("Noise.outColor", "Image.colorGain")
        self.assertIsNone(graph.Translator(g, self.resolver).translate("Image.outColor"))


class UtilityWarningTests(unittest.TestCase):
    def setUp(self):
        g = self.graph = EnumGraph()
        g.add("Surface", "openPBRSurface")
        g.file()
        self.resolver = self.enterContext(fake_resolver(g))

    def test_translated_network_is_quiet_and_names_nested_file_settings(self):
        g = self.graph
        g.add("Blend", "blendColors", **{utility._BLEND_FACTOR: .5, "color1": (1., 0., 0.), "color2": (0., 0., 1.)})
        g.wire("Image.outColor", "Blend.color1")
        g.wire("Blend.output", "Surface.baseColor")
        material = cm.read_material(g, "Surface")
        self.assertEqual(material.warnings, [])
        self.assertIsNotNone(material.textures["base_color"].signal)
        g.attrs["Image.preFilter"] = True
        self.assertEqual(cm.read_material(g, "Surface").warnings, [
            "Blend.color1 <- Image.outColor (file): Cycles omits file settings (Image.preFilter)"])

    def test_nested_warning_skips_conversion_nodes_and_hidden_layers(self):
        g = self.graph
        g.add("Conversion", "unitConversion")
        g.file("Hidden", colorSpace="Gamma 2.2 / Rec.709", preFilter=True)
        g.attrs["Image.preFilter"] = True
        g.wire("Image.outColor", "Conversion.input")
        g.add("Layers", "layeredTexture", inputs=[0, 1], **{"inputs[0].isVisible": False})
        g.wire("Conversion.output", "Layers.inputs[1].color")
        g.wire("Hidden.outColor", "Layers.inputs[0].color")
        g.add("ArnoldLayers", "aiLayerRgba", enable1=True, enable2=False)
        g.enums["ArnoldLayers", "operation1"] = ("over",)
        g.wire("Layers.outColor", "ArnoldLayers.input1")
        g.wire("Hidden.outColor", "ArnoldLayers.input2")
        g.wire("ArnoldLayers.outColor", "Surface.baseColor")
        query = g.listConnections

        def connection_query(owner, **options):
            result = query(owner, **options)
            return [item.replace("Conversion.output", "Image.outColor") for item in result] if (
                options.get("skipConversionNodes")) else result

        with mock.patch.object(g, "listConnections", side_effect=connection_query) as connections, \
                mock.patch.object(g, "nodeType", wraps=g.nodeType) as node_type, \
                mock.patch.object(self.resolver, "_prepare_gamma") as convert:
            translator = cm.material_translator(g)
            for _ in range(2):
                self.assertEqual(cm.read_material(g, "Surface", translator=translator).warnings, [
                    "Layers.inputs[1].color <- Image.outColor (file): Cycles omits file settings (Image.preFilter)"])
            convert.assert_not_called()
            self.assertEqual(sorted(call.args[0] for call in connections.call_args_list),
                             ["ArnoldLayers", "Image", "Layers", "Surface"])
            self.assertEqual(sorted(call.args[0] for call in node_type.call_args_list),
                             ["ArnoldLayers", "Image", "Layers", "Surface"])

    def test_visible_zero_mix_skips_files_unless_mix_is_connected(self):
        g = self.graph
        g.file("ZeroLayer", colorSpace="Gamma 2.2 / Rec.709", preFilter=True)
        g.add("MixKeys", "animCurveTU", output=0.)
        g.add("Layers", "layeredTexture", inputs=[0], **{"inputs[0].alpha": 0., "inputs[0].isVisible": True})
        g.add("ArnoldLayers", "aiLayerRgba", enable1=True, mix1=0.)
        g.enums["ArnoldLayers", "operation1"] = ("over",)
        for node, color, mix in (("Layers", "inputs[0].color", "inputs[0].alpha"),
                                 ("ArnoldLayers", "input1", "mix1")):
            with self.subTest(node=node):
                g.wire("ZeroLayer.outColor", f"{node}.{color}")
                g.wire(f"{node}.outColor", "Surface.baseColor")
                with mock.patch.object(self.resolver, "_prepare_gamma", return_value=None) as convert:
                    material = cm.read_material(g, "Surface")
                    self.assertEqual(material.warnings, [])
                    convert.assert_not_called()
                    g.attrs[f"{node}.{mix}"] = 1e-10
                    material = cm.read_material(g, "Surface")
                    self.assertTrue(any("ZeroLayer.preFilter" in warning for warning in material.warnings))
                    convert.assert_called_once()
                    convert.reset_mock()
                    g.attrs[f"{node}.{mix}"] = 0.
                    g.wire("MixKeys.output", f"{node}.{mix}")
                    material = cm.read_material(g, "Surface")
                    self.assertTrue(material.animated_graph)
                    self.assertTrue(any("ZeroLayer.preFilter" in warning for warning in material.warnings))
                    convert.assert_called_once()

    def test_zero_alpha_none_layer_still_replaces_the_accumulator(self):
        # Blend mode None ignores the layer alpha (MtoA layer_rgba, kick layered_*_none), so alpha 0 is not skipped.
        g = self.graph
        g.file("NoneLayer", colorSpace="Gamma 2.2 / Rec.709", preFilter=True)
        g.add("Layers", "layeredTexture", inputs=[0, 1], **{
            "inputs[0].alpha": 0., "inputs[0].isVisible": True, "inputs[0].blendMode": 0,
            "inputs[1].alpha": 1., "inputs[1].isVisible": True, "inputs[1].blendMode": 1,
            "inputs[1].color": (.2, .4, .6)})
        g.wire("NoneLayer.outColor", "Layers.inputs[0].color")
        g.wire("Layers.outColor", "Surface.baseColor")
        with mock.patch.object(self.resolver, "_prepare_gamma", return_value=None) as convert:
            material = cm.read_material(g, "Surface")
            convert.assert_called_once()
        self.assertTrue(any("NoneLayer.preFilter" in warning for warning in material.warnings))

    def test_declined_handler_reason_precedes_the_legacy_fallback(self):
        g = self.graph
        g.add("LR", "aiLayerRgba", enable1=True, operation1=1)
        g.enums["LR", "operation1"] = ("overwrite", "hard_light")
        g.wire("Image.outColor", "LR.input1")
        g.wire("LR.outColor", "Surface.baseColor")
        warnings = cm.read_material(g, "Surface").warnings
        self.assertEqual(warnings[0], "Surface.baseColor <- LR.outColor (aiLayerRgba): Cycles cannot translate this "
                                      "network natively (LR.operation1 = 'hard_light' is not translated)")
        self.assertIn("could not be baked", warnings[1])


@unittest.skipUnless(Usd, "pxr unavailable")
class UtilityAuthoringTests(unittest.TestCase):
    def setUp(self):
        g = self.graph = Graph()
        g.add("Surface", "standardSurface", base=1., transmission=0., subsurface=0.)
        g.file()
        g.add("Cond", "condition", operation=2, secondTerm=.5)
        g.wire("Image.outColorR", "Cond.firstTerm")
        g.wire("Image.outColor", "Cond.colorIfTrue")
        g.add("HSV", "remapHsv")
        for attr in ("hue", "saturation", "value"):
            g.attrs[f"HSV.{attr}"] = [0, 1]
            for i, value in enumerate((0., 1.)):
                g.attrs.update({f"HSV.{attr}[{i}].{attr}_Position": float(i), f"HSV.{attr}[{i}].{attr}_FloatValue": value,
                                f"HSV.{attr}[{i}].{attr}_Interp": 1})
        g.wire("Cond.outColor", "HSV.color")
        g.wire("HSV.outColor", "Surface.baseColor")
        self.enterContext(fake_resolver(g))

    def test_usd_inputs_have_cycles_types(self):
        stage = Usd.Stage.CreateInMemory()
        root = UsdShade.Material.Define(stage, "/Material").GetPrim()
        cm.author_networks(stage, {"Material": cm.read_material(self.graph, "Surface")}, prims=[root])
        shaders = {UsdShade.Shader(p).GetIdAttr().Get(): UsdShade.Shader(p) for p in root.GetChildren()}
        for node_id in ("cycles:math", "cycles:mix_color", "cycles:separate_color", "cycles:combine_color"):
            self.assertIn(node_id, shaders)
        mix = shaders["cycles:mix_color"]
        self.assertEqual(mix.GetInput("use_clamp").GetTypeName(), Sdf.ValueTypeNames.Bool)
        self.assertFalse(mix.GetInput("use_clamp").Get())
        types = {UsdShade.Shader(p).GetInput("color_type").Get() for p in root.GetChildren()
                 if UsdShade.Shader(p).GetInput("color_type")}
        self.assertEqual(types, {"hsv"})
        principled = UsdShade.Shader(root.GetChild("CyclesPrincipled"))
        source = principled.GetInput("base_color").GetConnectedSource()
        self.assertEqual(UsdShade.Shader(source[0].GetPrim()).GetIdAttr().Get(), "cycles:combine_color")

    def test_element_and_namespaced_names_make_valid_prims(self):
        g = self.graph
        g.add("ns:Layers", "layeredTexture", inputs=[0], **{
            "inputs[0].blendMode": 1, "inputs[0].alpha": .5, "inputs[0].isVisible": True, "inputs[0].color": (1., 0., 0.)})
        g.wire("Image.outColorG", "ns:Layers.inputs[0].colorB")
        g.wire("ns:Layers.outColor", "Surface.baseColor")
        stage = Usd.Stage.CreateInMemory()
        root = UsdShade.Material.Define(stage, "/Material").GetPrim()
        cm.author_networks(stage, {"Material": cm.read_material(g, "Surface")}, prims=[root])
        names = [p.GetName() for p in root.GetChildren()]
        self.assertTrue(all(Sdf.Path.IsValidIdentifier(name) for name in names), names)
        self.assertTrue(any(name.startswith("ns_Layers_") for name in names), names)


if __name__ == "__main__":
    unittest.main()
