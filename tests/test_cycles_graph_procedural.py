"""Native ramp, checker, grid and bump networks (cycles_graph_procedural), and the bake layout."""

from __future__ import annotations

import math
import operator
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from test_cycles_material_warnings import Graph, cm, fake_resolver, load_resolver

import cycles_graph as graph
import cycles_graph_procedural as procedural
from silica_viewport_overrides import material_signature

try:
    from pxr import Usd, UsdShade
except ImportError:
    Usd = None

_MATH = {"add": operator.add, "subtract": operator.sub, "multiply": operator.mul,
         "divide": lambda a, b: a / b if b else 0., "maximum": max, "minimum": min,
         "greater_than": lambda a, b: float(a > b), "less_than": lambda a, b: float(a < b),
         "fraction": lambda a: a - math.floor(a), "floored_modulo": lambda a, b: a - b * math.floor(a / b),
         "floor": math.floor, "absolute": abs, "sqrt": lambda a: math.sqrt(max(a, 0.)),
         "arctan2": math.atan2, "multiply_add": lambda a, b, c: a * b + c, "power": operator.pow}


def evaluate(signal, uv, image=lambda path: (.5, .5, .5, 1.)):
    """Evaluate a cycles_graph Output in Python with Cycles' node semantics (no USD)."""
    def value(item):
        return sample(item.node, item.socket) if isinstance(item, graph.Output) else item

    def sample(n, socket):
        kind = n.id.split(":")[1]
        inputs = dict(n.inputs)
        get = lambda name, default=None: value(inputs.get(name, default))  # noqa: E731
        if kind == "texture_coordinate":
            return (*uv, 0.)
        if kind == "image_texture":
            rgba = image(str(inputs["filename"]))
            return rgba[3] if socket == "alpha" else rgba[:3]
        if kind in ("separate_xyz", "separate_color"):
            vector = get("vector" if kind == "separate_xyz" else "color")
            return vector[("xyz" if kind == "separate_xyz" else "rgb").index(socket)]
        if kind == "combine_color":
            return tuple(get(k) for k in "rgb")
        if kind == "combine_xyz":
            return get("x"), get("y"), 0.
        if kind == "mapping":
            return tuple(v * s + t for v, s, t in zip(get("vector"), get("scale"), get("location")))
        if kind == "vector_rotate":
            x, y, z = get("vector")
            cx, cy, _ = get("center")
            c, s = math.cos(get("angle")), math.sin(get("angle"))
            return cx + c * (x - cx) - s * (y - cy), cy + c * (y - cy) + s * (x - cx), z
        if kind == "vector_math":
            op, a = get("math_type"), get("vector1")
            a = (a,) * 3 if isinstance(a, float) else a
            if op == "fraction":
                return tuple(_MATH["fraction"](x) for x in a)
            b = get("vector2")
            b = (b,) * 3 if isinstance(b, (int, float)) else b
            if op == "dot_product":
                return sum(x * y for x, y in zip(a, b))
            if op == "multiply_add":
                return tuple(x * y + z for x, y, z in zip(a, b, get("vector3")))
            return tuple(_MATH[op](x, y) for x, y in zip(a, b))
        if kind in ("mix_float", "mix_color"):
            fac = min(1., max(0., get("fac")))
            a, b = get("a"), get("b")
            if kind == "mix_float":
                return a * (1. - fac) + b * fac
            return tuple(x * (1. - fac) + y * fac for x, y in zip(a, b))
        if kind == "math":
            args = [get(k) for k in ("value1", "value2", "value3") if k in inputs]
            result = _MATH[get("math_type")](*args)
            return min(1., max(0., result)) if inputs.get("use_clamp") else result
        raise AssertionError(f"unexpected node {n.id}")

    return value(signal)


class ProceduralTests(unittest.TestCase):
    def setUp(self):
        g = self.graph = Graph()
        g.add("Surface", "standardSurface", base=1., transmission=0., subsurface=0.)
        g.add("Place", "place2dTexture")
        self.resolver = self.enterContext(fake_resolver(g))

    def translate(self, plug, is_data=False):
        return graph.Translator(self.graph, self.resolver).translate(plug, is_data=is_data)

    def ramp(self, entries, name="Ramp", **attrs):
        g = self.graph
        g.add(name, "ramp", **attrs, colorEntryList=list(entries))
        for index, (position, color) in entries.items():
            g.attrs[f"{name}.colorEntryList[{index}].position"] = position
            g.attrs[f"{name}.colorEntryList[{index}].color"] = color
        g.wire("Place.outUV", f"{name}.uvCoord")
        return name

    def assertColor(self, actual, expected, places=6):
        for a, e in zip(actual, expected, strict=True):
            self.assertAlmostEqual(a, e, places=places)

    def test_v_ramp_sorts_entries_and_interpolates_linearly_in_v(self):
        # Indices out of position order; position 0 is v = 0 (Maya's VP2 mayaRampInternal: type 0 reads uv.y).
        self.ramp({2: (1., (0., 0., 1.)), 0: (0., (.9, .9, .9)), 5: (.5, (.1, .2, .3))}, type=0, interpolation=1)
        signal = self.translate("Ramp.outColor")
        for v, expected in ((0., (.9, .9, .9)), (.25, (.5, .55, .6)), (.5, (.1, .2, .3)), (.75, (.05, .1, .65)),
                            (.999, (.0002, .0004, .9986))):
            with self.subTest(v=v):
                self.assertColor(evaluate(signal, (.3, v)), expected, places=3)
        self.assertColor(evaluate(signal, (.9, .25)), evaluate(signal, (.1, .25)))

    def test_ramp_types_follow_the_viewport_fragment(self):
        entries = {0: (0., (0., 0., 0.)), 1: (1., (1., 1., 1.))}
        cases = {
            1: [((.3, .9), .3)],
            2: [((.2, .6), .4)],
            3: [((.5, .9), .5), ((.9, .5), .75), ((.1, .5), .25), ((.5, .1), 1.)],
            4: [((.9, .9), math.sqrt(2. * (.16 + .16))), ((.5, .7), math.sqrt(2.) * .2)],
            5: [((.9, .6), .8), ((.45, .2), .6)],
        }
        for kind, samples in cases.items():
            self.setUp()
            self.ramp(entries, type=kind)
            signal = self.translate("Ramp.outColorR")
            for uv, expected in samples:
                with self.subTest(kind=kind, uv=uv):
                    self.assertAlmostEqual(evaluate(signal, uv), min(1., expected), places=5)

    def test_procedural_placement_reports_uv_noise(self):
        g = self.graph
        g.attrs["Place.noiseUV"] = (.2, .3)
        self.ramp({0: (0., (.1, .2, .3)), 1: (1., (.3, .2, .1))})
        for name, attrs in (("Checker", {"color1": (1., 1., 1.)}), ("Grid", {"fillerColor": (.3, .2, .1)})):
            g.add(name, name.lower(), **attrs)
            g.wire("Place.outUV", f"{name}.uvCoord")
        for name in ("Ramp", "Checker", "Grid"):
            with self.subTest(node=name):
                g.wire(f"{name}.outColor", "Surface.baseColor")
                material = cm.read_material(g, "Surface")
                self.assertIsNotNone(material.textures["base_color"].signal)
                self.assertEqual(material.warnings, [f"{name}: Cycles omits UV noise (Place.noiseUV)"])

    def test_none_and_smooth_interpolation(self):
        entries = {0: (.2, (0., 0., 0.)), 1: (.6, (1., 1., 1.))}
        self.ramp(entries, interpolation=0)
        step = self.translate("Ramp.outColorG")
        self.assertEqual([evaluate(step, (.5, v)) for v in (.1, .3, .59, .61, .9)], [0., 0., 0., 1., 1.])
        self.setUp()
        self.ramp(entries, interpolation=4)
        smooth = self.translate("Ramp.outColorG")
        for v in (.1, .3, .4, .5, .7):
            f = min(1., max(0., (v - .2) / .4))
            with self.subTest(v=v):
                self.assertAlmostEqual(evaluate(smooth, (.5, v)), f * f * (3. - 2. * f), places=6)

    def test_unsupported_settings_decline_to_the_bake(self):
        entries = {0: (0., (0., 0., 0.)), 1: (1., (1., 1., 1.))}
        for attrs in ({"type": 6}, {"interpolation": 2}, {"interpolation": 6}, {"noise": .1}, {"uWave": .2},
                      {"hueNoise": .3}):
            with self.subTest(attrs=attrs):
                self.setUp()
                self.ramp(entries, **attrs)
                self.assertIsNone(self.translate("Ramp.outColor"))
        self.setUp()
        self.ramp(entries)
        self.graph.add("Driver", "noise")
        self.graph.wire("Driver.outAlpha", "Ramp.colorEntryList[1].position")
        self.assertIsNone(self.translate("Ramp.outColor"))
        self.graph.nodes["Driver"] = "animCurveTU"
        self.assertTrue(self.translate("Ramp.outColor").animated)

    def test_textured_entry_colour_and_stretched_placement(self):
        g = self.graph
        g.file("Paint")
        self.ramp({0: (0., (0., 0., 0.)), 1: (1., (1., 1., 1.))}, type=1)
        g.wire("Paint.outColor", "Ramp.colorEntryList[1].color")
        g.attrs.update({"Place.repeatUV": (2., 1.), "Place.rotateUV": 90.})
        signal = self.translate("Ramp.outColor")
        image = lambda path: (.2, .4, .8, 1.)  # noqa: E731
        # repeat (2, 1), then rotateUV 90 about (0.5, 0.5): the U ramp reads frac(0.5 - (v - 0.5)).
        for uv in ((.1, .2), (.4, .7), (.8, .45)):
            t = (1. - uv[1]) % 1.
            with self.subTest(uv=uv):
                self.assertColor(evaluate(signal, uv, image), (.2 * t, .4 * t, .8 * t), places=5)

    def test_colour_balance_alpha_and_default_colour(self):
        self.ramp({0: (0., (.2, .4, .6)), 1: (1., (.2, .4, .6))}, colorGain=(.5, 1., 2.), colorOffset=(.1, 0., 0.),
                  invert=True, alphaGain=.5, alphaOffset=.25, defaultColor=(1., 0., 1.))
        # Arnold color_correct as MtoA exports it (kick, 27 Nov 2026): invert, then gain, then offset.
        rgb = ((1. - .2) * .5 + .1, (1. - .4) * 1., (1. - .6) * 2.)
        self.assertColor(evaluate(self.translate("Ramp.outColor"), (.3, .3)), rgb)
        # ramp_rgb is opaque: alpha 1, inverted, then alpha gain/offset.
        self.assertAlmostEqual(evaluate(self.translate("Ramp.outAlpha"), (.3, .3)), (1. - 1.) * .5 + .25)
        self.graph.attrs["Ramp.alphaIsLuminance"] = True
        luminance = .2126 * .2 + .7152 * .4 + .0722 * .6  # of the ramp colour, before the correction
        self.assertAlmostEqual(evaluate(self.translate("Ramp.outAlpha"), (.3, .3)), (1. - luminance) * .5 + .25)
        self.graph.attrs.update({"Place.wrapU": False, "Place.offset": (.5, 0.)})
        self.assertColor(evaluate(self.translate("Ramp.outColor"), (.7, .3)), (1., 0., 1.))
        self.assertEqual(evaluate(self.translate("Ramp.outAlpha"), (.7, .3)), 0.)

    def test_ramp_alpha_without_balance_is_the_red_channel(self):
        """MtoA links ramp_rgb into the float input; Arnold reads R (kick: 0.6 where R = 0.6)."""
        self.ramp({0: (0., (.6, .2, .1)), 1: (1., (.6, .2, .1))})
        self.assertAlmostEqual(evaluate(self.translate("Ramp.outAlpha"), (.3, .3)), .6)

    def test_checker_contrast_and_repeat(self):
        g = self.graph
        g.add("Checker", "checker", color1=(1., .5, 0.), color2=(0., 0., 1.), contrast=.5)
        g.wire("Place.outUV", "Checker.uvCoord")
        g.attrs["Place.repeatUV"] = (2., 3.)
        signal, alpha = self.translate("Checker.outColor"), self.translate("Checker.outAlpha")
        for uv, even in (((.1, .1), True), ((.3, .1), False), ((.3, .2), True), ((.05, .2), False)):
            w = .75 if even else .25
            with self.subTest(uv=uv):
                self.assertColor(evaluate(signal, uv), (w, .5 * w, 1. - w))
                self.assertAlmostEqual(evaluate(alpha, uv), w)

    def test_grid_widths_and_contrast(self):
        g = self.graph
        g.add("Grid", "grid", fillerColor=(.2, .2, .2), lineColor=(1., 0., 0.), uWidth=.2, vWidth=.1)
        g.wire("Place.outUV", "Grid.uvCoord")
        signal = self.translate("Grid.outColor")
        for uv, line in (((.5, .5), False), ((.09, .5), True), ((.11, .5), False), ((.91, .5), True),
                         ((.5, .04), True), ((.5, .06), False)):
            with self.subTest(uv=uv):
                self.assertColor(evaluate(signal, uv), (1., 0., 0.) if line else (.2, .2, .2))
        g.attrs["Grid.contrast"] = .5
        self.assertColor(evaluate(self.translate("Grid.outColor"), (.5, .5)), (.4, .15, .15))

    def test_checker_with_a_textured_colour(self):
        g = self.graph
        g.add("Checker", "checker", color1=(1., 1., 1.), color2=(0., 0., 0.), contrast=1.)
        self.ramp({0: (0., (0., 0., 0.)), 1: (1., (1., 1., 1.))}, type=1)
        g.wire("Ramp.outColor", "Checker.color2")
        self.assertColor(evaluate(self.translate("Checker.outColor"), (.75, .25)), (.75, .75, .75))
        g.add("Other", "noise")
        g.wire("Other.outColor", "Checker.color1")
        self.assertIsNone(self.translate("Checker.outColor"))


class NormalTests(unittest.TestCase):
    def setUp(self):
        g = self.graph = Graph()
        g.add("Surface", "openPBRSurface")
        g.file("Height", alphaIsLuminance=True)
        g.add("Bump", "bump2d", bumpInterp=0, bumpDepth=4.)
        g.wire("Height.outAlpha", "Bump.bumpValue")
        g.wire("Bump.outNormal", "Surface.normalCamera")
        self.resolver = self.enterContext(fake_resolver(g))

    def read(self):
        return cm.read_material(self.graph, "Surface")

    def test_height_bump_is_a_cycles_bump_with_distance_bump_depth(self):
        material = self.read()
        self.assertEqual(material.warnings, [])
        bump = material.normal_map.signal
        self.assertEqual((bump.node.id, bump.socket, bump.kind), ("cycles:bump", "normal", "vector"))
        inputs = dict(bump.node.inputs)
        self.assertEqual((inputs["distance"], inputs["strength"]), (4., 1.))
        self.assertNotIn("normal", inputs)
        # alphaIsLuminance: the height is the Rec.709 luminance of the file colour.
        self.assertAlmostEqual(evaluate(inputs["height"], (.5, .5), lambda path: (.2, .4, .6, 1.)),
                               sum(w * c for w, c in zip(graph.LUMINANCE_WEIGHTS, (.2, .4, .6))))
        self.graph.attrs["Bump.bumpDepth"] = -2.
        self.assertEqual(dict(self.read().normal_map.signal.node.inputs)["distance"], -2.)

    def test_tangent_bump_keeps_the_legacy_normal_map(self):
        self.graph.attrs["Bump.bumpInterp"] = 1
        for depth in (.5, -.5, 1.):
            with self.subTest(depth=depth):
                self.graph.attrs["Bump.bumpDepth"] = depth
                material = self.read()
                self.assertEqual(material.normal_map.signal.kind, "color")
                self.assertEqual(material.normal_strength, 1.)
                self.assertEqual(material.warnings, [f"Bump: {procedural.TANGENT_DEPTH_WARNING}"] if depth != 1. else [])

    def test_bump_chain_over_a_tangent_normal_map(self):
        g = self.graph
        g.file("Normal")
        g.add("Tangent", "bump2d", bumpInterp=1, bumpDepth=.5)
        g.wire("Normal.outAlpha", "Tangent.bumpValue")
        g.wire("Tangent.outNormal", "Bump.normalCamera")
        material = self.read()
        self.assertEqual(material.warnings, [f"Tangent: {procedural.TANGENT_DEPTH_WARNING}"])
        upstream = dict(material.normal_map.signal.node.inputs)["normal"]
        inputs = dict(upstream.node.inputs)
        self.assertEqual((upstream.node.id, inputs["space"], inputs["strength"]), ("cycles:normal_map", "tangent", 1.))
        self.assertEqual(inputs["color"].socket, "color")
        self.assertEqual(dict(inputs["color"].node.inputs)["filename"], Path("/maps/Normal.exr"))
        g.add("Odd", "blendColors")
        g.wire("Odd.output", "Bump.normalCamera")
        self.assertEqual(self.read().warnings, [
            "Bump.normalCamera <- Odd.output (blendColors): Cycles bumps the surface normal without this upstream normal"])

    def test_bump_chain_of_two_heights_and_ai_bump2d(self):
        g = self.graph
        g.add("Fine", "aiBump2d", bumpHeight=.25)
        g.file("Detail")
        g.wire("Detail.outColorR", "Fine.bumpMap")
        g.wire("Fine.outValue", "Bump.normalCamera")
        upstream = dict(self.read().normal_map.signal.node.inputs)["normal"]
        self.assertEqual((upstream.node.id, dict(upstream.node.inputs)["distance"]), ("cycles:bump", .25))

    def test_procedural_height_bakes_into_a_native_bump(self):
        g = self.graph
        g.add("Noise", "noise")
        g.bakes.add("Noise.outAlpha")
        g.wire("Noise.outAlpha", "Bump.bumpValue")
        material = self.read()
        self.assertEqual(material.warnings, ["Bump.bumpValue <- Noise.outAlpha (noise): baked, 512 px"])
        height = dict(material.normal_map.signal.node.inputs)["height"]
        image = dict(height.node.inputs)["color"].node
        self.assertEqual(dict(image.inputs), {"filename": Path("/bakes/Noise.outAlpha.png"), "colorspace": graph.DATA})

    def test_baked_height_uses_the_connected_channel_and_notes_follow_memoized_outputs(self):
        g = self.graph
        g.add("Noise", "noise")
        g.add("Unrelated", "lambert")
        g.add("Shared", "standardSurface")
        g.wire("Bump.outNormal", "Shared.normalCamera")
        for channel in "GB":
            with self.subTest(channel=channel):
                source = f"Noise.outColor{channel}"
                g.bakes.add(source)
                g.wire(source, "Bump.bumpValue")
                translator = cm.material_translator(g)
                unrelated_signature = material_signature(cm.read_material(g, "Unrelated", translator=translator))
                material = cm.read_material(g, "Surface", translator=translator)
                height = dict(material.normal_map.signal.node.inputs)["height"]
                self.assertEqual(height.socket, channel.lower())
                self.assertEqual(evaluate(height, (.3, .4), lambda path: (.1, .5, .6, 1.)),
                                 {"G": .5, "B": .6}[channel])
                self.assertEqual(material.warnings, [f"Bump.bumpValue <- {source} (noise): baked, 512 px"])
                unrelated = cm.read_material(g, "Unrelated", translator=translator)
                self.assertEqual(unrelated.warnings, [])
                self.assertEqual(material_signature(unrelated), unrelated_signature)
                self.assertEqual(cm.read_material(g, "Shared", translator=translator).warnings, material.warnings)

    def test_native_height_and_normal_files_report_omitted_settings(self):
        g = self.graph
        g.add("Place", "place2dTexture", noiseUV=(.1, .2))
        g.wire("Place.outUV", "Height.uvCoord")
        g.attrs.update({"Height.preFilter": True, "Height.useFrameExtension": True, "Height.frameExtension": 3,
                        "Height.colorSpace": "Sony SLog3 / SGamut3"})
        g.add("Map", "aiNormalMap", invertX=True)
        g.wire("Height.outColor", "Map.input")
        for plug in ("Bump.outNormal", "Map.outValue"):
            with self.subTest(plug=plug):
                g.wire(plug, "Surface.normalCamera")
                material = self.read()
                self.assertEqual(material.normal_map.signal.kind, "vector")
                warnings = " ".join(material.warnings)
                for label in ("Place.noiseUV", "Height.preFilter", "Height.useFrameExtension",
                              "Height.frameExtension", "Sony SLog3 / SGamut3"):
                    self.assertIn(label, warnings)

    def test_ai_normal_map_options(self):
        g = self.graph
        g.add("Map", "aiNormalMap", strength=.5)
        g.file("Normal")
        g.wire("Normal.outColor", "Map.input")
        g.wire("Map.outValue", "Surface.normalCamera")
        material = self.read()
        self.assertEqual(material.normal_map.signal.kind, "color")  # plain maps keep the legacy path
        self.assertEqual(material.normal_strength, .5)
        g.attrs.update({"Map.invertY": True})
        signal = self.read().normal_map.signal
        inputs = dict(signal.node.inputs)
        self.assertEqual((signal.node.id, inputs["space"], inputs["strength"]), ("cycles:normal_map", "tangent", .5))
        self.assertColor(evaluate(inputs["color"], (.5, .5), lambda path: (.2, .7, .9, 1.)), (.2, .3, .9))
        g.attrs.update({"Map.colorToSigned": False, "Map.tangentSpace": False})
        inputs = dict(self.read().normal_map.signal.node.inputs)
        self.assertEqual(inputs["space"], "object")
        self.assertColor(evaluate(inputs["color"], (.5, .5), lambda path: (.2, -.6, .4, 1.)), (.6, .8, .7))
        # order YXZ (2): output x reads the file's G, y its R; invertX and invertZ on top. Unsigned, object space.
        g.attrs["Map.order"] = 2
        g.attrs.update({"Map.invertX": True, "Map.invertZ": True, "Map.invertY": False})
        material = self.read()
        self.assertEqual(material.warnings, [])
        inputs = dict(material.normal_map.signal.node.inputs)
        self.assertEqual(inputs["space"], "object")
        self.assertColor(evaluate(inputs["color"], (.5, .5), lambda path: (.2, .7, .9, 1.)), (.15, .6, .05))

    def test_ai_normal_map_order_swaps_channels_like_kick(self):
        # kick: output axis i reads the file channel named order[i] ("YXZ": x <- G, y <- R). Probed for all six.
        g = self.graph
        g.add("Map", "aiNormalMap", invertY=True)  # the flip forces the native normal_map path
        g.file("Normal")
        g.wire("Normal.outColor", "Map.input")
        g.wire("Map.outValue", "Surface.normalCamera")
        rgb = (.2, .7, .9)
        for order, letters in enumerate(procedural._ORDERS):
            with self.subTest(order=letters):
                g.attrs.update({"Map.order": order, "Map.invertY": False, "Map.colorToSigned": True,
                                "Map.tangentSpace": True})
                g.attrs["Map.invertX"] = True  # forces a native normal_map for XYZ as well
                inputs = dict(self.read().normal_map.signal.node.inputs)
                got = evaluate(inputs["color"], (.5, .5), lambda path: (*rgb, 1.))
                want = [rgb["XYZ".index(letters[axis])] for axis in range(3)]
                want[0] = 1. - want[0]
                self.assertColor(got, want)

    def test_bump_chain_names_the_ai_normal_map_setting_that_declined(self):
        # A driven strength Cycles cannot follow makes the chain decline; the note names the attribute.
        g = self.graph
        g.add("Map", "aiNormalMap")
        g.add("Driver", "unknown")
        g.wire("Driver.out", "Map.strength")
        g.file("Normal")
        g.wire("Normal.outColor", "Map.input")
        g.wire("Map.outValue", "Bump.normalCamera")
        material = self.read()
        self.assertEqual(material.normal_map.signal.node.id, "cycles:bump")
        self.assertNotIn("normal", dict(material.normal_map.signal.node.inputs))
        self.assertTrue(any("Bump.normalCamera <- Map.outValue" in warning and "Map.strength" in warning
                            for warning in material.warnings), material.warnings)

    def test_tangent_bump_flips_and_swap_are_a_native_normal_map(self):
        # aiFlipR, aiFlipG and aiSwapTangents are normal_map's invert_x, invert_y and order YXZ in MtoA/kick.
        self.graph.attrs.update({"Bump.bumpInterp": 1, "Bump.bumpDepth": 1.,
                                 "Bump.aiFlipR": True, "Bump.aiFlipG": True, "Bump.aiSwapTangents": True})
        material = self.read()
        self.assertEqual(material.warnings, [])
        signal = material.normal_map.signal
        inputs = dict(signal.node.inputs)
        self.assertEqual((signal.node.id, inputs["space"], inputs["strength"]), ("cycles:normal_map", "tangent", 1.))
        # x <- G inverted, y <- R inverted, z <- B
        self.assertColor(evaluate(inputs["color"], (.5, .5), lambda path: (.2, .7, .9, 1.)), (.3, .8, .9))

    def test_object_space_bump_reads_the_colour_as_the_signed_normal(self):
        # MtoA exports bumpInterp 2 as normal_map(tangent_space off, color_to_signed off): n = colour, not 2c - 1.
        self.graph.attrs.update({"Bump.bumpInterp": 2, "Bump.bumpDepth": 1.})
        inputs = dict(self.read().normal_map.signal.node.inputs)
        self.assertEqual(inputs["space"], "object")
        self.assertColor(evaluate(inputs["color"], (.5, .5), lambda path: (.2, .7, .9, 1.)), (.6, .85, .95))

    def test_normal_strength_above_one_follows_arnolds_blend(self):
        # kick: n' = (s*nx, s*ny, 1 + s*(nz - 1)) also past 1. The encode affine feeds Cycles' (strength 1) decode.
        for strength in (1.5, 2., 4.):
            with self.subTest(strength=strength):
                n = (.6, -.3, math.sqrt(1. - .36 - .09))
                scale, offset = procedural.strength_affine(strength)
                encoded = tuple(c * s + o for c, s, o in zip(tuple((v + 1.) / 2. for v in n), scale, offset))
                decoded = tuple(2. * v - 1. for v in encoded)
                want = (strength * n[0], strength * n[1], strength * n[2] + 1. - strength)
                for got, expected in zip(decoded, want):
                    self.assertAlmostEqual(got, expected)

    def test_tangent_depth_is_ignored_when_the_image_uses_the_legacy_resolver(self):
        g = self.graph
        g.add("Unknown", "unknown")
        g.wire("Unknown.out", "Height.uvCoord")
        g.attrs.update({"Bump.bumpInterp": 1, "Bump.bumpDepth": -.5})
        material = self.read()
        self.assertIsNone(material.normal_map.signal)
        self.assertEqual(material.normal_strength, 1.)
        self.assertEqual(sum(procedural.TANGENT_DEPTH_WARNING in warning for warning in material.warnings), 1)

    def assertColor(self, actual, expected):
        for a, e in zip(actual, expected, strict=True):
            self.assertAlmostEqual(a, e)

    @unittest.skipUnless(Usd, "pxr unavailable")
    def test_authored_bump_feeds_the_principled_normal(self):
        stage = Usd.Stage.CreateInMemory()
        root = UsdShade.Material.Define(stage, "/Material").GetPrim()
        cm.author_networks(stage, {"Material": self.read()}, prims=[root])
        shader = UsdShade.Shader(root.GetChild("CyclesPrincipled"))
        source, socket, _ = shader.GetInput("normal").GetConnectedSource()
        bump = UsdShade.Shader(source.GetPrim())
        self.assertEqual((bump.GetIdAttr().Get(), str(socket)), ("cycles:bump", "normal"))
        self.assertEqual(bump.GetInput("distance").Get(), 4.)
        self.assertTrue(bump.GetInput("height").HasConnectedSource())
        ids = {UsdShade.Shader(p).GetIdAttr().Get() for p in root.GetChildren()}
        self.assertNotIn("cycles:normal_map", ids)


class BakeTests(unittest.TestCase):
    def test_bake_rows_run_down_v_and_columns_along_u_with_linear_values(self):
        g = Graph()
        g.add("Surface", "phong")
        g.add("Fractal", "fractal")
        g.wire("Fractal.outColor", "Surface.color")
        res = 64
        calls = []

        def color_at_point(node, *, output, su=1, sv=1, **bounds):
            calls.append(bounds)
            # V varies fastest; R encodes u and G encodes v at the sample.
            values = []
            for iu in range(su):
                for iv in range(sv):
                    u = bounds["minU"] + iu * (bounds["maxU"] - bounds["minU"]) / (su - 1) if su > 1 else .5
                    v = bounds["minV"] + iv * (bounds["maxV"] - bounds["minV"]) / (sv - 1) if sv > 1 else .5
                    values.extend((u, v, .1))
            return values

        g.colorAtPoint = color_at_point
        with tempfile.TemporaryDirectory() as cache, load_resolver(g) as r, \
                mock.patch.dict("os.environ", SILICA_TEXTURE_CACHE_DIR=cache):
            r._PROCEDURAL_BAKE_RES = res
            writer = mock.Mock(side_effect=lambda path, pixels, w, h: str(path))
            r._write_cached_png = writer
            info = r._find_connected_tex_info("Surface", "color")
            pixels = writer.call_args.args[1]
        self.assertEqual(calls[1], {"minU": .5 / res, "maxU": 1. - .5 / res, "minV": .5 / res, "maxV": 1. - .5 / res})
        self.assertFalse(info["is_srgb"])
        self.assertEqual(info["baked_px"], res)

        def pixel(x, y):
            i = (y * res + x) * 3
            return pixels[i], pixels[i + 1], pixels[i + 2]

        self.assertEqual(pixel(0, 0)[:2], (round(.5 / res * 255), round((1. - .5 / res) * 255)))  # u 0, v 1
        self.assertEqual(pixel(res - 1, res - 1)[:2], (round((1. - .5 / res) * 255), round(.5 / res * 255)))
        self.assertEqual(pixel(10, 3)[2], round(.1 * 255))  # stored as sampled: no transfer curve

    def test_bake_message_marks_3d_textures_approximate(self):
        g = Graph()
        g.add("Marble", "marble")
        g.add("Noise", "noise")
        self.assertEqual(procedural.bake_message(g, "Noise.outColor", 512), "baked, 512 px")
        self.assertEqual(procedural.bake_message(g, "Marble.outColor", 256),
                         "baked, 256 px, approximate (3D texture sampled in UV space)")
        g.add("Custom", "myTexture")
        g.getClassification = lambda kind: ["texture/3d"]
        self.assertIn("approximate", procedural.bake_message(g, "Custom.outColor", 64))


if __name__ == "__main__":
    unittest.main()
