"""Exercise native file and placement translation through the in-memory USD shader network."""

from __future__ import annotations

import math
import operator
import os
import struct
import tempfile
import unittest
from dataclasses import replace
from functools import cache
from pathlib import Path
from unittest import mock

from test_cycles_material_warnings import Graph, cm, fake_resolver, load_resolver

import cycles_graph as graph
import cycles_render
import silica_viewport_overrides as viewport

try:
    from pxr import Usd, UsdGeom, UsdShade
except ImportError:
    Usd = None


class TranslatorRegressionTests(unittest.TestCase):
    def setUp(self):
        g = self.graph = Graph()
        g.add("Surface", "standardSurface", base=1.)
        g.file()
        g.add("Place", "place2dTexture")
        g.wire("Place.outUV", "Image.uvCoord")
        g.wire("Image.outColor", "Surface.baseColor")
        self.enterContext(fake_resolver(g))

    def test_rendering_space_follows_reachable_files_in_each_material(self):
        g = self.graph
        g.colorManagementPrefs = mock.Mock(return_value="ACEScg")
        g.attrs["Image.colorSpace"] = "scene-linear Rec.2020"
        unused = g.assigned("Surface")
        g.members[unused] = []
        g.add("Plain", "standardSurface")
        raw = g.assigned("Plain")
        g.file("RawImage")
        g.wire("RawImage.outColor", "Plain.baseColor")
        materials, _ = cm.scene_materials(g)
        self.assertIn("ACEScg", cm.color_management_warning([materials[unused]]))
        self.assertIsNone(cm.color_management_warning([materials[raw]]))

    def test_viewport_warns_once_an_assigned_material_reaches_the_file(self):
        g = self.graph
        g.colorManagementPrefs = mock.Mock(return_value="ACEScg")
        g.attrs["Image.colorSpace"] = "scene-linear Rec.2020"
        sg = g.assigned("Surface")
        g.members[sg] = []
        with mock.patch.object(viewport, "shading_networks", return_value={sg: ("Surface", [])}), \
                mock.patch.object(viewport, "push_materials") as push, \
                mock.patch.object(viewport, "_watch_materials"), \
                mock.patch.object(viewport, "animated_networks", return_value=set()), \
                mock.patch.object(cycles_render, "print_warnings") as print_warnings, \
                mock.patch.dict(viewport._STATE, {"materials": {}, "source_revisions": {}, "material_assets": {}}):
            viewport.sync_materials()
            push.assert_called_once_with({}, full=True)
            print_warnings.assert_not_called()

            g.members[sg] = ["|Mesh"]
            path = viewport.hydra_material_path(sg)
            viewport._STATE["materials"][path] = "authored"
            viewport.sync_materials([sg])
            print_warnings.assert_called_once()
            self.assertIn("ACEScg", print_warnings.call_args.args[0]["color management"][0])
            self.assertEqual(print_warnings.call_args.kwargs, {"once": True})

    @unittest.skipUnless(Usd, "pxr unavailable")
    def test_export_reports_only_color_mismatch_bound_to_geometry(self):
        g = self.graph
        g.colorManagementPrefs = mock.Mock(return_value="ACEScg")
        g.attrs["Image.colorSpace"] = "scene-linear Rec.2020"
        textured_group = g.assigned("Surface")
        g.add("Plain", "standardSurface")
        plain_group = g.assigned("Plain")
        materials, _ = cm.scene_materials(g)

        stage = Usd.Stage.CreateInMemory()
        textured = UsdShade.Material.Define(stage, f"/Materials/{textured_group}")
        plain = UsdShade.Material.Define(stage, f"/Materials/{plain_group}")
        authored = cm.author_networks(stage, materials)
        authored_materials = {path.rsplit("/", 1)[0]: materials[name] for name, path in authored.items()}
        mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
        mesh.CreateFaceVertexCountsAttr([3])
        binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
        binding.Bind(plain)
        self.assertIsNone(cycles_render.assigned_color_management_warning(stage, authored_materials))
        subset = binding.CreateMaterialBindSubset("Face", [0])
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(textured)
        self.assertIn("ACEScg", cycles_render.assigned_color_management_warning(stage, authored_materials))
        mesh.MakeInvisible()
        self.assertIsNone(cycles_render.assigned_color_management_warning(stage, authored_materials))
        mesh.MakeVisible()
        binding.Bind(textured)
        UsdShade.MaterialBindingAPI(subset.GetPrim()).Bind(plain)
        binding.SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.partition)
        self.assertIsNone(cycles_render.assigned_color_management_warning(stage, authored_materials))

    def test_unknown_colorspace_alpha_read_is_independent_of_color_and_order(self):
        g = self.graph
        g.attrs.update({"Image.colorSpace": "ARRI LogC", "Image.fileHasAlpha": True,
                        "Place.offset": (.125, .25)})
        for extension, color_space in (("png", graph.SRGB), ("exr", graph.LINEAR)):
            g.attrs["Image.fileTextureName"] = f"/maps/Image.{extension}"
            for first, second in (("outColor", "outAlpha"), ("outAlpha", "outColor")):
                resolver = cm.material_translator(g).resolver
                with self.subTest(extension=extension, first=first), mock.patch.object(
                        resolver, "_prepare_associated", return_value="/cache/associated.tif") as prepare:
                    translator = cm.material_translator(g)
                    signals = {plug: translator.translate(f"Image.{plug}", is_data=plug == "outAlpha")
                               for plug in (first, second)}
                    color, alpha = signals["outColor"], signals["outAlpha"]
                    self.assertEqual((color.socket, alpha.socket), ("color", "alpha"))
                    self.assertIsNot(color.node, alpha.node)
                    color_inputs, alpha_inputs = dict(color.node.inputs), dict(alpha.node.inputs)
                    self.assertEqual(color_inputs["colorspace"], color_space)
                    self.assertEqual(alpha_inputs, {**color_inputs, "colorspace": graph.DATA})
                    self.assertIs(color_inputs["vector"], alpha_inputs["vector"])
                    red = translator.translate("Image.outColorR", is_data=True)
                    self.assertIs(dict(red.node.inputs)["color"].node, color.node)
                    if extension == "png":
                        prepare.assert_called_once_with("/maps/Image.png", (), True, revisions=mock.ANY)
                        self.assertEqual(color_inputs["filename"], Path("/cache/associated.tif"))
                    else:
                        prepare.assert_not_called()

    def test_unknown_color_space_still_associates_when_a_copy_cannot_be_written(self):
        from test_cycles_graph_utility import evaluate

        g = self.graph
        g.attrs.update({"Image.colorSpace": "Unknown", "Image.fileHasAlpha": True,
                        "Image.fileTextureName": "/maps/Image.png"})
        translator = cm.material_translator(g)
        with mock.patch.object(translator.resolver, "_prepare_associated", return_value=None):
            signal = translator.translate("Image.outColor")
        sample = evaluate(signal, (.3, .4), image=lambda path, u, v: ((.6, .4, .2), .5))
        for actual, encoded in zip(sample, (.3, .2, .1)):
            self.assertAlmostEqual(actual, ((encoded + .055) / 1.055) ** 2.4)

    def test_maya_input_spaces_and_ocio_aliases_apply_transfer_before_primaries(self):
        from test_cycles_graph_utility import evaluate

        g = self.graph
        cases = {
            "Gamma 2.2 / Rec.709": (2.2, None), "Rec.1886 / Rec.709 video": (2.4, None),
            "AdobeRGB": (563 / 256, "scene-linear adobergb"),
            "Gamma 2.2 Encoded AdobeRGB": (563 / 256, "scene-linear adobergb"),
            "DCI-P3 D65": (2.6, "scene-linear dci-p3 d65"),
            "sRGB Encoded P3-D65": ("srgb", "scene-linear dci-p3 d65"),
            "sRGB Encoded AP1": ("srgb", "acescg"), "Gamma 2.2 Encoded AP1": (2.2, "acescg"),
            "Linear Rec.2020": (1., "scene-linear rec.2020"), "Linear P3-D65": (1., "scene-linear dci-p3 d65"),
            "Linear AdobeRGB": (1., "scene-linear adobergb"), "Linear Rec.709 (sRGB)": (1., None),
            "sRGB - Texture": ("builtin_srgb", None), "ACES - ACEScg": (1., "acescg"),
        }
        rgb = (.25, .5, .75)
        for name, (gamma, primaries) in cases.items():
            with self.subTest(name=name):
                g.attrs["Image.colorSpace"] = name
                translator = cm.material_translator(g)
                with mock.patch.object(translator.resolver, "_prepare_gamma", return_value=None):
                    signal = translator.translate("Image.outColor")
                matrix = graph._TO_REC709.get(primaries)
                settings = translator.file_settings("Image")
                self.assertEqual((settings.matrix, settings.colorspace_warnings), (matrix, ()))
                if gamma == "builtin_srgb":
                    self.assertEqual(settings.space, graph.SRGB)
                    continue
                decoded = tuple(((c + .055) / 1.055) ** 2.4 if gamma == "srgb" else c ** gamma for c in rgb)
                expected = tuple(sum(a * b for a, b in zip(row, decoded)) for row in matrix) if matrix else decoded
                for actual, value in zip(evaluate(signal, (.3, .4), image=lambda *args: (rgb, 1.)), expected):
                    self.assertAlmostEqual(actual, value)

    def test_udim_coverage_keeps_tile_and_masks_locally(self):
        from test_cycles_graph_utility import evaluate

        g = self.graph
        g.attrs.update({"Image.fileTextureName": "/maps/Image.<UDIM>.exr", "Place.coverage": (.9, .8),
                        "Image.defaultColor": (.1, .2, .3)})
        for repeat in ((1., 1.), (2., 1.)):
            with self.subTest(repeat=repeat):
                g.attrs["Place.repeatUV"] = repeat
                translator = cm.material_translator(g)
                translator.udim_tiles = lambda path: (1001, 1002, 1012)
                color = translator.translate("Image.outColor")
                alpha = translator.translate("Image.outAlpha")
                for u, v, want in ((.225, .4, (.25, .5, 0.)), (1.225, .4, (.25, .5, 1.)),
                                   (1.225, 1.4, (.25, .5, 11.)), (1.95, .4, None), (1.2, 1.9, None),
                                   (2.225, .4, None)):
                    def sample(path, x, y):
                        tx, ty = math.floor(x), math.floor(y)
                        return (x - tx, y - ty, float(tx + 10 * ty)), .7

                    result = evaluate(color, (u, v), image=sample)
                    expected = ((want[0] * repeat[0], *want[1:]) if want else (.1, .2, .3))
                    for actual, value in zip(result, expected):
                        self.assertAlmostEqual(actual, value)
                    self.assertAlmostEqual(evaluate(alpha, (u, v), image=sample), .7 if want else 0.)

    def test_viewport_signature_tracks_source_revisions_for_filtered_copies(self):
        g = self.graph
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name, filenames, prepared, colorspace, alpha in (
            ("single", ("single.png",), "_prepare_associated", "sRGB", True),
            ("atlas.<UDIM>", ("atlas.1001.png", "atlas.1002.png"), "_prepare_gamma", "Gamma 2.2 / Rec.709", False),
        ):
            with self.subTest(name=name):
                for filename in filenames:
                    (root / filename).write_bytes(b"unchanged metadata")
                g.attrs.update({"Image.fileTextureName": str(root / f"{name}.png"),
                                "Image.colorSpace": colorspace, "Image.fileHasAlpha": alpha})
                translator = cm.material_translator(g)
                with mock.patch.object(translator.resolver, prepared, return_value=f"/cache/{name}.exr"):
                    material = cm.read_material(g, "Surface", translator=translator)
                    before = viewport.material_signature(material)
                    path = root / filenames[-1]
                    stat = path.stat()
                    path.write_bytes(b"new size")
                    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                    self.assertEqual(before, viewport.material_signature(material))
                    after = viewport.material_signature(cm.read_material(g, "Surface"))
                    self.assertNotEqual(before, after)
                    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
                    self.assertNotEqual(after, viewport.material_signature(cm.read_material(g, "Surface")))

    def test_acescct_is_a_supported_data_read_that_shares_one_image_node(self):
        g = self.graph
        g.attrs.update({"Image.colorSpace": "ACEScct", "Image.fileTextureName": "/maps/Image.exr",
                        "Image.fileHasAlpha": True})
        translator = cm.material_translator(g)
        color = translator.translate("Image.outColor")
        alpha = translator.translate("Image.outAlpha", is_data=True)
        file = translator.file_settings("Image")
        self.assertEqual((file.space, file.acescct_decode, file.separate_alpha, file.colorspace_warnings),
                         (graph.DATA, True, False, ()))
        self.assertEqual(color.node.id, "cycles:combine_color")  # the AP1 -> Rec.709 channels, after the decode
        self.assertEqual(file.matrix, graph._TO_REC709["acescg"])
        self.assertEqual(alpha.node.id, "cycles:image_texture")

    def test_udim_wrap_off_uses_tile_bounds_instead_of_atlas_uv_bounds(self):
        g = self.graph
        g.attrs.update({"Image.fileTextureName": "/maps/Image.<UDIM>.exr", "Place.wrapU": False})
        translator = cm.material_translator(g)
        translator.udim_tiles = mock.Mock(return_value=(1001, 1002))
        color = translator.translate("Image.outColor")
        self.assertIsNone(translator.file_settings("Image").placement.outside)
        outside = dict(color.node.inputs)["fac"]
        self.assertEqual(outside.node.name, "UDIMMissing")
        image = dict(color.node.inputs)["a"]
        self.assertEqual(dict(image.node.inputs)["tiles"], (1001, 1002))
        self.assertNotIn("vector", dict(image.node.inputs))  # Atlas UVs reach the image unchanged.

    def test_time_driven_noise_cannot_be_sampled_as_a_file_setting(self):
        g = self.graph
        g.add("Clock", "time")
        g.add("Expr", "expression")
        g.add("Noise", "noise")
        g.wire("Noise.outColor", "Image.colorGain")
        for source in ("Clock.outTime", "Expr.output"):
            with self.subTest(source=source):
                g.wire(source, "Noise.time")
                material = cm.read_material(g, "Surface")
                self.assertIsNone(material.textures["base_color"].signal)
                self.assertIn("Image.colorGain <- Noise.outColor (noise)", material.warnings[0])
                self.assertFalse(material.animated_graph)

    def test_texture_driving_a_file_setting_is_translated_or_declines_never_flattened(self):
        """A texture upstream of colorGain keeps its pattern: translated natively when it has a handler (batch B:
        file, multiplyDivide, ...), otherwise the socket declines with a warning. Never one sampled constant."""
        g = self.graph
        g.file("Upstream")
        g.add("Key", "animCurveTU")
        g.add("Math", "multiplyDivide")
        g.wire("Key.output", "Upstream.exposure")
        g.wire("Upstream.outColor", "Image.colorGain")
        direct = cm.read_material(g, "Surface")
        self.assertIsNotNone(direct.textures["base_color"].signal)

        g.wire("Upstream.outColor", "Math.input1")
        g.wire("Key.output", "Math.input2X")
        g.wire("Math.output", "Image.colorGain")
        mixed = cm.read_material(g, "Surface")
        self.assertIsNotNone(mixed.textures["base_color"].signal)

        g.add("Noise", "noise")  # no handler: a procedural that bakes
        g.add("Clock", "time")
        g.wire("Clock.outTime", "Noise.time")
        g.wire("Noise.outColor", "Image.colorGain")
        declined = cm.read_material(g, "Surface")
        self.assertIsNone(declined.textures["base_color"].signal)
        self.assertTrue(any("Image.colorGain <- Noise.outColor (noise)" in w for w in declined.warnings),
                        declined.warnings)

    def test_animated_plain_utility_is_read_at_the_frame(self):
        g = self.graph
        g.add("Key", "animCurveUA")
        g.add("Math", "multiplyDivide")
        g.wire("Key.output", "Math.input1X")
        g.wire("Math.outputX", "Image.exposure")
        g.attrs["Image.exposure"] = 2.
        material = cm.read_material(g, "Surface")
        self.assertTrue(material.animated_graph)
        self.assertEqual(material.warnings, [])
        self.assertEqual(dict(material.textures["base_color"].signal.node.inputs)["scale"], 4.)
        g.getClassification = mock.Mock(return_value=["rendernode/test/texture:utility/general"])
        self.assertIsNone(cm.read_material(g, "Surface").textures["base_color"].signal)

    def test_legacy_fallback_names_driven_default_color_component(self):
        g = self.graph
        g.add("Noise", "noise")
        g.wire("Noise.outColorG", "Image.defaultColorB", parent="defaultColor")
        material = cm.read_material(g, "Surface")
        self.assertIsNone(material.textures["base_color"].signal)
        self.assertEqual(material.warnings, [
            "Surface.baseColor <- Image.outColor (file): Cycles uses the image without file adjustments "
            "(Image.defaultColorB <- Noise.outColorG (noise))",
        ])

    def test_color_components_cover_supported_color_sockets(self):
        g = self.graph
        g.parent_queries_include_children = True
        g.add("Unhandled", "unknown")
        socket_maps = {
            "lambert": {"color": "base_color"},
            "blinn": {"color": "base_color", "specularColor": "specular_tint",
                      "reflectedColor": "coat_tint", "incandescence": "emission_color"},
            "phong": {"color": "base_color", "specularColor": "specular_tint",
                      "reflectedColor": "coat_tint", "incandescence": "emission_color"},
            "standardSurface": {"baseColor": "base_color", **cm.STANDARD_COLORS},
            "aiStandardSurface": {"baseColor": "base_color", **cm.STANDARD_COLORS},
            "openPBRSurface": {"baseColor": "base_color", **cm.COLORS, "emissionColor": "emission_color"},
        }
        for kind, sockets in socket_maps.items():
            g.add(kind, kind)
            for attr in sockets:
                g.attrs[f"{kind}.{attr}"] = (.25, .5, .75)
                children = g.children[kind, attr] = [f"{attr}{c}" for c in "XYZ"]
                g.wire("Image.outAlpha", f"{kind}.{children[0]}", parent=attr)
                g.wire("Image.outColorB", f"{kind}.{children[1]}", parent=attr)
            base_attr = next(iter(sockets))
            unsupported = f"{kind}.{g.children[kind, base_attr][2]}"
            g.wire("Unhandled.output", unsupported, parent=base_attr)
            material = cm.read_material(g, kind)
            self.assertEqual(material.warnings, [
                f"{unsupported} <- Unhandled.output (unknown): {cm._VALUE_FALLBACK}",
            ])
            for socket in sockets.values():
                with self.subTest(kind=kind, socket=socket):
                    signal = material.textures[socket].signal
                    self.assertEqual(signal.node.id, "cycles:combine_color")
                    red, green, blue = dict(signal.node.inputs).values()
                    self.assertEqual((red.kind, red.socket), ("float", "alpha"))
                    self.assertEqual((green.kind, green.socket), ("float", "b"))
                    self.assertEqual(blue, .75)

    def test_shared_file_and_placer_queries_are_reused_in_export_and_viewport(self):
        g = self.graph
        g.attrs["Image.colorSpace"] = "sRGB"
        g.attrs["Image.filter"] = .5
        g.add("Other", "standardSurface", base=1.)
        g.wire("Image.outColorG", "Other.specularRoughness")
        g.wire("Image.outAlpha", "Other.opacity")
        first_sg, second_sg = g.assigned("Surface"), g.assigned("Other")
        with mock.patch.object(g, "attributeQuery", wraps=g.attributeQuery) as query:
            def shared_queries():
                return sum(call.kwargs["node"] in ("Image", "Place") for call in query.call_args_list)

            first = cm.read_material(g, "Surface")
            expected_queries = shared_queries()
            self.assertGreater(expected_queries, 0)
            second = cm.read_material(g, "Other")
            query.reset_mock()
            materials, _ = cm.scene_materials(g)
            self.assertEqual(shared_queries(), expected_queries)
            self.assertEqual(materials, {first_sg: first, second_sg: second})
            query.reset_mock()
            with mock.patch.object(viewport, "shading_networks", return_value={
                    first_sg: ("Surface", []), second_sg: ("Other", [])}), \
                    mock.patch.object(viewport, "push_materials") as push, \
                    mock.patch.object(viewport, "_watch_materials"), \
                    mock.patch.object(viewport, "animated_networks", return_value=set()), \
                    mock.patch.dict(viewport._STATE, {"animated_materials": set()}):
                viewport.sync_materials()
            self.assertEqual(shared_queries(), expected_queries)
            push.assert_called_once_with({
                viewport.hydra_material_path(first_sg): first, viewport.hydra_material_path(second_sg): second,
            }, full=True)


@unittest.skipUnless(Usd, "pxr unavailable")
class NativeTextureTests(unittest.TestCase):
    def setUp(self):
        g = self.graph = Graph()
        g.add("Surface", "standardSurface", base=1., transmission=0., subsurface=0.)
        g.file(fileHasAlpha=True)
        g.add("Place", "place2dTexture")
        g.wire("Place.outUV", "Image.uvCoord")
        g.wire("Image.outColor", "Surface.baseColor")
        self.resolver = self.enterContext(fake_resolver(g))

    def read(self, **kwargs):
        return cm.read_material(self.graph, "Surface", **kwargs)

    def stage(self, material=None):
        stage = Usd.Stage.CreateInMemory()
        root = UsdShade.Material.Define(stage, "/Material").GetPrim()
        cm.author_networks(stage, {"Material": self.read() if material is None else material}, prims=[root])
        return stage, UsdShade.Shader(root.GetChild("CyclesPrincipled"))

    def edge(self, shader, name, kind=None, output=None):
        source = shader.GetInput(name).GetConnectedSource()
        self.assertIsNotNone(source, (shader.GetPath(), name))
        upstream, socket = UsdShade.Shader(source[0].GetPrim()), str(source[1])
        if kind:
            self.assertEqual(upstream.GetIdAttr().Get(), f"cycles:{kind}")
        if output:
            self.assertEqual(socket, output)
        return upstream, socket

    def nodes(self, stage, kind):
        return [UsdShade.Shader(p) for p in stage.GetPrimAtPath("/Material").GetChildren()
                if p.GetAttribute("info:id").Get() == f"cycles:{kind}"]

    def connection(self, shader, *args):
        source, socket = self.edge(shader, *args)
        return source.GetPath(), socket

    def test_identity_matches_legacy_usd_layout(self):
        for repeat, offset in (((1., 1.), (0., 0.)), ((2., 3.), (.1, .2))):
            with self.subTest(repeat=repeat, offset=offset):
                self.graph.attrs.update({"Image.colorSpace": "sRGB", "Image.fileHasAlpha": False,
                                         "Place.repeatUV": repeat, "Place.offset": offset})
                material = self.read()
                legacy = replace(material, textures={"base_color": replace(material.textures["base_color"], signal=None)})
                current, shader = self.stage(material)
                previous, _ = self.stage(legacy)
                self.assertEqual(viewport._network_layout(current.GetPrimAtPath("/Material")),
                                 viewport._network_layout(previous.GetPrimAtPath("/Material")))
                image, _ = self.edge(shader, "base_color", "image_texture", "color")
                self.assertEqual(image.GetInput("colorspace").Get(), cm.SRGB)
                if repeat == (1., 1.):
                    self.assertEqual(len(list(current.GetPrimAtPath("/Material").GetChildren())), 2)
                else:
                    mapping, _ = self.edge(image, "vector", "mapping", "vector")
                    self.assertEqual(tuple(mapping.GetInput("scale").Get()), (*repeat, 1.))
                    self.edge(mapping, "vector", "texture_coordinate", "UV")

    def test_file_adjustments_use_mtoa_order_and_luminance_weights(self):
        self.graph.attrs.update({"Image.invert": True, "Image.alphaIsLuminance": True,
                                 "Image.colorGain": (.5, 2., 3.), "Image.exposure": 2.,
                                 "Image.colorOffset": (.25, -.5, .75), "Image.alphaGain": 2.,
                                 "Image.alphaOffset": -.25})
        self.graph.wire("Image.outAlpha", "Surface.specularRoughness")
        stage, shader = self.stage()
        inverted, _ = self.edge(shader, "base_color", "vector_math", "vector")
        offset, _ = self.edge(inverted, "vector2", "vector_math", "vector")
        exposure, _ = self.edge(offset, "vector1", "vector_math", "vector")
        gain, _ = self.edge(exposure, "vector1", "vector_math", "vector")
        self.assertEqual([n.GetInput("math_type").Get() for n in (offset, exposure, gain, inverted)],
                         ["add", "scale", "multiply", "subtract"])
        self.assertEqual(tuple(gain.GetInput("vector2").Get()), (.5, 2., 3.))
        self.assertEqual(exposure.GetInput("scale").Get(), 4.)
        self.assertEqual(tuple(offset.GetInput("vector2").Get()), (.25, -.5, .75))
        self.edge(gain, "vector1", "image_texture", "color")
        alpha_offset, _ = self.edge(shader, "roughness", "math", "value")
        alpha_gain, _ = self.edge(alpha_offset, "value1", "math", "value")
        lum, _ = self.edge(alpha_gain, "value1", "vector_math", "value")
        self.assertEqual(lum.GetInput("math_type").Get(), "dot_product")
        for weight, expected in zip(lum.GetInput("vector2").Get(), (.2126, .7152, .0722)):
            self.assertAlmostEqual(weight, expected)
        self.assertEqual(self.connection(lum, "vector1"), (inverted.GetPath(), "vector"))
        self.assertEqual(alpha_gain.GetInput("value2").Get(), 2.)
        self.assertEqual(alpha_offset.GetInput("value2").Get(), -.25)
        self.assertEqual(len(self.nodes(stage, "math")), 2)
        evaluate = self.evaluate((.5, .5, 0.), (.2, .1, .025, .75))
        for actual, expected in zip(evaluate(*self.edge(shader, "base_color")), (.35, .7, -.05)):
            self.assertAlmostEqual(actual, expected)

    def test_alpha_without_luminance_uses_image_alpha_even_for_rgb_files(self):
        self.graph.wire("Image.outAlpha", "Surface.specularRoughness")
        self.graph.attrs["Image.fileHasAlpha"] = False
        stage, shader = self.stage()
        self.assertEqual(self.connection(shader, "base_color", "image_texture", "color")[0],
                         self.connection(shader, "roughness", "image_texture", "alpha")[0])
        self.graph.attrs.update({"Image.invert": True, "Image.alphaGain": .5, "Image.alphaOffset": .25})
        for has_alpha, sample, expected in ((True, .3, .6), (False, 1., .25)):
            with self.subTest(has_alpha=has_alpha):
                self.graph.attrs["Image.fileHasAlpha"] = has_alpha
                stage, shader = self.stage()
                evaluate = self.evaluate((.5, .5, 0.), (.2, .4, .6, sample))
                self.assertAlmostEqual(evaluate(*self.edge(shader, "roughness", "math", "value")), expected)

    def test_luminance_of_rgb_only_file_uses_color_gain(self):
        self.graph.attrs.update({"Image.fileHasAlpha": False, "Image.alphaIsLuminance": True,
                                 "Image.colorGain": (.5, .5, .5)})
        self.graph.wire("Image.outAlpha", "Surface.specularRoughness")
        stage, shader = self.stage()
        evaluate = self.evaluate((.5, .5, 0.), (.2, .4, .6, 1.))
        self.assertAlmostEqual(evaluate(*self.edge(shader, "roughness")), .5 * (.2126 * .2 + .7152 * .4 + .0722 * .6))

    def test_lambert_color_components_author_scalar_outputs_and_adjusted_luminance(self):
        g = self.graph
        g.add("Lambert", "lambert", diffuse=1.)
        g.attrs.update({"Image.alphaIsLuminance": True, "Image.alphaGain": .5, "Image.alphaOffset": .1})
        for source, expected in (("Image.outColorR", .425), ("Image.outAlpha", .3125)):
            with self.subTest(source=source):
                for channel in "RGB":
                    g.wire(source, f"Lambert.color{channel}", parent="color")
                material = cm.read_material(g, "Lambert")
                self.assertEqual(material.warnings, [])
                _, shader = self.stage(material)
                color = self.edge(shader, "base_color", "combine_color", "color")
                evaluate = self.evaluate((.5, .5, 0.), (.425, .425, .425, 1.))
                for actual in evaluate(*color):
                    self.assertAlmostEqual(actual, expected)

    def test_shared_image_separation_and_transparency(self):
        self.graph.attrs.update({"Image.colorGain": (.5, .75, 1.), "Image.invert": True, "Image.alphaGain": .8})
        for channel, attr in zip("RGB", ("metalness", "specularRoughness", "transmission")):
            self.graph.wire(f"Image.outColor{channel}", f"Surface.{attr}")
        self.graph.wire("Image.outTransparency", "Surface.emissionColor")
        self.graph.wire("Image.outTransparencyG", "Surface.coat")
        self.graph.wire("Image.outTransparencyR", "Surface.specularIOR")
        self.graph.wire("Image.outTransparencyB", "Surface.coatRoughness")
        stage, shader = self.stage()
        self.assertEqual(len(self.nodes(stage, "image_texture")), 1)
        split, = self.nodes(stage, "separate_color")
        for channel, socket in zip("rgb", ("metallic", "roughness", "transmission_weight")):
            self.assertEqual(self.connection(shader, socket, "separate_color", channel)[0], split.GetPath())
        self.assertEqual(self.connection(split, "color", "vector_math"), self.connection(shader, "base_color"))
        self.assertEqual(self.connection(shader, "emission_color"), self.connection(shader, "base_color"))
        self.assertEqual(self.connection(shader, "coat_weight", "separate_color", "g"), (split.GetPath(), "g"))
        self.assertEqual(self.connection(shader, "ior", "separate_color", "r"), (split.GetPath(), "r"))
        self.assertEqual(self.connection(shader, "coat_roughness", "separate_color", "b"), (split.GetPath(), "b"))
        self.assertEqual(len(self.nodes(stage, "math")), 0)

    def test_srgb_color_and_scalar_share_a_decoded_sample_and_placement(self):
        g = self.graph
        g.attrs.update({"Image.colorSpace": "sRGB", "Image.fileHasAlpha": False, "Place.repeatU": 2.})
        g.wire("Image.outColorR", "Surface.specularRoughness")
        g.file("Other", colorSpace="sRGB")
        g.wire("Place.outUV", "Other.uvCoord")
        g.wire("Other.outColor", "Surface.emissionColor")
        stage, shader = self.stage()
        paint, _ = self.edge(shader, "base_color", "image_texture")
        roughness, _ = self.edge(shader, "roughness", "separate_color", "r")
        channel_image, _ = self.edge(roughness, "color", "image_texture")
        emission, _ = self.edge(shader, "emission_color", "image_texture")
        self.assertEqual(paint.GetInput("colorspace").Get(), cm.SRGB)
        self.assertEqual(channel_image.GetPath(), paint.GetPath())
        self.assertEqual(emission.GetInput("colorspace").Get(), cm.SRGB)
        self.assertEqual(len(self.nodes(stage, "mapping")), 1)
        self.assertEqual(self.connection(paint, "vector"), self.connection(emission, "vector"))
        g.attrs["Image.colorSpace"] = "Raw"
        stage, shader = self.stage()
        paint, _ = self.edge(shader, "base_color", "image_texture")
        self.assertEqual(paint.GetInput("colorspace").Get(), cm.DATA)
        channel, _ = self.edge(shader, "roughness", "separate_color", "r")
        self.assertEqual(self.connection(channel, "color"), (paint.GetPath(), "color"))

    def test_srgb_rgb_file_uses_color_read_for_luminance_and_transparency(self):
        self.graph.attrs.update({"Image.colorSpace": "sRGB", "Image.fileHasAlpha": False,
                                 "Image.alphaIsLuminance": True})
        self.graph.wire("Image.outAlpha", "Surface.specularRoughness")
        self.graph.wire("Image.outTransparencyG", "Surface.metalness")
        stage, shader = self.stage()
        image, = self.nodes(stage, "image_texture")
        self.assertEqual(image.GetInput("colorspace").Get(), cm.SRGB)
        lum, _ = self.edge(shader, "roughness", "vector_math", "value")
        split, _ = self.edge(shader, "metallic", "separate_color", "g")
        self.assertEqual(self.connection(lum, "vector1"), (image.GetPath(), "color"))
        self.assertEqual(self.connection(split, "color"), (image.GetPath(), "color"))

    def test_rgba_png_uses_one_sample_for_color_components_and_alpha(self):
        g = self.graph
        g.attrs["Image.fileTextureName"] = "/maps/Image.png"
        g.wire("Image.outColorG", "Surface.metalness")
        g.wire("Image.outAlpha", "Surface.opacity")
        stored = (.025, .852, .5, .707)
        for space in ("Raw", "scene-linear Rec.709-sRGB", "Utility - sRGB - Texture"):
            with self.subTest(space=space):
                g.attrs["Image.colorSpace"] = space
                stage, shader = self.stage()
                image, = self.nodes(stage, "image_texture")
                self.assertEqual(image.GetInput("colorspace").Get(), cm.DATA)
                self.assertEqual(self.connection(shader, "alpha"), (image.GetPath(), "alpha"))
                evaluate = self.evaluate((.5, .5, 0.), stored)
                rgb = tuple(v * stored[3] for v in stored[:3])
                if "Texture" in space:
                    rgb = (rgb[0] / 12.92, *(((v + .055) / 1.055) ** 2.4 for v in rgb[1:]))
                for actual, expected in zip(evaluate(*self.edge(shader, "base_color")), rgb):
                    self.assertAlmostEqual(actual, expected)
                self.assertAlmostEqual(evaluate(*self.edge(shader, "metallic")), rgb[1])

    def test_associated_exr_uses_stored_rgb_and_preserves_srgb_toe(self):
        self.graph.wire("Image.outAlpha", "Surface.opacity")
        stage, shader = self.stage()
        self.assertEqual(self.connection(shader, "alpha", "image_texture", "alpha")[0],
                         self.connection(shader, "base_color", "image_texture", "color")[0])
        self.graph.attrs["Image.colorSpace"] = "sRGB"
        stage, shader = self.stage()
        stored = (-.005, .04045, .852, .25)
        evaluate = self.evaluate((.5, .5, 0.), stored)
        for actual, expected in zip(evaluate(*self.edge(shader, "base_color")),
                                    (-.005 / 12.92, .04045 / 12.92, ((.852 + .055) / 1.055) ** 2.4)):
            self.assertAlmostEqual(actual, expected, delta=1e-7)

    def test_unknown_input_warns_with_or_without_alpha(self):
        self.graph.attrs["Image.colorSpace"] = "Camera Log"
        self.graph.wire("Image.outColorR", "Surface.specularRoughness")
        for has_alpha in (False, True):
            with self.subTest(has_alpha=has_alpha):
                self.graph.attrs["Image.fileHasAlpha"] = has_alpha
                warnings = self.read().warnings
                self.assertEqual(len(warnings), 2)
                self.assertTrue(all("Image.colorSpace='Camera Log'" in warning for warning in warnings))

    def test_maya_rendering_space_is_read_once_and_unsupported_target_warns(self):
        g = self.graph
        g.colorManagementPrefs = mock.Mock(return_value="ACEScg")
        g.attrs["Image.colorSpace"] = "scene-linear Rec.2020"
        g.wire("Image.outColorR", "Surface.specularRoughness")
        with mock.patch.dict(os.environ, {"SILICA_OCIO": "0"}):
            translator = cm.material_translator(g)
            material = self.read(translator=translator)
        g.colorManagementPrefs.assert_called_once_with(query=True, renderingSpaceName=True)
        # With OCIO off, Maya's ACEScg rendering space mismatch is aggregated from authored material graphs.
        self.assertFalse(any("rendering space" in warning for warning in material.warnings), material.warnings)
        self.assertIn("ACEScg", cm.color_management_warning([material]))
        _, shader = self.stage(material)
        self.edge(shader, "base_color", "image_texture", "color")

    def test_linear_gamuts_apply_a_signed_matrix_before_scalar_extraction(self):
        g = self.graph
        g.colorManagementPrefs = mock.Mock(return_value="scene-linear Rec.709-sRGB")
        g.wire("Image.outColorR", "Surface.specularRoughness")
        for space, expected in (
                ("scene-linear Rec.2020", (1.660491, -.124550, -.018151)),
                ("scene-linear DCI-P3 D65", (1.224940, -.042057, -.019638)),
                ("scene-linear AdobeRGB", (1.398356, 0., 0.)),
                ("ACEScg", (1.705051, -.130256, -.024003)),
                ("ACES2065-1", (2.521686, -.276480, -.015378))):
            with self.subTest(space=space):
                g.attrs["Image.colorSpace"] = space
                material = self.read()
                self.assertEqual(material.warnings, [])
                stage, shader = self.stage(material)
                self.assertEqual(len(self.nodes(stage, "vector_math")), 3)
                sample = self.evaluate((.5, .5, 0.), (1., 0., 0., 1.))
                for actual, target in zip(sample(*self.edge(shader, "base_color")), expected, strict=True):
                    self.assertAlmostEqual(actual, target, delta=1e-6)
                self.assertAlmostEqual(sample(*self.edge(shader, "roughness")), expected[0], delta=1e-6)

    def test_gamma_rec709_fallback_uses_pure_power_and_keeps_signed_values(self):
        g = self.graph
        g.wire("Image.outColorG", "Surface.specularRoughness")
        for gamma in (1.8, 2.2, 2.4):
            with self.subTest(gamma=gamma):
                g.attrs["Image.colorSpace"] = f"Gamma {gamma} Encoded Rec.709"
                with mock.patch.object(self.resolver, "_prepare_gamma", return_value=None):
                    _, shader = self.stage()
                sample = self.evaluate((.5, .5, 0.), (-.25, .2, .5, 1.))
                for actual, expected in zip(sample(*self.edge(shader, "base_color")), (-.25, .2 ** gamma, .5 ** gamma)):
                    self.assertAlmostEqual(actual, expected, delta=1e-7)
                self.assertAlmostEqual(sample(*self.edge(shader, "roughness")), .2 ** gamma, delta=1e-7)

    def test_prefiltered_gamma_image_is_sampled_as_linear_data(self):
        g = self.graph
        g.attrs.update({"Image.fileTextureName": "/maps/Image.png", "Image.colorSpace": "Gamma 2.2 Encoded Rec.709"})
        g.wire("Image.outColorR", "Surface.specularRoughness")
        with mock.patch.object(self.resolver, "_prepare_gamma", return_value="/cache/linear.exr") as prepare:
            stage, shader = self.stage()
        prepare.assert_called_once_with("/maps/Image.png", (), 2.2, True, revisions=mock.ANY)
        image, = self.nodes(stage, "image_texture")
        self.assertEqual(image.GetInput("filename").Get().path, "/cache/linear.exr")
        self.assertEqual(image.GetInput("colorspace").Get(), cm.DATA)
        self.assertEqual(self.connection(shader, "base_color"), (image.GetPath(), "color"))
        split, _ = self.edge(shader, "roughness", "separate_color", "r")
        self.assertEqual(self.connection(split, "color"), (image.GetPath(), "color"))

    def test_zero_alpha_tga_ignores_the_channel_for_both_socket_types(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "paint.tga"
        header = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, 1, 1, 32, 0x28)
        path.write_bytes(header + b"\x20\x40\x80\0")
        g = self.graph
        g.wire("Image.outAlpha", "Surface.opacity")
        for space, reader in (("Raw", cm.DATA), ("sRGB", cm.SRGB)):
            for maya_has_alpha in (True, False):
                with self.subTest(space=space, maya_has_alpha=maya_has_alpha):
                    g.attrs.update({"Image.fileTextureName": str(path), "Image.colorSpace": space,
                                    "Image.fileHasAlpha": maya_has_alpha})
                    stage, shader = self.stage()
                    image, = self.nodes(stage, "image_texture")
                    # kick keeps the RGB and reads the stored alpha (0) for an all-zero TGA alpha.
                    self.assertEqual(image.GetInput("alpha_type").Get(), "channel_packed")
                    self.assertEqual(image.GetInput("colorspace").Get(), cm.DATA)
                    if space == "Raw":
                        self.assertEqual(self.connection(shader, "base_color"), (image.GetPath(), "color"))
                    self.assertEqual(self.connection(shader, "alpha"), (image.GetPath(), "alpha"))

    def test_zero_alpha_tga_udim_does_not_override_its_neighbor(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        header = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, 1, 1, 32, 0x28)
        for tile, alpha in ((1001, 0), (1002, 128)):
            (root / f"map.{tile}.tga").write_bytes(header + b"\x20\x40\x80" + bytes((alpha,)))
        g = self.graph
        g.attrs["Image.fileTextureName"] = str(root / "map.<UDIM>.tga")
        g.wire("Image.outAlpha", "Surface.opacity")
        # 1001's all-zero alpha: RGB kept, alpha read as 0 (kick); 1002's alpha 0.5 associates the RGB.
        # Round 2: the association is baked into a cached copy (1002 only), so the graph samples it as data
        # and multiplies nothing. Without a copy (no oiiotool) the graph multiplies after filtering, per tile.
        for prepared in ("/cache/associated.<UDIM>.exr", None):
            with self.subTest(prepared=prepared), \
                    mock.patch.object(self.resolver, "_prepare_associated", return_value=prepared) as prepare:
                stage, shader = self.stage()
                prepare.assert_called_once_with(str(root / "map.<UDIM>.tga"), (1001, 1002), (1002,), revisions=mock.ANY)
                images = self.nodes(stage, "image_texture")
                self.assertEqual(len(images), 2)
                packed, = [tex for tex in images if tex.GetInput("alpha_type").Get() == "channel_packed"]
                image, = [tex for tex in images if tex != packed]
                self.assertEqual(image.GetInput("colorspace").Get(), cm.DATA)
                self.assertEqual(packed.GetInput("alpha_type").Get(), "channel_packed")
                if prepared:
                    self.assertEqual(image.GetInput("filename").Get().path, prepared)
                for uv, alpha, factor in (((.25, .25, 0.), 0., 1.), ((1.25, .25, 0.), .5, 1. if prepared else .5)):
                    with self.subTest(uv=uv):
                        sample = self.evaluate(uv, (.5, .25, .125, alpha))
                        self.assertEqual(sample(*self.edge(shader, "alpha")), alpha)
                        self.assertEqual(sample(*self.edge(shader, "base_color")),
                                         (.5 * factor, .25 * factor, .125 * factor))

    def test_straight_alpha_image_is_sampled_from_an_associated_copy_then_decoded(self):
        g = self.graph
        g.attrs.update({"Image.fileTextureName": "/maps/Image.png", "Image.colorSpace": "sRGB"})
        g.wire("Image.outAlpha", "Surface.opacity")
        stored = (.5, .25, .75, .5)  # the copy holds stored RGB x alpha already
        with mock.patch.object(self.resolver, "_prepare_associated", return_value="/cache/assoc.exr") as prepare:
            stage, shader = self.stage()
        prepare.assert_called_once_with("/maps/Image.png", (), True, revisions=mock.ANY)
        image, = self.nodes(stage, "image_texture")
        self.assertEqual(image.GetInput("filename").Get().path, "/cache/assoc.exr")
        self.assertEqual(image.GetInput("colorspace").Get(), cm.DATA)
        self.assertEqual(self.connection(shader, "alpha"), (image.GetPath(), "alpha"))
        evaluate = self.evaluate((.5, .5, 0.), stored)
        srgb = lambda v: v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4
        for actual, value in zip(evaluate(*self.edge(shader, "base_color")), stored[:3]):
            self.assertAlmostEqual(actual, srgb(value), delta=1e-7)  # decoded only: no second alpha multiply
        self.assertEqual(evaluate(*self.edge(shader, "alpha")), .5)

    def test_associated_alpha_and_missing_alpha_keep_their_image_untouched(self):
        g = self.graph
        for name, has_alpha in (("Image.exr", True), ("Image.png", False)):
            with self.subTest(name=name):
                g.attrs.update({"Image.fileTextureName": f"/maps/{name}", "Image.fileHasAlpha": has_alpha,
                                "Image.colorSpace": "sRGB"})
                with mock.patch.object(self.resolver, "_prepare_associated") as prepare:
                    stage, _ = self.stage()
                prepare.assert_not_called()
                image, = self.nodes(stage, "image_texture")
                self.assertEqual(image.GetInput("filename").Get().path, f"/maps/{name}")

    def test_acescct_decodes_exactly_before_the_primaries_matrix(self):
        g = self.graph
        g.attrs.update({"Image.colorSpace": "ACEScct", "Image.fileHasAlpha": False})
        g.wire("Image.outColorR", "Surface.specularRoughness")

        def decode(value):
            return ((value - .0729055341958355) / 10.5402377416545 if value <= .155251141552511
                    else 2. ** (value * 17.52 - 9.72))

        stored = (.05, .155251141552511, .6)  # toe, the cut itself (toe branch), log segment
        for rendering, matrix in (("ACEScg", False), ("scene-linear Rec.709-sRGB", True)):
            with self.subTest(rendering=rendering):
                g.colorManagementPrefs = mock.Mock(return_value=rendering)
                material = self.read()
                self.assertEqual(material.warnings, [])
                stage, shader = self.stage(material)
                image, = self.nodes(stage, "image_texture")
                self.assertEqual(image.GetInput("colorspace").Get(), cm.DATA)
                self.assertEqual(len(self.nodes(stage, "vector_math")), 3 if matrix else 0)
                linear = tuple(decode(v) for v in stored)
                if matrix:
                    linear = tuple(sum(a * b for a, b in zip(linear, row)) for row in cm.graph._TO_REC709["acescg"])
                sample = self.evaluate((.5, .5, 0.), (*stored, 1.))
                for actual, expected in zip(sample(*self.edge(shader, "base_color")), linear, strict=True):
                    self.assertAlmostEqual(actual, expected, delta=1e-7)
                self.assertAlmostEqual(sample(*self.edge(shader, "roughness")), linear[0], delta=1e-7)
        self.assertAlmostEqual(decode(.155251141552511), .0078125, delta=1e-12)  # ACEScct toe = 2^-7

    def test_outside_uses_unadjusted_default_color_and_zero_alpha(self):
        self.graph.attrs.update({"Place.wrapU": False, "Place.coverage": (.5, .75),
                                 "Image.defaultColor": (.125, .25, .5), "Image.invert": True,
                                 "Image.alphaOffset": .5})
        self.graph.wire("Image.outAlpha", "Surface.specularRoughness")
        stage, shader = self.stage()
        rgba, _ = self.edge(shader, "base_color", "mix_color", "result")
        alpha, _ = self.edge(shader, "roughness", "mix_float", "result")
        self.assertEqual(tuple(rgba.GetInput("b").Get()), (.125, .25, .5))
        self.assertEqual(alpha.GetInput("b").Get(), 0.)
        self.assertEqual(self.connection(rgba, "fac", "math"), self.connection(alpha, "fac", "math"))
        self.edge(rgba, "a", "vector_math", "vector")
        self.edge(alpha, "a", "math", "value")

    def test_placement_formula_including_negative_tiles_and_boundary(self):
        self.graph.attrs.update({"Place.rotateFrame": 90., "Place.translateFrame": (.1, -.2),
                                 "Place.coverage": (.5, .75), "Place.wrapV": False,
                                 "Place.repeatUV": (2.4, 1.9), "Place.offset": (-.7, .4),
                                 "Place.stagger": True, "Place.mirrorV": True, "Place.mirrorU": True,
                                 "Place.rotateUV": -90.})
        stage, shader = self.stage()
        color, _ = self.edge(shader, "base_color", "mix_color")
        image, _ = self.edge(color, "a", "image_texture")
        rotate, _ = self.edge(image, "vector", "vector_rotate")
        self.assertAlmostEqual(rotate.GetInput("angle").Get(), -math.pi / 2)
        combine, _ = self.edge(rotate, "vector", "combine_xyz")
        for axis in "xy":
            self.edge(combine, axis, "mix_float", "result")
        for u, v in ((.1, .45), (.2, .1), (-.3, .8), (.3, 1.8), (.2, .45)):
            with self.subTest(uv=(u, v)):
                x, y = 1. - v - .1, u + .2
                outside = x % 1. > .5 or y % 1. > .75 or y < 0. or y > .75
                evaluate = self.evaluate((u, v, 0.))
                self.assertEqual(bool(evaluate(*self.edge(color, "fac"))), outside)
                if outside:
                    continue
                x, y = (x % 1.) / .5 * 2.4 - .7, (y % 1.) / .75 * 1.9 + .4
                if y % 2. >= 1.:
                    x += .5
                    y = 2. * math.floor(y) + 1. - y
                if x % 2. >= 1.:
                    x = 2. * math.floor(x) + 1. - x
                for value, expected in zip(evaluate(*self.edge(image, "vector")), (y, 1. - x, 0.)):
                    self.assertAlmostEqual(value, expected, places=5)

    def test_offset_and_wrap_only_test_lookup_bounds(self):
        self.graph.attrs.update({"Place.wrapU": False, "Place.offsetU": .5,
                                 "Image.defaultColor": (1., 0., 1.)})
        self.graph.wire("Image.outAlpha", "Surface.opacity")
        stage, shader = self.stage()
        color, _ = self.edge(shader, "base_color", "mix_color")
        alpha, _ = self.edge(shader, "alpha", "mix_float")
        image, _ = self.edge(color, "a", "image_texture")
        for u, outside in ((-.51, True), (-.5, False), (.5, False), (.51, True)):
            with self.subTest(u=u):
                stored = (.25, .5, .75, .8)
                evaluate = self.evaluate((u, 1.5, 0.), stored)
                self.assertEqual(bool(evaluate(*self.edge(color, "fac"))), outside)
                self.assertEqual(evaluate(*self.edge(image, "vector")), (u + .5, 1.5, 0.))
                self.assertEqual(evaluate(color, "result"), (1., 0., 1.) if outside else stored[:3])
                self.assertEqual(evaluate(alpha, "result"), 0. if outside else .8)

    def test_each_advanced_placement_option_checks_wrap_before_offset(self):
        g = self.graph
        g.attrs.update({"Place.wrapU": False, "Place.offsetU": .5})
        for attr, value in (("repeatUV", (2., 1.)), ("coverage", (.9, 1.)), ("translateFrame", (.1, 0.)),
                            ("rotateFrame", 20.), ("rotateUV", 20.), ("mirrorU", True), ("mirrorV", True),
                            ("stagger", True)):
            with self.subTest(attr=attr):
                g.attrs[f"Place.{attr}"] = value
                stage, shader = self.stage()
                color, _ = self.edge(shader, "base_color", "mix_color")
                self.assertFalse(self.evaluate((.75, .5, 0.))(*self.edge(color, "fac")))
                if attr == "repeatUV":
                    image, _ = self.edge(color, "a", "image_texture")
                    self.assertEqual(self.evaluate((.75, .5, 0.))(*self.edge(image, "vector")), (2., .5, 0.))
                del g.attrs[f"Place.{attr}"]

    def evaluate(self, uv, image_sample=None):
        """Evaluate the authored math and placement using a fixed image sample."""
        math_ops = {"add": operator.add, "subtract": operator.sub, "multiply": operator.mul,
                    "divide": operator.truediv, "maximum": max, "minimum": min, "greater_than": operator.gt,
                    "less_than": operator.lt, "fraction": lambda a: a - math.floor(a),
                    "floored_modulo": operator.mod, "floor": math.floor,
                    "multiply_add": lambda a, b, c: a * b + c, "power": operator.pow,
                    "compare": lambda a, b, epsilon: float(abs(a - b) <= epsilon)}

        @cache
        def sample(shader, output):
            def value(name):
                i = shader.GetInput(name)
                return sample(*self.edge(shader, name)) if i.HasConnectedSource() else i.Get()

            kind = shader.GetIdAttr().Get().split(":")[1]
            if kind == "texture_coordinate":
                return uv
            if kind == "image_texture":
                return image_sample[3] if output == "alpha" else image_sample[:3]
            if kind == "separate_color":
                return value("color")["rgb".index(output)]
            if kind == "combine_color":
                return tuple(value(k) for k in "rgb")
            if kind == "separate_xyz":
                return value("vector")["xyz".index(output)]
            if kind == "combine_xyz":
                return value("x"), value("y"), 0.
            if kind == "mapping":
                return tuple(v * s + t for v, s, t in zip(value("vector"), value("scale"), value("location")))
            if kind == "vector_math":
                op = value("math_type")
                a = value("vector1")
                if op == "scale":
                    return tuple(v * value("scale") for v in a)
                b = value("vector2")
                if isinstance(b, (int, float)):
                    b = (b,) * 3
                if op == "dot_product":
                    return sum(x * y for x, y in zip(a, b))
                return tuple(math_ops[op](x, y) for x, y in zip(a, b))
            if kind == "vector_rotate":
                x, y, z = value("vector")
                cx, cy, _ = value("center")
                c, s = math.cos(value("angle")), math.sin(value("angle"))
                return cx + c * (x - cx) - s * (y - cy), cy + c * (y - cy) + s * (x - cx), z
            if kind in ("mix_float", "mix_color"):
                return value("b") if value("fac") else value("a")
            self.assertEqual(kind, "math")
            return math_ops[value("math_type")](*(value(k) for k in ("value1", "value2", "value3") if shader.GetInput(k)))

        return sample

    def test_coverage_above_one_and_wrap_off_keep_the_boundary(self):
        self.graph.attrs.update({"Place.coverage": (2., 1.), "Place.wrapU": False})
        stage, shader = self.stage()
        color, _ = self.edge(shader, "base_color", "mix_color")
        image, _ = self.edge(color, "a", "image_texture")
        for u, outside in ((-.01, True), (0., False), (2., False), (2.01, True)):
            with self.subTest(u=u):
                evaluate = self.evaluate((u, .1, 0.))
                self.assertEqual(bool(evaluate(*self.edge(color, "fac"))), outside)
                if not outside:
                    self.assertEqual(evaluate(*self.edge(image, "vector"))[0], u / 2.)

    def test_udim_tile_list_and_path_match_source_resolution(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for tile in (1001, 1012):
            (root / f"map.{tile}.exr").touch()
        self.graph.attrs.update({"Image.fileTextureName": str(root / "map.1001.exr"), "Image.uvTilingMode": 3})
        # Use the actual path resolution for this test, while retaining the fake Maya commands.
        with load_resolver(self.graph):
            for name in ("map.1001.exr", "map.<UDIM>.exr"):
                with self.subTest(name=name):
                    self.graph.attrs["Image.fileTextureName"] = str(root / name)
                    stage, shader = self.stage()
                    color, _ = self.edge(shader, "base_color", "mix_color")
                    image, _ = self.edge(color, "a", "image_texture")
                    self.assertEqual(image.GetInput("filename").Get().path, str(root / "map.<UDIM>.exr"))
                    self.assertEqual(list(image.GetInput("tiles").Get()), [1001, 1012])

    def test_udim_repeat_wraps_inside_each_tile(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for tile in (1001, 1002):
            (root / f"map.{tile}.exr").touch()
        self.graph.attrs.update({"Image.fileTextureName": str(root / "map.<UDIM>.exr"), "Place.repeatU": 2.})
        stage, shader = self.stage()
        color, _ = self.edge(shader, "base_color", "mix_color")
        image, _ = self.edge(color, "a", "image_texture")
        for u, expected in ((.125, .25), (.625, .25), (1.125, 1.25), (1.625, 1.25)):
            with self.subTest(u=u):
                evaluate = self.evaluate((u, .25, 0.))
                self.assertEqual(evaluate(*self.edge(image, "vector")), (expected, .25, 0.))
                self.assertEqual(evaluate(*self.edge(color, "fac")), 0.)

    def test_udim_wrap_off_keeps_present_tiles_and_defaults_for_missing_tiles(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for tile in (1001, 1002):
            (root / f"map.{tile}.exr").touch()
        self.graph.attrs.update({"Image.fileTextureName": str(root / "map.<UDIM>.exr"), "Place.wrapU": False,
                                 "Image.defaultColor": (.125, .25, .5)})
        self.graph.wire("Image.outAlpha", "Surface.opacity")
        _, shader = self.stage()
        for u, present in ((-.25, False), (.5, True), (1.5, True), (2.5, False)):
            with self.subTest(u=u):
                evaluate = self.evaluate((u, .5, 0.), (.25, .5, .75, .5))
                self.assertEqual(evaluate(*self.edge(shader, "base_color")),
                                 (.25, .5, .75) if present else (.125, .25, .5))
                self.assertEqual(evaluate(*self.edge(shader, "alpha")), .5 if present else 0.)

    def test_missing_udim_tiles_use_default_and_zero_alpha_after_adjustments(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        template = str(root / "map.<UDIM>.v2000.exr")
        for tile in (1001, 1003, 1011):
            Path(template.replace("<UDIM>", str(tile))).touch()
        Path(template.replace("<UDIM>", "1002")).mkdir()
        self.graph.attrs.update({"Image.fileTextureName": template, "Image.defaultColor": (.125, .25, .5),
                                 "Image.invert": True, "Image.alphaOffset": .5, "Place.offsetU": .25})
        self.graph.wire("Image.outAlpha", "Surface.specularRoughness")
        _, shader = self.stage()
        color = self.edge(shader, "base_color", "mix_color")
        alpha = self.edge(shader, "roughness", "mix_float")
        for u, v, present in ((.25, .5, True), (1.25, .5, False), (2.25, .5, True), (.25, 1.5, True),
                              (9.9, .5, False), (-.3, .5, False), (.75, .5, False)):
            with self.subTest(u=u, v=v):
                evaluate = self.evaluate((u, v, 0.), (.25, .5, .75, .25))
                self.assertEqual(evaluate(*color), (.75, .5, .25) if present else (.125, .25, .5))
                self.assertEqual(evaluate(*alpha), 1.25 if present else 0.)

    def test_viewport_reauthors_when_native_or_legacy_udim_tiles_change(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                path = str(root / f"map_{legacy}.<UDIM>.exr")
                Path(path.replace("<UDIM>", "1001")).touch()
                self.graph.attrs["Image.fileTextureName"] = path
                stage = Usd.Stage.CreateInMemory()
                lib = mock.Mock()
                lib.silica_hd_update_materials.return_value = 0
                with mock.patch.dict(viewport._STATE, {"materials": {}}), \
                        mock.patch.object(viewport, "_material_stage", return_value=stage), \
                        mock.patch.object(viewport, "library", return_value=lib):
                    material = (cm.CyclesMaterial(params={}, textures={"base_color": cm.TextureInput(path)})
                                if legacy else self.read())
                    self.assertEqual(viewport.push_materials({"/Material": material}, full=True)["set"],
                                     ["/Material"])
                    Path(path.replace("<UDIM>", "1002")).touch()
                    if not legacy:
                        material = self.read()
                    self.assertFalse(viewport.update_material_in_place(stage, "/Material", material))
                    self.assertEqual(viewport.push_materials({"/Material": material}, full=True)["set"],
                                     ["/Material"])
                    image, = self.nodes(stage, "image_texture")
                    self.assertEqual(list(image.GetInput("tiles").Get()), [1001, 1002])
                    self.assertEqual(viewport.push_materials({"/Material": material}, full=True)["set"], [])

    def test_legacy_udim_uses_file_default_and_zero_alpha_for_missing_tiles(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / "map.1001.exr").touch()
        g = self.graph
        g.attrs.update({"Image.fileTextureName": str(root / "map.<UDIM>.exr"), "Image.defaultColor": (.125, .25, .5)})
        (root / "mask.1001.exr").touch()
        g.file("Mask", fileTextureName=str(root / "mask.<UDIM>.exr"), fileHasAlpha=True)
        g.add("Noise", "noise")
        g.wire("Noise.outColor", "Image.colorGain")
        g.wire("Noise.outColor", "Mask.colorGain")
        g.wire("Mask.outAlpha", "Surface.specularRoughness")
        for luminance in (False, True):
            with self.subTest(luminance=luminance):
                g.attrs["Mask.alphaIsLuminance"] = luminance
                stage, shader = self.stage()
                evaluate = self.evaluate((1.5, .5, 0.), (.25, .5, .75, .25))
                self.assertEqual(evaluate(*self.edge(shader, "base_color")), (.125, .25, .5))
                self.assertEqual(evaluate(*self.edge(shader, "roughness")), (0., 0., 0.) if luminance else 0.)
                self.assertEqual({Path(image.GetInput("filename").Get().path).name
                                  for image in self.nodes(stage, "image_texture")},
                                 {"map.<UDIM>.exr", "mask.<UDIM>.exr"})

    def test_declined_handler_preserves_legacy_bake_and_warnings(self):
        self.graph.add("Noise", "noise")
        self.graph.bakes.add("Noise.outColor")
        self.graph.wire("Noise.outColor", "Surface.baseColor")
        decline = mock.Mock(return_value=None)
        with mock.patch.dict(graph.HANDLERS, noise=decline):
            stage, shader = self.stage()
        decline.assert_called_once()
        image, _ = self.edge(shader, "base_color", "image_texture")
        self.assertEqual(image.GetInput("filename").Get().path, "/bakes/Noise.outColor.png")
        self.assertEqual(len(self.nodes(stage, "image_texture")), 1)

    def test_noise_and_filter_warnings_survive_native_translation(self):
        self.graph.attrs.update({"Image.filter": .5, "Place.noiseUV": (.2, .3), "Place.rotateUV": 30.,
                                 "Image.colorGain": (.5, .5, .5)})
        self.graph.wire("Place.noiseUV", "Image.noiseUV")
        material = self.read()
        self.assertIsNotNone(material.textures["base_color"].signal)
        self.assertEqual(material.warnings, [
            "Surface.baseColor <- Image.outColor (file): Cycles omits file settings (Image.filter)",
            "Surface.baseColor <- Image.outColor (file): Cycles omits UV noise (Place.noiseUV)",
        ])

    def test_normal_opacity_coat_emission_and_displacement_share_a_surface_graph(self):
        g = self.graph
        g.attrs.update({"Image.fileHasAlpha": False, "Image.colorGain": (2., 2., 2.), "Place.repeatU": 3.})
        sg = g.assigned("Surface")
        g.add("Normal", "aiNormalMap")
        g.add("Disp", "displacementShader", displacement=0., scale=.1)
        for source, dest in (("Image.outColor", "Normal.input"), ("Normal.outValue", "Surface.normalCamera"),
                             ("Image.outColor", "Surface.emissionColor"), ("Image.outColor", "Surface.coatColor"),
                             ("Image.outColorG", "Surface.opacity"), ("Image.outColorG", "Disp.displacement"),
                             ("Disp.displacement", sg + ".displacementShader")):
            g.wire(source, dest)
        stage, shader = self.stage(self.read(shading_group=sg))
        self.assertEqual(len(self.nodes(stage, "image_texture")), 1)
        self.assertEqual(len(self.nodes(stage, "mapping")), 1)
        normal, _ = self.edge(shader, "normal", "normal_map", "normal")
        disp, = self.nodes(stage, "displacement")
        self.assertEqual(self.connection(shader, "alpha", "separate_color", "g"), self.connection(disp, "height"))
        self.assertEqual(self.connection(shader, "coat_tint", "vector_math"), self.connection(shader, "emission_color"))
        self.assertEqual(self.connection(shader, "emission_color"), self.connection(normal, "color"))

    def test_value_only_edit_updates_the_existing_viewport_material(self):
        self.graph.attrs.update({"Image.exposure": 1., "Place.rotateUV": 15.})
        material = self.read()
        stage, shader = self.stage(material)
        exposure, _ = self.edge(shader, "base_color", "vector_math")
        rotate, = self.nodes(stage, "vector_rotate")
        known = {"/Material": viewport.material_signature(material)}
        lib = mock.Mock()
        lib.silica_hd_update_materials.return_value = 0
        with mock.patch.dict(viewport._STATE, {"materials": known}), \
                mock.patch.object(viewport, "_material_stage", return_value=stage), \
                mock.patch.object(viewport, "library", return_value=lib), \
                mock.patch.object(viewport, "update_material_in_place", wraps=viewport.update_material_in_place) as update:
            self.assertEqual(viewport.push_materials({"/Material": self.read()}, full=True)["set"], [])
            update.assert_not_called()
            self.graph.attrs.update({"Image.exposure": 2., "Place.rotateUV": 30.})
            self.assertEqual(viewport.push_materials({"/Material": self.read()}, full=True)["set"], ["/Material"])
            update.assert_called_once()
        self.assertEqual(exposure.GetInput("scale").Get(), 4.)
        self.assertAlmostEqual(rotate.GetInput("angle").Get(), math.pi / 6)

    def test_scene_warns_once_and_reads_the_frame_value(self):
        g = self.graph
        g.add("Keys", "animCurveTU")
        g.add("defaultArnoldRenderOptions", "aiOptions", mb_shader_enable=True)
        g.add("Other", "standardSurface", base=1.)
        g.wire("Keys.output", "Place.rotateFrame")
        g.wire("Image.outColor", "Other.baseColor")
        g.assigned("Surface")
        g.assigned("Other")
        g.attrs["Place.rotateFrame"] = 10.
        materials, warnings = cm.scene_materials(g, motion_blur=True)
        self.assertEqual(warnings, {})
        self.assertEqual(materials.shader_motion_warning, graph.SHADER_BLUR_WARNING)
        self.assertTrue(all(material.animated_graph for material in materials.values()))
        g.attrs["Place.rotateFrame"] = 40.
        stage, _ = self.stage()
        rotate, = self.nodes(stage, "vector_rotate")
        self.assertAlmostEqual(rotate.GetInput("angle").Get(), math.radians(40.))
        self.assertIsNone(cm.scene_materials(g)[0].shader_motion_warning)
        g.attrs["defaultArnoldRenderOptions.mb_shader_enable"] = False
        self.assertIsNone(cm.scene_materials(g, motion_blur=True)[0].shader_motion_warning)


class FileColorSpaceNames(unittest.TestCase):
    def test_maya_2027_srgb_and_linear_names(self):
        self.assertEqual(graph._FILE_COLOR_SPACES["srgb encoded rec.709 (srgb)"], graph.SRGB)
        self.assertEqual(graph._FILE_COLOR_SPACES["srgb"], graph.SRGB)
        self.assertEqual(graph._FILE_COLOR_SPACES["scene-linear rec.709-srgb"], graph.LINEAR)
        self.assertEqual(graph._FILE_COLOR_SPACES["raw"], graph.DATA)


class OcioFileColorSpaceTests(unittest.TestCase):
    def setUp(self):
        g = self.graph = Graph()
        g.add("Surface", "openPBRSurface", baseWeight=1., baseColor=(0.25, 0.5, 0.75))
        g.file(fileHasAlpha=False)
        g.add("Place", "place2dTexture")
        g.wire("Place.outUV", "Image.uvCoord")
        g.wire("Image.outColor", "Surface.baseColor")
        self.resolver = self.enterContext(fake_resolver(g))
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = self.tmp / "config.ocio"
        self.config.write_text(
            "ocio_profile_version: 2\n"
            "roles:\n"
            "  data: Raw\n"
            "  default: sRGB Encoded Rec.709 (sRGB)\n"
            "  scene_linear: ACEScg\n",
            encoding="utf-8",
        )
        self.enterContext(mock.patch.dict(os.environ, {}, clear=False))
        os.environ.pop("SILICA_OCIO", None)

    def _enable_ocio(self, rendering_space="ACEScg"):
        def prefs(*, query=False, cmEnabled=False, configFilePath=False, renderingSpaceName=False, **_kwargs):
            if cmEnabled:
                return True
            if configFilePath:
                return str(self.config)
            if renderingSpaceName:
                return rendering_space
            return None

        self.graph.colorManagementPrefs = prefs

    def test_ocio_passes_maya_colorspace_verbatim_and_skips_hand_decoders(self):
        self._enable_ocio("ACEScg")
        spaces = (
            "sRGB", "Gamma 2.2 / Rec.709", "Rec.1886 / Rec.709 video", "AdobeRGB", "DCI-P3 D65",
            "ACEScg", "ACES2065-1", "scene-linear Rec.709-sRGB", "scene-linear DCI-P3 D65",
            "scene-linear AdobeRGB", "scene-linear Rec.2020",
            "sRGB Encoded Rec.709 (sRGB)", "Gamma 1.8 Encoded Rec.709", "Gamma 2.2 Encoded Rec.709",
            "Gamma 2.4 Encoded Rec.709", "sRGB Encoded AP1", "Gamma 2.2 Encoded AP1",
            "sRGB Encoded P3-D65", "Gamma 2.2 Encoded AdobeRGB",
            "ACEScct", "ARRI LogC (v3-EI800) / AlexaWideGamut", "RED Log3G10 / REDWideGamutRGB",
            "Sony SLog3 / SGamut3", "Log film scan (ADX10)",
        )
        for space in spaces:
            with self.subTest(space=space):
                self.graph.attrs["Image.colorSpace"] = space
                translator = cm.material_translator(self.graph)
                with mock.patch.object(translator.resolver, "_prepare_gamma") as prep_gamma:
                    signal = translator.translate("Image.outColor")
                prep_gamma.assert_not_called()
                settings = translator.file_settings("Image")
                self.assertTrue(settings.ocio_active)
                self.assertEqual(settings.space, space)
                self.assertEqual(settings.colorspace_warnings, ())
                self.assertIsNone(settings.rendering_space_mismatch)
                self.assertFalse(settings.srgb_decode)
                self.assertIsNone(settings.gamma)
                self.assertFalse(settings.acescct_decode)
                self.assertIsNone(settings.matrix)
                self.assertEqual(signal.node.id, "cycles:image_texture")
                self.assertEqual(dict(signal.node.inputs)["colorspace"], space)

    def test_ocio_raw_and_empty_colorspace_use_config_roles(self):
        self._enable_ocio("ACEScg")
        for raw_name in ("Raw", "Utility - Raw", "data", "Non-Color"):
            with self.subTest(raw_name=raw_name):
                self.graph.attrs["Image.colorSpace"] = raw_name
                translator = cm.material_translator(self.graph)
                settings = translator.file_settings("Image")
                self.assertEqual(settings.space, graph.DATA)
                self.assertIsNone(settings.rendering_space_mismatch)
        self.graph.attrs["Image.colorSpace"] = ""
        for ext, expected in (("png", graph.OCIO_DEFAULT), ("exr", graph.LINEAR)):
            with self.subTest(ext=ext):
                self.graph.attrs["Image.fileTextureName"] = f"/maps/Image.{ext}"
                translator = cm.material_translator(self.graph)
                self.assertEqual(translator.file_settings("Image").space, expected)

    def test_ocio_straight_alpha_uses_associated_copy_with_channel_packed_once(self):
        self._enable_ocio("ACEScg")
        self.graph.attrs.update({
            "Image.fileTextureName": "/maps/Image.png",
            "Image.colorSpace": "sRGB Encoded Rec.709 (sRGB)",
            "Image.fileHasAlpha": True,
        })
        translator = cm.material_translator(self.graph)
        with mock.patch.object(translator.resolver, "_prepare_associated", return_value="/cache/assoc.tif") as prep_a, \
                mock.patch.object(translator.resolver, "_prepare_gamma") as prep_g:
            color = translator.translate("Image.outColor")
            alpha = translator.translate("Image.outAlpha", is_data=True)
        prep_a.assert_called_once_with("/maps/Image.png", (), True, revisions=mock.ANY)
        prep_g.assert_not_called()
        self.assertIs(color.node, alpha.node)
        inputs = dict(color.node.inputs)
        self.assertEqual(inputs["filename"], Path("/cache/assoc.tif"))
        self.assertEqual(inputs["colorspace"], "sRGB Encoded Rec.709 (sRGB)")
        self.assertEqual(inputs["alpha_type"], "channel_packed")

    def test_ocio_associated_exr_and_zero_alpha_tga_use_channel_packed(self):
        self._enable_ocio("ACEScg")
        self.graph.attrs.update({
            "Image.fileTextureName": "/maps/Image.exr",
            "Image.colorSpace": "ACEScct",
            "Image.fileHasAlpha": True,
        })
        translator = cm.material_translator(self.graph)
        with mock.patch.object(translator.resolver, "_prepare_associated") as prep_a:
            color = translator.translate("Image.outColor")
            alpha = translator.translate("Image.outAlpha", is_data=True)
        prep_a.assert_not_called()
        self.assertIs(color.node, alpha.node)
        inputs = dict(color.node.inputs)
        self.assertEqual(inputs["colorspace"], "ACEScct")
        self.assertEqual(inputs["alpha_type"], "channel_packed")

        tga = self.tmp / "zero.tga"
        tga.write_bytes(struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, 1, 1, 32, 0x28) + b"\x20\x40\x80\0")
        self.graph.attrs.update({"Image.fileTextureName": str(tga), "Image.colorSpace": "sRGB", "Image.fileHasAlpha": False})
        translator = cm.material_translator(self.graph)
        color = translator.translate("Image.outColor")
        alpha = translator.translate("Image.outAlpha", is_data=True)
        self.assertIs(color.node, alpha.node)
        inputs = dict(color.node.inputs)
        self.assertEqual(inputs["colorspace"], "sRGB")
        self.assertEqual(inputs["alpha_type"], "channel_packed")

    def test_silica_ocio_zero_reverts_to_legacy_no_ocio_path(self):
        self._enable_ocio("ACEScg")
        self.graph.attrs.update({"Image.colorSpace": "ACEScct", "Image.fileHasAlpha": False})
        with mock.patch.dict(os.environ, {"SILICA_OCIO": "0"}):
            translator = cm.material_translator(self.graph)
            material = cm.read_material(self.graph, "Surface", translator=translator)
            settings = translator.file_settings("Image")
        self.assertFalse(settings.ocio_active)
        self.assertEqual(settings.space, graph.DATA)
        self.assertTrue(settings.acescct_decode)
        self.assertEqual(settings.rendering_space_mismatch, "ACEScg")
        self.assertIn("ACEScg", cm.color_management_warning([material]))

    def test_legacy_fallback_and_constants_under_ocio(self):
        self._enable_ocio("ACEScg")
        self.graph.add("Noise", "noise")
        self.graph.bakes.add("Noise.outColor")
        self.graph.wire("Noise.outColor", "Surface.baseColor")
        self.graph.attrs["Surface.emissionColor"] = (0.9, 0.3, 0.1)
        material = cm.read_material(self.graph, "Surface")
        # Baked procedural colour maps are scene-linear; shader constants pass through unchanged.
        self.assertEqual(material.textures["base_color"].colorspace, graph.LINEAR)
        self.assertEqual(material.params["emission_color"], (0.9, 0.3, 0.1))
        self.assertIsNone(cm.color_management_warning([material]))
