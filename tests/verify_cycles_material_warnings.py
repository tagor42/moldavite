"""Export real Maya material graphs to a temporary USD stage and check the exact warning map.

Run with Maya 2027 mayapy. Requires mayaUsdPlugin, lookdevKit, mtoa and ffmpeg.
The base USD stage is constructed explicitly so the Preview Surface fallback is reproducible.
Height conversion and one composite failure are injected after their inputs resolve.
"""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import zlib
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
PASS = "PASS Cycles material warnings (export only)"
CONSTANT = "Cycles uses the evaluated Maya value as a constant"
MISSING = "the network has no usable file and could not be baked"


def write_image(path):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">2I5B", 2, 2, 8, 2, 0, 0, 0)
    pixels = b"\0\x10\x40\xc0\x40\xc0\x10\0\xc0\x40\x10\x10\xc0\x40"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


def verify(root):
    from maya import cmds

    cmds.file(new=True, force=True)
    for plugin in ("mayaUsdPlugin", "lookdevKit", "mtoa"):
        cmds.loadPlugin(plugin, quiet=True)

    from pxr import Sdf, Usd, UsdGeom, UsdShade

    import cycles_materials as cm
    import cycles_textures as resolver

    expected = defaultdict(list)
    assignment = {}
    quiet = {"PlainSG", "PreviewOKSG"}

    def node(kind, name):
        return cmds.createNode(kind, name=name, skipSelect=True)

    def wire(source, dest):
        cmds.connectAttr(source, dest, force=True)

    def number(node_name, attr, value):
        cmds.setAttr(f"{node_name}.{attr}", value)

    def color(node_name, attr, values):
        plug = f"{node_name}.{attr}"
        cmds.setAttr(plug, *values, type=cmds.getAttr(plug, type=True))

    def material(kind, name):
        shader = node(kind, name)
        sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}SG")
        mesh = cmds.polyCube(name=f"{name}Mesh", constructionHistory=False)[0]
        wire(f"{shader}.outColor", f"{sg}.surfaceShader")
        cmds.sets(mesh, edit=True, forceElement=sg)
        assignment[sg] = mesh
        return shader

    def image(name, filename=None):
        file_node = node("file", name)
        if filename is not None:
            cmds.setAttr(f"{file_node}.fileTextureName", str(filename), type="string")
            cmds.setAttr(f"{file_node}.colorSpace", "Raw", type="string")
        return file_node

    def note(group, dest, source, kind, fallback):
        expected[f"{group}SG"].append(f"{dest} <- {source} ({kind}): {fallback}")

    def missing_note(group, file, reason):
        expected[f"{group}SG"].append(
            f"{file}.fileTextureName: {reason}. Cycles uses the file's defaultColor and alpha 0, as Arnold")

    def attr(node_name, *names):
        return next(name for name in names if cmds.attributeQuery(name, node=node_name, exists=True))

    texture = root / "map.png"
    write_image(texture)
    image("Image", texture)
    image("Empty")
    image("Missing", root / "absent.png")

    material("openPBRSurface", "Plain")
    place = node("place2dTexture", "PlainPlace")
    number(place, "repeatU", 2.0)
    number(place, "offsetV", 0.25)
    wire("PlainPlace.outUV", "Image.uvCoord")
    wire("PlainPlace.repeatUV", "Image.repeatUV")
    wire("PlainPlace.offset", "Image.offset")
    wire("Image.outColor", "Plain.baseColor")

    material("openPBRSurface", "Baked")
    for kind, destination in (("ramp", "baseColor"), ("noise", "coatColor"), ("checker", "fuzzColor"),
                             ("fractal", "emissionColor")):
        procedural = node(kind, f"Baked_{kind}")
        wire(f"{procedural}.outColor", f"Baked.{destination}")
        # ramp and checker are native Cycles graphs (cycles_graph_procedural); a ramp without entries bakes.
        if kind in ("noise", "fractal") or (kind == "ramp" and not cmds.getAttr(f"{procedural}.colorEntryList",
                                                                                 multiIndices=True)):
            note("Baked", f"Baked.{destination}", f"{procedural}.outColor", kind, "baked, 64 px")

    material("openPBRSurface", "Losses")
    wire("Empty.outColorG", "Losses.baseColorR")
    wire("Missing.outAlpha", "Losses.specularRoughness")
    wire("Image.outTransparencyG", "Losses.baseMetalness")
    wire("Image.outAlpha", "Losses.baseWeight")
    wire("Image.outAlpha", "Losses.emissionLuminance")
    wire("Image.outAlpha", "Losses.transmissionDepth")
    node("bump2d", "NoNormal")
    wire("NoNormal.outNormal", "Losses.normalCamera")
    wire("NoNormal.outNormal", "Losses.geometryCoatNormal")
    displacement = node("displacementShader", "FailedDisplacement")
    wire(f"{displacement}.displacement", "LossesSG.displacementShader")
    wire("Missing.outAlpha", f"{displacement}.displacement")
    # An absent image reads as the file's defaultColor and alpha 0, as MtoA's missing_texture_color.
    missing_note("Losses", "Empty", "no image (the path is empty)")
    missing_note("Losses", "Missing", "no image or UDIM tiles at this path")
    for destination in ("baseWeight", "emissionLuminance"):
        note("Losses", f"Losses.{destination}", "Image.outAlpha", "file", CONSTANT)
    note("Losses", "Losses.transmissionDepth", "Image.outAlpha", "file", "the Cycles shader has no input for this connection")
    note("Losses", "Losses.normalCamera", "NoNormal.outNormal", "bump2d",
         "the normal network has no usable image. Cycles uses the surface normal")
    note("Losses", "Losses.geometryCoatNormal", "NoNormal.outNormal", "bump2d", "Cycles uses the default coat normal")
    note("Losses", "FailedDisplacement.displacement", "Missing.outAlpha", "file",
         "Missing.fileTextureName has no available image or UDIM tiles. Cycles leaves the surface in place")

    material("openPBRSurface", "Processing")
    # Since texture networks batch B these processors are Cycles graphs (cycles_graph_utility): no warnings,
    # except where an input cannot be translated. Then the handler's reason precedes the legacy bypass.
    processors = (
        ("gammaCorrect", "Gamma", ("value",), "outValue", "baseColor"),
        ("reverse", "Reverse", ("input",), "output", "specularColor"),
        ("remapHsv", "HSV", ("color",), "outColor", "coatColor"),
        ("remapValue", "Remap", ("inputValue",), "outValue", "geometryOpacity"),
        ("colorCorrect", "Correct", ("inColor", "inputColor", "color", "input", "colInput"), "outColor", "fuzzColor"),
        ("aiColorCorrect", "ArnoldCorrect", ("input",), "outColor", "emissionColor"),
    )
    node("noise", "Driver")
    for kind, name, inputs, output, destination in processors:
        node(kind, name)
        inp = attr(name, *inputs)
        src_attr = "outColorR" if kind == "remapValue" else "outColor"
        wire(f"Image.{src_attr}", f"{name}.{inp}")
        wire(f"{name}.{output}", f"Processing.{destination}")
        if kind == "gammaCorrect":
            color(name, "gamma", (1, 2, 1))
        elif kind == "colorCorrect":
            number(name, attr(name, "satGain", "colSaturation", "saturation"), 0.25)  # lookdevKit names it satGain
        elif kind == "aiColorCorrect":
            wire("Driver.outAlpha", f"{name}.exposure")
            note("Processing", f"Processing.{destination}", f"{name}.{output}", kind,
                 "Cycles cannot translate this network natively "
                 "(ArnoldCorrect.exposure <- Driver.outAlpha (noise) has no Cycles translation)")
            note("Processing", f"Processing.{destination}", f"{name}.{output}", kind,
                 "Cycles bypasses aiColorCorrect (ArnoldCorrect.exposure <- Driver.outAlpha (noise)) "
                 "and uses the image from Image")
        elif kind in ("remapHsv", "remapValue"):
            number(name, "outputMax", 0.6)

    material("standardSurface", "Standard")
    image("Adjusted", texture)
    node("place2dTexture", "Rotating")
    node("uvChooser", "UVs")
    color("Adjusted", "colorGain", (0.5, 1, 1))
    number("Rotating", "rotateUV", 25)
    wire(f"UVs.{attr('UVs', 'outUv', 'outUV')}", "Rotating.uvCoord")
    wire("Rotating.outUV", "Adjusted.uvCoord")
    wire("Adjusted.outColor", "Standard.baseColor")
    wire("Image.outColor", "Standard.opacity")
    node("bump2d", "ObjectBump")
    number("ObjectBump", "bumpInterp", 2)
    wire("Image.outAlpha", "ObjectBump.bumpValue")
    wire("ObjectBump.outNormal", "Standard.normalCamera")
    note("Standard", "Standard.baseColor", "Adjusted.outColor", "file",
         "Cycles uses the image without file adjustments (Adjusted.colorGain)")
    uv_attr = attr("UVs", "outUv", "outUV")
    note("Standard", "Standard.baseColor", "Adjusted.outColor", "file",
         f"Cycles uses the default UV set with exported repeat and offset only, omitting UV settings (Rotating.rotateUV, Rotating.uvCoord <- UVs.{uv_attr} (uvChooser))")
    # A file on standardSurface.opacity is carried as a live alpha texture (mean of RGB), as Arnold reads it;
    # no warning (asserted below).
    # An object-space bump2d (bumpInterp 2) is a native Cycles object-space normal map (as MtoA exports it to kick):
    # no warning, no "treats object-space normals as tangent-space" note (tests/verify_cycles_bump.py).

    material("lambert", "Legacy")
    wire("Empty.outColor", "Legacy.color")
    wire("Image.outColor", "Legacy.incandescence")
    wire("Image.outColor", "Legacy.transparency")
    node("blendColors", "Intermediary")
    wire("Image.outColor", "Intermediary.color1")
    wire("Intermediary.output", "Legacy.normalCamera")
    missing_note("Legacy", "Empty", "no image (the path is empty)")
    note("Legacy", "Legacy.incandescence", "Image.outColor", "file",
         "the reduced Cycles shader has no input for this connection")
    # blendColors on normalCamera is a native graph since batch B (read as a tangent-space normal map).

    material("blinn", "Height")
    wire("Image.outAlpha", "Height.eccentricity")
    node("bump2d", "HeightBump")
    wire("Image.outAlpha", "HeightBump.bumpValue")
    wire("HeightBump.outNormal", "Height.normalCamera")
    note("Height", "Height.eccentricity", "Image.outAlpha", "file",
         "Cycles converts the evaluated Maya eccentricity to constant roughness")
    # The height bump2d is a native Cycles bump node (no height-to-normal conversion, no warning).

    material("layeredShader", "Layers")
    node("phong", "Lower")
    node("phongE", "Upper")
    image("LowMap", texture)
    image("HighMap", root / "high.png")
    write_image(root / "high.png")
    wire("LowMap.outColor", "Lower.normalCamera")
    wire("HighMap.outColor", "Upper.normalCamera")
    wire("Image.outAlpha", "Lower.cosinePower")
    wire("Image.outAlpha", "Upper.roughness")
    wire("Lower.outColor", "Layers.inputs[1].color")
    wire("Upper.outColor", "Layers.inputs[0].color")
    node("noise", "FailedLayer")  # no native handler (utility maths nodes are graphs since batch B); its bake fails
    wire("FailedLayer.outColor", "Layers.inputs[0].transparency")
    wire("FailedLayer.outColor", "Layers.inputs[1].transparency")
    note("Layers", "Lower.cosinePower", "Image.outAlpha", "file",
         "Cycles converts the evaluated Maya cosine power to constant roughness")
    note("Layers", "Upper.roughness", "Image.outAlpha", "file", "Cycles uses the evaluated Maya roughness as constant roughness")
    note("Layers", "Layers.inputs[0].transparency", "FailedLayer.outColor", "noise",
         f"{MISSING}. Cycles uses a constant blend from the evaluated Maya transparency")
    note("Layers", "Layers.inputs[1].transparency", "FailedLayer.outColor", "noise",
         "Cycles uses the bottom layer as the opaque base of the blend")

    material("aiMixShader", "Mix")
    node("aiMixShader", "Nested")
    node("lambert", "Deep")
    node("lambert", "MixOther")
    color("MixOther", "color", (0.25, 0.1, 0.25))
    node("noise", "FailedMix")
    wire("Nested.outColor", "Mix.shader1")
    wire("MixOther.outColor", "Mix.shader2")
    wire("Deep.outColor", "Nested.shader1")
    wire("FailedMix.outAlpha", "Mix.mix")
    note("Mix", "Mix.mix", "FailedMix.outAlpha", "noise",
         f"{MISSING}. Cycles uses a constant blend from the evaluated Maya mix")
    note("Mix", "Nested.shader1", "Deep.outColor", "lambert",
         "the shader recursion limit was reached. Cycles uses the default PBR layer")

    material("aiMixShader", "Composite")
    node("lambert", "Red")
    node("lambert", "Blue")
    color("Red", "color", (1, 0, 0))
    color("Blue", "color", (0, 0, 1))
    number("Composite", "mix", 0.25)
    wire("Red.outColor", "Composite.shader1")
    wire("Blue.outColor", "Composite.shader2")
    # A baked mask (a checker is a native Cycles graph now and would blend live, without a composite).
    node("noise", "CompositeMask")
    wire("CompositeMask.outColorR", "Composite.mix")
    weight = cmds.getAttr("Composite.mix")
    note("Composite", "Composite.mix", "CompositeMask.outColorR", "noise",
         f"mask composites failed (albedo: Cycles uses the constant blend at weight {weight:g})")

    material("usdPreviewSurface", "PreviewOK")
    material("usdPreviewSurface", "PreviewLoss")
    wire("Image.outColor", "PreviewOK.diffuseColor")
    wire("Intermediary.output", "PreviewLoss.diffuseColor")
    wire("Image.outAlpha", "PreviewLoss.occlusion")
    note("PreviewLoss", "PreviewLoss.diffuseColor", "Intermediary.output", "blendColors",
         "the connection did not carry over to UsdPreviewSurface. Cycles uses a constant surface input")
    note("PreviewLoss", "PreviewLoss.occlusion", "Image.outAlpha", "file",
         "Cycles renders UsdPreviewSurface without this input")

    material("openPBRSurface", "Fallback")
    wire("Image.outAlpha", "Fallback.transmissionWeight")
    note("Fallback", "FallbackSG.surfaceShader", "Fallback.outColor", "openPBRSurface",
         "Cycles uses MayaUSD's UsdPreviewSurface because the native surface did not carry over")
    note("Fallback", "Fallback.transmissionWeight", "Image.outAlpha", "file",
         "Cycles renders UsdPreviewSurface without this input")

    stage = Usd.Stage.CreateNew(str(root / "material-warnings.usda"))
    for sg, mesh in assignment.items():
        usd_name = "RenamedFallback" if sg == "FallbackSG" else sg
        path = f"/Looks/{usd_name}"
        usd_mat = UsdShade.Material.Define(stage, path)
        preview = UsdShade.Shader.Define(stage, f"{path}/Preview")
        preview.CreateIdAttr("UsdPreviewSurface")
        output = preview.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        usd_mat.CreateSurfaceOutput().ConnectToSource(output)
        geom = UsdGeom.Mesh.Define(stage, f"/{mesh}")
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(usd_mat)
        if sg == "PreviewOKSG":
            file_shader = UsdShade.Shader.Define(stage, f"{path}/File")
            file_shader.CreateIdAttr("UsdUVTexture")
            file_shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
            rgb = file_shader.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)

    real_bake = resolver._bake_procedural_plug

    def bake(source, tag):
        return None if source.startswith(("FailedLayer.", "FailedMix.")) else real_bake(source, tag, res=64)

    # Only Composite uses a resolved texture mask and requires a compositor call here.
    with (
        patch.object(resolver, "_bake_procedural_plug", side_effect=bake),
        patch.object(resolver, "_height_to_normal", return_value=None) as height_conversion,
        patch.object(resolver.pipeline, "composite_masked_png", return_value=None) as composite,
    ):
        materials, warnings = cm.scene_materials(cmds)
        authored = cm.author_networks(stage, materials)

    height_conversion.assert_not_called()  # height bump2d is a native Cycles bump
    assert composite.call_count == 3, composite.call_args_list
    stage.GetRootLayer().Save()
    assert "FallbackSG" not in authored and "PlainSG" in authored and "BakedSG" in authored, authored
    assert "PreviewOKSG" not in authored and "PreviewLossSG" not in authored, authored
    assert set(materials["BakedSG"].textures) == {"base_color", "coat_tint", "sheen_tint", "emission_color"}
    alpha = materials["StandardSG"].textures["alpha"]
    assert alpha.output == "color" and alpha.scalar_operations == ("mean",), alpha
    assert materials["PlainSG"].textures["base_color"].repeat == (2.0, 1.0)
    assert materials["PlainSG"].textures["base_color"].offset == (0.0, 0.25)
    normal = materials["LayersSG"].normal_map
    assert normal and Path(normal.path).stem == "high", normal
    note("Layers", "Lower.normalCamera", "LowMap.outColor", "file",
         f"Layers discards this normal layer and keeps {normal.path}")
    assert quiet.isdisjoint(warnings), {sg: warnings[sg] for sg in quiet & warnings.keys()}
    actual = {sg: sorted(items) for sg, items in warnings.items()}
    expected = {sg: sorted(items) for sg, items in expected.items()}
    assert actual == expected, json.dumps({"actual": actual, "expected": expected}, indent=2, sort_keys=True)


def main():
    import maya.standalone

    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with tempfile.TemporaryDirectory(prefix=".cycles-material-warnings-", dir=PROJECT) as scratch:
        os.environ.setdefault("MAYA_APP_DIR", str(Path(scratch) / "prefs"))
        with patch.object(tempfile, "tempdir", scratch):
            maya.standalone.initialize(name="python")
            try:
                verify(Path(scratch))
            finally:
                maya.standalone.uninitialize()
    print(PASS)


if __name__ == "__main__":
    main()
