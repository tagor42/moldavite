"""Verify both legacy conversion targets, undo, and per-card Cycles beauty from Maya standalone."""

from __future__ import annotations

import math
import os
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

# run-all-tests.zsh invokes this script via runpy.run_path.
TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(TESTS), str(TESTS.parent / "maya_scripts")]

WIDTH, HEIGHT = 96, 64
CENTRES = ((16, 16), (48, 16), (80, 16), (16, 48), (48, 48), (80, 48))
COLOR = (0.16, 0.22, 0.32)


def tga(path, left, right=None):
    """Write RGB pixels, with an optional vertical split at U=0.5."""
    size = 32
    header = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, size, size, 24, 0x20)
    row = bytes(reversed(left)) * (size // 2) + bytes(reversed(right or left)) * (size // 2)
    path.write_bytes(header + row * size)
    return path


def file_texture(cmds, name, path, space):
    node = cmds.shadingNode("file", asTexture=True, isColorManaged=True, name=name)
    cmds.setAttr(f"{node}.fileTextureName", str(path), type="string")
    cmds.setAttr(f"{node}.ignoreColorSpaceFileRules", True)
    spaces = cmds.colorManagementPrefs(query=True, inputSpaceNames=True) or []
    choices = ("sRGB", "sRGB - Texture", "Utility - sRGB - Texture") if space == "sRGB" else (
        "Raw", "Utility - Raw", "Non-Color",
    )
    cmds.setAttr(f"{node}.colorSpace", next((name for name in choices if name in spaces), space), type="string")
    return node


def surface(cmds, shader_type, name, mesh=None):
    shader = cmds.shadingNode(shader_type, asShader=True, name=name)
    group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}SG")
    cmds.connectAttr(f"{shader}.outColor", f"{group}.surfaceShader")
    if mesh:
        cmds.sets(mesh, edit=True, forceElement=group)
    return shader, group


def card(cmds, name, shader_type, shader_name, centre, *, curved=True):
    from maya.api import OpenMaya as om

    size = 1.8
    subdivisions = 18 if curved else 1
    mesh = cmds.polyPlane(name=name, width=size, height=size, axis=(0, 0, 1),
                          subdivisionsX=subdivisions, subdivisionsY=subdivisions,
                          constructionHistory=False)[0]
    shape = cmds.listRelatives(mesh, shapes=True, fullPath=True)[0]
    selection = om.MSelectionList()
    selection.add(shape)
    fn = om.MFnMesh(selection.getDagPath(0))
    points = fn.getPoints(om.MSpace.kObject)
    counts, vertex_ids = fn.getVertices()
    fn.setUVs([p.x / size + .5 for p in points], [p.y / size + .5 for p in points])
    fn.assignUVs(counts, vertex_ids)
    if curved:
        points = om.MPointArray([om.MPoint(p.x, p.y, -.18 * (p.x ** 2 + p.y ** 2)) for p in points])
        fn.setPoints(points, om.MSpace.kObject)
        cmds.polySoftEdge(mesh, angle=180, constructionHistory=False)
    x, y = centre
    cmds.move((x - WIDTH / 2) * .075, (HEIGHT / 2 - y) * .075, 0, mesh)
    shader, group = surface(cmds, shader_type, shader_name, mesh)
    cmds.setAttr(f"{shader}.color", *COLOR, type="float3")
    if shader_type == "phong":
        cmds.setAttr(f"{shader}.specularColor", .5, .5, .5, type="float3")
        cmds.setAttr(f"{shader}.cosinePower", 20)
    return mesh, shader, group


def source(cmds, plug):
    return cmds.connectionInfo(plug, sourceFromDestination=True)


def from_file(cmds, plug, expected):
    node = source(cmds, plug).split(".")[0]
    assert cmds.nodeType(node) == "file", (plug, node)
    actual = Path(cmds.getAttr(f"{node}.fileTextureName"))
    assert actual.resolve() == expected.resolve(), (plug, actual, expected)
    return node


def scene_graph(cmds):
    """Snapshot all node names and source/destination plugs, including set memberships."""
    edges = set()
    for node in cmds.ls(long=True):
        connections = cmds.listConnections(node, source=True, destination=False,
                                           plugs=True, connections=True) or []
        edges.update(zip(connections[::2], connections[1::2]))
    return set(cmds.ls()), edges


def render(root, camera, name, install, oiiotool):
    import numpy as np

    import cycles_render
    import silica_maya as silica
    from verify_cycles_final_frame import read

    path = root / f"{name}.exr"
    cycles_render.render_cycles_exr(str(path), width=WIDTH, height=HEIGHT, spp=12, camera=camera,
                                   exec_mode="vector", image_format="exr", install=install, export_aovs=False,
                                   export_light_groups=False, keep_exr=True, denoise_png=False,
                                   write_aov_previews=False, adaptive=False)
    state = silica._LAST_RENDER_STATE
    assert state["cycles"]["device"] == "CPU", state["cycles"]
    beauty = read(oiiotool, path, "R,G,B")
    assert beauty.shape == (HEIGHT, WIDTH, 3) and np.isfinite(beauty).all(), beauty.shape
    return beauty


def compare_beauty(before, after, target):
    """The converted shaders render exactly like the legacy ones. OpenPBR conversions of the coated legacy
    shaders (Phong, Blinn: reflectivity is the coat) are reported only: Arnold renders a legacy shader as a
    Standard Surface, and OpenPBR takes the base specular IOR relative to the coat IOR, in Arnold as in Cycles
    (cycles_materials.coat_specular_scale; verify_legacy_shaders_arnold.py reports the same difference)."""
    import numpy as np

    def crop(image, index, radius):
        x, y = CENTRES[index]
        return image[y - radius:y + radius, x - radius:x + radius]

    def difference(label, reference, converted, strict, limit=None):
        baseline = np.abs(reference).mean()
        assert baseline > .005, (label, "baseline rendered black", baseline)
        error = np.abs(converted - reference).mean() / baseline
        if strict:
            assert f"{error:.2%}" == "0.00%", (label, error)
        elif limit is not None:
            assert error <= limit, (label, error, limit)
        note = "" if strict else f" (OpenPBR coat, limit {limit:.2%})" if limit is not None else " (report only: OpenPBR coat)"
        print(f"  {label} beauty difference {error:.2%}{note}")

    for index, label in enumerate(("default Phong", "Blinn", "Lambert", "linear EXR Phong")):
        strict = target == "standardSurface" or label == "Lambert"
        difference(label, crop(before, index, 9), crop(after, index, 9), strict)
        if index < 3:
            difference(f"{label} highlight region", crop(before, index, 3), crop(after, index, 3), strict)

    # Sample both halves away from the mask seam and the edges of the card.
    mask_before, mask_after = crop(before, 4, 9), crop(after, 4, 9)
    standard = target == "standardSurface"
    difference("whole reflectivity mask card", mask_before, mask_after, standard)
    # The filtered mask is not exactly 0 next to the seam, so a trace of the OpenPBR coat shows (0.015 %).
    difference("reflectivity mask 0", mask_before[:, :6], mask_after[:, :6], standard, limit=0.001)
    difference("reflectivity mask 1", mask_before[:, -6:], mask_after[:, -6:], standard)
    difference("loose Lambert vs directly wired reference", crop(before, 5, 9), crop(after, 5, 9), True)


def verify(root, target):
    from maya import cmds

    import cycles_materials
    import cycles_render
    import silica_materials_convert as converter
    import silica_maya as silica

    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm")
    cmds.undoInfo(state=True)
    standard = target == "standardSurface"
    base_attr, specular_attr, coat_attr = ("base", "specular", "coat") if standard else (
        "baseWeight", "specularWeight", "coatWeight",
    )
    install = cycles_render.find_install()
    oiiotool = silica._find_tool("oiiotool")
    if install:
        assert oiiotool, "oiiotool is required to build and compare the EXRs"

    maps = root / "loose"
    maps.mkdir()
    loose_paint = tga(maps / "HB_D.tga", (92, 145, 220))
    loose_normal = tga(maps / "HB_N.tga", (128, 128, 255))
    loose_gloss = tga(maps / "HB_G.tga", (191, 191, 191))
    mask = tga(root / "T_HR_HERO_Tactical_MSK.tga", (0, 0, 0), (255, 255, 255))
    transparency = tga(root / "Transparency.tga", (10, 20, 30), (30, 50, 70))

    fixtures = (
        ("PhongCard", "phong", "DefaultPhong"), ("BlinnCard", "blinn", "DefaultBlinn"),
        ("LambertCard", "lambert", "DefaultLambert"), ("LinearCard", "phong", "LinearPhong"),
        ("MaskCard", "phong", "MaskPhong"), ("HB", "lambert", "ImportedLambert"),
    )
    cards = [card(cmds, *fixture, centre, curved=i != 5)
             for i, (fixture, centre) in enumerate(zip(fixtures, CENTRES))]
    phong, linear, masked, loose = (cards[i][1] for i in (0, 3, 4, 5))
    extra_group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="ExtraPhongSG")
    cmds.connectAttr(f"{phong}.outColor", f"{extra_group}.surfaceShader")

    if oiiotool:
        linear_exr = root / "LinearPaint.exr"
        color = ",".join(map(str, COLOR))
        subprocess.run([oiiotool, "--pattern", f"constant:color={color}", "16x16", "3", "-d", "float",
                        "-o", str(linear_exr)], check=True, capture_output=True)
        linear_file = file_texture(cmds, "OriginalLinear", linear_exr, "Raw")
        linear_space = cmds.getAttr(f"{linear_file}.colorSpace")
        assert linear_space in ("Raw", "Utility - Raw", "Non-Color"), linear_space
        cmds.connectAttr(f"{linear_file}.outColor", f"{linear}.color")

    mask_file = file_texture(cmds, "OriginalMask", mask, "Raw")
    cmds.connectAttr(f"{mask_file}.outColorR", f"{masked}.reflectivity")
    opacity_file = file_texture(cmds, "OriginalTransparency", transparency, "Raw")
    cmds.connectAttr(f"{opacity_file}.outColor", f"{masked}.transparency")
    # A coat of weight 1 with Maya's default black reflectedColor absorbs the base (MtoA's translation),
    # so the masked half would render black; a grey reflected colour as on the production FBX characters.
    cmds.setAttr(f"{masked}.reflectedColor", 0.8, 0.8, 0.8, type="double3")
    shared, shared_group = surface(cmds, "phong", "SharedPhong")
    shared_file = file_texture(cmds, "SharedColorAndMask", mask, "sRGB")
    shared_space = cmds.getAttr(f"{shared_file}.colorSpace")
    assert "srgb" in shared_space.lower(), shared_space
    cmds.connectAttr(f"{shared_file}.outColor", f"{shared}.color")
    cmds.connectAttr(f"{shared_file}.outColorR", f"{shared}.reflectivity")
    mean_shader, mean_group = surface(cmds, "lambert", "MeanLambert")
    rgb = cmds.createNode("multiplyDivide", name="MeanRGB")
    cmds.setAttr(f"{rgb}.input1", .25, .5, .75, type="float3")
    cmds.connectAttr(f"{rgb}.output", f"{mean_shader}.transparency")

    reference = root / "referenced.ma"
    reference.write_text(
        '//Maya ASCII 2027 scene\nrequires maya "2027";\n'
        'createNode phong -n "ReferencePhong";\n'
        'createNode shadingEngine -n "ReferencePhongSG";\n'
        'connectAttr "ReferencePhong.outColor" "ReferencePhongSG.surfaceShader";\n',
        encoding="utf-8",
    )
    cmds.file(str(reference), reference=True, namespace="LegacyReference")
    ref_shader = "LegacyReference:ReferencePhong"
    ref_group = "LegacyReference:ReferencePhongSG"
    assert cmds.referenceQuery(ref_shader, isNodeReferenced=True)

    camera, camera_shape = cmds.camera(name="LegacyConversionCamera", orthographic=True, orthographicWidth=7.2)
    cmds.setAttr(f"{camera_shape}.filmFit", 1)
    cmds.setAttr(f"{camera}.translateZ", 8)
    cmds.directionalLight(name="TestKey", intensity=2.0)
    globals_node = silica.ensure_globals_node()
    for attr, value in (("enableMotionBlur", False), ("enableDof", False), ("transparentBackground", True),
                        ("enableDenoise", False), ("samplingSeed", 17), ("lockSamplingPattern", True)):
        cmds.setAttr(f"{globals_node}.{attr}", value)

    if install:
        # Wire the loose colour and normal on the legacy Lambert for its beauty reference.
        direct = file_texture(cmds, "DirectHBReference", loose_paint, "sRGB")
        direct_normal = file_texture(cmds, "DirectHBNormal", loose_normal, "Raw")
        bump = cmds.createNode("bump2d", name="DirectHBBump")
        cmds.setAttr(f"{bump}.bumpInterp", 1)
        cmds.connectAttr(f"{direct}.outColor", f"{loose}.color")
        cmds.connectAttr(f"{direct_normal}.outAlpha", f"{bump}.bumpValue")
        cmds.connectAttr(f"{bump}.outNormal", f"{loose}.normalCamera")
        baseline = render(root, camera, "original", install, oiiotool)
        cmds.disconnectAttr(f"{direct}.outColor", f"{loose}.color")
        cmds.disconnectAttr(f"{bump}.outNormal", f"{loose}.normalCamera")
    cmds.select([mesh for mesh, _, _ in cards], replace=True)
    original_selection = cmds.ls(selection=True, long=True)
    before_graph = scene_graph(cmds)
    surface_sources = {group: source(cmds, f"{group}.surfaceShader") for group in cmds.ls(type="shadingEngine")}
    memberships = {group: cmds.sets(group, query=True) for _, _, group in cards}

    results = converter.convert_legacy_materials(target, "all", match_loose=True, extra_texture_folder=maps)
    assert results["converted"] == len(cards) + 2, results
    by_name = {entry["material"]: entry for entry in results["materials"]}
    converted = {old: entry["new_shader"] for old, entry in by_name.items() if entry["status"] == "converted"}
    assert by_name[ref_shader]["status"] == "skipped" and by_name[ref_shader]["reason"] == "referenced shader"
    assert source(cmds, f"{ref_group}.surfaceShader") == f"{ref_shader}.outColor"
    for old, group in ([(shader, group) for _, shader, group in cards]
                       + [(phong, extra_group), (shared, shared_group), (mean_shader, mean_group)]):
        new = converted[old]
        assert source(cmds, f"{group}.surfaceShader") == f"{new}.outColor", (group, new)
        assert cmds.nodeType(new) == target, new
        assert new == f"{old}_{'standard' if standard else 'openPBR'}", new
    assert cmds.ls(selection=True, long=True) == original_selection
    assert {group: cmds.sets(group, query=True) for group in memberships} == memberships
    assert math.isclose(cmds.getAttr(f"{converted[phong]}.specularRoughness"), .28355819, abs_tol=1e-6)
    for (_, shader, _), specular in zip(cards[:3], (1., .7, 0.), strict=True):
        new = converted[shader]
        assert math.isclose(cmds.getAttr(f"{new}.{specular_attr}"), specular, abs_tol=1e-6)
        assert math.isclose(cmds.getAttr(f"{new}.{base_attr}"), .8, abs_tol=1e-6)
        if specular:
            assert cmds.getAttr(f"{new}.specularColor")[0] == cmds.getAttr(f"{shader}.specularColor")[0]
            assert cmds.getAttr(f"{new}.coatColor")[0] == (0., 0., 0.)
            assert cmds.getAttr(f"{new}.specularIOR") == cmds.getAttr(f"{new}.coatIOR") == 3.

    if oiiotool:
        assert from_file(cmds, f"{converted[linear]}.baseColor", linear_exr) == linear_file
        assert cmds.getAttr(f"{linear_file}.colorSpace") == linear_space
    assert source(cmds, f"{converted[masked]}.{coat_attr}") == f"{mask_file}.outColorR"
    assert from_file(cmds, f"{converted[masked]}.{coat_attr}", mask) == mask_file
    assert from_file(cmds, f"{converted[shared]}.baseColor", mask) == shared_file
    data = from_file(cmds, f"{converted[shared]}.{coat_attr}", mask)
    assert data != shared_file
    assert cmds.getAttr(f"{data}.colorSpace") == cmds.getAttr(f"{mask_file}.colorSpace")
    assert cmds.getAttr(f"{shared_file}.colorSpace") == shared_space

    if standard:
        reverse, output = source(cmds, f"{converted[mean_shader]}.opacity").split(".")
        assert cmds.nodeType(reverse) == "reverse" and output == "output"
        assert source(cmds, f"{reverse}.input") == f"{rgb}.output"
        assert cmds.getAttr(f"{converted[mean_shader]}.opacity")[0] == (.75, .5, .25)
    else:
        opacity_src = source(cmds, f"{converted[mean_shader]}.geometryOpacity")
        mean, _, operations = converter.scalar_texture_source(cmds, opacity_src)
        assert operations == ("mean", "invert") and cmds.nodeType(mean) == "vectorProduct"
        assert math.isclose(cmds.getAttr(f"{mean}.outputX"), .5, abs_tol=1e-6)

    converted_loose = converted[loose]
    from_file(cmds, f"{converted_loose}.baseColor", loose_paint)
    new_bump = source(cmds, f"{converted_loose}.normalCamera").split(".")[0]
    assert cmds.nodeType(new_bump) == "bump2d" and cmds.getAttr(f"{new_bump}.bumpInterp") == 1
    from_file(cmds, f"{new_bump}.bumpValue", loose_normal)
    roughness_src = source(cmds, f"{converted_loose}.specularRoughness")
    reverse, attr, operations = converter.scalar_texture_source(cmds, roughness_src)
    assert cmds.nodeType(reverse) == "reverse" and operations == ("invert",)
    from_file(cmds, f"{reverse}.{attr}", loose_gloss)

    converted_graph = scene_graph(cmds)
    second = converter.convert_legacy_materials(target, "all", match_loose=True,
                                                extra_texture_folder=maps, print_lines=False)
    assert second["converted"] == 0, second
    assert scene_graph(cmds) == converted_graph

    cmds.undo()
    restored_nodes, restored_edges = scene_graph(cmds)
    before_nodes, before_edges = before_graph
    assert restored_nodes == before_nodes, (restored_nodes - before_nodes, before_nodes - restored_nodes)
    assert restored_edges == before_edges, (restored_edges - before_edges, before_edges - restored_edges)
    assert {group: source(cmds, f"{group}.surfaceShader") for group in surface_sources} == surface_sources
    cmds.redo()

    material = cycles_materials.read_material(cmds, converted_loose)
    assert material.textures["roughness"].scalar_operations == ("invert",), material.warnings
    material = cycles_materials.read_material(cmds, converted[masked])
    # standardSurface.opacity <- reverse is a native Cycles graph since texture networks batch B: mean(1 - rgb).
    operations = ("mean",) if standard else ("mean", "invert")
    assert material.textures["alpha"].scalar_operations == operations, (material.textures["alpha"], material.warnings)
    if install:
        compare_beauty(baseline, render(root, camera, "converted", install, oiiotool), target)
        print(f"PASS {target} conversion, undo, and CPU Cycles beauty")
    else:
        print(f"PASS {target} conversion and undo. SKIP CPU render because silica-cycles-render is unavailable.")
        if not oiiotool:
            print("SKIP linear EXR fixture because oiiotool is unavailable.")


if __name__ == "__main__":
    import maya.standalone

    with TemporaryDirectory(prefix="silica-materials-convert-") as directory:
        root = Path(directory)
        os.environ.setdefault("MAYA_APP_DIR", str(root / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            for target in ("standardSurface", "openPBRSurface"):
                folder = root / target
                folder.mkdir()
                verify(folder, target)
        finally:
            maya.standalone.uninitialize()
