"""Verify Maya file and place2dTexture settings against Arnold (mayapy).

One top-down scene: a grid of unit planes, each with its own openPBRSurface (specular and coat
off) and its own file. Colour cases drive baseColor from file.outColor. Scalar cases drive
geometryOpacity from the scalar plug and usually set baseColor white. A distant light shines straight down;
kick is direct-only and the Cycles driver uses --max-bounces 0, as verify_cycles_merge_paths does.

Textures (written into the run folder, 256x256, 8-bit, untagged so Raw is linear):
R a u ramp, G a v ramp, B a coarse 4x4 checker, A a radial ramp. An RGB-only copy feeds
alphaIsLuminance. UDIM tiles tex.1001.png and tex.1002.png differ in every channel. The ramps
make flips, rotations and offsets visible.

Each plane is measured as an 8x8 grid of 3x3 means, inset from the silhouette, per channel.
SILICA_ARNOLD_REFRESH=1 stores that grid under verify_cycles_texture_file in
tests/arnold_reference.json. Cycles must match per case (mean and max absolute difference).

The viewport network (read_material + author_networks on an in-memory material) must match the
network export_stage wrote for the same shading group: shader ids, constant inputs and
connections. Prim paths and node names are ignored. MayaUSD's Preview Surface is not part of
either side.

  mayapy tests/verify_cycles_texture_file.py [--device CPU|METAL] [--keep DIR]
  SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_texture_file.py [--keep DIR]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "tests"), str(PROJECT / "maya_scripts")]

import arnold_reference
from verify_cycles_final_frame import read

REFERENCE = Path(__file__).stem
TEX_SIZE = 256
COLS, ROWS = 7, 5
PLANE, GAP = 1.0, 0.25
PIXELS_PER_UNIT = 64
GRID_W = COLS * PLANE + (COLS - 1) * GAP
GRID_H = ROWS * PLANE + (ROWS - 1) * GAP
WIDTH = int(round(GRID_W * PIXELS_PER_UNIT))
HEIGHT = int(round(GRID_H * PIXELS_PER_UNIT))
PLANE_PX = int(round(PLANE * PIXELS_PER_UNIT))
GAP_PX = int(round(GAP * PIXELS_PER_UNIT))
PATCHES, PATCH, INSET = 8, 3, 8
SPP, ARNOLD_AA = 16, 4  # one distant light, direct only: 16 camera samples on each side
# Mean is over every patch channel; max is the worst channel of one patch. Measured 27 Nov 2026 (kick 7.5.4,
# 30 cases, CPU): worst mean 0.0014 (srgb_rgb), worst max 0.019 (srgb_rgb, the curve at the checker edges);
# a missed setting moved a case by 0.03-0.3. all_default: mean 0.0002, max 0.0055.
MEAN_ATOL = 0.005
MAX_ATOL = 0.03
DEFAULT_MEAN_ATOL = 0.002
DEFAULT_MAX_ATOL = 0.015
MIN_SPREAD = 0.005  # a missed texture is a flat colour; the ramps sit well above this

# file: authored on the file node. place: authored on place2dTexture (wired into the file the
# way Maya does). scalar: that plug drives geometryOpacity. outColor drives baseColor in
# colour-only cases and when color_and_scalar is set. texture: rgba (default), rgb, or udim.
# uv: scale the plane's 0..1 UVs about (0, 0).
CASES = (
    {"name": "color_gain", "file": {"colorGain": (0.5, 1.0, 0.25)}},
    {"name": "color_offset", "file": {"colorOffset": (0.2, 0.0, 0.1)}},
    {"name": "exposure", "file": {"exposure": 1.0}},
    {"name": "invert", "file": {"invert": True}},
    {"name": "alpha_gain_offset", "scalar": "outAlpha", "file": {"alphaGain": 0.5, "alphaOffset": 0.25}},
    {"name": "alpha_is_luminance", "scalar": "outAlpha", "texture": "rgb", "file": {"alphaIsLuminance": True}},
    # A file without alpha and alphaIsLuminance off: MtoA reads alpha 1, a flat plane (kick, 27 Nov 2026), not
    # the luminance Moldavite used before.
    {"name": "alpha_no_alpha", "scalar": "outAlpha", "texture": "rgb", "flat": True},
    {"name": "out_transparency", "scalar": "outTransparencyG", "file": {"alphaGain": 0.8}},
    {"name": "out_color_r", "scalar": "outColorR"},
    {"name": "out_color_g", "scalar": "outColorG"},
    {"name": "out_color_b", "scalar": "outColorB"},
    {"name": "default_color", "file": {"defaultColor": (1.0, 0.0, 1.0)}, "place": {"wrapU": False, "offsetU": 0.5}},
    {"name": "udim", "texture": "udim", "uv": (2.0, 1.0), "file": {"uvTilingMode": 3}},
    {"name": "srgb", "file": {"colorSpace": "sRGB"}},
    {"name": "repeat_uv", "place": {"repeatU": 2.0, "repeatV": 3.0}},
    {"name": "offset", "place": {"offsetU": 0.25, "offsetV": 0.1}},
    {"name": "rotate_uv", "place": {"rotateUV": 30.0}},
    {"name": "rotate_frame", "place": {"rotateFrame": 20.0}},
    {"name": "translate_frame", "place": {"translateFrameU": 0.1, "translateFrameV": 0.2}},
    {"name": "coverage", "place": {"coverageU": 0.5, "coverageV": 0.75}},
    {"name": "wrap_u", "place": {"wrapU": False, "repeatU": 2.0}},
    {"name": "mirror_u", "place": {"mirrorU": True, "repeatU": 2.0}},
    {"name": "mirror_v", "place": {"mirrorV": True, "repeatV": 2.0}},
    {"name": "stagger", "place": {"stagger": True, "repeatU": 2.0, "repeatV": 2.0}},
    # repeat 2 and offset 0.1 on both axes; colorGain 0.7 on every channel.
    {"name": "combined", "file": {"colorGain": (0.7, 0.7, 0.7), "invert": True},
     "place": {"repeatU": 2.0, "repeatV": 2.0, "offsetU": 0.1, "offsetV": 0.1, "rotateUV": 15.0, "mirrorU": True}},
    {"name": "all_default"},
    {"name": "srgb_rgb", "texture": "rgb", "file": {"colorSpace": "sRGB"}},
    # Maya 2027's own name for sRGB, as the FBX importer sets it, on an RGBA file (alpha association).
    {"name": "srgb_maya_name", "file": {"colorSpace": "sRGB Encoded Rec.709 (sRGB)"}},
    {"name": "color_and_alpha", "scalar": "outAlpha", "color_and_scalar": True},
    {"name": "alpha_is_luminance_gain", "scalar": "outAlpha", "texture": "rgb",
     "file": {"alphaIsLuminance": True, "colorGain": (0.5, 0.5, 0.5)}},
    {"name": "offset_repeat_wrap_off", "file": {"defaultColor": (1.0, 0.0, 1.0)},
     "place": {"offsetU": 0.5, "wrapU": False, "repeatU": 2.0}},
)
_PLACE_LINKS = (
    ("coverage", "coverage"), ("translateFrame", "translateFrame"), ("rotateFrame", "rotateFrame"),
    ("mirrorU", "mirrorU"), ("mirrorV", "mirrorV"), ("stagger", "stagger"),
    ("wrapU", "wrapU"), ("wrapV", "wrapV"), ("repeatUV", "repeatUV"), ("offset", "offset"),
    ("rotateUV", "rotateUV"), ("noiseUV", "noiseUV"),
    ("vertexUvOne", "vertexUvOne"), ("vertexUvTwo", "vertexUvTwo"),
    ("vertexUvThree", "vertexUvThree"), ("vertexCameraOne", "vertexCameraOne"),
    ("outUV", "uvCoord"),
)
_REQUIRED_LINKS = (
    ("coverage", "coverage"), ("translateFrame", "translateFrame"), ("rotateFrame", "rotateFrame"),
    ("mirrorU", "mirrorU"), ("mirrorV", "mirrorV"), ("stagger", "stagger"),
    ("wrapU", "wrapU"), ("wrapV", "wrapV"), ("repeatUV", "repeatUV"), ("offset", "offset"),
    ("rotateUV", "rotateUV"), ("outUV", "uvCoord"),
)


def _check_layout():
    assert len(CASES) <= COLS * ROWS, (len(CASES), COLS, ROWS)
    assert WIDTH == COLS * PLANE_PX + (COLS - 1) * GAP_PX, (WIDTH, PLANE_PX, GAP_PX)
    assert HEIGHT == ROWS * PLANE_PX + (ROWS - 1) * GAP_PX, (HEIGHT, PLANE_PX, GAP_PX)
    span = PLANE_PX - 2 * INSET - PATCH
    stops = [INSET + int(round(i * span / (PATCHES - 1))) for i in range(PATCHES)]
    assert stops[0] >= INSET and stops[-1] + PATCH <= PLANE_PX - INSET, stops
    assert all(b - a >= PATCH for a, b in zip(stops, stops[1:])), stops


def _u8(*channels: np.ndarray) -> bytes:
    stacked = np.stack([np.clip(np.rint(channel * 255.0), 0, 255) for channel in channels], axis=-1)
    return np.ascontiguousarray(stacked.astype(np.uint8)).tobytes()


def write_textures(root: Path) -> dict[str, Path]:
    """Linear 8-bit PNGs. write_png8 is top-down; v = 1 on the first row (Maya's bottom-up v)."""
    import silica_pipeline

    size = TEX_SIZE
    y, x = np.mgrid[0:size, 0:size]
    u = x / (size - 1)
    v = 1.0 - y / (size - 1)
    cell_x = (x * 4) // size
    cell_y = (y * 4) // size
    checker = ((cell_x + cell_y) % 2 == 0).astype(np.float64)
    radial = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2) / np.sqrt(0.5)
    radial = np.clip(radial, 0.0, 1.0)
    block = ((cell_x >= 2) ^ (cell_y >= 2)).astype(np.float64)

    ramp = root / "ramp.png"
    silica_pipeline.write_png8(ramp, _u8(u, v, checker, radial), size, size, alpha=True)
    rgb = root / "ramp-rgb.png"
    silica_pipeline.write_png8(rgb, _u8(u, v, checker), size, size, alpha=False)
    udim = root / "udim"
    silica_pipeline.write_png8(udim / "tex.1001.png", _u8(u, v, checker, radial), size, size, alpha=True)
    # Not a flip or repeat of 1001: the channels are swapped and B is a 2x2 block.
    silica_pipeline.write_png8(udim / "tex.1002.png", _u8(v, 1.0 - u, block, 1.0 - radial), size, size, alpha=True)
    return {"rgba": ramp, "rgb": rgb, "udim": udim / "tex.1001.png"}


def _input_space(cmds, preferred: str) -> str:
    """Maya's name for this input space. 'sRGB' and 'Raw' when the config lists them."""
    spaces = cmds.colorManagementPrefs(query=True, inputSpaceNames=True) or []
    if preferred not in ("sRGB", "Raw"):
        assert preferred in spaces, (preferred, spaces)
        return preferred
    choices = (("sRGB", "sRGB - Texture", "Utility - sRGB - Texture") if preferred == "sRGB"
               else ("Raw", "Utility - Raw", "Non-Color"))
    return next((name for name in choices if name in spaces), preferred)


def _set(cmds, node, attr, value):
    plug = f"{node}.{attr}"
    if isinstance(value, bool):
        cmds.setAttr(plug, value)
    elif isinstance(value, str):
        cmds.setAttr(plug, value, type="string")
    elif isinstance(value, tuple):
        cmds.setAttr(plug, *value, type="double3")
    else:
        cmds.setAttr(plug, value)


def _connect_place(cmds, place, file_node):
    linked = set()
    for src, dst in _PLACE_LINKS:
        if cmds.attributeQuery(src, node=place, exists=True) and cmds.attributeQuery(dst, node=file_node, exists=True):
            cmds.connectAttr(f"{place}.{src}", f"{file_node}.{dst}", force=True)
            linked.add((src, dst))
    for src, dst in (("outUvFilterSize", "uvFilterSize"), ("outUVFilterSize", "uvFilterSize")):
        if (src, dst) in linked:
            break
        if cmds.attributeQuery(src, node=place, exists=True) and cmds.attributeQuery(dst, node=file_node, exists=True):
            cmds.connectAttr(f"{place}.{src}", f"{file_node}.{dst}", force=True)
            break
    missing = [pair for pair in _REQUIRED_LINKS if pair not in linked]
    if missing:
        raise RuntimeError(f"{place} is not wired to {file_node}: {missing}")


def _set_has_alpha(cmds, node, has_alpha):
    plug = f"{node}.fileHasAlpha"
    if not cmds.attributeQuery("fileHasAlpha", node=node, exists=True):
        return
    try:
        if cmds.getAttr(plug, lock=True):
            cmds.setAttr(plug, lock=False)
        cmds.setAttr(plug, bool(has_alpha))
    except RuntimeError:
        pass


def _scale_uv(cmds, shape, su, sv):
    cmds.polyEditUV(f"{shape}.map[*]", pivotU=0, pivotV=0, scaleU=su, scaleV=sv)
    us = cmds.polyEditUV(f"{shape}.map[*]", query=True, uValue=True)
    vs = cmds.polyEditUV(f"{shape}.map[*]", query=True, vValue=True)
    assert us and vs and max(us) - min(us) > 1.5 and max(vs) - min(vs) > 0.9, (us, vs)


def build_scene(cmds, textures: dict[str, Path]):
    import mtoa.core

    cmds.file(new=True, force=True)
    cmds.upAxis(axis="y")
    cmds.currentUnit(linear="cm")
    cmds.colorManagementPrefs(edit=True, renderingSpaceName=arnold_reference.REFERENCE_RENDERING_SPACE)
    mtoa.core.createOptions()
    cmds.setAttr("defaultArnoldRenderOptions.lightLinking", 1)
    cmds.setAttr("defaultArnoldRenderOptions.shadowLinking", 2)

    cam, cam_shape = cmds.camera(name="Top", orthographic=True, orthographicWidth=GRID_W)
    cam, cam_shape = cmds.ls(cam, long=True)[0], cmds.ls(cam_shape, long=True)[0]
    cmds.setAttr(f"{cam_shape}.filmFit", 1)  # horizontal: orthographicWidth is the image width
    cmds.setAttr(f"{cam}.translateY", 10)
    cmds.setAttr(f"{cam}.rotateX", -90)  # image up is world -Z, as in verify_cycles_merge_paths

    light = cmds.directionalLight(name="Down", intensity=1)
    transform = cmds.listRelatives(light, parent=True, fullPath=True)[0]
    cmds.setAttr(f"{transform}.rotateX", -90)  # straight down, onto the planes' +Y
    light = cmds.ls(light, long=True)[0]
    cmds.setAttr(f"{light}.color", 1, 1, 1, type="double3")
    cmds.setAttr(f"{light}.aiAngle", 0)
    cmds.setAttr(f"{light}.aiCastShadows", False)  # nothing occludes a nadir light; avoids acne

    planes = []
    for index, case in enumerate(CASES):
        col, row = index % COLS, index // COLS
        name = case["name"]
        plane = cmds.polyPlane(name=name, width=PLANE, height=PLANE, subdivisionsX=1, subdivisionsY=1,
                               constructionHistory=False)[0]
        x = -GRID_W / 2 + PLANE / 2 + col * (PLANE + GAP)
        z = -GRID_H / 2 + PLANE / 2 + row * (PLANE + GAP)
        cmds.move(x, 0, z, plane)
        shape = cmds.listRelatives(plane, shapes=True, fullPath=True)[0]
        if "uv" in case:
            _scale_uv(cmds, shape, *case["uv"])

        shader = cmds.shadingNode("openPBRSurface", asShader=True, name=f"{name}Mat")
        group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}SG")
        cmds.connectAttr(f"{shader}.outColor", f"{group}.surfaceShader", force=True)
        cmds.setAttr(f"{shader}.specularWeight", 0)
        cmds.setAttr(f"{shader}.coatWeight", 0)  # openPBR's coat
        cmds.setAttr(f"{shader}.baseDiffuseRoughness", 0)
        cmds.sets(plane, edit=True, forceElement=group)

        kind = case.get("texture", "rgba")
        file_node = cmds.shadingNode("file", asTexture=True, isColorManaged=True, name=f"{name}File")
        place = cmds.shadingNode("place2dTexture", asUtility=True, name=f"{name}Place")
        for attr, value in case.get("place", {}).items():
            _set(cmds, place, attr, value)
        file_values = dict(case.get("file", {}))
        space = file_values.pop("colorSpace", "Raw")
        cmds.setAttr(f"{file_node}.fileTextureName", str(textures[kind]), type="string")
        cmds.setAttr(f"{file_node}.ignoreColorSpaceFileRules", True)
        cmds.setAttr(f"{file_node}.colorSpace", _input_space(cmds, space), type="string")
        for attr, value in file_values.items():
            _set(cmds, file_node, attr, value)
        _set_has_alpha(cmds, file_node, kind != "rgb")
        _connect_place(cmds, place, file_node)
        if "scalar" in case:
            # geometryOpacity takes a texture in Moldavite (baseWeight is a constant there); it lands in the
            # premultiplied colour over the black background in both renderers (Arnold's beauty EXR is RGB).
            cmds.connectAttr(f"{file_node}.{case['scalar']}", f"{shader}.geometryOpacity", force=True)
        if "scalar" not in case or case.get("color_and_scalar"):
            cmds.setAttr(f"{shader}.baseWeight", 1)
            cmds.connectAttr(f"{file_node}.outColor", f"{shader}.baseColor", force=True)
        else:
            cmds.setAttr(f"{shader}.baseColor", 1, 1, 1, type="double3")
        planes.append({"name": name, "shader": shader, "sg": group, "col": col, "row": row})
    cmds.select(clear=True)
    return cam_shape, planes


def _stops(origin: int) -> list[int]:
    span = PLANE_PX - 2 * INSET - PATCH
    return [origin + INSET + int(round(i * span / (PATCHES - 1))) for i in range(PATCHES)]


def _origin(col: int, row: int) -> tuple[int, int]:
    """Top-left pixel of a plane. Row 0 is world -Z, which is the top of the image."""
    return col * (PLANE_PX + GAP_PX), row * (PLANE_PX + GAP_PX)


def measure(oiiotool, exr) -> dict[str, list]:
    rgb = read(oiiotool, exr, "R,G,B")
    assert rgb.shape == (HEIGHT, WIDTH, 3), (exr, rgb.shape)
    grids = {}
    for index, case in enumerate(CASES):
        col, row = index % COLS, index // COLS
        x0, y0 = _origin(col, row)
        grid = []
        for y in _stops(y0):
            line = []
            for x in _stops(x0):
                window = rgb[y:y + PATCH, x:x + PATCH]
                assert window.shape == (PATCH, PATCH, 3), (case["name"], window.shape, x, y)
                line.append([float(channel) for channel in window.mean(axis=(0, 1))])
            grid.append(line)
        assert np.isfinite(grid).all(), case["name"]
        grids[case["name"]] = grid
    return grids


def check_metrics(actual, reference):
    failures = []
    for case in CASES:
        name = case["name"]
        got = np.asarray(actual[name], dtype=np.float64)
        expected = np.asarray(reference[name], dtype=np.float64)
        assert got.shape == expected.shape == (PATCHES, PATCHES, 3), (name, got.shape, expected.shape)
        diff = np.abs(got - expected)
        mean, maximum = float(diff.mean()), float(diff.max())
        mean_tol, max_tol = ((DEFAULT_MEAN_ATOL, DEFAULT_MAX_ATOL) if name == "all_default"
                             else (MEAN_ATOL, MAX_ATOL))
        print(f"{name}: mean abs {mean:.5f} max abs {maximum:.5f}")
        if mean > mean_tol or maximum > max_tol:
            failures.append(f"{name} mean {mean:.5f} (tol {mean_tol}) max {maximum:.5f} (tol {max_tol})")
        for label, grid in (("Cycles", got), ("Arnold", expected)):
            spread = float(grid.std())
            if spread < MIN_SPREAD and not case.get("flat"):
                failures.append(f"{name} {label} is flat (std {spread:.5f})")
    if failures:
        raise AssertionError("file / place2dTexture differs from Arnold: " + "; ".join(failures))


def _freeze(value):
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, float)):
        return round(float(value), 6)
    type_name = type(value).__name__
    if type_name == "AssetPath":
        return str(value.path)
    try:
        return tuple(_freeze(item) for item in value)
    except TypeError:
        return str(value)


def _connectable_path(source):
    if hasattr(source, "GetPath"):
        return source.GetPath()
    return source.GetPrim().GetPath()


def _cycles_network(prim):
    """Shader ids, constant inputs and connections reachable from the cycles material outputs.

    Node names and prim paths are dropped. Preview Surface lives on the universal surface
    output and is not walked."""
    from pxr import UsdShade

    stage = prim.GetStage()
    material = UsdShade.Material(prim)
    outputs = []
    for output in material.GetOutputs():
        name = output.GetAttr().GetName()
        if name.startswith("outputs:"):
            name = name[len("outputs:"):]
        if "cycles" not in name.split(":"):
            continue
        sources = output.GetConnectedSources()[0]
        if sources:
            outputs.append((name, sources[0]))
    if not outputs:
        raise AssertionError(f"{prim.GetPath()} has no cycles material output")

    shaders = {}

    def walk(connectable):
        path = _connectable_path(connectable)
        if path in shaders:
            return
        shader = UsdShade.Shader.Get(stage, path)
        if not shader:
            raise AssertionError(f"{path} is connected into the cycles network but is not a shader")
        consts, links = [], []
        for inp in shader.GetInputs():
            sources = inp.GetConnectedSources()[0]
            if sources:
                for src in sources:
                    links.append((str(inp.GetBaseName()), _connectable_path(src.source), str(src.sourceName)))
            else:
                consts.append((str(inp.GetBaseName()), _freeze(inp.Get())))
        shaders[path] = (str(shader.GetIdAttr().Get()), tuple(sorted(consts)), links)
        for src_path in {src for _name, src, _output in links}:
            if src_path not in shaders:
                walk(UsdShade.ConnectableAPI(stage.GetPrimAtPath(src_path)))

    for _name, info in outputs:
        walk(info.source)

    color = {path: (node_id, consts) for path, (node_id, consts, _links) in shaders.items()}
    for _ in range(len(shaders) + 1):
        refined = {}
        for path, (node_id, consts, links) in shaders.items():
            wired = tuple(sorted((inp, color[src], out) for inp, src, out in links))
            refined[path] = (node_id, consts, wired)
        order = sorted(set(refined.values()), key=repr)
        rank = {value: index for index, value in enumerate(order)}
        color = {path: rank[refined[path]] for path in shaders}
    signature = tuple(sorted(
        (node_id, consts, tuple(sorted((inp, color[src], out) for inp, src, out in links)))
        for node_id, consts, links in shaders.values()
    ))
    output_sig = tuple(sorted(
        (name, color[_connectable_path(info.source)], str(info.sourceName)) for name, info in outputs
    ))
    return signature, output_sig


def _format_network(signature) -> list[str]:
    nodes, outputs = signature
    lines = [f"output {name} -> class {rank} .{socket}" for name, rank, socket in outputs]
    for node_id, consts, links in nodes:
        values = ", ".join(f"{key}={value!r}" for key, value in consts)
        wires = ", ".join(f"{dst} <- class {src} .{out}" for dst, src, out in links)
        lines.append(f"{node_id} [{values}] ({wires})")
    return lines


def check_viewport_parity(cmds, stage_path, planes):
    """The viewport authors each material the way push_materials does, then matches export_stage."""
    import difflib

    from pxr import Usd, UsdShade

    import cycles_materials

    exported = Usd.Stage.Open(str(stage_path))
    for plane in planes:
        name = cycles_materials.usd_name(plane["sg"])
        material = cycles_materials.read_material(cmds, plane["shader"])
        if material is None:
            raise AssertionError(f"{plane['name']}: read_material returned nothing")
        scratch = Usd.Stage.CreateInMemory()
        prim = UsdShade.Material.Define(scratch, f"/{name}").GetPrim()
        cycles_materials.author_networks(scratch, {prim.GetName(): material}, prims=[prim])
        matches = [item for item in exported.Traverse() if item.IsA(UsdShade.Material) and item.GetName() == name]
        if len(matches) != 1:
            raise AssertionError(f"{plane['name']}: expected one material {name}, "
                                 f"found {[str(p.GetPath()) for p in matches]}")
        viewport_net = _cycles_network(prim)
        export_net = _cycles_network(matches[0])
        if viewport_net != export_net:
            diff = difflib.unified_diff(_format_network(export_net), _format_network(viewport_net),
                                        fromfile="export_stage", tofile="viewport", lineterm="")
            text = "\n".join(list(diff)[:80])
            raise AssertionError(f"{plane['name']}: viewport network differs from export_stage\n{text}")
    print(f"PASS viewport Cycles networks match export_stage ({len(planes)} materials)")


def verify(cmds, root, args):
    import cycles_render
    import silica_maya

    _check_layout()
    oiiotool = args.oiiotool or silica_maya._find_tool("oiiotool")
    assert oiiotool, "oiiotool not found"
    install = cycles_render.require_install()
    refresh = arnold_reference.refresh_requested()
    reference = {} if refresh else arnold_reference.load(REFERENCE, required_cases=tuple(c["name"] for c in CASES))
    textures = write_textures(root)
    camera_shape, planes = build_scene(cmds, textures)
    stage = root / "cycles.usda"
    report = cycles_render.export_stage(cmds, stage, camera=camera_shape, width=WIDTH, height=HEIGHT, spp=SPP)
    check_viewport_parity(cmds, stage, planes)

    if refresh:
        arnold_exr = arnold_reference.export_and_render_ass(
            cmds, camera_shape, root, width=WIDTH, height=HEIGHT, aa=ARNOLD_AA, kick=args.kick,
            diffuse_depth=0, specular_depth=0, transmission_depth=0, total_depth=1,
            light_links=cmds.getAttr("defaultArnoldRenderOptions.lightLinking"),
            shadow_links=cmds.getAttr("defaultArnoldRenderOptions.shadowLinking"))
        reference = measure(oiiotool, arnold_exr)
        # Keep the kick even when the starting tolerances are still tight: the compare below prints
        # every case, and the next run (without SILICA_ARNOLD_REFRESH) reads this file.
        flat_ok = {case["name"] for case in CASES if case.get("flat")}
        flat = [name for name, grid in reference.items()
                if float(np.asarray(grid).std()) < MIN_SPREAD and name not in flat_ok]
        if flat:
            raise AssertionError(f"Arnold planes are flat, not stored: {flat}")
        meta = arnold_reference.refresh_metadata(REFERENCE, args.kick, cmds, date.today().isoformat())
        arnold_reference.store(REFERENCE, reference, {**meta, "width": WIDTH, "height": HEIGHT, "aa": ARNOLD_AA,
                                                     "spp": SPP, "patches": PATCHES, "patch_pixels": PATCH})

    exr = root / f"cycles-{args.device.lower()}.exr"
    command = [str(install.driver), "--input", str(stage), "--camera", report["camera"], "--device", args.device,
               "--width", str(WIDTH), "--height", str(HEIGHT), "--samples", str(SPP),
               "--max-bounces", "0", "--diffuse-bounces", "0", "--glossy-bounces", "0",
               "--transmission-bounces", "0", "--adaptive-threshold", "0",
               "--output", f"beauty={exr}"]
    with exr.with_suffix(".log").open("w") as log:
        subprocess.run(command, env=install.env(), stdout=log, stderr=subprocess.STDOUT, check=True)
    check_metrics(measure(oiiotool, exr), reference)
    print(f"PASS file and place2dTexture patch colours vs Arnold ({args.device}, {len(CASES)} planes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK",
                                                        "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    parser.add_argument("--device", choices=("CPU", "METAL"), default="CPU")
    parser.add_argument("--keep", type=Path, help="retain stages, images and logs in this directory")
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != __file__])

    import maya.standalone

    with TemporaryDirectory(prefix="silica-texture-file-") as scratch:
        root = (args.keep or Path(scratch)).resolve()
        root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MAYA_APP_DIR", str(Path(scratch) / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            from maya import cmds

            cmds.loadPlugin("mayaUsdPlugin", quiet=True)
            cmds.loadPlugin("mtoa", quiet=True)
            verify(cmds, root, args)
        finally:
            maya.standalone.uninitialize()


if __name__ == "__main__":
    main()
