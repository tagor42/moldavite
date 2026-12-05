"""Verify Maya ramp, checker, grid, bump networks and procedural bakes against Arnold (mayapy).

One top-down scene, built like verify_cycles_texture_file: a grid of unit planes, each with its own
openPBRSurface (specular and coat off) and its own network. Colour cases drive baseColor; scalar cases
drive geometryOpacity with a white base; normal cases drive normalCamera with a white base. One distant
light shines at an angle, so a tilted normal changes the shading; kick is direct-only and the Cycles
driver uses --max-bounces 0.

Every case has a non-default setting that moves the result when it is ignored: ramp types,
interpolation none and smooth, a textured entry colour, a stretched place2dTexture, colour balance,
checker contrast with repeat, grid widths, bump2d heights (bumpDepth 4) from a 16-bit file, a bump
chain over a tangent normal map, aiNormalMap strength and invertY, aiBump2d, and the bakes (noise, and
fractal on repeat (4, 1)). Noise outColorG and outColorB also drive bump2d. Each of those noises is
balanced so the driven channel is the constant 0.5: Arnold's bump is flat, and a wrong-channel read is
bumpy. The colour bakes are also compared with Maya's own colorAtPoint at pixel centres,
which proves their orientation and linear values without Arnold.

Each plane is measured as an 8x8 grid of 3x3 means, inset from the silhouette, per channel.
SILICA_ARNOLD_REFRESH=1 stores that grid under verify_cycles_texture_procedural in
tests/arnold_reference.json. Cycles must match per case (mean and max absolute difference).

The viewport network (read_material + author_networks) must match the network export_stage wrote for
the same shading group (verify_cycles_texture_file.check_viewport_parity).

  mayapy tests/verify_cycles_texture_procedural.py [--device CPU|METAL] [--keep DIR]
  SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_texture_procedural.py [--keep DIR]
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
import zlib
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "tests"), str(PROJECT / "maya_scripts")]

import arnold_reference
from verify_cycles_final_frame import read
from verify_cycles_texture_file import _connect_place, _input_space, _set, check_viewport_parity

REFERENCE = Path(__file__).stem
TEX_SIZE = 256
COLS, ROWS = 6, 5  # 26 cases
PLANE, GAP = 1.0, 0.25
PIXELS_PER_UNIT = 64
GRID_W = COLS * PLANE + (COLS - 1) * GAP
GRID_H = ROWS * PLANE + (ROWS - 1) * GAP
WIDTH = int(round(GRID_W * PIXELS_PER_UNIT))
HEIGHT = int(round(GRID_H * PIXELS_PER_UNIT))
PLANE_PX = int(round(PLANE * PIXELS_PER_UNIT))
GAP_PX = int(round(GAP * PIXELS_PER_UNIT))
PATCHES, PATCH, INSET = 8, 3, 8
SPP, ARNOLD_AA = 16, 4
BAKE_PX = 64
# Measured 27 Nov 2026 (kick 7.5.4): ramp types, interpolations, placement, checker and grid within mean 0.0008
# and max 0.0025 (patch centres; the pattern filters are not reproduced).
MEAN_ATOL = 0.005
MAX_ATOL = 0.03
# Heights: the pattern matches Arnold's bump2d (correlation 0.999) but Cycles' bump node tilts about 8 % more
# (bump_height mean 0.165 Arnold, 0.178 Cycles): Cycles samples the height at dP offsets, Arnold at its own.
NORMAL_MEAN_ATOL = 0.02
NORMAL_MAX_ATOL = 0.05
# Bakes: MtoA renders noise with its own MayaNoise shader (and its own fractal), which does not reproduce Maya's
# pattern (patch correlation 0.13 and 0.0), so only the plane's mean level is compared; orientation and values
# are proven against Maya's own colorAtPoint (check_bakes).
BAKE_MEAN_ATOL = 0.03
BAKE_MAX_ATOL = None
MIN_SPREAD = 0.005
BAKE_SAMPLE_ATOL = 1.0 / 255.0 + 1e-4  # 8-bit rounding of a linear value

RGB_ENTRIES = ((0.0, (0.9, 0.1, 0.1)), (0.4, (0.1, 0.9, 0.1)), (1.0, (0.1, 0.1, 0.9)))
BW_ENTRIES = ((0.15, (0.9, 0.9, 0.9)), (0.85, (0.1, 0.1, 0.1)))

# kind: ramp, checker, grid, bump (bump2d height), chain (bump2d height over a tangent bump2d),
# ai_normal (aiNormalMap), ai_bump (aiBump2d), bake (a Maya procedural Moldavite samples),
# bake_height (one channel of a baked procedural into bump2d).
# node: attributes on the pattern / bump node. place: on place2dTexture. entries: ramp colorEntryList.
# scalar: that output drives geometryOpacity. textured: ramp entry 1 takes paint.outColor.
# noise: colorGain / colorOffset on the baked noise. flat: a uniform plane may be stored and compared.
CASES = (
    {"name": "ramp_v_linear", "kind": "ramp", "node": {"type": 0, "interpolation": 1}},
    {"name": "ramp_u", "kind": "ramp", "node": {"type": 1, "interpolation": 1}},
    {"name": "ramp_diagonal", "kind": "ramp", "node": {"type": 2, "interpolation": 1}},
    {"name": "ramp_radial", "kind": "ramp", "node": {"type": 3, "interpolation": 1}},
    {"name": "ramp_circular", "kind": "ramp", "node": {"type": 4, "interpolation": 1}},
    {"name": "ramp_box", "kind": "ramp", "node": {"type": 5, "interpolation": 1}},
    {"name": "ramp_none", "kind": "ramp", "node": {"type": 0, "interpolation": 0}, "entries": BW_ENTRIES},
    # MEASURE: smooth is 3f^2 - 2f^3 between entries; MtoA may map it to Arnold's own smooth curve.
    {"name": "ramp_smooth", "kind": "ramp", "node": {"type": 0, "interpolation": 4}, "entries": BW_ENTRIES},
    {"name": "ramp_textured_entry", "kind": "ramp", "node": {"type": 1, "interpolation": 1}, "textured": True},
    {"name": "ramp_place", "kind": "ramp", "node": {"type": 0, "interpolation": 1},
     "place": {"repeatU": 2.0, "repeatV": 1.0, "rotateUV": 30.0}},
    {"name": "ramp_balance", "kind": "ramp", "node": {"type": 1, "colorGain": (0.5, 1.0, 0.25),
                                                      "colorOffset": (0.1, 0.0, 0.0), "invert": True}},
    # MtoA links ramp_rgb into the float input; Arnold reads its R (kick, 27 Nov 2026).
    {"name": "ramp_alpha", "kind": "ramp", "node": {"type": 1}, "scalar": "outAlpha"},
    # MEASURE: color1 on the even cells (floor(2u) + floor(2v)), as Maya's mayaChecker fragment.
    {"name": "checker_contrast", "kind": "checker",
     "node": {"color1": (0.9, 0.5, 0.1), "color2": (0.1, 0.2, 0.8), "contrast": 0.5},
     "place": {"repeatU": 2.0, "repeatV": 3.0}},
    # MEASURE: lines centred on the tile edges, uWidth / 2 on each side (mayaGridComputeContrast).
    {"name": "grid_width", "kind": "grid",
     "node": {"fillerColor": (0.2, 0.5, 0.8), "lineColor": (0.9, 0.1, 0.1), "uWidth": 0.2, "vWidth": 0.1}},
    # MEASURE: Cycles bump distance = bumpDepth, strength 1 (Arnold bump2d bump_height = bumpDepth).
    {"name": "bump_height", "kind": "bump", "node": {"bumpDepth": 4.0}},
    {"name": "bump_chain", "kind": "chain", "node": {"bumpDepth": 4.0}},
    # MEASURE (audit item 13): a tangent-space bump2d alone (bumpInterp 1) on the tangent normal map, at depth
    # +0.5 and -0.5. Decides whether a negative depth inverts the perturbation (Moldavite passed abs(depth)).
    {"name": "tangent_positive", "kind": "tangent", "node": {"bumpDepth": 0.5}},
    {"name": "tangent_negative", "kind": "tangent", "node": {"bumpDepth": -0.5}},
    {"name": "ai_normal_map", "kind": "ai_normal", "node": {"strength": 0.5}},
    # MEASURE: invertY flips the signed green channel before Cycles' tangent normal map.
    {"name": "ai_normal_map_invert", "kind": "ai_normal", "node": {"invertY": True}},
    {"name": "ai_bump2d", "kind": "ai_bump", "node": {"bumpHeight": 4.0}},
    {"name": "baked_noise", "kind": "bake", "texture": "noise"},
    {"name": "baked_fractal", "kind": "bake", "texture": "fractal", "place": {"repeatU": 4.0, "repeatV": 1.0}},
    # MEASURE: colorGain (1, 0, 1) and colorOffset (0, 0.5, 0) make noise.outColorG the constant 0.5.
    # That plug drives bump2d (bumpInterp 0, bumpDepth 2). Arnold's bump is flat; a wrong-channel read
    # is bumpy. MtoA's MayaNoise pattern differs from Maya's noise, so the constant channel is the test.
    {"name": "baked_height_g", "kind": "bake_height", "channel": "outColorG", "flat": True,
     "noise": {"colorGain": (1.0, 0.0, 1.0), "colorOffset": (0.0, 0.5, 0.0)},
     "node": {"bumpDepth": 2.0}},
    # MEASURE: colorGain (1, 1, 0) and colorOffset (0, 0, 0.5) make noise.outColorB the constant 0.5.
    {"name": "baked_height_b", "kind": "bake_height", "channel": "outColorB", "flat": True,
     "noise": {"colorGain": (1.0, 1.0, 0.0), "colorOffset": (0.0, 0.0, 0.5)},
     "node": {"bumpDepth": 2.0}},
    # Maya's UI default ramp: the create callback adds red/green/blue at 0/0.5/1 (a ramp created in batch mode has
    # no entries at all; Moldavite then bakes it).
    {"name": "ramp_default", "kind": "ramp", "entries": ((0.0, (1.0, 0.0, 0.0)), (0.5, (0.0, 1.0, 0.0)), (1.0, (0.0, 0.0, 1.0)))},
)
_NORMAL_KINDS = {"bump", "chain", "tangent", "ai_normal", "ai_bump", "bake_height"}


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


def _write_png16(path: Path, rgb: np.ndarray) -> None:
    """Top-down 16-bit RGB PNG (8-bit heights quantise the bump gradient into steps)."""
    height, width, _ = rgb.shape
    samples = np.clip(np.rint(rgb * 65535.0), 0, 65535).astype(">u2")
    rows = b"".join(b"\0" + row.tobytes() for row in samples)

    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(data, zlib.crc32(name)))

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 16, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b""))


def write_textures(root: Path) -> dict[str, Path]:
    """Linear PNGs; row 0 is v = 1 (Maya's bottom-up v)."""
    import silica_pipeline

    size = TEX_SIZE
    y, x = np.mgrid[0:size, 0:size]
    u = (x + 0.5) / size
    v = 1.0 - (y + 0.5) / size
    # Height: a gentle bump in u and v (bumpDepth 4 tilts the normal by up to ~40 degrees on a unit plane).
    height = 0.5 + 0.03 * (np.sin(2 * np.pi * u) + np.cos(2 * np.pi * v))
    _write_png16(root / "height.png", np.repeat(height[:, :, None], 3, axis=2))
    # Tangent-space normal map: tilts along u and v (green up, OpenGL convention, as Maya and Arnold).
    n = np.stack([0.35 * np.sin(2 * np.pi * v), 0.25 * np.sin(2 * np.pi * u), np.ones_like(u)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    silica_pipeline.write_png8(root / "normal.png", _u8(*(n[..., i] * 0.5 + 0.5 for i in range(3))), size, size)
    silica_pipeline.write_png8(root / "paint.png", _u8(u, v, np.full_like(u, 0.5)), size, size)
    return {"height": root / "height.png", "normal": root / "normal.png", "paint": root / "paint.png"}


def _file(cmds, name, path, **attrs):
    file_node = cmds.shadingNode("file", asTexture=True, isColorManaged=True, name=name)
    place = cmds.shadingNode("place2dTexture", asUtility=True, name=f"{name}Place")
    cmds.setAttr(f"{file_node}.fileTextureName", str(path), type="string")
    cmds.setAttr(f"{file_node}.ignoreColorSpaceFileRules", True)
    cmds.setAttr(f"{file_node}.colorSpace", _input_space(cmds, "Raw"), type="string")
    for attr, value in attrs.items():
        _set(cmds, file_node, attr, value)
    _connect_place(cmds, place, file_node)
    return file_node


def _place(cmds, name, texture, values):
    place = cmds.shadingNode("place2dTexture", asUtility=True, name=f"{name}Place")
    for attr, value in values.items():
        _set(cmds, place, attr, value)
    cmds.connectAttr(f"{place}.outUV", f"{texture}.uvCoord", force=True)
    for output in ("outUvFilterSize", "outUVFilterSize"):
        if cmds.attributeQuery(output, node=place, exists=True):
            cmds.connectAttr(f"{place}.{output}", f"{texture}.uvFilterSize", force=True)
            break


def _ramp_entries(cmds, ramp, entries):
    for index in cmds.getAttr(f"{ramp}.colorEntryList", multiIndices=True) or []:
        cmds.removeMultiInstance(f"{ramp}.colorEntryList[{index}]", b=True)
    for index, (position, color) in enumerate(entries):
        cmds.setAttr(f"{ramp}.colorEntryList[{index}].position", position)
        cmds.setAttr(f"{ramp}.colorEntryList[{index}].color", *color, type="double3")


def _pattern(cmds, case, textures):
    name, kind = case["name"], case["kind"]
    maya_type = case.get("texture", kind)
    node = cmds.shadingNode(maya_type, asTexture=True, name=f"{name}Tex")
    _place(cmds, name, node, case.get("place", {}))
    if kind == "ramp" and case.get("entries", RGB_ENTRIES) is not None:
        _ramp_entries(cmds, node, case.get("entries", RGB_ENTRIES))
    for attr, value in case.get("node", {}).items():
        _set(cmds, node, attr, value)
    if case.get("textured"):
        paint = _file(cmds, f"{name}Paint", textures["paint"])
        cmds.connectAttr(f"{paint}.outColor", f"{node}.colorEntryList[1].color", force=True)
    return node


def _normal(cmds, case, textures):
    """The normalCamera source plug of a normal case."""
    name, kind, values = case["name"], case["kind"], case.get("node", {})
    if kind == "bake_height":
        # Maya noise bakes. bumpValue is this noise channel (outColorG or outColorB).
        # colorGain and colorOffset are on the noise, so the driven channel can be constant.
        noise = cmds.shadingNode("noise", asTexture=True, name=f"{name}Noise")
        _place(cmds, name, noise, {})
        for attr, value in case.get("noise", {}).items():
            _set(cmds, noise, attr, value)
        node = cmds.shadingNode("bump2d", asUtility=True, name=f"{name}Bump")
        cmds.setAttr(f"{node}.bumpInterp", 0)
        cmds.connectAttr(f"{noise}.{case['channel']}", f"{node}.bumpValue", force=True)
        output = "outNormal"
    elif kind == "tangent":
        # A tangent-space bump2d alone, as Maya's UI wires a normal map: file.outAlpha -> bumpValue.
        image = _file(cmds, f"{name}Normal", textures["normal"])
        node = cmds.shadingNode("bump2d", asUtility=True, name=f"{name}Tangent")
        cmds.setAttr(f"{node}.bumpInterp", 1)
        cmds.connectAttr(f"{image}.outAlpha", f"{node}.bumpValue", force=True)
        output = "outNormal"
    elif kind == "ai_normal":
        image = _file(cmds, f"{name}Normal", textures["normal"])
        node = cmds.shadingNode("aiNormalMap", asUtility=True, name=f"{name}NormalMap")
        cmds.connectAttr(f"{image}.outColor", f"{node}.input", force=True)
        output = "outValue"
    elif kind == "ai_bump":
        image = _file(cmds, f"{name}Height", textures["height"], alphaIsLuminance=True)
        node = cmds.shadingNode("aiBump2d", asUtility=True, name=f"{name}Bump")
        cmds.connectAttr(f"{image}.outAlpha", f"{node}.bumpMap", force=True)
        output = "outValue"
    else:
        image = _file(cmds, f"{name}Height", textures["height"], alphaIsLuminance=True)
        node = cmds.shadingNode("bump2d", asUtility=True, name=f"{name}Bump")
        cmds.setAttr(f"{node}.bumpInterp", 0)
        cmds.connectAttr(f"{image}.outAlpha", f"{node}.bumpValue", force=True)
        output = "outNormal"
        if kind == "chain":
            normal = _file(cmds, f"{name}Normal", textures["normal"])
            tangent = cmds.shadingNode("bump2d", asUtility=True, name=f"{name}Tangent")
            cmds.setAttr(f"{tangent}.bumpInterp", 1)
            cmds.connectAttr(f"{normal}.outAlpha", f"{tangent}.bumpValue", force=True)
            cmds.connectAttr(f"{tangent}.outNormal", f"{node}.normalCamera", force=True)
    for attr, value in values.items():
        _set(cmds, node, attr, value)
    return f"{node}.{output}"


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
    cmds.setAttr(f"{cam_shape}.filmFit", 1)
    cmds.setAttr(f"{cam}.translateY", 10)
    cmds.setAttr(f"{cam}.rotateX", -90)

    light = cmds.directionalLight(name="Key", intensity=1)
    transform = cmds.listRelatives(light, parent=True, fullPath=True)[0]
    # 50 degrees from straight down, from a corner: tilts along both plane axes change the shading.
    cmds.setAttr(f"{transform}.rotateX", -40)
    cmds.setAttr(f"{transform}.rotateY", 35)
    light = cmds.ls(light, long=True)[0]
    cmds.setAttr(f"{light}.color", 1, 1, 1, type="double3")
    cmds.setAttr(f"{light}.aiAngle", 0)
    cmds.setAttr(f"{light}.aiCastShadows", False)

    planes = []
    for index, case in enumerate(CASES):
        col, row = index % COLS, index // COLS
        name = case["name"]
        plane = cmds.polyPlane(name=name, width=PLANE, height=PLANE, subdivisionsX=1, subdivisionsY=1,
                               constructionHistory=False)[0]
        x = -GRID_W / 2 + PLANE / 2 + col * (PLANE + GAP)
        z = -GRID_H / 2 + PLANE / 2 + row * (PLANE + GAP)
        cmds.move(x, 0, z, plane)

        shader = cmds.shadingNode("openPBRSurface", asShader=True, name=f"{name}Mat")
        group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}SG")
        cmds.connectAttr(f"{shader}.outColor", f"{group}.surfaceShader", force=True)
        cmds.setAttr(f"{shader}.specularWeight", 0)
        cmds.setAttr(f"{shader}.coatWeight", 0)
        cmds.setAttr(f"{shader}.baseDiffuseRoughness", 0)
        cmds.setAttr(f"{shader}.baseWeight", 1)
        cmds.sets(plane, edit=True, forceElement=group)

        texture = None
        if case["kind"] in _NORMAL_KINDS:
            cmds.setAttr(f"{shader}.baseColor", 1, 1, 1, type="double3")
            cmds.connectAttr(_normal(cmds, case, textures), f"{shader}.normalCamera", force=True)
        else:
            texture = _pattern(cmds, case, textures)
            if "scalar" in case:
                cmds.setAttr(f"{shader}.baseColor", 1, 1, 1, type="double3")
                cmds.connectAttr(f"{texture}.{case['scalar']}", f"{shader}.geometryOpacity", force=True)
            else:
                cmds.connectAttr(f"{texture}.outColor", f"{shader}.baseColor", force=True)
        planes.append({"name": name, "shader": shader, "sg": group, "texture": texture, "case": case})
    cmds.select(clear=True)
    return cam_shape, planes


def _stops(origin: int) -> list[int]:
    span = PLANE_PX - 2 * INSET - PATCH
    return [origin + INSET + int(round(i * span / (PATCHES - 1))) for i in range(PATCHES)]


def _origin(col: int, row: int) -> tuple[int, int]:
    return col * (PLANE_PX + GAP_PX), row * (PLANE_PX + GAP_PX)


def measure(oiiotool, exr) -> dict[str, list]:
    rgb = read(oiiotool, exr, "R,G,B")
    assert rgb.shape == (HEIGHT, WIDTH, 3), (exr, rgb.shape)
    grids = {}
    for index, case in enumerate(CASES):
        x0, y0 = _origin(index % COLS, index // COLS)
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


def _tolerances(case):
    if case["kind"] in _NORMAL_KINDS:
        return NORMAL_MEAN_ATOL, NORMAL_MAX_ATOL
    if case["kind"] == "bake":
        return BAKE_MEAN_ATOL, BAKE_MAX_ATOL
    return MEAN_ATOL, MAX_ATOL


def check_metrics(actual, reference):
    failures = []
    for case in CASES:
        name = case["name"]
        got = np.asarray(actual[name], dtype=np.float64)
        expected = np.asarray(reference[name], dtype=np.float64)
        assert got.shape == expected.shape == (PATCHES, PATCHES, 3), (name, got.shape, expected.shape)
        diff = np.abs(got - expected)
        mean, maximum = float(diff.mean()), float(diff.max())
        mean_tol, max_tol = _tolerances(case)
        if max_tol is None:  # a bake: the level, not the pattern
            mean = maximum = abs(float(got.mean()) - float(expected.mean()))
            max_tol = mean_tol
        print(f"{name}: mean abs {mean:.5f} max abs {maximum:.5f}")
        if mean > mean_tol or maximum > max_tol:
            failures.append(f"{name} mean {mean:.5f} (tol {mean_tol}) max {maximum:.5f} (tol {max_tol})")
        for label, grid in (("Cycles", got), ("Arnold", expected)):
            spread = float(grid.std())
            # flat: baked_height_g/b. A constant channel makes Arnold's bump flat; a wrong channel is bumpy
            # and fails the patch comparison above. Same allowance as the utility verify's "flat" cases.
            if spread < MIN_SPREAD and not case.get("flat"):
                failures.append(f"{name} {label} is flat (std {spread:.5f})")
    if failures:
        raise AssertionError("procedural textures differ from Arnold: " + "; ".join(failures))


def check_native(cmds, planes):
    """Native graphs where Moldavite translates the node (a declined ramp would silently bake)."""
    import cycles_materials

    for plane in planes:
        material = cycles_materials.read_material(cmds, plane["shader"])
        kind = plane["case"]["kind"]
        if kind in _NORMAL_KINDS:
            signal = material.normal_map.signal if material.normal_map else None
            expected = "normal_map" if plane["name"] == "ai_normal_map" else None
            ok = signal is not None and (signal.kind == "color" if expected else signal.kind == "vector")
            if kind == "tangent":  # a plain tangent map may be read as colour or, inverted, as a vector graph
                ok = signal is not None
        else:
            textures = list(material.textures.values())
            ok = bool(textures) and textures[0].signal is not None
            if kind == "bake":
                ok = bool(textures) and textures[0].signal is None and textures[0].path
        baked = [w for w in material.warnings if "baked, " in w]
        if kind in ("bake", "bake_height"):
            ok = ok and len(baked) == 1 and f"baked, {cycles_textures_res()} px" in baked[0]
        elif baked:
            ok = False
        if not ok:
            raise AssertionError(f"{plane['name']}: unexpected Moldavite translation ({material.textures}, "
                                 f"{material.normal_map}, {material.warnings})")
    print(f"PASS native procedural and bump graphs, bakes warn 'baked, N px' ({len(planes)} materials)")


def cycles_textures_res():
    import cycles_textures

    return cycles_textures._PROCEDURAL_BAKE_RES


def check_bakes(cmds, oiiotool, planes, root):
    """The baked image equals Maya's colorAtPoint at its pixel centres: row 0 is v = 1, linear values."""
    import cycles_textures

    os.environ["SILICA_TEXTURE_CACHE_DIR"] = str(root / "bake-check")
    try:
        for plane in planes:
            if plane["case"]["kind"] != "bake":
                continue
            node = plane["texture"]
            path = cycles_textures._bake_procedural_plug(f"{node}.outColor", "verify-procedural", BAKE_PX)
            assert path, plane["name"]
            pixels = read(oiiotool, Path(path), "R,G,B")
            assert pixels.shape == (BAKE_PX, BAKE_PX, 3), pixels.shape
            worst = 0.0
            for x, y in ((3, 5), (40, 12), (60, 50), (20, 61), (31, 31), (5, 58)):
                u, v = (x + 0.5) / BAKE_PX, 1.0 - (y + 0.5) / BAKE_PX
                expected = np.clip(np.asarray(cmds.colorAtPoint(node, output="RGB", u=u, v=v), dtype=float), 0, 1)
                worst = max(worst, float(np.abs(pixels[y, x] - expected).max()))
            print(f"{plane['name']}: bake vs colorAtPoint max abs {worst:.5f}")
            if worst > BAKE_SAMPLE_ATOL:
                raise AssertionError(f"{plane['name']}: the bake differs from colorAtPoint ({worst:.5f})")
    finally:
        os.environ.pop("SILICA_TEXTURE_CACHE_DIR", None)
    print("PASS procedural bakes match Maya's colorAtPoint (orientation and linear values)")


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
    check_native(cmds, planes)
    check_bakes(cmds, oiiotool, planes, root)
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
    print(f"PASS procedural textures and bump networks vs Arnold ({args.device}, {len(CASES)} planes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK",
                                                        "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    parser.add_argument("--device", choices=("CPU", "METAL"), default="CPU")
    parser.add_argument("--keep", type=Path, help="retain stages, images and logs in this directory")
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != __file__])

    import maya.standalone

    with TemporaryDirectory(prefix="silica-texture-procedural-") as scratch:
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
