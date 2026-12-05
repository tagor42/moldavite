"""Verify Maya file and place2dTexture edge cases against Arnold (mayapy).

One top-down scene: a grid of unit planes, each with its own surface and its own file. Colour
cases drive baseColor from file.outColor on an openPBRSurface (specular and coat off). Scalar
cases drive geometryOpacity and set baseColor white. Component cases connect channel plugs to
the colour children of a lambert (diffuse 1) or an openPBRSurface. A white lambert also tests
Maya's parent transparency connection. A distant light shines straight down. The test runs kick
direct-only and the Cycles driver with --max-bounces 0, as in verify_cycles_merge_paths.

Textures (written into the run folder, 256x256, 8-bit, untagged so Raw is linear):
R a u ramp, G a v ramp, B a coarse 4x4 checker. The alpha set is that RGB with three alpha
patterns (0, 0.5, and a left-half 0 / right-half 0..1 ramp), each as an uncompressed 32-bit TGA
and a PNG of the same pixels. TGA 2.0 variants add attribute types 0, 2, 3 and 4, with premultiplied
pixels for type 4. UDIM tiles differ in every channel; the gap set omits 1002.

Planes are measured as an 8x8 grid of 3x3 means, inset from the silhouette, per channel.
The magnified cut-out instead samples individual columns across its central alpha edge.
SILICA_ARNOLD_REFRESH=1 stores these measurements under verify_cycles_texture_edges in
tests/arnold_reference.json. Cycles must match per case (mean and max absolute difference).
udim_coverage and udim_repeat_span are a known MtoA 5.6 difference: a UDIM file with a uv_transform
reads every tile right of 1001 at in-tile u = 0. Those two compare only the tile-1001 half with
Arnold. The tile-1002 half is checked against the tex.1002.png formula in write_textures.

The viewport network (read_material + author_networks on an in-memory material) must match the
network export_stage wrote for the same shading group: shader ids, constant inputs and
connections. Prim paths and node names are ignored. MayaUSD's Preview Surface is not part of
either side.

  mayapy tests/verify_cycles_texture_edges.py [--device CPU|METAL] [--keep DIR]
  SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_texture_edges.py [--keep DIR]
"""

from __future__ import annotations

import argparse
import os
import struct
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
COLS, ROWS = 5, 10
PLANE, GAP = 1.0, 0.25
PIXELS_PER_UNIT = 64
GRID_W = COLS * PLANE + (COLS - 1) * GAP
GRID_H = ROWS * PLANE + (ROWS - 1) * GAP
WIDTH = int(round(GRID_W * PIXELS_PER_UNIT))
HEIGHT = int(round(GRID_H * PIXELS_PER_UNIT))
PLANE_PX = int(round(PLANE * PIXELS_PER_UNIT))
GAP_PX = int(round(GAP * PIXELS_PER_UNIT))
PATCHES, PATCH, INSET = 8, 3, 8
EDGE_RADIUS, EDGE_ROWS = 8, 16  # pixels on either side of the edge, rows averaged per column
TGA_ATTRIBUTE_TYPES = (0, 2, 3, 4)
TGA_ALPHA_PATTERNS = ("alpha05", "mixed")
SPP, ARNOLD_AA = 16, 4  # one distant light, direct only: 16 camera samples on each side
# MEASURE: starting tolerances mean 0.005, max 0.03. These edges are not calibrated yet; in
# verify_cycles_texture_file a missed setting moved a case by 0.03-0.3 (worst kept case mean
# 0.0014, max 0.019, kick 7.5.4, 27 Nov 2026). Flat planes are allowed where the fixture
# expects a constant (transparent PNG, or an opaque white alpha probe).
MEAN_ATOL = 0.005
MAX_ATOL = 0.03
MIN_SPREAD = 0.005  # a missed texture is a flat colour; the ramps sit well above this

# texture: key from write_textures. rgba is the radial-alpha ramp (the default); rgb is the
# RGB-only copy. surface: openPBRSurface (default) or lambert. transparency: parent plug
# driving a white lambert's transparency. scalar: that plug drives
# geometryOpacity and baseColor stays white, unless color_and_scalar also connects outColor.
# components: (file output, shader child) pairs, with no parent colour connection. place / file:
# authored on place2dTexture and the file node. uv: scale the plane's 0..1 UVs about (0, 0).
# arnold_cols: compare only this many patch columns with Arnold. The remaining columns are a
# Moldavite-side check (udim_coverage and udim_repeat_span, the tile-1002 half).
CASES = (
    # The alpha-zero TGA has no extension declaring its alpha meaningful.
    {"name": "alpha0_tga", "texture": "alpha0_tga"},
    {"name": "alpha0_png", "texture": "alpha0_png", "flat": True},
    {"name": "alpha05_tga", "texture": "alpha05_tga"},
    {"name": "alpha05_png", "texture": "alpha05_png"},
    {"name": "mixed_tga", "texture": "mixed_tga"},
    {"name": "mixed_png", "texture": "mixed_png"},
    {"name": "alpha0_tga_srgb", "texture": "alpha0_tga", "file": {"colorSpace": "sRGB"}},
    {"name": "mixed_png_srgb", "texture": "mixed_png", "file": {"colorSpace": "sRGB"}},
    {"name": "mixed_tga_opacity", "texture": "mixed_tga", "scalar": "outAlpha"},
    {"name": "mixed_png_opacity", "texture": "mixed_png", "scalar": "outAlpha"},
    # One RGB-only sRGB file into both sockets: outColorR is geometryOpacity, outColor is baseColor.
    {"name": "srgb_rgb_sockets", "texture": "rgb", "scalar": "outColorR", "color_and_scalar": True,
     "file": {"colorSpace": "sRGB"}},
    # Mixed-alpha PNG, sRGB, red channel only. baseColor stays white.
    {"name": "srgb_mixed_r", "texture": "mixed_png", "scalar": "outColorR", "file": {"colorSpace": "sRGB"}},
    # Names Maya lists from colorManagementPrefs(query=True, inputSpaceNames=True). RGB-only, so
    # the transfer and the primaries are the colour on the plane.
    {"name": "gamma22_rec709", "texture": "rgb", "file": {"colorSpace": "Gamma 2.2 Encoded Rec.709"}},
    {"name": "rec2020_linear", "texture": "rgb", "file": {"colorSpace": "scene-linear Rec.2020"}},
    {"name": "lambert_components", "surface": "lambert", "texture": "rgb", "components": (
        ("outColorR", "colorR"), ("outColorG", "colorG"), ("outColorB", "colorB"))},
    {"name": "openpbr_components", "texture": "rgb", "components": (
        ("outColorR", "baseColorR"), ("outColorG", "baseColorG"), ("outColorB", "baseColorB"))},
    # Luminance of an RGB-only file, then alphaGain 0.5 and alphaOffset 0.1, into every colour child.
    {"name": "lambert_alpha_luma", "surface": "lambert", "texture": "rgb",
     "file": {"alphaIsLuminance": True, "alphaGain": 0.5, "alphaOffset": 0.1},
     "components": (("outAlpha", "colorR"), ("outAlpha", "colorG"), ("outAlpha", "colorB"))},
    # wrapU off and repeatU 2 leave an outside region. Do gain, offset and invert reach defaultColor?
    {"name": "outside_balance", "file": {"colorGain": (0.5, 0.5, 0.5), "colorOffset": (0.1, 0.1, 0.1),
                                          "invert": True, "defaultColor": (1.0, 0.0, 1.0)},
     "place": {"wrapU": False, "repeatU": 2.0}},
    {"name": "rotate_translate_frame", "place": {"rotateFrame": 25.0, "translateFrameU": 0.15,
                                                 "translateFrameV": 0.1}},
    {"name": "coverage_translate", "place": {"coverageU": 0.6, "coverageV": 0.6, "translateFrameU": 0.2,
                                             "translateFrameV": 0.1}},
    {"name": "coverage_repeat", "place": {"coverageU": 0.5, "coverageV": 1.0, "repeatU": 3.0, "repeatV": 1.0}},
    {"name": "mirror_u_repeat3", "place": {"mirrorU": True, "repeatU": 3.0}},
    {"name": "stagger_offset", "place": {"stagger": True, "offsetU": 0.25, "offsetV": 0.0,
                                         "repeatU": 2.0, "repeatV": 2.0}},
    # UVs 0..3 cover tiles 1001-1003. 1002 is absent, so that band is defaultColor green.
    {"name": "udim_missing", "texture": "udim_gap", "uv": (3.0, 1.0),
     "file": {"uvTilingMode": 3, "defaultColor": (0.0, 1.0, 0.0)}},
    # UVs stay 0..1. repeat (2, 1) is on the placement; 1001 and 1002 are both on disk and differ.
    {"name": "udim_repeat", "texture": "udim_repeat", "file": {"uvTilingMode": 3},
     "place": {"repeatU": 2.0, "repeatV": 1.0}},
    {"name": "alpha0_tga_alpha", "texture": "alpha0_tga", "scalar": "outAlpha", "flat": True},
    # Use separate planes so opacity cannot mask the association of RGB.
    *({"name": f"tga_ext{attribute}_{pattern}_color", "texture": f"tga_ext{attribute}_{pattern}"}
      for attribute in TGA_ATTRIBUTE_TYPES for pattern in TGA_ALPHA_PATTERNS),
    # Keep the measured value even if a reader returns uniform opacity for a TGA 2.0 variant.
    *({"name": f"tga_ext{attribute}_{pattern}_alpha", "texture": f"tga_ext{attribute}_{pattern}",
       "scalar": "outAlpha", "flat": True}
      for attribute in TGA_ATTRIBUTE_TYPES for pattern in TGA_ALPHA_PATTERNS),
    # U samples the middle eight texels of a 16px row, putting the edge at the plane centre.
    # kick, 27 Nov 2026: with the associated copy the light fringe is gone (Moldavite no longer exceeds the coloured
    # side). Arnold's smart_bicubic magnification spreads the edge over about twice as many pixels as Cycles' linear
    # interpolation (mean 0.010, max 0.030); matching it needs Cycles' cubic interpolation for every texture.
    {"name": "magnified_alpha_edge", "texture": "cutout_png", "edge_profile": True,
     "place": {"repeatU": 0.5, "offsetU": 0.25}, "mean_atol": 0.015, "max_atol": 0.04},
    {"name": "invert_alpha_balance", "texture": "mixed_png", "scalar": "outAlpha",
     "file": {"invert": True, "alphaGain": 0.5, "alphaOffset": 0.25}},
    # Gain 0.5 and offset 0.25 commute with inversion. The second offset distinguishes the orders.
    {"name": "invert_alpha_balance_order", "texture": "mixed_png", "scalar": "outAlpha",
     "file": {"invert": True, "alphaGain": 0.5, "alphaOffset": 0.125}},
    {"name": "lambert_parent_transparency", "surface": "lambert", "texture": "mixed_png",
     "transparency": "outTransparency", "flat": True},
    {"name": "udim_wrap_u_off", "texture": "udim_repeat", "uv": (2.0, 1.0),
     "file": {"uvTilingMode": 3, "defaultColor": (0.0, 1.0, 0.0)}, "place": {"wrapU": False}},
    # The ACEScct decode is exponential: at albedo above 1 (beauty ~1.7) filtering before the decode differs from
    # Arnold by 2-6 % relative (max 0.062 after Principled's negative clamp; mean 0.0013), kick 27 Nov 2026.
    {"name": "acescct_color_and_alpha", "texture": "mixed_png", "scalar": "outAlpha", "color_and_scalar": True,
     "file": {"colorSpace": "ACEScct"}, "max_atol": 0.07},
    # MEASURE: coverage (0.8, 0.8) while U runs 0..2 across tiles 1001 and 1002 (both on disk, different
    # in every channel). Known MtoA 5.6 difference: a UDIM file with a uv_transform reads every tile
    # right of 1001 at in-tile u = 0 (an edge smear). Moldavite does not copy it. arnold_cols compares
    # columns 0-3 (tile 1001) with Arnold; columns 4-7 are checked against the tile-1002 formula.
    {"name": "udim_coverage", "texture": "udim_repeat", "uv": (2.0, 1.0), "arnold_cols": 4,
     "file": {"uvTilingMode": 3}, "place": {"coverageU": 0.8, "coverageV": 0.8}},
    # MEASURE: repeat (2, 1) while U runs 0..2 across tiles 1001 and 1002. Known MtoA 5.6 difference,
    # the same edge smear on tile 1002. Columns 0-3 match Arnold; columns 4-7 must be tile 1002 read at
    # in-tile u = frac(2 * frac(u)), v = v.
    {"name": "udim_repeat_span", "texture": "udim_repeat", "uv": (2.0, 1.0), "arnold_cols": 4,
     "file": {"uvTilingMode": 3}, "place": {"repeatU": 2.0, "repeatV": 1.0}},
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
    assert len({case["name"] for case in CASES}) == len(CASES)
    assert WIDTH == COLS * PLANE_PX + (COLS - 1) * GAP_PX, (WIDTH, PLANE_PX, GAP_PX)
    assert HEIGHT == ROWS * PLANE_PX + (ROWS - 1) * GAP_PX, (HEIGHT, PLANE_PX, GAP_PX)
    span = PLANE_PX - 2 * INSET - PATCH
    stops = [INSET + int(round(i * span / (PATCHES - 1))) for i in range(PATCHES)]
    assert stops[0] >= INSET and stops[-1] + PATCH <= PLANE_PX - INSET, stops
    assert all(b - a >= PATCH for a, b in zip(stops, stops[1:])), stops
    assert PLANE_PX % 2 == 0 and 0 < EDGE_RADIUS <= PLANE_PX // 2
    assert 0 < EDGE_ROWS <= PLANE_PX and (PLANE_PX - EDGE_ROWS) % 2 == 0


def _u8(*channels: np.ndarray) -> bytes:
    stacked = np.stack([np.clip(np.rint(channel * 255.0), 0, 255) for channel in channels], axis=-1)
    return np.ascontiguousarray(stacked.astype(np.uint8)).tobytes()


def write_tga32(path: Path, rgba: bytes, width: int, height: int, *, attribute_type: int | None = None) -> Path:
    """Uncompressed true-colour TGA, type 2, 32-bit BGRA, with optional TGA 2.0 attributes.

    The image descriptor is 0x28: alpha bits 8 in the low nibble, and bit 5 set so the origin
    is the top left. That is the same top-down row order as write_png8 (and as the 24-bit TGA
    in verify_legacy_shaders_arnold), so one RGBA buffer is the same picture in both files.
    The descriptor and stored alpha bytes are preserved even for attribute types 0 and 2
    so the extension is the only metadata difference. For type 4, pass premultiplied RGBA.
    """
    stride = width * 4
    if width <= 0 or height <= 0 or width > 65535 or height > 65535 or len(rgba) != stride * height:
        raise ValueError("TGA pixel data does not match the image dimensions")
    bgra = np.frombuffer(rgba, dtype=np.uint8).reshape(height, width, 4)[..., [2, 1, 0, 3]]
    header = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, width, height, 32, 0x28)
    contents = header + np.ascontiguousarray(bgra).tobytes()
    if attribute_type is not None:
        extension = struct.pack("<H492xB", 495, attribute_type)
        footer = struct.pack("<II18s", len(contents), 0, b"TRUEVISION-XFILE.\0")
        contents += extension + footer
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)
    return path


def write_textures(root: Path) -> dict[str, Path]:
    """Linear 8-bit images. write_png8 and write_tga32 are top-down; v = 1 on the first row."""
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
    # Left half 0. The right half is its own 0..1 ramp: 0 at u = 0.5, 1 at u = 1.
    mixed = np.clip((u - 0.5) * 2.0, 0.0, 1.0)
    rgb = _u8(u, v, checker)
    alphas = {
        "alpha0": _u8(u, v, checker, np.zeros_like(u)),
        "alpha05": _u8(u, v, checker, np.full_like(u, 0.5)),
        "mixed": _u8(u, v, checker, mixed),
    }

    ramp = root / "ramp.png"
    silica_pipeline.write_png8(ramp, _u8(u, v, checker, radial), size, size, alpha=True)
    rgb_path = root / "ramp-rgb.png"
    silica_pipeline.write_png8(rgb_path, rgb, size, size, alpha=False)
    textures: dict[str, Path] = {"rgba": ramp, "rgb": rgb_path}
    for stem, pixels in alphas.items():
        png = root / f"{stem}.png"
        tga = root / f"{stem}.tga"
        silica_pipeline.write_png8(png, pixels, size, size, alpha=True)
        write_tga32(tga, pixels, size, size)
        textures[f"{stem}_png"] = png
        textures[f"{stem}_tga"] = tga

    for pattern in TGA_ALPHA_PATTERNS:
        # Multiply the stored 8-bit values, including quantized alpha, for type 4.
        straight = np.frombuffer(alphas[pattern], dtype=np.uint8).reshape(size, size, 4) / 255.0
        r, g, b, a = np.moveaxis(straight, -1, 0)
        associated = _u8(r * a, g * a, b * a, a)
        for attribute in TGA_ATTRIBUTE_TYPES:
            key = f"tga_ext{attribute}_{pattern}"
            pixels = associated if attribute == 4 else alphas[pattern]
            textures[key] = write_tga32(root / f"{key}.tga", pixels, size, size, attribute_type=attribute)

    edge_size = 16
    _, edge_x = np.mgrid[0:edge_size, 0:edge_size]
    opaque = edge_x >= edge_size // 2
    cutout = _u8(*(np.where(opaque, channel, 1.0) for channel in (0.2, 0.4, 0.7)), opaque)
    textures["cutout_png"] = silica_pipeline.write_png8(root / "cutout.png", cutout, edge_size, edge_size, alpha=True)

    gap = root / "udim-gap"
    repeat = root / "udim-repeat"
    tile = _u8(u, v, checker, radial)
    swapped = _u8(v, 1.0 - u, block, 1.0 - radial)  # not a flip or repeat of 1001
    silica_pipeline.write_png8(gap / "tex.1001.png", tile, size, size, alpha=True)
    silica_pipeline.write_png8(gap / "tex.1003.png", swapped, size, size, alpha=True)
    silica_pipeline.write_png8(repeat / "tex.1001.png", tile, size, size, alpha=True)
    silica_pipeline.write_png8(repeat / "tex.1002.png", swapped, size, size, alpha=True)
    textures["udim_gap"] = gap / "tex.1001.png"
    textures["udim_repeat"] = repeat / "tex.1001.png"
    missing = sorted({case.get("texture", "rgba") for case in CASES} - textures.keys())
    if missing:
        raise RuntimeError(f"cases without a texture: {missing}")
    return textures


def _input_space(cmds, preferred: str) -> str:
    """Maya's name for this input space. 'sRGB' and 'Raw' when the config lists them."""
    spaces = cmds.colorManagementPrefs(query=True, inputSpaceNames=True) or []
    if preferred == "ACEScct" and preferred not in spaces:
        alias = next((name for name in spaces if "acescct" in name.lower()), None)
        assert alias, (preferred, spaces)
        return alias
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

        surface = case.get("surface", "openPBRSurface")
        shader = cmds.shadingNode(surface, asShader=True, name=f"{name}Mat")
        group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}SG")
        cmds.connectAttr(f"{shader}.outColor", f"{group}.surfaceShader", force=True)
        if surface == "openPBRSurface":
            cmds.setAttr(f"{shader}.specularWeight", 0)
            cmds.setAttr(f"{shader}.coatWeight", 0)  # openPBR's coat
            cmds.setAttr(f"{shader}.baseDiffuseRoughness", 0)
        elif surface == "lambert":
            cmds.setAttr(f"{shader}.diffuse", 1)
        else:
            raise RuntimeError(surface)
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
        if "transparency" in case:
            assert surface == "lambert", name
            cmds.setAttr(f"{shader}.color", 1, 1, 1, type="double3")
            cmds.connectAttr(f"{file_node}.{case['transparency']}", f"{shader}.transparency", force=True)
        elif "components" in case:
            for src, dst in case["components"]:
                cmds.connectAttr(f"{file_node}.{src}", f"{shader}.{dst}", force=True)
            # The children carry the texture. baseWeight stays at 1 so the colour is the beauty.
            if surface == "openPBRSurface":
                cmds.setAttr(f"{shader}.baseWeight", 1)
        elif "scalar" in case:
            # geometryOpacity takes a texture in Moldavite (baseWeight is a constant there); it lands in the
            # premultiplied colour over the black background in both renderers (Arnold's beauty EXR is RGB).
            if surface != "openPBRSurface":
                raise RuntimeError(f"{name}: geometryOpacity is an openPBRSurface input")
            cmds.connectAttr(f"{file_node}.{case['scalar']}", f"{shader}.geometryOpacity", force=True)
            if case.get("color_and_scalar"):
                cmds.setAttr(f"{shader}.baseWeight", 1)
                cmds.connectAttr(f"{file_node}.outColor", f"{shader}.baseColor", force=True)
            else:
                cmds.setAttr(f"{shader}.baseColor", 1, 1, 1, type="double3")
        else:
            if surface != "openPBRSurface":
                raise RuntimeError(f"{name}: outColor drives openPBRSurface.baseColor")
            cmds.setAttr(f"{shader}.baseWeight", 1)
            cmds.connectAttr(f"{file_node}.outColor", f"{shader}.baseColor", force=True)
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
        if case.get("edge_profile"):
            edge_x = x0 + PLANE_PX // 2
            edge_y = y0 + (PLANE_PX - EDGE_ROWS) // 2
            window = rgb[edge_y:edge_y + EDGE_ROWS, edge_x - EDGE_RADIUS:edge_x + EDGE_RADIUS]
            profile = window.mean(axis=0)
            assert np.isfinite(profile).all(), case["name"]
            grids[case["name"]] = profile.tolist()
            continue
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


def _patch_centres():
    """Plane fractions of the 8 patch centres, left to right and top to bottom.

    Each centre is the middle of that patch's 3x3 window: 0.148, 0.242, 0.352, 0.445, 0.555,
    0.648, 0.758, 0.852. u uses these left to right. v is 1 minus the same fraction, so it
    decreases from the top row to the bottom row.
    """
    return tuple((stop + PATCH / 2) / PLANE_PX for stop in _stops(0))


def _frac(value):
    return float(value - np.floor(value))


def _q8(value):
    """8-bit rounding, as write_textures' _u8 stores the tile."""
    return float(np.clip(np.rint(np.clip(value, 0.0, 1.0) * 255.0), 0, 255) / 255.0)


def _tile1002_beauty(u, v):
    """R and G beauty of tex.1002.png at an in-tile coordinate.

    write_textures stores _u8(v, 1 - u, block, 1 - radial) with
    radial = clip(sqrt((u - .5)^2 + (v - .5)^2) / sqrt(.5), 0, 1). Straight alpha; Moldavite
    associates (RGB * alpha). Beauty is colour / pi. B is the block pattern and is skipped.
    """
    radial = min(1.0, max(0.0, ((u - 0.5) ** 2 + (v - 0.5) ** 2) ** 0.5 / (0.5 ** 0.5)))
    alpha = _q8(1.0 - radial)
    return _q8(v) * alpha / np.pi, _q8(1.0 - u) * alpha / np.pi


def _tile1002_point(case, u_plane, v_plane):
    """Expected R and G beauty of tex.1002.png at one plane coordinate, from the placement on that case."""
    frac_u = _frac(u_plane)
    if case["name"] == "udim_coverage":
        # coverage 0.8, wrap on: in-tile u = frac(u) / 0.8, v = v / 0.8. Past the frame is defaultColor.
        coverage_u = case["place"]["coverageU"]
        coverage_v = case["place"]["coverageV"]
        if frac_u > coverage_u or v_plane > coverage_v:
            return 0.5 / np.pi, 0.5 / np.pi
        return _tile1002_beauty(frac_u / coverage_u, v_plane / coverage_v)
    if case["name"] == "udim_repeat_span":
        # repeat (2, 1): in-tile u = frac(2 * frac(u)), v = v.
        scaled = case["place"]["repeatU"] * frac_u
        return _tile1002_beauty(_frac(scaled), v_plane)
    raise AssertionError(case["name"])


def _tile1002_expected(case, column, row, centres):
    """Expected R and G beauty for one tile-1002 patch: the formula averaged over the patch's 3x3 pixel centres,
    so a patch across a repeat seam or the coverage edge is expected as the mean the patch measures."""
    del centres  # the pixel centres below replace the patch centre
    scale_u, scale_v = case["uv"]
    stops = _stops(0)
    samples = [_tile1002_point(case, (stops[column] + i + 0.5) / PLANE_PX * scale_u,
                               (1.0 - (stops[row] + j + 0.5) / PLANE_PX) * scale_v)
               for j in range(PATCH) for i in range(PATCH)]
    return tuple(float(np.mean([sample[k] for sample in samples])) for k in range(2))


def _check_tile1002(case, grid):
    """Columns 4-7 of the Cycles grid against the tile-1002 formula. Tolerance 0.01 per patch, R and G (current
    Moldavite reads udim_repeat_span's tile 1002 within 0.001 of the pixel-averaged formula)."""
    centres = _patch_centres()
    first = case["arnold_cols"]
    worst = 0.0
    failures = []
    for row in range(PATCHES):
        for column in range(first, PATCHES):
            expected = _tile1002_expected(case, column, row, centres)
            got = grid[row, column]
            err = max(abs(float(got[0]) - expected[0]), abs(float(got[1]) - expected[1]))
            worst = max(worst, err)
            if err > 0.01:
                failures.append(f"{case['name']} tile 1002 patch [{row},{column}] R/G abs {err:.5f} (tol 0.01)")
    print(f"{case['name']} tile 1002 (Moldavite formula, cols {first}-{PATCHES - 1}): max R/G abs {worst:.5f}")
    return failures


def check_metrics(actual, reference):
    failures = []
    for case in CASES:
        name = case["name"]
        got = np.asarray(actual[name], dtype=np.float64)
        expected = np.asarray(reference[name], dtype=np.float64)
        shape = (2 * EDGE_RADIUS, 3) if case.get("edge_profile") else (PATCHES, PATCHES, 3)
        assert got.shape == expected.shape == shape, (name, got.shape, expected.shape)
        if name in ("rec2020_linear", "acescct_color_and_alpha"):
            # The texture graph preserves signed RGB. Cycles clamps negative base color in Principled.
            raw_diff = np.abs(got - expected)
            print(f"{name} (signed Arnold beauty): mean abs {raw_diff.mean():.5f} max abs {raw_diff.max():.5f}")
            expected = np.maximum(expected, 0.)
        cols = case.get("arnold_cols")
        compared_got, compared_expected = got, expected
        if cols:
            # Full grid stays stored. Arnold is only compared on the tile-1001 columns.
            compared_got, compared_expected = got[:, :cols], expected[:, :cols]
        diff = np.abs(compared_got - compared_expected)
        mean, maximum = float(diff.mean()), float(diff.max())
        mean_tol, max_tol = case.get("mean_atol", MEAN_ATOL), case.get("max_atol", MAX_ATOL)
        scope = f" cols 0-{cols - 1}" if cols else ""
        print(f"{name}{scope}: mean abs {mean:.5f} max abs {maximum:.5f}")
        if mean > mean_tol or maximum > max_tol:
            failures.append(f"{name}{scope} mean {mean:.5f} (tol {mean_tol}) max {maximum:.5f} (tol {max_tol})")
        for label, grid in (("Cycles", compared_got), ("Arnold", compared_expected)):
            # kick (27 Nov 2026): the all-zero TGA alpha keeps the RGB but outAlpha is 0, so the plane is invisible.
            if name == "alpha0_tga_alpha" and np.max(np.abs(grid)) > MAX_ATOL:
                failures.append(f"{name} {label} did not render the expected invisible plane")
            spread = float(grid.std())
            if spread < MIN_SPREAD and not case.get("flat"):
                failures.append(f"{name} {label} is flat (std {spread:.5f})")
        if cols and name in ("udim_coverage", "udim_repeat_span"):
            failures.extend(_check_tile1002(case, got))
    if failures:
        raise AssertionError("file / place2dTexture edges differ from Arnold: " + "; ".join(failures))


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
                                                     "spp": SPP, "patches": PATCHES, "patch_pixels": PATCH,
                                                     "edge_profile_columns": 2 * EDGE_RADIUS,
                                                     "edge_profile_rows": EDGE_ROWS})

    exr = root / f"cycles-{args.device.lower()}.exr"
    command = [str(install.driver), "--input", str(stage), "--camera", report["camera"], "--device", args.device,
               "--width", str(WIDTH), "--height", str(HEIGHT), "--samples", str(SPP),
               "--max-bounces", "0", "--diffuse-bounces", "0", "--glossy-bounces", "0",
               "--transmission-bounces", "0", "--adaptive-threshold", "0",
               "--output", f"beauty={exr}"]
    with exr.with_suffix(".log").open("w") as log:
        subprocess.run(command, env=install.env(), stdout=log, stderr=subprocess.STDOUT, check=True)
    check_metrics(measure(oiiotool, exr), reference)
    print(f"PASS file and place2dTexture edge measurements vs Arnold ({args.device}, {len(CASES)} planes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK",
                                                        "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    parser.add_argument("--device", choices=("CPU", "METAL"), default="CPU")
    parser.add_argument("--keep", type=Path, help="retain stages, images and logs in this directory")
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != __file__])

    import maya.standalone

    with TemporaryDirectory(prefix="silica-texture-edges-") as scratch:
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
