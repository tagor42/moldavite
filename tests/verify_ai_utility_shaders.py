"""Compare Moldavite translations of MtoA utility and layering shaders against kick.

Builds a sphere-and-ground (or case-specific) Maya scene for each MtoA node, exports and renders
both Cycles (Moldavite) and Arnold (kick), and checks mean luminance ratio, per-pixel correlation,
alpha/holdout behaviour, and expected approximation/unsupported warnings.

Run with mayapy:
  mayapy tests/verify_ai_utility_shaders.py [out_dir] [--device CPU|METAL] [--cases case1,case2]
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
sys.path.insert(0, str(PROJECT / "tests"))

SIZE = 160
SPP = 64
ARNOLD_AA = 4


def _write_png_rgb(path: Path, width: int, height: int, pixels_rgb) -> Path:
    """Write a minimal 8-bit sRGB PNG without external imaging libraries."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type None
        for x in range(width):
            r, g, b = pixels_rgb(x, y, width, height)
            raw.extend((
                max(0, min(255, int(round(r * 255.0)))),
                max(0, min(255, int(round(g * 255.0)))),
                max(0, min(255, int(round(b * 255.0)))),
            ))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b"")
    path.write_bytes(png)
    return path


def _make_test_texture(case_dir: Path, name: str = "checker_grad.png") -> Path:
    def pixel(x, y, w, h):
        u = (x + 0.5) / w
        v = 1.0 - (y + 0.5) / h
        cx = int(u * 4) % 2
        cy = int(v * 4) % 2
        check = 0.85 if (cx ^ cy) else 0.25
        return (0.15 + 0.75 * u, 0.15 + 0.75 * v, check)

    return _write_png_rgb(case_dir / name, 64, 64, pixel)


def _set_attr(cmds, node: str, attr: str, value) -> None:
    plug = f"{node}.{attr}"
    if isinstance(value, str):
        cmds.setAttr(plug, value, type="string")
    elif isinstance(value, tuple):
        attr_type = cmds.getAttr(plug, type=True)
        cmds.setAttr(plug, *value, type=attr_type)
    else:
        cmds.setAttr(plug, value)


def _assign(cmds, obj: str, shader: str, sg_name: str) -> str:
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=sg_name)
    cmds.connectAttr(f"{shader}.outColor", f"{sg}.surfaceShader", force=True)
    cmds.sets(obj, edit=True, forceElement=sg)
    return sg


def _base_scene(cmds, silica, *, transparent_bg: bool = False, extra_geometry: str = "sphere"):
    """Create camera, key directional light, ground plane, and hero mesh."""
    cmds.file(new=True, force=True)
    globals_node = silica.ensure_globals_node()
    cmds.setAttr(f"{globals_node}.lightsVisibleInCamera", False)
    cmds.setAttr(f"{globals_node}.transparentBackground", bool(transparent_bg))

    cam, cam_shape = cmds.camera(name="UtilityTestCam", focalLength=50.0)
    cmds.setAttr(f"{cam_shape}.horizontalFilmAperture", 36.0 / 25.4)
    cmds.setAttr(f"{cam_shape}.verticalFilmAperture", 36.0 / 25.4)
    cmds.move(0.0, 2.2, 5.2, cam)
    cmds.rotate(-18.0, 0.0, 0.0, cam)

    ground = cmds.polyPlane(name="Ground", width=12.0, height=12.0, subdivisionsX=4, subdivisionsY=4,
                            constructionHistory=False)[0]
    cmds.move(0.0, 0.0, 0.0, ground)
    gmat = cmds.shadingNode("aiStandardSurface", asShader=True, name="GroundMat")
    _set_attr(cmds, gmat, "base", 1.0)
    _set_attr(cmds, gmat, "baseColor", (0.45, 0.45, 0.45))
    _set_attr(cmds, gmat, "specular", 0.0)
    _assign(cmds, ground, gmat, "GroundSG")

    if extra_geometry == "cube":
        hero = cmds.polyCube(name="Hero", width=1.6, height=1.6, depth=1.6, constructionHistory=False)[0]
        cmds.move(0.0, 0.8, 0.0, hero)
        cmds.rotate(0.0, 32.0, 0.0, hero)
    elif extra_geometry == "two_cards":
        # Two angled planes: one front-facing (+Z normal) and one back-facing (-Z normal).
        front = cmds.polyPlane(name="FrontCard", width=1.4, height=1.4, subdivisionsX=2, subdivisionsY=2,
                               axis=(0.0, 0.0, 1.0), constructionHistory=False)[0]
        cmds.move(-0.85, 1.0, 0.0, front)
        back = cmds.polyPlane(name="BackCard", width=1.4, height=1.4, subdivisionsX=2, subdivisionsY=2,
                              axis=(0.0, 0.0, -1.0), constructionHistory=False)[0]
        cmds.move(0.85, 1.0, 0.0, back)
        hero = cmds.polyUnite(front, back, name="Hero", constructionHistory=False)[0]
    else:
        hero = cmds.polySphere(name="Hero", radius=1.0, subdivisionsAxis=48, subdivisionsHeight=32,
                               constructionHistory=False)[0]
        cmds.move(0.0, 1.0, 0.0, hero)

    light_shape = cmds.directionalLight(name="KeyLight", intensity=2.5)
    light_shape = cmds.ls(light_shape, long=True)[0]
    light_xform = cmds.listRelatives(light_shape, parent=True, fullPath=True)[0]
    cmds.setAttr(f"{light_xform}.rotate", -42.0, 35.0, 0.0, type="double3")
    cmds.setAttr(f"{light_shape}.aiAngle", 0.0)
    cmds.setAttr(f"{light_shape}.aiExposure", 0.0)
    cmds.setAttr(f"{light_shape}.color", 1.0, 1.0, 1.0, type="double3")

    return cam, cam_shape, hero, ground


def _hero_standard(cmds, name="HeroMat"):
    mat = cmds.shadingNode("aiStandardSurface", asShader=True, name=name)
    _set_attr(cmds, mat, "base", 1.0)
    _set_attr(cmds, mat, "specular", 0.0)
    return mat


# ---------------------------------------------------------------------------
# Case builders
# ---------------------------------------------------------------------------

def _case_ai_image(cmds, silica, case_dir: Path):
    cam, cam_shape, hero, _ = _base_scene(cmds, silica)
    tex = _make_test_texture(case_dir)
    img = cmds.shadingNode("aiImage", asTexture=True, name="TestAiImage")
    _set_attr(cmds, img, "filename", str(tex))
    _set_attr(cmds, img, "colorSpace", "sRGB")
    _set_attr(cmds, img, "sscale", 2.0)
    _set_attr(cmds, img, "tscale", 2.0)
    _set_attr(cmds, img, "soffset", 0.1)
    _set_attr(cmds, img, "toffset", 0.05)
    mat = _hero_standard(cmds)
    cmds.connectAttr(f"{img}.outColor", f"{mat}.baseColor", force=True)
    _assign(cmds, hero, mat, "HeroSG")
    return cam, cam_shape


def _case_ai_ramp_rgb(cmds, silica, case_dir: Path):
    cam, cam_shape, hero, _ = _base_scene(cmds, silica)
    ramp = cmds.shadingNode("aiRampRgb", asTexture=True, name="TestRampRgb")
    _set_attr(cmds, ramp, "type", 2)  # v (MtoA enum: 0=custom, 1=u, 2=v)
    cmds.setAttr(f"{ramp}.ramp[0].ramp_Position", 0.0)
    cmds.setAttr(f"{ramp}.ramp[0].ramp_Color", 0.85, 0.15, 0.1, type="double3")
    cmds.setAttr(f"{ramp}.ramp[0].ramp_Interp", 1)
    cmds.setAttr(f"{ramp}.ramp[1].ramp_Position", 0.5)
    cmds.setAttr(f"{ramp}.ramp[1].ramp_Color", 0.15, 0.75, 0.25, type="double3")
    cmds.setAttr(f"{ramp}.ramp[1].ramp_Interp", 1)
    cmds.setAttr(f"{ramp}.ramp[2].ramp_Position", 1.0)
    cmds.setAttr(f"{ramp}.ramp[2].ramp_Color", 0.15, 0.25, 0.9, type="double3")
    cmds.setAttr(f"{ramp}.ramp[2].ramp_Interp", 1)
    mat = _hero_standard(cmds)
    cmds.connectAttr(f"{ramp}.outColor", f"{mat}.baseColor", force=True)
    _assign(cmds, hero, mat, "HeroSG")
    return cam, cam_shape


def _case_ai_ramp_float(cmds, silica, case_dir: Path):
    cam, cam_shape, hero, _ = _base_scene(cmds, silica)
    fr = cmds.shadingNode("aiFacingRatio", asUtility=True, name="RampInputFR")
    ramp = cmds.shadingNode("aiRampFloat", asTexture=True, name="TestRampFloat")
    _set_attr(cmds, ramp, "type", 0)  # custom (MtoA enum: 0=custom)
    cmds.connectAttr(f"{fr}.outValue", f"{ramp}.input", force=True)
    cmds.setAttr(f"{ramp}.ramp[0].ramp_Position", 0.0)
    cmds.setAttr(f"{ramp}.ramp[0].ramp_FloatValue", 0.1)
    cmds.setAttr(f"{ramp}.ramp[0].ramp_Interp", 1)
    cmds.setAttr(f"{ramp}.ramp[1].ramp_Position", 1.0)
    cmds.setAttr(f"{ramp}.ramp[1].ramp_FloatValue", 0.9)
    cmds.setAttr(f"{ramp}.ramp[1].ramp_Interp", 1)
    mat = _hero_standard(cmds)
    cmds.connectAttr(f"{ramp}.outValue", f"{mat}.baseColorR", force=True)
    cmds.connectAttr(f"{ramp}.outValue", f"{mat}.baseColorG", force=True)
    cmds.connectAttr(f"{ramp}.outValue", f"{mat}.baseColorB", force=True)
    _assign(cmds, hero, mat, "HeroSG")
    return cam, cam_shape


def _case_ai_triplanar(cmds, silica, case_dir: Path):
    cam, cam_shape, hero, _ = _base_scene(cmds, silica, extra_geometry="cube")
    tex = _make_test_texture(case_dir, "triplanar.png")
    img = cmds.shadingNode("aiImage", asTexture=True, name="TriImg")
    _set_attr(cmds, img, "filename", str(tex))
    _set_attr(cmds, img, "colorSpace", "sRGB")
    tri = cmds.shadingNode("aiTriplanar", asTexture=True, name="TestTriplanar")
    _set_attr(cmds, tri, "coordSpace", 1)  # object
    _set_attr(cmds, tri, "scale", (0.8, 0.8, 0.8))
    _set_attr(cmds, tri, "blend", 0.0)
    cmds.connectAttr(f"{img}.outColor", f"{tri}.input", force=True)
    mat = _hero_standard(cmds)
    cmds.connectAttr(f"{tri}.outColor", f"{mat}.baseColor", force=True)
    _assign(cmds, hero, mat, "HeroSG")
    return cam, cam_shape


def _case_ai_two_sided(cmds, silica, case_dir: Path):
    cam, cam_shape, hero, _ = _base_scene(cmds, silica, extra_geometry="two_cards")
    front_mat = _hero_standard(cmds, "FrontMat")
    _set_attr(cmds, front_mat, "baseColor", (0.85, 0.15, 0.1))
    back_mat = _hero_standard(cmds, "BackMat")
    _set_attr(cmds, back_mat, "baseColor", (0.1, 0.35, 0.85))
    ts = cmds.shadingNode("aiTwoSided", asShader=True, name="TestTwoSided")
    cmds.connectAttr(f"{front_mat}.outColor", f"{ts}.front", force=True)
    cmds.connectAttr(f"{back_mat}.outColor", f"{ts}.back", force=True)
    _assign(cmds, hero, ts, "HeroSG")
    return cam, cam_shape


def _case_ai_user_data_color(cmds, silica, case_dir: Path):
    cam, cam_shape, hero, _ = _base_scene(cmds, silica)
    shape = cmds.listRelatives(hero, shapes=True, fullPath=True)[0]
    cmds.addAttr(shape, longName="mtoa_constant_tint", attributeType="float3", usedAsColor=True)
    cmds.addAttr(shape, longName="mtoa_constant_tintR", attributeType="float", parent="mtoa_constant_tint")
    cmds.addAttr(shape, longName="mtoa_constant_tintG", attributeType="float", parent="mtoa_constant_tint")
    cmds.addAttr(shape, longName="mtoa_constant_tintB", attributeType="float", parent="mtoa_constant_tint")
    cmds.setAttr(f"{shape}.mtoa_constant_tint", 0.2, 0.75, 0.45, type="float3")
    ud = cmds.shadingNode("aiUserDataColor", asUtility=True, name="TestUserDataCol")
    _set_attr(cmds, ud, "attribute", "tint")
    mat = _hero_standard(cmds)
    cmds.connectAttr(f"{ud}.outColor", f"{mat}.baseColor", force=True)
    _assign(cmds, hero, mat, "HeroSG")
    return cam, cam_shape


def _case_ai_user_data_float(cmds, silica, case_dir: Path):
    cam, cam_shape, hero, _ = _base_scene(cmds, silica)
    shape = cmds.listRelatives(hero, shapes=True, fullPath=True)[0]
    cmds.addAttr(shape, longName="mtoa_constant_albedo_scale", attributeType="double", defaultValue=0.65)
    cmds.setAttr(f"{shape}.mtoa_constant_albedo_scale", 0.65)
    ud = cmds.shadingNode("aiUserDataFloat", asUtility=True, name="TestUserDataFlt")
    _set_attr(cmds, ud, "attribute", "albedo_scale")
    mat = _hero_standard(cmds)
    cmds.connectAttr(f"{ud}.outValue", f"{mat}.baseColorR", force=True)
    cmds.connectAttr(f"{ud}.outValue", f"{mat}.baseColorG", force=True)
    cmds.connectAttr(f"{ud}.outValue", f"{mat}.baseColorB", force=True)
    _assign(cmds, hero, mat, "HeroSG")
    return cam, cam_shape


def _case_ai_facing_ratio(cmds, silica, case_dir: Path):
    cam, cam_shape, hero, _ = _base_scene(cmds, silica)
    fr = cmds.shadingNode("aiFacingRatio", asUtility=True, name="TestFacingRatio")
    _set_attr(cmds, fr, "bias", 0.35)
    _set_attr(cmds, fr, "gain", 0.65)
    _set_attr(cmds, fr, "invert", True)
    flat = cmds.shadingNode("aiFlat", asShader=True, name="FacingFlat")
    cmds.connectAttr(f"{fr}.outValue", f"{flat}.colorR", force=True)
    cmds.connectAttr(f"{fr}.outValue", f"{flat}.colorG", force=True)
    cmds.connectAttr(f"{fr}.outValue", f"{flat}.colorB", force=True)
    _assign(cmds, hero, flat, "HeroSG")
    return cam, cam_shape


def _case_ai_ambient_occlusion(cmds, silica, case_dir: Path):
    cam, cam_shape, hero, _ = _base_scene(cmds, silica)
    ao = cmds.shadingNode("aiAmbientOcclusion", asShader=True, name="TestAO")
    _set_attr(cmds, ao, "samples", 4)
    _set_attr(cmds, ao, "farClip", 3.0)
    _set_attr(cmds, ao, "black", (0.05, 0.05, 0.1))
    _set_attr(cmds, ao, "white", (0.95, 0.95, 0.9))
    _assign(cmds, hero, ao, "HeroSG")
    return cam, cam_shape


def _case_ai_ao_motion_blur(cmds, silica, case_dir: Path):
    cam, cam_shape, hero, _ = _base_scene(cmds, silica)
    ao = cmds.shadingNode("aiAmbientOcclusion", asShader=True, name="TestAOMotion")
    _set_attr(cmds, ao, "samples", 4)
    _set_attr(cmds, ao, "farClip", 3.0)
    _set_attr(cmds, ao, "black", (0.05, 0.05, 0.1))
    _set_attr(cmds, ao, "white", (0.95, 0.95, 0.9))
    _assign(cmds, hero, ao, "HeroSG")
    # Animate hero across shutter interval and enable motion blur (AO darkening regression check).
    cmds.setKeyframe(hero, attribute="translateX", t=0.0, v=-0.6)
    cmds.setKeyframe(hero, attribute="translateX", t=1.0, v=0.0)
    cmds.setKeyframe(hero, attribute="translateX", t=2.0, v=0.6)
    cmds.currentTime(1.0, edit=True)
    g = silica.ensure_globals_node()
    cmds.setAttr(f"{g}.enableMotionBlur", True)
    if cmds.attributeQuery("motionSteps", node=g, exists=True):
        cmds.setAttr(f"{g}.motionSteps", 2)
    return cam, cam_shape


def _case_ai_round_corners(cmds, silica, case_dir: Path):
    cam, cam_shape, hero, _ = _base_scene(cmds, silica, extra_geometry="cube")
    rc = cmds.shadingNode("aiRoundCorners", asUtility=True, name="TestRoundCorners")
    _set_attr(cmds, rc, "samples", 6)
    _set_attr(cmds, rc, "radius", 0.08)
    mat = _hero_standard(cmds)
    _set_attr(cmds, mat, "baseColor", (0.65, 0.65, 0.7))
    _set_attr(cmds, mat, "specular", 0.8)
    _set_attr(cmds, mat, "specularRoughness", 0.25)
    cmds.connectAttr(f"{rc}.outValue", f"{mat}.normalCamera", force=True)
    _assign(cmds, hero, mat, "HeroSG")
    return cam, cam_shape


def _case_ai_curvature(cmds, silica, case_dir: Path):
    cam, cam_shape, hero, _ = _base_scene(cmds, silica, extra_geometry="cube")
    curv = cmds.shadingNode("aiCurvature", asShader=True, name="TestCurvature")
    _set_attr(cmds, curv, "output", 0)  # convex
    _set_attr(cmds, curv, "radius", 0.25)
    _set_attr(cmds, curv, "samples", 4)
    _assign(cmds, hero, curv, "HeroSG")
    return cam, cam_shape


def _case_ai_wireframe(cmds, silica, case_dir: Path):
    cam, cam_shape, hero, _ = _base_scene(cmds, silica, extra_geometry="cube")
    wf = cmds.shadingNode("aiWireframe", asShader=True, name="TestWireframe")
    _set_attr(cmds, wf, "edgeType", 0)  # triangles
    _set_attr(cmds, wf, "lineWidth", 1.5)
    _set_attr(cmds, wf, "rasterSpace", True)
    _set_attr(cmds, wf, "fillColor", (0.85, 0.85, 0.85))
    _set_attr(cmds, wf, "lineColor", (0.1, 0.1, 0.1))
    _assign(cmds, hero, wf, "HeroSG")
    return cam, cam_shape


def _case_ai_layer_shader(cmds, silica, case_dir: Path):
    cam, cam_shape, hero, _ = _base_scene(cmds, silica)
    base = _hero_standard(cmds, "LayerBase")
    _set_attr(cmds, base, "baseColor", (0.8, 0.15, 0.1))
    top = _hero_standard(cmds, "LayerTop")
    _set_attr(cmds, top, "baseColor", (0.1, 0.25, 0.85))
    fr = cmds.shadingNode("aiFacingRatio", asUtility=True, name="LayerMaskFR")
    ls = cmds.shadingNode("aiLayerShader", asShader=True, name="TestLayerShader")
    _set_attr(cmds, ls, "enable1", True)
    _set_attr(cmds, ls, "mix1", 1.0)
    _set_attr(cmds, ls, "enable2", True)
    cmds.connectAttr(f"{base}.outColor", f"{ls}.input1", force=True)
    cmds.connectAttr(f"{top}.outColor", f"{ls}.input2", force=True)
    cmds.connectAttr(f"{fr}.outValue", f"{ls}.mix2", force=True)
    _assign(cmds, hero, ls, "HeroSG")
    return cam, cam_shape


def _case_ai_layer_rgba(cmds, silica, case_dir: Path):
    cam, cam_shape, hero, _ = _base_scene(cmds, silica)
    lr = cmds.shadingNode("aiLayerRgba", asTexture=True, name="TestLayerRgba")
    _set_attr(cmds, lr, "enable1", True)
    _set_attr(cmds, lr, "input1", (0.85, 0.2, 0.15))
    _set_attr(cmds, lr, "mix1", 0.5)
    _set_attr(cmds, lr, "operation1", 0)  # over
    _set_attr(cmds, lr, "enable2", True)
    _set_attr(cmds, lr, "input2", (0.15, 0.3, 0.85))
    _set_attr(cmds, lr, "mix2", 1.0)
    _set_attr(cmds, lr, "operation2", 0)
    mat = _hero_standard(cmds)
    cmds.connectAttr(f"{lr}.outColor", f"{mat}.baseColor", force=True)
    _assign(cmds, hero, mat, "HeroSG")
    return cam, cam_shape


def _case_ai_car_paint(cmds, silica, case_dir: Path):
    cam, cam_shape, hero, _ = _base_scene(cmds, silica)
    cp = cmds.shadingNode("aiCarPaint", asShader=True, name="TestCarPaint")
    _set_attr(cmds, cp, "base", 0.85)
    _set_attr(cmds, cp, "baseColor", (0.05, 0.2, 0.75))
    _set_attr(cmds, cp, "specularRoughness", 0.15)
    _set_attr(cmds, cp, "coat", 1.0)
    _set_attr(cmds, cp, "coatRoughness", 0.04)
    _set_attr(cmds, cp, "flakeDensity", 0.35)
    _set_attr(cmds, cp, "flakeScale", 0.02)
    _assign(cmds, hero, cp, "HeroSG")
    return cam, cam_shape


def _case_ai_toon(cmds, silica, case_dir: Path):
    cam, cam_shape, hero, _ = _base_scene(cmds, silica)
    toon = cmds.shadingNode("aiToon", asShader=True, name="TestToon")
    _set_attr(cmds, toon, "base", 0.9)
    _set_attr(cmds, toon, "baseColor", (0.8, 0.45, 0.15))
    _assign(cmds, hero, toon, "HeroSG")
    return cam, cam_shape


def _case_ai_shadow_matte(cmds, silica, case_dir: Path):
    cam, cam_shape, hero, ground = _base_scene(cmds, silica, transparent_bg=True)
    hero_mat = _hero_standard(cmds)
    _set_attr(cmds, hero_mat, "baseColor", (0.7, 0.2, 0.2))
    _assign(cmds, hero, hero_mat, "HeroSG")
    sm = cmds.shadingNode("aiShadowMatte", asShader=True, name="TestShadowMatte")
    _assign(cmds, ground, sm, "GroundShadowCatcherSG")
    return cam, cam_shape


def _case_ai_matte(cmds, silica, case_dir: Path):
    cam, cam_shape, hero, _ = _base_scene(cmds, silica, transparent_bg=True)
    matte = cmds.shadingNode("aiMatte", asShader=True, name="TestMatte")
    _set_attr(cmds, matte, "color", (0.0, 0.0, 0.0))
    if cmds.attributeQuery("colorA", node=matte, exists=True):
        _set_attr(cmds, matte, "colorA", 0.0)
    _set_attr(cmds, matte, "opacity", (1.0, 1.0, 1.0))
    _assign(cmds, hero, matte, "HeroSG")
    return cam, cam_shape


def _case_ai_clip_geo(cmds, silica, case_dir: Path):
    cam, cam_shape, hero, _ = _base_scene(cmds, silica)
    hero_mat = _hero_standard(cmds)
    _set_attr(cmds, hero_mat, "baseColor", (0.2, 0.65, 0.3))
    _assign(cmds, hero, hero_mat, "HeroSG")
    clipper = cmds.polyCube(name="ClipBox", width=1.4, height=1.4, depth=1.4, constructionHistory=False)[0]
    cmds.move(0.7, 1.2, 0.4, clipper)
    cg = cmds.shadingNode("aiClipGeo", asShader=True, name="TestClipGeo")
    _assign(cmds, clipper, cg, "ClipGeoSG")
    return cam, cam_shape


@dataclass(frozen=True)
class CaseSpec:
    builder: object
    ratio_min: float | None = 0.97
    ratio_max: float | None = 1.03
    corr_min: float | None = 0.99
    transparent_bg: bool = False
    expect_warning: str | None = None
    mode: str = "rgb"  # "rgb" | "holdout" | "warning_only"
    known_difference: str | None = None


CASES: dict[str, CaseSpec] = {
    "ai_image": CaseSpec(_case_ai_image, 0.97, 1.03, 0.99),
    "ai_ramp_rgb": CaseSpec(_case_ai_ramp_rgb, 0.97, 1.03, 0.99),
    "ai_ramp_float": CaseSpec(_case_ai_ramp_float, 0.97, 1.03, 0.99),
    "ai_triplanar": CaseSpec(_case_ai_triplanar, 0.97, 1.03, 0.98),
    "ai_two_sided": CaseSpec(_case_ai_two_sided, 0.97, 1.03, 0.99),
    "ai_user_data_color": CaseSpec(_case_ai_user_data_color, 0.97, 1.03, 0.99),
    "ai_user_data_float": CaseSpec(_case_ai_user_data_float, 0.97, 1.03, 0.99),
    "ai_facing_ratio": CaseSpec(_case_ai_facing_ratio, 0.97, 1.03, 0.99),
    "ai_layer_shader": CaseSpec(_case_ai_layer_shader, 0.97, 1.03, 0.99),
    "ai_layer_rgba": CaseSpec(_case_ai_layer_rgba, 0.97, 1.03, 0.99),
    "ai_ambient_occlusion": CaseSpec(
        _case_ai_ambient_occlusion, 0.90, 1.10, 0.95,
        known_difference="Cycles ambient_occlusion and Arnold AO differ slightly in hemisphere ray bias",
    ),
    "ai_round_corners": CaseSpec(
        _case_ai_round_corners, 0.90, 1.10, 0.95,
        known_difference="Cycles bevel uses stochastic disk sampling vs Arnold round_corners normal blend",
    ),
    "ai_curvature": CaseSpec(
        _case_ai_curvature, 0.50, 1.60, 0.70,
        expect_warning="approximated",
        known_difference=(
            "Cycles approximates Arnold ray-traced curvature using inverted ambient_occlusion "
            "(measured baseline: ratio 0.904, corr 0.778)"
        ),
    ),
    "ai_wireframe": CaseSpec(
        _case_ai_wireframe, 0.85, 1.15, 0.85,
        known_difference="Cycles wireframe pixel-width metric differs slightly from Arnold raster-space filter",
    ),
    "ai_car_paint": CaseSpec(
        _case_ai_car_paint, 0.70, 1.35, 0.45,
        expect_warning="approximated",
        known_difference=(
            "Cycles Principled BSDF + procedural Voronoi flakes approximates Arnold analytical car_paint; "
            "flake pattern differs pixel-by-pixel (measured baseline: ratio 0.889, corr 0.512)"
        ),
    ),
    "ai_toon": CaseSpec(
        _case_ai_toon, None, None, None,
        expect_warning="not supported",
        mode="warning_only",
        known_difference="aiToon edge detection and cel tonemapping are not supported in Cycles",
    ),
    "ai_shadow_matte": CaseSpec(
        _case_ai_shadow_matte, 0.80, 1.25, 0.90,
        transparent_bg=True,
        known_difference=(
            "Cycles approximate shadow catcher over transparent background vs Arnold shadow_matte "
            "(measured baseline: ratio 1.209)"
        ),
    ),
    "ai_matte": CaseSpec(
        _case_ai_matte, None, None, None,
        transparent_bg=True,
        mode="holdout",
        known_difference="Cycles holdout produces transparent black (0, 0, 0, 0) on camera rays",
    ),
    "ai_clip_geo": CaseSpec(
        _case_ai_clip_geo, None, None, None,
        expect_warning="not supported",
        mode="warning_only",
        known_difference=(
            "aiClipGeo boolean ray clipping is not supported in Cycles; clip mesh renders transparent "
            "(measured baseline: corr 0.788)"
        ),
    ),
    "ai_ao_motion_blur": CaseSpec(_case_ai_ao_motion_blur, 0.85, 1.15, 0.95),
}
ALL_CASES = tuple(CASES)


def measure_rgb(cycles_rgb, kick_rgb) -> dict:
    import numpy as np

    c_luma = cycles_rgb.mean(axis=2)
    k_luma = kick_rgb.mean(axis=2)
    peak = float(k_luma.max())
    mask = k_luma > (peak * 0.05) if peak > 1e-6 else np.ones_like(k_luma, dtype=bool)
    c_vals = c_luma[mask]
    k_vals = k_luma[mask]
    mean_c = float(c_vals.mean())
    mean_k = float(k_vals.mean())
    ratio = float(mean_c / mean_k) if mean_k > 1e-7 else None
    corr = float(np.corrcoef(c_vals, k_vals)[0, 1]) if c_vals.std() > 1e-7 and k_vals.std() > 1e-7 else 1.0
    return {
        "lit_pixels": int(mask.sum()),
        "mean_luma_cycles": round(mean_c, 6),
        "mean_luma_kick": round(mean_k, 6),
        "mean_luma_ratio": round(ratio, 5) if ratio is not None else None,
        "luma_corr": round(corr, 6) if corr is not None else None,
    }


def _cycles_cmd(install, usd: Path, report: dict, out: Path, device: str, *,
                transparent_bg: bool = False, ocio_config=None) -> list[str]:
    ocio = ["--ocio-config", str(ocio_config)] if ocio_config else []
    opaque = [] if transparent_bg else ["--opaque"]
    return [
        str(install.driver),
        *ocio,
        "--quiet",
        "--input", str(usd),
        "--camera", report["camera"],
        "--device", device,
        "--width", str(SIZE),
        "--height", str(SIZE),
        "--samples", str(SPP),
        "--max-bounces", "2",
        "--diffuse-bounces", "1",
        "--glossy-bounces", "1",
        *opaque,
        "--output", f"beauty={out}",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path)
    parser.add_argument("--device", choices=("CPU", "METAL"), default="METAL")
    parser.add_argument("--cases", default="", help="Comma-separated subset of cases to run")
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK", "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    parser.add_argument("--no-kick", action="store_true", help="Skip Arnold kick comparison (run Maya export + Cycles render + warnings/pixel checks only)")
    args = parser.parse_args([a for a in sys.argv[1:] if not a.endswith(".py")])

    selected = tuple(c.strip() for c in args.cases.split(",") if c.strip()) if args.cases else ALL_CASES
    unknown = [c for c in selected if c not in CASES]
    if unknown:
        parser.error(f"Unknown case(s): {', '.join(unknown)}. Valid: {', '.join(ALL_CASES)}")

    scratch = None
    if args.out is None:
        scratch = TemporaryDirectory(prefix="silica-ai-utility-")
        args.out = Path(scratch.name)
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)

    import maya.standalone

    maya.standalone.initialize(name="python")
    try:
        from maya import cmds

        import arnold_reference
        import cycles_render
        import numpy as np
        import silica_maya as silica
        import silica_pipeline as pipeline
        from verify_cycles_final_frame import read

        cmds.loadPlugin("mayaUsdPlugin", quiet=True)
        cmds.loadPlugin("mtoa", quiet=True)

        install = cycles_render.require_install()
        oiiotool = args.oiiotool or pipeline.find_tool("oiiotool")
        if not oiiotool:
            parser.error("set --oiiotool to the OpenImageIO executable")

        results = {}
        failures = []
        for case in selected:
            spec = CASES[case]
            case_dir = root / case
            case_dir.mkdir(parents=True, exist_ok=True)
            cam, cam_shape = spec.builder(cmds, silica, case_dir)
            arnold_reference.use_reference_rendering_space(cmds)

            usd = case_dir / f"{case}.usda"
            cycles_exr = case_dir / "cycles.exr"
            report = cycles_render.export_stage(cmds, usd, camera=cam, width=SIZE, height=SIZE, spp=SPP)
            with (case_dir / "cycles.log").open("w") as log:
                subprocess.run(
                    _cycles_cmd(install, usd, report, cycles_exr, args.device,
                                transparent_bg=spec.transparent_bg,
                                ocio_config=cycles_render.resolve_maya_ocio_config(cmds)[0]),
                    env=install.env(),
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )

            cycles_rgb = read(oiiotool, cycles_exr, "R,G,B")
            if not np.isfinite(cycles_rgb).all():
                failures.append(f"{case}: Cycles output contains NaN/Inf")

            if args.no_kick:
                c_luma = cycles_rgb.mean(axis=2)
                metrics = {
                    "mean_luma_cycles": round(float(c_luma.mean()), 6),
                    "max_luma_cycles": round(float(c_luma.max()), 6),
                    "kick_skipped": True,
                }
                if spec.mode == "rgb" and float(c_luma.max()) < 1e-4:
                    failures.append(f"{case}: Cycles render is completely black (max_luma={c_luma.max()})")
            else:
                kick_exr = arnold_reference.export_and_render_ass(
                    cmds,
                    cam_shape,
                    case_dir,
                    width=SIZE,
                    height=SIZE,
                    aa=ARNOLD_AA,
                    kick=args.kick,
                    ass_name=f"{case}.ass",
                    diffuse_depth=1,
                    specular_depth=1,
                    transmission_depth=1,
                    total_depth=2,
                )
                kick_rgb = read(oiiotool, kick_exr, "R,G,B")
                metrics = measure_rgb(cycles_rgb, kick_rgb)

            raw_warnings = report.get("warnings") or {}
            if isinstance(raw_warnings, dict):
                warnings_list = [str(msg) for msgs in raw_warnings.values()
                                 for msg in (msgs if isinstance(msgs, (list, tuple)) else [msgs])]
            else:
                warnings_list = [str(w) for w in raw_warnings]
            warnings_blob = " ".join(warnings_list).lower()
            if spec.expect_warning and spec.expect_warning.lower() not in warnings_blob:
                failures.append(f"{case}: expected warning containing {spec.expect_warning!r}, got {warnings_list}")

            if spec.mode == "holdout":
                cy_a = read(oiiotool, cycles_exr, "A")
                h, w = cy_a.shape
                center_rgb = float(cycles_rgb[h // 2 - 8:h // 2 + 8, w // 2 - 8:w // 2 + 8, :].mean())
                center_a = float(cy_a[h // 2 - 8:h // 2 + 8, w // 2 - 8:w // 2 + 8].mean())
                metrics.update(center_rgb_cycles=round(center_rgb, 6), center_alpha_cycles=round(center_a, 6))
                if center_rgb > 0.01 or center_a > 0.05:
                    failures.append(f"{case}: holdout center expected (rgb<=0.01, alpha<=0.05), got ({center_rgb}, {center_a})")
            elif spec.mode == "rgb" and not args.no_kick:
                ratio = metrics["mean_luma_ratio"]
                corr = metrics["luma_corr"]
                if spec.ratio_min is not None and (ratio is None or not (spec.ratio_min <= ratio <= spec.ratio_max)):
                    failures.append(f"{case}: mean_luma_ratio={ratio} (expected [{spec.ratio_min}, {spec.ratio_max}])")
                if spec.corr_min is not None and (corr is None or corr < spec.corr_min):
                    failures.append(f"{case}: luma_corr={corr} (expected >= {spec.corr_min})")

            record = {
                "case": case,
                "mode": spec.mode,
                "known_difference": spec.known_difference,
                "warnings": warnings_list,
                **metrics,
            }
            results[case] = record
            print(json.dumps(record), flush=True)

        (root / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        assert not failures, "\n".join(failures)
        print(f"PASS all {len(selected)} ai utility shader cases")
    finally:
        maya.standalone.uninitialize()
        if scratch is not None:
            scratch.cleanup()


if __name__ == "__main__":
    main()
