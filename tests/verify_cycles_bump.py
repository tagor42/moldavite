"""Bump and normal mapping of aiStandardSurface in Cycles against Arnold (kick).

Every case renders a flat sphere (or plane) and the same object with a bump or normal network in both renderers and
compares the bump contribution D = bump - flat (Rec.709 luminance, the lit area only):
  * the std ratio of D (Cycles / Arnold) and the correlation of the two D images: contrast and pattern,
  * the 95th percentile of |D| after a 5 x 5 box blur (fine noise averaged away), as a ratio,
  * the mean of D as a ratio (the cases with a constant slope, where D has no pattern),
  * the level bias: how far the mean of D (the brightness change the bump makes) is from Arnold's, in units of the flat
    mean luminance (a subsurface lobe split from its specular must keep the specular's darkening of the base),
  * the flat ratio: the same object without the network, so a change in a material that has no bump shows here.
Cases: skin pores (SSS skin, bump and normal map, directional and dome), fabric normal maps (strength 1 and 2), leather
with a coat normal, a procedural ramp bump, and a plane with an eggcrate height map swept over the bump depth, the
texture resolution (128 - 2048 px), the bit depth (8 / 16), the object scale (0.2 - 5) and the UV repeat; a constant
tilted normal map (a steep normal map's slope everywhere) on a specular-only sphere and on OpenPBR fuzz alone, on the
base and on the coat normal. The textures are generated here (tests/bump_textures.py).

What the mapping does (cycles_graph_procedural.py, cycles_materials.py): a bump2d / aiBump2d height is a Cycles bump in
object space (use_object_space) with distance = bumpDepth, because Arnold displaces along the object-space normal; an
aiNormalMap strength is not capped (Arnold blends the normal with the unperturbed one, also above 1); a coat normal
follows its own network; the subsurface lobe of Standard Surface ignores the bump in Arnold, so it does here. Moldavite's
Cycles kernel (hdcycles-viewport.patch) gives the specular lobes over a bump or normal map Arnold's shadow terminator term
(Chiang et al. 2019; upstream Cycles had none: a 39 degree tilt was 1.5x Arnold's under the dome), and OpenPBR fuzz
follows no normal map, as in Arnold (a negative sheen_roughness, see cycles_materials.py).

Refresh the reference with SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_bump.py. The normal run reads it
without invoking kick.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import sys
import zlib
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "tests"), str(PROJECT / "maya_scripts")]

import arnold_reference
import attribute_sweep as sweep
import bump_textures as texgen

REFERENCE = Path(__file__).stem
SIZE, SPP, ARNOLD_AA = 192, 128, 16
BLUR = 5
LUMA = np.asarray(sweep.REC709_LUMA)

# Measured on 6 Dec 2026 (kick 7.5.4, 192 px, 128 spp): see BANDS. Defaults for a plain diffuse + specular object.
DEFAULT = dict(flat=(0.95, 1.05), std=(0.90, 1.20), corr=0.95, blur_p95=(0.85, 1.20), bias=0.03)
DIR = {"kind": "dir", "theta": 50, "phi": 30, "intensity": 3.0}
DIR_PLANE = {"kind": "dir", "theta": 55, "phi": 30, "intensity": 2.5}
DOME = {"kind": "dome"}
SKIN = {"base": 1.0, "baseColor": [0.8, 0.5, 0.4], "specular": 0.6, "specularRoughness": 0.4, "subsurface": 1.0,
        "subsurfaceColor": [0.85, 0.45, 0.35], "subsurfaceRadius": [1.0, 0.4, 0.2], "subsurfaceScale": 0.05,
        "subsurfaceType": 1}
CLOTH = {"baseColor": [0.4, 0.15, 0.1], "specular": 0.2, "specularRoughness": 0.6, "sheen": 0.0}
LEATHER = {"baseColor": [0.25, 0.12, 0.06], "specular": 0.5, "specularRoughness": 0.5, "coat": 1.0,
           "coatRoughness": 0.15}
SPHERE = {"geo": "sphere", "size": 2.0}
SPECULAR_ONLY = {"base": 0.0, "baseColor": [0.0, 0.0, 0.0], "specular": 1.0}
FUZZ_ONLY = {"baseWeight": 0.0, "baseColor": [0.0, 0.0, 0.0], "specularWeight": 0.0, "fuzzWeight": 1.0,
             "fuzzColor": [1.0, 1.0, 1.0], "fuzzRoughness": 0.5}


def pores(**extra):
    return {"pattern": "pores", "res": 1024, "bits": 16, "cells": 24, "radius": 0.3, **extra}


def weave(**extra):
    return {"pattern": "weave", "k": 24, "res": 1024, "bits": 8, **extra}


def egg(**extra):
    return {"pattern": "eggcrate", "k": 4, "res": 512, "bits": 8, **extra}


def tilt(degrees):
    """A constant tangent-space normal tilted by degrees (azimuth 225: towards -u, -v)."""
    return {"pattern": "tilt", "tilt": degrees, "azimuth": 225, "res": 16, "bits": 16}


CASES: dict = {}


def case(name, **spec):
    CASES[name] = spec


for light, tag in ((DIR, "dir"), (DOME, "dome")):
    # Under a dome the pores' contrast is a few thousandths and the subsurface random walk's noise differs between the
    # flat and bumped renders (different closures, different sampling sequence): more samples.
    case(f"skin_pore_bump_{tag}", **SPHERE, light=light, attrs=SKIN, net={"kind": "bump", "tex": pores(), "depth": 0.03},
         **({"spp": 1024} if tag == "dome" else {}))
    case(f"fabric_normal_map_{tag}", **SPHERE, light=light, attrs=CLOTH,
         net={"kind": "ainormal", "tex": weave(depth=0.02)})
    case(f"leather_coat_normal_{tag}", **SPHERE, light=light, attrs=LEATHER,
         net={"kind": "ainormal", "tex": pores(depth=0.03)}, coat_net={"kind": "ainormal", "tex": weave(depth=0.01)})
case("skin_pore_normal_map_dir", **SPHERE, light=DIR, attrs=SKIN, net={"kind": "ainormal", "tex": pores(depth=0.02)})
case("fabric_normal_strength2_dir", **SPHERE, light=DIR, attrs=CLOTH,
     net={"kind": "ainormal", "tex": weave(depth=0.01), "depth": 2.0})
case("procedural_ramp_bump_plane", light=DIR_PLANE, net={"kind": "proc", "type": "ramp", "out": "outColorR",
                                                          "depth": 0.1})
PLANE = dict(light=DIR_PLANE)
case("bump_plane_baseline", **PLANE, net={"kind": "bump", "tex": egg(), "depth": 0.05})
case("bump_plane_depth_0_3", **PLANE, net={"kind": "bump", "tex": egg(), "depth": 0.3})
case("bump_plane_res_128", **PLANE, net={"kind": "bump", "tex": egg(res=128), "depth": 0.05})
case("bump_plane_res_2048", **PLANE, net={"kind": "bump", "tex": egg(res=2048), "depth": 0.05})
case("bump_plane_16_bit", **PLANE, net={"kind": "bump", "tex": egg(bits=16), "depth": 0.05})
case("bump_plane_size_0_2", **PLANE, size=0.2, net={"kind": "bump", "tex": egg(), "depth": 0.05})
case("bump_plane_size_5", **PLANE, size=5.0, net={"kind": "bump", "tex": egg(), "depth": 0.05})
case("bump_plane_uv_repeat_3", **PLANE, net={"kind": "bump", "tex": egg(), "depth": 0.05, "repeat": [3, 3]})
case("specular_normal_tilt39_dome", **SPHERE, light=DOME, attrs={**SPECULAR_ONLY, "specularRoughness": 0.45},
     net={"kind": "ainormal", "tex": tilt(39)})
case("specular_normal_tilt20_rough02_dome", **SPHERE, light=DOME, attrs={**SPECULAR_ONLY, "specularRoughness": 0.2},
     net={"kind": "ainormal", "tex": tilt(20)})
case("fuzz_normal_tilt39_dome", **SPHERE, light=DOME, shader="openPBRSurface", attrs=FUZZ_ONLY,
     net={"kind": "ainormal", "tex": tilt(39)})
case("fuzz_coat_normal_tilt39_dome", **SPHERE, light=DOME, shader="openPBRSurface",
     attrs={**FUZZ_ONLY, "coatWeight": 0.0}, coat_net={"kind": "ainormal", "tex": tilt(39)},
     coat_attr="geometryCoatNormal")

# Measured on 6 Dec 2026 (kick 7.5.4, Cycles Metal; about 1.5x headroom for run-to-run noise). Before this mapping, same
# rig: skin pores (bump, normal map) 1.77 / 1.42 times Arnold's contrast at a correlation of 0.70 / 0.79 under a
# distant light and 3.3 / 2.4 at 0.64 under a dome (the subsurface lobe took the bump, Arnold's does not); a leather
# coat normal was ignored (0.05 times, correlation 0.18); a normal map strength above 2 was capped; every height bump
# of Cycles was in tangent space with a fixed 8-bit Sobel strength. The level bias on a plane is Arnold's light-facing
# clamp (the shaded ratio is limited to 2 - cos(theta)), which makes its bump darker on average (the mean ratio 0.6)
# and grows with the slope: depth 0.3 and UV repeat 3 triple it.
SKIN_BAND = dict(std=(0.92, 1.15), corr=0.92, blur_p95=(0.80, 1.15), bias=0.025)
BANDS: dict = {
    "skin_pore_bump_dir": SKIN_BAND,
    "skin_pore_normal_map_dir": SKIN_BAND,
    # A few thousandths of contrast: Arnold's reference render (AA 16) and the random walk's noise approach the pores'
    # size. With the glossy split (6 Dec 2026 audit) 1.07 / 0.93; the two-Principled split read 1.34 / 0.73.
    "skin_pore_bump_dome": dict(std=(0.90, 1.35), corr=0.80, blur_p95=(0.80, 1.40), bias=0.03),
    # A constant slope: D has no pattern, only a level. Arnold's std is zero, so only the mean is compared.
    "procedural_ramp_bump_plane": dict(constant=True, mean=(0.90, 1.10), bias=0.02),
    "bump_plane_size_0_2": dict(std=(0.95, 1.20), bias=0.05),
    "bump_plane_depth_0_3": dict(std=(0.95, 1.30), bias=0.10),
    "bump_plane_uv_repeat_3": dict(std=(0.95, 1.25), bias=0.10),
    # OpenPBR fuzz: Arnold's D is zero (noise only), so only the level is compared.
    "fuzz_normal_tilt39_dome": dict(level=True, bias=0.02),
    "fuzz_coat_normal_tilt39_dome": dict(level=True, bias=0.02),
}


# ---------------------------------------------------------------- reference encoding
def encode(array):
    data = zlib.compress(np.asarray(array, dtype=np.float16).tobytes(), 9)
    return base64.b64encode(data).decode("ascii")


def decode(text, size):
    raw = zlib.decompress(base64.b64decode(text))
    return np.frombuffer(raw, dtype=np.float16).astype(np.float64).reshape(size, size)


# ---------------------------------------------------------------- metrics
def blur(x, n=BLUR):
    pad = n // 2
    xp = np.pad(x, pad, mode="edge")
    out = np.zeros_like(x)
    for i in range(n):
        for j in range(n):
            out += xp[i:i + x.shape[0], j:j + x.shape[1]]
    return out / (n * n)


def mask_for(geo, size=SIZE):
    y, x = np.mgrid[0:size, 0:size]
    cx, cy = (x + 0.5) / size - 0.5, (y + 0.5) / size - 0.5
    if geo == "sphere":
        return np.hypot(cx, cy) < 0.5 / 1.2 * 0.85
    return (np.abs(cx) < 0.35) & (np.abs(cy) < 0.35)


def compare(d_cycles, d_arnold, mask, flat_mean):
    a, c = d_arnold[mask], d_cycles[mask]
    result = {"std": float(c.std() / max(a.std(), 1e-12)),
              "bias": float((c.mean() - a.mean()) / flat_mean),
              "corr": float(np.corrcoef(a, c)[0, 1]) if a.std() > 1e-9 and c.std() > 1e-9 else float("nan"),
              "mean": float(c.mean() / a.mean()) if abs(a.mean()) > 1e-9 else float("nan")}
    ba, bc = blur(d_arnold)[mask], blur(d_cycles)[mask]
    result["blur_p95"] = float(np.percentile(np.abs(bc), 95) / max(np.percentile(np.abs(ba), 95), 1e-12))
    return result


# ---------------------------------------------------------------- scene
def png_or_exr(texdir, tex, uv_size, oiiotool):
    key = json.dumps(tex, sort_keys=True) + f"|{uv_size}"
    name = hashlib.sha1(key.encode()).hexdigest()[:12]
    bits = tex.get("bits", 8)
    path = Path(texdir) / f"{tex['pattern']}_{tex['kind']}_{tex['res']}_{bits}_{name}.{'exr' if bits == 32 else 'png'}"
    if path.exists():
        return path
    if tex["pattern"] == "tilt":
        t, a = math.radians(tex["tilt"]), math.radians(tex["azimuth"])
        normal = np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t)])
        texgen.write_png(path, np.broadcast_to(texgen.encode_normals(normal), (tex["res"], tex["res"], 3)), bits)
        return path
    kwargs = {k: tex[k] for k in ("k", "cells", "radius", "seed") if k in tex}
    height, hu, hv = texgen.PATTERNS[tex["pattern"]](tex["res"], **kwargs)
    if tex["kind"] == "height":
        image = height
    else:
        image = texgen.encode_normals(texgen.normals_from_height(hu, hv, tex["depth"], uv_size))
    if bits == 32:
        texgen.write_exr(path, image, oiiotool)
    else:
        texgen.write_png(path, image, bits)
    return path


def place_node(cmds, repeat=(1, 1)):
    place = cmds.shadingNode("place2dTexture", asUtility=True)
    cmds.setAttr(f"{place}.repeatUV", repeat[0], repeat[1], type="double2")
    return place


def hook(cmds, place, node):
    for attr in ("coverage", "translateFrame", "rotateFrame", "mirrorU", "mirrorV", "stagger", "wrapU", "wrapV",
                 "repeatUV", "offset", "rotateUV", "noiseUV", "vertexUvOne", "vertexUvTwo", "vertexUvThree",
                 "vertexCameraOne"):
        if cmds.attributeQuery(attr, node=node, exists=True):
            cmds.connectAttr(f"{place}.{attr}", f"{node}.{attr}", force=True)
    cmds.connectAttr(f"{place}.outUV", f"{node}.uvCoord", force=True)
    cmds.connectAttr(f"{place}.outUvFilterSize", f"{node}.uvFilterSize", force=True)


def file_node(cmds, path, repeat):
    node = cmds.shadingNode("file", asTexture=True)
    cmds.setAttr(f"{node}.fileTextureName", str(path), type="string")
    cmds.setAttr(f"{node}.colorSpace", "Raw", type="string")
    cmds.setAttr(f"{node}.ignoreColorSpaceFileRules", True)
    cmds.setAttr(f"{node}.alphaIsLuminance", True)
    hook(cmds, place_node(cmds, repeat), node)
    return node


def build_net(cmds, net, texdir, uv_size, oiiotool):
    """The plug that feeds normalCamera / coatNormal."""
    kind = net["kind"]
    repeat = tuple(net.get("repeat", (1, 1)))
    if kind == "bump":
        image = file_node(cmds, png_or_exr(texdir, {**net["tex"], "kind": "height"}, uv_size, oiiotool), repeat)
        bump = cmds.shadingNode("bump2d", asUtility=True)
        cmds.setAttr(f"{bump}.bumpInterp", 0)
        cmds.setAttr(f"{bump}.bumpDepth", net["depth"])
        cmds.connectAttr(f"{image}.outAlpha", f"{bump}.bumpValue")
        return f"{bump}.outNormal"
    if kind == "ainormal":
        tex = {**net["tex"], "kind": "normal"}
        image = file_node(cmds, png_or_exr(texdir, tex, uv_size, oiiotool), repeat)
        node = cmds.shadingNode("aiNormalMap", asUtility=True)
        cmds.setAttr(f"{node}.strength", net.get("depth", 1.0))
        cmds.connectAttr(f"{image}.outColor", f"{node}.input")
        return f"{node}.outValue"
    if kind == "proc":
        texture = cmds.shadingNode(net["type"], asTexture=True)
        hook(cmds, place_node(cmds, repeat), texture)
        bump = cmds.shadingNode("bump2d", asUtility=True)
        cmds.setAttr(f"{bump}.bumpDepth", net["depth"])
        cmds.connectAttr(f"{texture}.{net.get('out', 'outAlpha')}", f"{bump}.bumpValue")
        return f"{bump}.outNormal"
    raise ValueError(kind)


def aim_rotation(cmds, to_light):
    locator = cmds.spaceLocator()[0]
    cmds.move(*[c * 10 for c in to_light], locator)
    target = cmds.createNode("transform")
    constraint = cmds.aimConstraint(target, locator, aimVector=(0, 0, -1), upVector=(0, 1, 0), worldUpType="vector",
                                    worldUpVector=(0, 1, 0))[0]
    rotation = cmds.getAttr(f"{locator}.rotate")[0]
    cmds.delete(constraint, locator, target)
    return rotation


def build_scene(cmds, silica, spec, texdir, table, dome_hdr, oiiotool, *, bumped):
    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm")
    cmds.currentTime(1, edit=True)
    sweep._set_rec709_rendering_space(cmds)
    globals_node = silica.ensure_globals_node()
    for attr in ("exportAovs", "exportLightGroups", "adaptiveSampling", "enableDenoise", "enableMotionBlur",
                 "enableDof"):
        if cmds.attributeQuery(attr, node=globals_node, exists=True):
            cmds.setAttr(f"{globals_node}.{attr}", False)
    for attr, value in (("lightsVisibleInCamera", False), ("transparentBackground", False),
                        ("lockSamplingPattern", True), ("samplingSeed", sweep.DEFAULT_SEED)):
        if cmds.attributeQuery(attr, node=globals_node, exists=True):
            cmds.setAttr(f"{globals_node}.{attr}", value)

    size = float(spec.get("size", 2.0))
    geo = spec.get("geo", "plane")
    camera, camera_shape = cmds.camera(name="BumpCam", orthographic=True, orthographicWidth=size * 1.2)
    cmds.setAttr(f"{camera_shape}.horizontalFilmAperture", 36.0 / 25.4)
    cmds.setAttr(f"{camera_shape}.verticalFilmAperture", 36.0 / 25.4)
    cmds.setAttr(f"{camera_shape}.filmFit", 1)
    cmds.setAttr(f"{camera_shape}.nearClipPlane", 0.01 * size)
    cmds.setAttr(f"{camera_shape}.farClipPlane", 100 * size)
    cmds.move(0, 0, 10 * size, camera)
    if geo == "plane":
        obj = cmds.polyPlane(name="BumpObj", width=size, height=size, axis=(0, 0, 1), subdivisionsX=1,
                             subdivisionsY=1, constructionHistory=False)[0]
    else:
        obj = cmds.polySphere(name="BumpObj", radius=size / 2, subdivisionsAxis=96, subdivisionsHeight=64,
                              constructionHistory=False)[0]
    material = cmds.shadingNode(spec.get("shader", "aiStandardSurface"), asShader=True, name="BumpMat")
    group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="BumpSG")
    cmds.connectAttr(f"{material}.outColor", f"{group}.surfaceShader", force=True)
    cmds.sets(obj, edit=True, forceElement=group)
    for attr, value in {"base": 1.0, "baseColor": [0.5, 0.5, 0.5], "specular": 0.0, **spec.get("attrs", {})}.items():
        sweep._set_attr(cmds, material, attr, value)
    uv_size = size if geo == "plane" else math.pi * size
    if bumped and spec.get("net"):
        cmds.connectAttr(build_net(cmds, spec["net"], texdir, uv_size, oiiotool), f"{material}.normalCamera",
                         force=True)
    if bumped and spec.get("coat_net"):
        cmds.connectAttr(build_net(cmds, spec["coat_net"], texdir, uv_size, oiiotool),
                         f"{material}.{spec.get('coat_attr', 'coatNormal')}", force=True)
    light = spec["light"]
    if light["kind"] == "dir":
        theta, phi = math.radians(light["theta"]), math.radians(light.get("phi", 0))
        to_light = (math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta))
        transform, shape = sweep._create_light_shape(cmds, "directionalLight", "BumpLight")
        cmds.setAttr(f"{transform}.rotate", *aim_rotation(cmds, to_light), type="double3")
        sweep._set_attr(cmds, shape, "intensity", float(light["intensity"]))
        sweep._set_attr(cmds, shape, "aiAngle", 0.0)
        sweep._set_attr(cmds, shape, "aiExposure", 0.0)
    else:
        sweep._add_rig_lighting(cmds, "dome", table["lightings"], table["rig"], dome_hdr)
    return camera, camera_shape


def flat_key(spec):
    stripped = {k: v for k, v in spec.items() if k not in ("net", "coat_net")}
    return hashlib.sha1(json.dumps(stripped, sort_keys=True).encode()).hexdigest()[:10]


# ---------------------------------------------------------------- run
def luminance(rgb):
    return np.asarray(rgb, dtype=np.float64)[..., :3] @ LUMA


def verify(cmds, root, args):
    import cycles_preview
    import cycles_render
    import silica_maya
    import silica_pipeline as pipeline

    if args.cases:
        wanted = args.cases.split(",")
        for name in list(CASES):
            if name not in wanted:
                del CASES[name]
    table = sweep.load_case_table()
    oiiotool = args.oiiotool or pipeline.find_tool("oiiotool", sweep.DEFAULT_OIIOTOOL_FALLBACKS)
    assert oiiotool, "oiiotool not found"
    install = cycles_render.require_install()
    dome_hdr, ies = root / "sweep_dome.hdr", root / "sweep_fixture.ies"
    asset_hashes = {str(dome_hdr): sweep.write_dome_hdr(dome_hdr), str(ies): sweep.write_ies_fixture(ies)}
    texdir = root / "tex"
    texdir.mkdir()
    refresh = arnold_reference.refresh_requested()
    mtoa_version = str(cmds.pluginInfo("mtoa", q=True, version=True) or "unknown")

    renders = {}                    # key -> Cycles luminance
    arnold = {}                     # key -> Arnold luminance (refresh only)
    session = cycles_preview.CyclesPreviewSession()
    try:
        jobs = {}
        for name, spec in CASES.items():
            jobs[name] = (spec, True)
            jobs.setdefault("flat_" + flat_key(spec), ({k: v for k, v in spec.items() if k not in ("net", "coat_net")},
                                                       False))
        for key, (spec, bumped) in jobs.items():
            case_dir = root / key
            case_dir.mkdir(exist_ok=True)
            camera, camera_shape = build_scene(cmds, silica_maya, spec, texdir, table, dome_hdr, oiiotool,
                                               bumped=bumped)
            if refresh:
                kick_rgb, *_ = sweep._render_kick_case(
                    cmds, camera_shape, case_dir, arnold_reference, pipeline, size=SIZE, aa=ARNOLD_AA, kick=args.kick,
                    mtoa_version=mtoa_version, cache_dir=None, asset_hashes=asset_hashes, oiiotool=oiiotool,
                    is_volume=False, keep_exr=False)
                arnold[key] = luminance(kick_rgb)
            cycles_rgb, _, _, warnings, _ = sweep._render_cycles_case(
                cmds, session, install, cycles_render, pipeline, camera, case_dir, size=SIZE,
                spp=int(spec.get("spp", SPP)), device="METAL",
                oiiotool=oiiotool, keep_exr=False, keep_usd=False)
            assert not warnings.get("materials"), (key, warnings)
            renders[key] = luminance(cycles_rgb)
    finally:
        session.close()

    if refresh:
        stored = {}
        for name, spec in CASES.items():
            flat = "flat_" + flat_key(spec)
            mask = mask_for(spec.get("geo", "plane"))
            stored[name] = {"d": encode(arnold[name] - arnold[flat]), "flat_mean": float(arnold[flat][mask].mean())}
        meta = arnold_reference.refresh_metadata(REFERENCE, args.kick, cmds, date.today().isoformat())
        arnold_reference.store(REFERENCE, stored, {**meta, "size": SIZE, "aa": ARNOLD_AA})
        print(f"Stored Arnold reference for {sorted(stored)}")
    reference = arnold_reference.load(REFERENCE, required_cases=CASES)

    failures = []
    for name, spec in CASES.items():
        flat = "flat_" + flat_key(spec)
        mask = mask_for(spec.get("geo", "plane"))
        entry = reference[name]
        measured = compare(renders[name] - renders[flat], decode(entry["d"], SIZE), mask, entry["flat_mean"])
        flat_ratio = float(renders[flat][mask].mean() / entry["flat_mean"])
        bands = {**DEFAULT, **BANDS.get(name, {})}
        constant = bool(bands.get("constant"))
        ok = bands["flat"][0] <= flat_ratio <= bands["flat"][1] and abs(measured["bias"]) <= bands["bias"]
        if bands.get("level"):
            pass
        elif constant:
            ok = ok and bands["mean"][0] <= measured["mean"] <= bands["mean"][1]
        else:
            ok = (ok and bands["std"][0] <= measured["std"] <= bands["std"][1]
                  and measured["corr"] >= bands["corr"]
                  and bands["blur_p95"][0] <= measured["blur_p95"] <= bands["blur_p95"][1])
        print(f"{'PASS' if ok else 'FAIL'} {name}: flat {flat_ratio:.3f}, D std ratio {measured['std']:.3f}, "
              f"corr {measured['corr']:.3f}, blurred p95 ratio {measured['blur_p95']:.3f}, mean ratio "
              f"{measured['mean']:.3f}, level bias {measured['bias']:+.4f}")
        if not ok:
            failures.append(name)
    assert not failures, f"bump / normal mapping differs from Arnold: {failures}"
    print("PASS Cycles bump and normal mapping match Arnold on every case")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", help="comma-separated case names (development; the reference is not refreshed)")
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK",
                                                        "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != __file__])

    import maya.standalone

    with TemporaryDirectory(prefix="silica-bump-") as scratch:
        root = Path(scratch).resolve()
        os.environ.setdefault("MAYA_APP_DIR", str(root / "prefs"))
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
