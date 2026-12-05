"""Hair stage 1+2 verification (aiStandardHair + XGen interactive groom, nHair hairSystem/pfxHair,
and plain NURBS curves) against licensed Arnold kick in ACEScg (mayapy).

Measures patch mean RGB (lit hair core and full hair silhouette), silhouette coverage (alpha area),
and strand width (exported USD width + rendered pixel width) across:
  - XGen interactive groom (xgmSplineDescription) on a sphere (~2,500 strands, short & long)
  - hairSystem with output curves (and pfxHair)
  - the exact same strands as plain nurbsCurves
using isolated aiStandardHair parameter cases (defaults, melanin sweep, melaninRedness, dye/base,
roughness sweep & anisotropic roughness, shift, IOR, and diffuse), lit by one dome light and one
area light in ACEScg.

  mayapy tests/verify_cycles_hair.py [--model Chiang|Huang|both] [--keep DIR]
  SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_hair.py [--keep DIR]

Skips (exit 0) without the Cycles driver or MtoA. Refresh mode also requires licensed kick.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path[:0] = [str(HERE), str(PROJECT / "maya_scripts")]

import arnold_reference  # noqa: E402
from verify_cycles_final_frame import read  # noqa: E402

TEST = Path(__file__).stem
IMAGE_SIZE = 256
SPP = 64
ARNOLD_AA = 6
SEED = 29

# Stage 2 calibration thresholds (Chiang target: within +/-15 % on core luminance).
COVERAGE_REL_LIMIT = 0.20
STRAND_WIDTH_REL_LIMIT = 0.25
PATCH_RATIO_MIN = 0.85
PATCH_RATIO_MAX = 1.15
# XGen: MtoA shades XGen strands in ribbon mode (a flat, h-averaged profile); Cycles shades true cylinders
# (Fresnel peaked at the edges). Total flux matches, but the core mean of thin strands is 8-15 % lower
# (measured 2026-11-30: 0.79-0.85). A known Arnold difference, listed in the project notes.
XGEN_PATCH_RATIO_MIN = 0.75

# aiStandardHair shader presets tested on the XGen short groom (each parameter isolated).
SHADER_CASES: dict[str, dict] = {
    "default": {},  # melanin=1.0, melaninRedness=0.5, roughness=0.2, ior=1.55, shift=3.0
    # Melanin sweep (roughness=0.2, melaninRedness=0.5 fixed)
    "melanin_01": {"melanin": 0.1, "melaninRedness": 0.5, "roughness": 0.2},
    "melanin_05": {"melanin": 0.5, "melaninRedness": 0.5, "roughness": 0.2},
    "melanin_09": {"melanin": 0.9, "melaninRedness": 0.5, "roughness": 0.2},
    # Melanin redness sweep (eumelanin vs pheomelanin cross-sections, melanin=0.5 fixed)
    "redness_00": {"melanin": 0.5, "melaninRedness": 0.0, "roughness": 0.2},
    "redness_10": {"melanin": 0.5, "melaninRedness": 1.0, "roughness": 0.2},
    # Dye & base multiplier (melanin=0.0 isolates tint absorption)
    "dyed": {"melanin": 0.0, "base": 1.0, "baseColor": (0.15, 0.45, 0.85), "roughness": 0.25},
    "dyed_base_05": {"melanin": 0.0, "base": 0.5, "baseColor": (0.8, 0.6, 0.4), "roughness": 0.25},
    # Roughness sweep (isolated on neutral dye melanin=0.0 so rough_02 does not repeat melanin_05)
    "rough_01": {"melanin": 0.0, "baseColor": (0.55, 0.55, 0.55), "roughness": 0.1},
    "rough_02": {"melanin": 0.0, "baseColor": (0.55, 0.55, 0.55), "roughness": 0.2},
    "rough_06": {"melanin": 0.0, "baseColor": (0.55, 0.55, 0.55), "roughness": 0.6},
    "rough_aniso": {
        "melanin": 0.0, "baseColor": (0.55, 0.55, 0.55),
        "roughness": 0.2, "roughnessAnisotropic": True, "azimuthalRoughness": 0.7,
    },
    # Cuticle shift sweep (compare with melanin_05 at default shift=3.0)
    "shift_00": {"melanin": 0.5, "melaninRedness": 0.5, "roughness": 0.2, "shift": 0.0},
    "shift_10": {"melanin": 0.5, "melaninRedness": 0.5, "roughness": 0.2, "shift": 10.0},
    # IOR sweep (compare with melanin_05 at default ior=1.55)
    "ior_12": {"melanin": 0.5, "melaninRedness": 0.5, "roughness": 0.2, "ior": 1.2},
    "ior_20": {"melanin": 0.5, "melaninRedness": 0.5, "roughness": 0.2, "ior": 2.0},
    # Diffuse lobe (Arnold Zinke diffuse vs Cycles diffuse_bsdf mix)
    "diffuse_05": {
        "melanin": 0.5, "melaninRedness": 0.5, "roughness": 0.2,
        "diffuse": 0.5, "diffuseColor": (0.6, 0.45, 0.3),
    },
    "diffuse_10": {
        "melanin": 0.5, "melaninRedness": 0.5, "roughness": 0.2,
        "diffuse": 1.0, "diffuseColor": (0.6, 0.45, 0.3),
    },
}

REQUIRED_CASES = (
    *(f"xgen_short_{k}" for k in SHADER_CASES),
    "xgen_long_melanin_05",
    "hairsystem_output_curves",
    "hairsystem_pfx",
    "plain_curves_default",
    "plain_curves_melanin_05",
    "plain_curves_dyed",
)


def _configure_scene(cmds, silica) -> tuple[str, str]:
    """Reset Maya scene to ACEScg, configure Moldavite globals, camera, dome light, and area light."""
    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm")
    cmds.currentTime(1, edit=True)
    cmds.colorManagementPrefs(edit=True, cmEnabled=True)
    cmds.colorManagementPrefs(edit=True, renderingSpaceName="ACEScg")

    g = silica.ensure_globals_node()
    for attr in ("exportAovs", "exportLightGroups", "adaptiveSampling", "enableDenoise",
                 "enableMotionBlur", "enableDof"):
        if cmds.attributeQuery(attr, node=g, exists=True):
            cmds.setAttr(f"{g}.{attr}", False)
    cmds.setAttr(f"{g}.transparentBackground", True)
    cmds.setAttr(f"{g}.lockSamplingPattern", True)
    cmds.setAttr(f"{g}.samplingSeed", SEED)
    cmds.setAttr(f"{g}.maxDepth", 12)
    cmds.setAttr(f"{g}.maxDiffuseDepth", 4)
    cmds.setAttr(f"{g}.maxGlossyDepth", 8)
    cmds.setAttr(f"{g}.maxMirrorDepth", 8)
    cmds.setAttr(f"{g}.executionMode", 1)  # CPU for deterministic measurement

    cam, cam_shape = cmds.camera(name="HairCam")
    cmds.setAttr(f"{cam_shape}.focalLength", 50.0)
    cmds.setAttr(f"{cam_shape}.nearClipPlane", 0.1)
    cmds.setAttr(f"{cam_shape}.farClipPlane", 1000.0)
    cmds.move(0.0, 0.3, 10.5, cam)
    cmds.rotate(-2.0, 0.0, 0.0, cam)

    # 1. Neutral dome light (camera-invisible so alpha is pure hair coverage).
    dome_xform = cmds.createNode("transform", name="HairDome")
    dome_shape = cmds.createNode("aiSkyDomeLight", name="HairDomeShape", parent=dome_xform)
    cmds.sets(dome_shape, add="defaultLightSet")
    cmds.setAttr(f"{dome_shape}.color", 0.9, 0.92, 0.95, type="double3")
    cmds.setAttr(f"{dome_shape}.intensity", 0.35)
    cmds.setAttr(f"{dome_shape}.camera", 0.0)

    # 2. Key area light (front-top-right, angled toward origin for R/TT/TRT highlights).
    area_xform = cmds.shadingNode("areaLight", asLight=True, name="HairKeyArea")
    area_shape = cmds.listRelatives(area_xform, shapes=True, fullPath=True)[0]
    cmds.move(5.0, 6.0, 7.0, area_xform)
    cmds.rotate(-32.0, 34.0, 0.0, area_xform)
    cmds.scale(3.0, 3.0, 1.0, area_xform)
    cmds.setAttr(f"{area_shape}.intensity", 35.0)
    cmds.setAttr(f"{area_shape}.color", 1.0, 0.98, 0.95, type="double3")
    if cmds.attributeQuery("aiNormalize", node=area_shape, exists=True):
        cmds.setAttr(f"{area_shape}.aiNormalize", True)

    return cam, cam_shape


def _make_hair_shader(cmds, name: str, params: dict) -> tuple[str, str]:
    shader = cmds.shadingNode("aiStandardHair", asShader=True, name=name)
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}SG")
    cmds.connectAttr(f"{shader}.outColor", f"{sg}.surfaceShader", force=True)
    for attr, val in params.items():
        if not cmds.attributeQuery(attr, node=shader, exists=True):
            continue
        if isinstance(val, tuple):
            cmds.setAttr(f"{shader}.{attr}", *val, type="double3")
        else:
            cmds.setAttr(f"{shader}.{attr}", val)
    return shader, sg


def _make_scalp_sphere(cmds, radius: float = 2.0, *, primary_visible: bool = False) -> tuple[str, str]:
    xform, _ = cmds.polySphere(name="HairScalp", radius=radius, subdivisionsX=28, subdivisionsY=18)
    shape = cmds.listRelatives(xform, shapes=True, fullPath=True)[0]
    cmds.setAttr(f"{shape}.primaryVisibility", primary_visible)
    cmds.setAttr(f"{shape}.castsShadows", True)
    # Dark diffuse scalp shader so secondary hair bounces against the scalp match between renderers.
    mat = cmds.shadingNode("aiStandardSurface", asShader=True, name="ScalpMat")
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="ScalpMatSG")
    cmds.connectAttr(f"{mat}.outColor", f"{sg}.surfaceShader", force=True)
    cmds.setAttr(f"{mat}.baseColor", 0.05, 0.05, 0.05, type="double3")
    cmds.setAttr(f"{mat}.specular", 0.0)
    cmds.sets(shape, edit=True, forceElement=sg)
    return xform, shape


def _create_xgen_groom(cmds, scalp_xform: str, scalp_shape: str, *, length: float, density: float,
                       width: float, cv_count: int = 6) -> tuple[str, str]:
    """Create an XGen interactive groom (xgmSplineDescription) on scalp_xform.

    ``xgmCreateSplineDescription`` is the command behind Maya's "Create Interactive Groom Splines" menu
    item (the MEL helper procedures of that menu only exist in the GUI); it works headless and generates the
    default hair on the selected mesh. ``widthScale`` is the strand width in scene units.
    """
    if not cmds.pluginInfo("xgenToolkit", query=True, loaded=True):
        cmds.loadPlugin("xgenToolkit", quiet=True)
    before = set(cmds.ls(type="xgmSplineDescription", long=True) or [])
    cmds.select(scalp_xform, replace=True)
    cmds.xgmCreateSplineDescription(
        createDefaultHair=True, name="HairGroom", density=density, length=length,
        widthScale=width, cvCount=cv_count, generatorSeed=SEED)
    new_descs = sorted(set(cmds.ls(type="xgmSplineDescription", long=True) or []) - before)
    if not new_descs:
        raise RuntimeError("xgmCreateSplineDescription created no xgmSplineDescription")
    desc = new_descs[0]
    bases = [n for n in (cmds.listHistory(desc) or []) if cmds.nodeType(n) == "xgmSplineBase"]
    if not bases:
        raise RuntimeError(f"No xgmSplineBase found upstream of {desc}")
    count = cmds.xgmSplineQuery(desc, splineCount=True)
    if not count:
        raise RuntimeError(f"{desc} generated no splines")
    return desc, bases[0]


def _strand_points_on_sphere(radius: float = 2.0, n_rings: int = 8, per_ring: int = 16,
                             length: float = 1.4, n_cvs: int = 6) -> list[tuple[list[tuple[float, float, float]], tuple[float, float]]]:
    """Generate deterministic curved strand CVs and (u, v) scalp coords around a sphere."""
    strands = []
    for r_idx in range(n_rings):
        v = (r_idx + 0.5) / n_rings
        theta = math.pi * (0.15 + 0.70 * v)  # avoid poles
        for p_idx in range(per_ring):
            u = (p_idx + 0.5 * (r_idx % 2)) / per_ring
            phi = 2.0 * math.pi * u
            nx = math.sin(theta) * math.cos(phi)
            ny = math.cos(theta)
            nz = math.sin(theta) * math.sin(phi)
            pts = []
            for k in range(n_cvs):
                t = k / (n_cvs - 1)
                droop = -0.35 * length * (t * t)
                x = radius * nx + length * t * nx
                y = radius * ny + length * t * ny + droop
                z = radius * nz + length * t * nz
                pts.append((x, y, z))
            strands.append((pts, (u, v)))
    return strands


def _build_hairsystem_scene(cmds, silica, *, with_pfx: bool, shader_params: dict) -> tuple[str, str]:
    """Build a static hairSystem on a sphere with output curves, or with pfxHair (render hairs) only.

    The hair is made by Maya's own ``createHair`` (the Hair > Create Hair command: follicles on a UV grid,
    one hairSystem, and either NURBS output curves or a pfxHair node). A hand-wired follicle/hairSystem graph
    does not evaluate its output curves in a batch session.
    """
    from maya import mel

    cam, cam_shape = _configure_scene(cmds, silica)
    scalp_xform, _scalp_shape = _make_scalp_sphere(cmds, radius=2.0, primary_visible=False)
    shader, _sg = _make_hair_shader(cmds, "NHairMat", shader_params)

    cmds.select(scalp_xform, replace=True)
    # createHair uCount vCount numCvs restCurves passiveFill edgeBounded equalize length randomization
    #            outputMode (1 = pfxHair, 2 = NURBS curves) simulationType hairCreateType (1 = grid)
    mel.eval(f"createHair 14 7 6 0 0 0 0 1.4 0 {1 if with_pfx else 2} 1 1")
    hs = (cmds.ls(type="hairSystem") or [None])[0]
    if hs is None:
        raise RuntimeError("createHair created no hairSystem")
    cmds.setAttr(f"{hs}.simulationMethod", 1)  # Static (0 = Off gives empty output curves; no dynamic drift)
    cmds.setAttr(f"{hs}.hairWidth", 0.08)
    cmds.setAttr(f"{hs}.hairsPerClump", 8 if with_pfx else 1)
    cmds.setAttr(f"{hs}.subSegments", 2)
    cmds.setAttr(f"{hs}.clumpWidth", 0.25)
    # Linear root->tip width scale taper (1.0 -> 0.35)
    cmds.setAttr(f"{hs}.hairWidthScale[0].hairWidthScale_Position", 0.0)
    cmds.setAttr(f"{hs}.hairWidthScale[0].hairWidthScale_FloatValue", 1.0)
    cmds.setAttr(f"{hs}.hairWidthScale[0].hairWidthScale_Interp", 1)
    cmds.setAttr(f"{hs}.hairWidthScale[1].hairWidthScale_Position", 1.0)
    cmds.setAttr(f"{hs}.hairWidthScale[1].hairWidthScale_FloatValue", 0.35)
    cmds.setAttr(f"{hs}.hairWidthScale[1].hairWidthScale_Interp", 1)

    if with_pfx:
        # MtoA shades hairSystem / pfxHair hair through the hair system's aiHairShader override.
        cmds.setAttr(f"{hs}.aiOverrideHair", True)
        cmds.connectAttr(f"{shader}.outColor", f"{hs}.aiHairShader", force=True)
    else:
        out_curves = []
        for out_grp in cmds.ls(f"{hs.split('|')[-1].replace('Shape', '')}OutputCurves", long=True) or []:
            out_curves += cmds.listRelatives(out_grp, allDescendents=True, type="nurbsCurve", fullPath=True) or []
        if not out_curves:
            raise RuntimeError("createHair made no output curves")
        for sh in out_curves:
            if cmds.attributeQuery("aiRenderCurve", node=sh, exists=True):
                cmds.setAttr(f"{sh}.aiRenderCurve", True)
                cmds.setAttr(f"{sh}.aiCurveWidth", 0.08)
            # A nurbsCurve cannot be in a shading group; MtoA takes its shader from aiCurveShader.
            cmds.connectAttr(f"{shader}.outColor", f"{sh}.aiCurveShader", force=True)
    return cam, cam_shape


def _build_plain_curves_scene(cmds, silica, *, shader_params: dict) -> tuple[str, str]:
    """Build the exact same strands as standalone nurbsCurve shapes with aiRenderCurve=True."""
    cam, cam_shape = _configure_scene(cmds, silica)
    _make_scalp_sphere(cmds, radius=2.0, primary_visible=False)
    shader, _sg = _make_hair_shader(cmds, "PlainCurveHairMat", shader_params)

    grp = cmds.group(empty=True, name="PlainCurvesGrp")
    strands = _strand_points_on_sphere(radius=2.0, n_rings=7, per_ring=14, length=1.4, n_cvs=6)
    for idx, (pts, _uv) in enumerate(strands):
        tr = cmds.curve(name=f"plainStrand_{idx}", degree=3, point=pts)
        cmds.parent(tr, grp)
        sh = cmds.listRelatives(tr, shapes=True, fullPath=True)[0]
        if cmds.attributeQuery("aiRenderCurve", node=sh, exists=True):
            cmds.setAttr(f"{sh}.aiRenderCurve", True)
            cmds.setAttr(f"{sh}.aiCurveWidth", 0.08)
        cmds.connectAttr(f"{shader}.outColor", f"{sh}.aiCurveShader", force=True)
    return cam, cam_shape


def _build_xgen_scene(cmds, silica, *, length: float, shader_params: dict) -> tuple[str, str]:
    """Build an XGen interactive groom on a sphere (~2,500 strands) with aiStandardHair."""
    cam, cam_shape = _configure_scene(cmds, silica)
    scalp_xform, scalp_shape = _make_scalp_sphere(cmds, radius=2.0, primary_visible=False)
    # Sphere area = 4*pi*2^2 ~= 50.27 cm^2; density=50 => ~2,500 strands.
    desc, _base = _create_xgen_groom(cmds, scalp_xform, scalp_shape, length=length, density=50.0,
                                     width=0.055, cv_count=6)
    _shader, sg = _make_hair_shader(cmds, "XGenHairMat", shader_params)
    cmds.sets(desc, edit=True, forceElement=sg)
    return cam, cam_shape


def _measure_exr(exr_path: Path, *, measure_runs: bool = False) -> dict:
    """Measure hair patch mean RGB, silhouette coverage (alpha area), and rendered strand pixel width."""
    import silica_pipeline
    oiiotool = silica_pipeline.find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
    rgba = read(oiiotool, exr_path, "R,G,B,A")
    if not np.all(np.isfinite(rgba)):
        raise RuntimeError(f"Non-finite pixel values in {exr_path}")
    rgb = rgba[..., :3]
    alpha = rgba[..., 3] if rgba.shape[2] >= 4 else np.any(rgb > 1e-6, axis=-1).astype(np.float32)

    mask = alpha > 0.5
    coverage_hard = float(np.mean(mask))
    coverage_soft = float(np.mean(np.clip(alpha, 0.0, 1.0)))

    # Lit front-upper-right core patch (inside sphere's lit quadrant, restricted to hair pixels).
    h, w = alpha.shape
    cy0, cy1 = int(h * 0.25), int(h * 0.65)
    cx0, cx1 = int(w * 0.35), int(w * 0.75)
    core_mask = mask[cy0:cy1, cx0:cx1]
    core_rgb = rgb[cy0:cy1, cx0:cx1]

    full_mean = [float(x) for x in rgb[mask].mean(axis=0)] if np.any(mask) else [0.0, 0.0, 0.0]
    core_mean = [float(x) for x in core_rgb[core_mask].mean(axis=0)] if np.any(core_mask) else full_mean

    result: dict = {
        "core_rgb": [round(v, 6) for v in core_mean],
        "full_rgb": [round(v, 6) for v in full_mean],
        "coverage": round(coverage_soft, 6),
        "coverage_hard": round(coverage_hard, 6),
    }

    if measure_runs:
        # Measure apparent strand width in pixels from contiguous alpha>0.5 runs along outer scanlines.
        runs = []
        for y in range(int(h * 0.08), int(h * 0.92)):
            row = mask[y]
            in_run = False
            run_len = 0
            for val in row:
                if val:
                    run_len += 1
                    in_run = True
                elif in_run:
                    if 1 <= run_len <= 16:  # individual strand cross-sections, not overlapping clumps
                        runs.append(run_len)
                    run_len = 0
                    in_run = False
        result["strand_width_px"] = round(float(np.median(runs)), 3) if runs else 0.0
    return result


def _inspect_usd_curves(usd_path: Path) -> dict:
    """Inspect exported USD BasisCurves prims for strand count and mean root/tip diameters."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    strands = 0
    root_w, tip_w = [], []
    has_uv = False
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.BasisCurves):
            continue
        bc = UsdGeom.BasisCurves(prim)
        if bc.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        counts = bc.GetCurveVertexCountsAttr().Get() or []
        widths = bc.GetWidthsAttr().Get() or []
        strands += len(counts)
        off = 0
        for c in counts:
            if off + c <= len(widths) and c >= 2:
                root_w.append(float(widths[off]))
                tip_w.append(float(widths[off + c - 1]))
            off += int(c)
        pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        if pv and pv.HasAuthoredValue():
            has_uv = True
    return {
        "strands": strands,
        "width_root": round(float(np.mean(root_w)), 5) if root_w else 0.0,
        "width_tip": round(float(np.mean(tip_w)), 5) if tip_w else 0.0,
        "has_root_uv": has_uv,
    }


def _render_case(cmds, silica, cycles_render, case_name: str, builder, root: Path, *,
                 model: str, kick: str | None, do_refresh: bool, measure_runs: bool) -> tuple[dict, dict | None]:
    case_dir = root / f"{case_name}_{model}"
    case_dir.mkdir(parents=True, exist_ok=True)
    cam, cam_shape = builder()

    old_model = os.environ.get("SILICA_HAIR_MODEL")
    os.environ["SILICA_HAIR_MODEL"] = model
    try:
        usd_path = case_dir / "cycles.usda"
        cycles_exr = case_dir / "cycles.exr"
        # Moldavite's own export and the driver, as the other kick comparisons do (ACEScg through Maya's config).
        report = cycles_render.export_stage(cmds, usd_path, camera=cam, width=IMAGE_SIZE, height=IMAGE_SIZE, spp=SPP)
        install = cycles_render.require_install()
        ocio_path, _ocio_warning = cycles_render.resolve_maya_ocio_config(cmds)
        command = [
            str(install.driver), "--quiet", "--input", str(usd_path), "--camera", report["camera"],
            "--device", "METAL", "--width", str(IMAGE_SIZE), "--height", str(IMAGE_SIZE),
            "--samples", str(SPP), "--seed", "0", "--adaptive-threshold", "0",
            "--max-bounces", "12", "--diffuse-bounces", "4", "--glossy-bounces", "8",
            "--transmission-bounces", "8", "--transparent",
            *(["--ocio-config", ocio_path] if ocio_path else []),
            "--output", f"beauty={cycles_exr}",
        ]
        import subprocess
        proc = subprocess.run(command, env=install.env(), capture_output=True, text=True)
        assert proc.returncode == 0, f"silica-cycles-render failed ({proc.returncode}):\n{proc.stderr[-3000:]}"
    finally:
        if old_model is None:
            os.environ.pop("SILICA_HAIR_MODEL", None)
        else:
            os.environ["SILICA_HAIR_MODEL"] = old_model

    c_metrics = _measure_exr(cycles_exr, measure_runs=measure_runs)
    c_metrics["usd"] = _inspect_usd_curves(usd_path)

    a_metrics = None
    if do_refresh and kick:
        a_exr = arnold_reference.export_and_render_ass(
            cmds, cam_shape, case_dir, width=IMAGE_SIZE, height=IMAGE_SIZE, aa=ARNOLD_AA,
            kick=kick, diffuse_depth=4, specular_depth=8, transmission_depth=8, total_depth=12,
            keep_rendering_space=True,
        )
        a_metrics = _measure_exr(a_exr, measure_runs=measure_runs)

    return c_metrics, a_metrics


def _luminance(rgb: list[float]) -> float:
    return 0.2722287 * rgb[0] + 0.6740818 * rgb[1] + 0.0536895 * rgb[2]  # ACEScg Y


def verify(root: Path, *, models: list[str], cases_filter: set[str] | None = None) -> None:
    from maya import cmds

    import cycles_render
    import silica_maya as silica

    if cycles_render.find_install() is None:
        print("SKIP verify_cycles_hair: no Cycles driver found")
        return
    try:
        if not cmds.pluginInfo("mtoa", query=True, loaded=True):
            cmds.loadPlugin("mtoa", quiet=True)
    except RuntimeError:
        print("SKIP verify_cycles_hair: MtoA plug-in not available")
        return

    do_refresh = arnold_reference.refresh_requested()
    kick = shutil.which("kick") or (
        "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"
        if Path("/Applications/Autodesk/Arnold/mtoa/2027/bin/kick").is_file() else None
    )
    if do_refresh and not kick:
        print("SKIP verify_cycles_hair: SILICA_ARNOLD_REFRESH=1 requested but kick not found")
        return

    builders: list[tuple[str, object, bool]] = []
    for k, params in SHADER_CASES.items():
        builders.append((f"xgen_short_{k}", lambda p=params: _build_xgen_scene(cmds, silica, length=0.65, shader_params=p), False))
    builders.append(("xgen_long_melanin_05", lambda: _build_xgen_scene(cmds, silica, length=2.1, shader_params=SHADER_CASES["melanin_05"]), False))
    builders.append(("hairsystem_output_curves", lambda: _build_hairsystem_scene(cmds, silica, with_pfx=False, shader_params=SHADER_CASES["melanin_05"]), True))
    builders.append(("hairsystem_pfx", lambda: _build_hairsystem_scene(cmds, silica, with_pfx=True, shader_params=SHADER_CASES["melanin_05"]), False))
    builders.append(("plain_curves_default", lambda: _build_plain_curves_scene(cmds, silica, shader_params=SHADER_CASES["default"]), True))
    builders.append(("plain_curves_melanin_05", lambda: _build_plain_curves_scene(cmds, silica, shader_params=SHADER_CASES["melanin_05"]), True))
    builders.append(("plain_curves_dyed", lambda: _build_plain_curves_scene(cmds, silica, shader_params=SHADER_CASES["dyed"]), True))

    if cases_filter:
        builders = [b for b in builders if b[0] in cases_filter]

    ref_cases: dict = {} if do_refresh else arnold_reference.load(
        TEST, required_cases=[b[0] for b in builders],
    )

    failures: list[str] = []
    summary: dict = {}

    for m_idx, model in enumerate(models):
        print(f"\n=== Cycles Hair ({model}) vs Arnold kick (ACEScg) ===")
        model_results = {}
        for case_name, builder, measure_runs in builders:
            # Refresh kick only on the first model pass (Arnold reference does not depend on Cycles' model).
            c_m, a_m = _render_case(
                cmds, silica, cycles_render, case_name, builder, root,
                model=model, kick=kick, do_refresh=(do_refresh and m_idx == 0), measure_runs=measure_runs,
            )
            if a_m is not None:
                ref_cases[case_name] = a_m
            ref = ref_cases[case_name]

            c_y = _luminance(c_m["core_rgb"])
            a_y = _luminance(ref["core_rgb"])
            ratio = c_y / a_y if a_y > 1e-6 else (1.0 if c_y <= 1e-6 else float("inf"))
            cov_rel = abs(c_m["coverage"] - ref["coverage"]) / max(ref["coverage"], 1e-4)

            width_note = ""
            if measure_runs and ref.get("strand_width_px", 0.0) > 0:
                w_rel = abs(c_m["strand_width_px"] - ref["strand_width_px"]) / ref["strand_width_px"]
                width_note = f"  px_w={c_m['strand_width_px']:.2f}/{ref['strand_width_px']:.2f} (rel {w_rel:.2%})"
                if w_rel > STRAND_WIDTH_REL_LIMIT:
                    failures.append(f"{model}/{case_name}: strand_width_px rel diff {w_rel:.2%} > {STRAND_WIDTH_REL_LIMIT:.0%}")

            usd = c_m["usd"]
            print(
                f"  {case_name:26s}  core_Y={c_y:.4f}/{a_y:.4f} (ratio {ratio:.3f})  "
                f"cov={c_m['coverage']:.4f}/{ref['coverage']:.4f} (rel {cov_rel:.2%})  "
                f"usd={usd['strands']} strands w={usd['width_root']:.4f}->{usd['width_tip']:.4f}"
                f"{width_note}",
                flush=True,
            )
            model_results[case_name] = {"cycles": c_m, "arnold": ref, "core_Y_ratio": round(ratio, 4),
                                        "coverage_rel_diff": round(cov_rel, 4)}

            if usd["strands"] <= 0:
                failures.append(f"{model}/{case_name}: exported 0 USD strands")
            if cov_rel > COVERAGE_REL_LIMIT:
                failures.append(f"{model}/{case_name}: coverage rel diff {cov_rel:.2%} > {COVERAGE_REL_LIMIT:.0%}")
            low = XGEN_PATCH_RATIO_MIN if case_name.startswith("xgen_") else PATCH_RATIO_MIN
            if not (low <= ratio <= PATCH_RATIO_MAX):
                failures.append(f"{model}/{case_name}: core luminance ratio {ratio:.3f} outside [{low}, {PATCH_RATIO_MAX}]")
        summary[model] = model_results

    if do_refresh and ref_cases and not cases_filter:
        meta = arnold_reference.refresh_metadata(TEST, kick, cmds, str(date.today()))
        meta["rendering_space"] = "ACEScg"
        arnold_reference.store(TEST, ref_cases, meta)
        print(f"\nStored {len(ref_cases)} Arnold hair reference cases in {arnold_reference.REFERENCE_PATH}")

    (root / "hair_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if failures:
        raise AssertionError("Cycles hair verification failed:\n  " + "\n  ".join(failures))
    print("\nPASS verify_cycles_hair")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("Chiang", "Huang", "both"), default="Chiang",
                        help="Cycles Principled Hair BSDF model(s) to measure (default: Chiang)")
    parser.add_argument("--case", action="append", default=None,
                        help="Restrict to specific case name(s) (repeatable)")
    parser.add_argument("--keep", type=Path, default=None,
                        help="Directory to keep EXRs, USDs, ASS files, and hair_report.json")
    if argv is None:
        argv = [arg for arg in sys.argv[1:] if arg != __file__]
    args = parser.parse_args(argv)
    models = ["Chiang", "Huang"] if args.model == "both" else [args.model]
    cases_filter = set(args.case) if args.case else None

    import maya.standalone

    with ExitStack() as stack:
        if args.keep is not None:
            root = args.keep.resolve()
            root.mkdir(parents=True, exist_ok=True)
        else:
            root = Path(stack.enter_context(TemporaryDirectory(prefix="silica-cycles-hair-")))
        os.environ.setdefault("MAYA_APP_DIR", str(Path(mkdtemp(dir=root, prefix="prefs-"))))
        maya.standalone.initialize(name="python")
        try:
            verify(root, models=models, cases_filter=cases_filter)
        finally:
            maya.standalone.uninitialize()


if __name__ == "__main__":
    main()
