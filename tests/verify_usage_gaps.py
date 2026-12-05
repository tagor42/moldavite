"""Kick-vs-Cycles verification cases for task/usage-gaps shaders and parameters.

Covers the 5 newly translated Arnold shader/utility nodes and specular_rotation:
  1. anisotropic (MtoA -> Arnold `standard`)
  2. aiStandard (deprecated Arnold `standard` with physical Fresnel)
  3. aiRaySwitch (`ray_switch_shader`)
  4. aiStateFloat (`state_float` UV / ray length)
  5. aiNoise (`noise` procedural — wider corr threshold due to Arnold vs Cycles noise hash)
  6. aiTrigo (`trigo` math utility)
  7. aiStandardSurface.specularRotation (`standard_surface.specular_rotation` with UV tangent)

Run under mayapy:
  mayapy tests/verify_usage_gaps.py [--export-only] [--no-kick] [--case NAME]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
for _dir in (str(PROJECT / "maya_scripts"), str(PROJECT / "tests")):
    if _dir not in sys.path:
        sys.path.insert(0, _dir)

import arnold_reference  # noqa: F401 - marks kick-comparison coverage for usage_matrix.py


def _setup_base_scene(cmds):
    cmds.file(new=True, force=True)
    if not cmds.pluginInfo("mtoa", query=True, loaded=True):
        cmds.loadPlugin("mtoa", quiet=True)
    sphere = cmds.polySphere(name="testSphere", radius=1.0, subdivisionsX=32, subdivisionsY=24)[0]
    cmds.move(0.0, 1.0, 0.0, sphere)
    ground = cmds.polyPlane(name="ground", width=8.0, height=8.0)[0]
    light = cmds.directionalLight(intensity=2.0, rotation=(-45.0, 35.0, 0.0))
    light_shape = cmds.ls(light, long=True)[0]
    if cmds.attributeQuery("aiAngle", node=light_shape, exists=True):
        cmds.setAttr(f"{light_shape}.aiAngle", 8.0)
    # Soft fill dome (invisible to camera) prevents single-pixel delta highlights and gives
    # metallic/anisotropic spheres realistic environment reflections across the full silhouette.
    dome_tr = cmds.createNode("transform", name="fillDome")
    dome_sh = cmds.createNode("aiSkyDomeLight", name="fillDomeShape", parent=dome_tr)
    cmds.setAttr(f"{dome_sh}.intensity", 0.35)
    cmds.setAttr(f"{dome_sh}.color", 0.85, 0.88, 0.95, type="double3")
    if cmds.attributeQuery("aiCamera", node=dome_sh, exists=True):
        cmds.setAttr(f"{dome_sh}.aiCamera", 0.0)
    cam = cmds.camera(name="renderCam")[0]
    cmds.move(0.0, 2.2, 4.5, cam)
    cmds.rotate(-18.0, 0.0, 0.0, cam)
    return sphere, ground, light, cam


def _assign(cmds, obj: str, shader: str) -> str:
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{shader}SG")
    cmds.connectAttr(f"{shader}.outColor", f"{sg}.surfaceShader", force=True)
    cmds.sets(obj, edit=True, forceElement=sg)
    return sg


def build_anisotropic(cmds):
    sphere, _, _, cam = _setup_base_scene(cmds)
    sh = cmds.shadingNode("anisotropic", asShader=True, name="anisoMat")
    cmds.setAttr(f"{sh}.color", 0.75, 0.55, 0.35, type="double3")
    cmds.setAttr(f"{sh}.roughness", 0.3)
    cmds.setAttr(f"{sh}.spreadX", 15.0)
    cmds.setAttr(f"{sh}.spreadY", 3.0)
    cmds.setAttr(f"{sh}.angle", 45.0)
    _assign(cmds, sphere, sh)
    return cam, sh


def build_ai_standard(cmds):
    sphere, _, _, cam = _setup_base_scene(cmds)
    sh = cmds.shadingNode("aiStandard", asShader=True, name="aiStdMat")
    cmds.setAttr(f"{sh}.Kd", 0.8)
    cmds.setAttr(f"{sh}.KdColor", 0.2, 0.5, 0.8, type="double3")
    cmds.setAttr(f"{sh}.Ks", 0.5)
    cmds.setAttr(f"{sh}.specularRoughness", 0.25)
    cmds.setAttr(f"{sh}.specularAnisotropy", 0.75)
    cmds.setAttr(f"{sh}.specularRotation", 0.2)
    cmds.setAttr(f"{sh}.specularFresnel", True)
    cmds.setAttr(f"{sh}.FresnelUseIOR", True)
    cmds.setAttr(f"{sh}.IOR", 1.5)
    _assign(cmds, sphere, sh)
    return cam, sh


def build_ray_switch(cmds):
    sphere, _, _, cam = _setup_base_scene(cmds)
    cam_mat = cmds.shadingNode("aiStandardSurface", asShader=True, name="camMat")
    cmds.setAttr(f"{cam_mat}.baseColor", 0.8, 0.15, 0.15, type="double3")
    diff_mat = cmds.shadingNode("aiStandardSurface", asShader=True, name="diffMat")
    cmds.setAttr(f"{diff_mat}.baseColor", 0.15, 0.8, 0.2, type="double3")
    rs = cmds.shadingNode("aiRaySwitch", asShader=True, name="raySwitchMat")
    cmds.connectAttr(f"{cam_mat}.outColor", f"{rs}.camera", force=True)
    cmds.connectAttr(f"{diff_mat}.outColor", f"{rs}.diffuseReflection", force=True)
    cmds.connectAttr(f"{diff_mat}.outColor", f"{rs}.specularReflection", force=True)
    _assign(cmds, sphere, rs)
    return cam, rs


def build_state_float(cmds):
    sphere, _, _, cam = _setup_base_scene(cmds)
    mat = cmds.shadingNode("aiStandardSurface", asShader=True, name="stateMat")
    sf = cmds.shadingNode("aiStateFloat", asUtility=True, name="stateU")
    cmds.setAttr(f"{sf}.variable", 8)  # u
    cmds.connectAttr(f"{sf}.outValue", f"{mat}.baseColorR", force=True)
    cmds.connectAttr(f"{sf}.outValue", f"{mat}.baseColorG", force=True)
    cmds.connectAttr(f"{sf}.outValue", f"{mat}.baseColorB", force=True)
    _assign(cmds, sphere, mat)
    return cam, mat


def build_noise(cmds):
    sphere, _, _, cam = _setup_base_scene(cmds)
    mat = cmds.shadingNode("aiStandardSurface", asShader=True, name="noiseMat")
    ns = cmds.shadingNode("aiNoise", asTexture=True, name="procNoise")
    cmds.setAttr(f"{ns}.octaves", 3)
    cmds.setAttr(f"{ns}.scale", 4.0, 4.0, 4.0, type="double3")
    cmds.setAttr(f"{ns}.color1", 0.1, 0.2, 0.5, type="double3")
    cmds.setAttr(f"{ns}.color2", 0.9, 0.8, 0.4, type="double3")
    cmds.connectAttr(f"{ns}.outColor", f"{mat}.baseColor", force=True)
    _assign(cmds, sphere, mat)
    return cam, mat


def build_trigo(cmds):
    sphere, _, _, cam = _setup_base_scene(cmds)
    mat = cmds.shadingNode("aiStandardSurface", asShader=True, name="trigoMat")
    sf = cmds.shadingNode("aiStateFloat", asUtility=True, name="stateV")
    cmds.setAttr(f"{sf}.variable", 9)  # v
    tg = cmds.shadingNode("aiTrigo", asUtility=True, name="procTrigo")
    cmds.setAttr(f"{tg}.function", 1)  # sin
    # Half a period keeps sin(pi*v) in [0, 1]. A full period gives negative base colours, which kick
    # renders as negative radiance (an Arnold defect, see briefs/known-differences.md); Cycles clamps.
    cmds.setAttr(f"{tg}.frequency", 3.14159265)
    cmds.connectAttr(f"{sf}.outValue", f"{tg}.inputR", force=True)
    cmds.connectAttr(f"{sf}.outValue", f"{tg}.inputG", force=True)
    cmds.connectAttr(f"{sf}.outValue", f"{tg}.inputB", force=True)
    cmds.connectAttr(f"{tg}.outColor", f"{mat}.baseColor", force=True)
    _assign(cmds, sphere, mat)
    return cam, mat


def build_specular_rotation(cmds):
    sphere, _, _, cam = _setup_base_scene(cmds)
    mat = cmds.shadingNode("aiStandardSurface", asShader=True, name="specRotMat")
    cmds.setAttr(f"{mat}.baseColor", 0.8, 0.8, 0.8, type="double3")
    cmds.setAttr(f"{mat}.metalness", 0.9)
    cmds.setAttr(f"{mat}.specularRoughness", 0.25)
    cmds.setAttr(f"{mat}.specularAnisotropy", 0.8)
    cmds.setAttr(f"{mat}.specularRotation", 0.25)
    _assign(cmds, sphere, mat)
    return cam, mat


@dataclass(frozen=True)
class CaseSpec:
    builder: object
    ratio_min: float = 0.80
    ratio_max: float = 1.25
    corr_min: float = 0.95
    min_lit_pixels: int = 2000


CASES: dict[str, CaseSpec] = {
    "anisotropic": CaseSpec(build_anisotropic, 0.75, 1.30, 0.92, 2000),
    "ai_standard": CaseSpec(build_ai_standard, 0.80, 1.25, 0.95, 2000),
    "ray_switch": CaseSpec(build_ray_switch, 0.85, 1.20, 0.97, 2000),
    "state_float": CaseSpec(build_state_float, 0.85, 1.20, 0.97, 2000),
    # Procedural noise hash differs between Arnold aiNoise and Cycles noise_texture.
    "noise": CaseSpec(build_noise, 0.80, 1.25, 0.90, 2000),
    "trigo": CaseSpec(build_trigo, 0.85, 1.20, 0.97, 2000),
    "specular_rotation": CaseSpec(build_specular_rotation, 0.80, 1.25, 0.92, 2000),
}


def _cycles_cmd(install, usd: Path, report: dict, out: Path, device: str, size: int, spp: int, ocio_config=None) -> list[str]:
    ocio = ["--ocio-config", str(ocio_config)] if ocio_config else []
    return [
        str(install.driver),
        *ocio,
        "--quiet",
        "--input", str(usd),
        "--camera", report["camera"],
        "--device", device,
        "--width", str(size),
        "--height", str(size),
        "--samples", str(spp),
        "--max-bounces", "2",
        "--diffuse-bounces", "1",
        "--glossy-bounces", "1",
        "--opaque",
        "--output", f"beauty={out}",
    ]


def _measure_rgb(cycles_rgb, kick_rgb) -> dict:
    import numpy as np

    c_luma = cycles_rgb.mean(axis=2)
    k_luma = kick_rgb.mean(axis=2)
    # Use a robust upper percentile (p99) rather than max() so a single specular pixel cannot
    # exclude the diffuse silhouette from the lit-pixel mask.
    ref_peak = float(np.percentile(k_luma, 99.0))
    mask = k_luma > (ref_peak * 0.05) if ref_peak > 1e-6 else np.ones_like(k_luma, dtype=bool)
    c_vals = c_luma[mask]
    k_vals = k_luma[mask]
    mean_c = float(c_vals.mean())
    mean_k = float(k_vals.mean())
    ratio = float(mean_c / mean_k) if mean_k > 1e-7 else None
    corr = float(np.corrcoef(c_vals, k_vals)[0, 1]) if c_vals.std() > 1e-7 and k_vals.std() > 1e-7 else 1.0
    mae = float(np.abs(cycles_rgb[mask] - kick_rgb[mask]).mean())
    return {
        "lit_pixels": int(mask.sum()),
        "mean_luma_cycles": round(mean_c, 6),
        "mean_luma_kick": round(mean_k, 6),
        "mean_luma_ratio": round(ratio, 5) if ratio is not None else None,
        "luma_corr": round(corr, 6) if corr is not None else None,
        "mae": round(mae, 6),
    }


def _check_metrics(name: str, spec: CaseSpec, metrics: dict) -> list[str]:
    errs: list[str] = []
    lit = metrics.get("lit_pixels", 0)
    ratio = metrics.get("mean_luma_ratio")
    corr = metrics.get("luma_corr")
    if lit < spec.min_lit_pixels:
        errs.append(f"{name}: lit_pixels={lit} < {spec.min_lit_pixels}")
    if ratio is None or not (spec.ratio_min <= ratio <= spec.ratio_max):
        errs.append(f"{name}: mean_luma_ratio={ratio} (expected [{spec.ratio_min}, {spec.ratio_max}])")
    if corr is None or corr < spec.corr_min:
        errs.append(f"{name}: luma_corr={corr} (expected >= {spec.corr_min})")
    return errs


def main(argv: list[str] | None = None) -> int:
    import json
    import os
    import subprocess

    parser = argparse.ArgumentParser(description="Verify task/usage-gaps shader translations.")
    parser.add_argument("--export-only", action="store_true", help="Export Cycles USD stages without rendering")
    parser.add_argument("--no-kick", action="store_true", help="Render with Cycles only and skip Arnold kick")
    parser.add_argument("--device", choices=("CPU", "METAL"), default="METAL")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--spp", type=int, default=64)
    parser.add_argument("--case", choices=sorted(CASES), default=None, help="Run a single case")
    parser.add_argument("--out-dir", default=None, help="Directory for exported stages / renders")
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK", "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    args = parser.parse_args(argv)

    import maya.standalone
    maya.standalone.initialize(name="python")
    try:
        from maya import cmds
        import numpy as np
        import cycles_materials
        import cycles_render
        import silica_pipeline as pipeline
        from verify_cycles_final_frame import read

        cmds.loadPlugin("mayaUsdPlugin", quiet=True)
        cmds.loadPlugin("mtoa", quiet=True)

        selected = [args.case] if args.case else list(CASES)
        failures: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(args.out_dir) if args.out_dir else Path(tmp)
            out_root.mkdir(parents=True, exist_ok=True)
            install = None if args.export_only else cycles_render.require_install()
            oiiotool = None if args.export_only else (args.oiiotool or pipeline.find_tool("oiiotool"))
            if not args.export_only and not oiiotool:
                parser.error("set --oiiotool to the OpenImageIO executable")

            results = {}
            for name in selected:
                spec = CASES[name]
                cam, shader = spec.builder(cmds)
                cam_shapes = cmds.listRelatives(cam, shapes=True, fullPath=True) or [cam]
                cam_shape = cam_shapes[0]
                mat = cycles_materials.read_material(cmds, shader)
                assert mat is not None, f"{name}: read_material returned None"
                case_dir = out_root / name
                case_dir.mkdir(parents=True, exist_ok=True)
                usd_path = case_dir / f"{name}.usda"
                report = cycles_render.export_stage(
                    cmds, usd_path, camera=cam, width=args.size, height=args.size, spp=args.spp,
                )
                assert report["materials"], f"{name}: no Cycles materials authored"
                if args.export_only:
                    print(f"[PASS export] {name}: materials={list(report['materials'])}, warnings={mat.warnings}")
                    continue

                cycles_exr = case_dir / "cycles.exr"
                with (case_dir / "cycles.log").open("w") as log:
                    subprocess.run(
                        _cycles_cmd(
                            install, usd_path, report, cycles_exr, args.device, args.size, args.spp,
                            ocio_config=cycles_render.resolve_maya_ocio_config(cmds)[0],
                        ),
                        env=install.env(),
                        check=True,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                cycles_rgb = read(oiiotool, cycles_exr, "R,G,B")
                assert np.isfinite(cycles_rgb).all(), f"{name}: Cycles output contains NaN/Inf"
                c_luma = cycles_rgb.mean(axis=2)
                assert float(c_luma.max()) > 0.01, f"{name}: Cycles output is black"

                if args.no_kick:
                    metrics = {
                        "mean_luma_cycles": round(float(c_luma.mean()), 6),
                        "max_luma_cycles": round(float(c_luma.max()), 6),
                        "kick_skipped": True,
                    }
                    print(f"[PASS cycles] {name}: {json.dumps(metrics)}", flush=True)
                else:
                    aa = arnold_reference.aa_samples(args.spp)
                    kick_exr = arnold_reference.export_and_render_ass(
                        cmds, cam_shape, case_dir, width=args.size, height=args.size, aa=aa,
                        kick=args.kick, ass_name=f"{name}.ass",
                        diffuse_depth=1, specular_depth=1, transmission_depth=1, total_depth=2,
                    )
                    kick_rgb = read(oiiotool, kick_exr, "R,G,B")
                    metrics = _measure_rgb(cycles_rgb, kick_rgb)
                    case_errs = _check_metrics(name, spec, metrics)
                    if case_errs:
                        failures.extend(case_errs)
                        print(f"[FAIL kick] {name}: {json.dumps(metrics)} -> {'; '.join(case_errs)}", flush=True)
                    else:
                        print(f"[PASS kick] {name}: {json.dumps(metrics)}", flush=True)
                results[name] = metrics
            if results:
                (out_root / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        if failures:
            print("FAIL " + "; ".join(failures), flush=True)
            os._exit(1)
        print(f"PASS all {len(selected)} usage_gaps cases", flush=True)
    finally:
        maya.standalone.uninitialize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
