"""Compare Moldavite diffuse roughness models (aiStandardSurface / standardSurface vs openPBRSurface) against kick.

Arnold's standard_surface uses qualitative Oren-Nayar (1994) with sigma^2 = 0.5 * roughness^2 and
no multi-scatter term; Arnold's openpbr_surface matches Cycles' OpenPBR EON model.

Run with mayapy:
  mayapy tests/verify_cycles_diffuse_roughness.py [out_dir] [--device CPU|METAL] [--cases case1,case2]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
sys.path.insert(0, str(PROJECT / "tests"))

SIZE = 128
SPP = 64
ARNOLD_AA = 4
SPHERE_RADIUS = 1.0
ORTHO_WIDTH = 2.2
INTERIOR_FRACTION = 0.95
RATIO_MIN = 0.99
RATIO_MAX = 1.01
CORR_MIN = 0.999

# case -> (shader_type, diffuse_roughness, light_angle_deg)
CASES = {
    "ai_r00_a30": ("aiStandardSurface", 0.0, 30.0),
    "ai_r00_a70": ("aiStandardSurface", 0.0, 70.0),
    "ai_r06_a30": ("aiStandardSurface", 0.6, 30.0),
    "ai_r06_a70": ("aiStandardSurface", 0.6, 70.0),
    "ai_r10_a30": ("aiStandardSurface", 1.0, 30.0),
    "ai_r10_a70": ("aiStandardSurface", 1.0, 70.0),
    "std_r10_a30": ("standardSurface", 1.0, 30.0),
    "std_r10_a70": ("standardSurface", 1.0, 70.0),
    "openpbr_r10_a30": ("openPBRSurface", 1.0, 30.0),
    "openpbr_r10_a70": ("openPBRSurface", 1.0, 70.0),
}
ALL_CASES = tuple(CASES)


def _set_attr(cmds, node: str, attr: str, value) -> None:
    plug = f"{node}.{attr}"
    if isinstance(value, str):
        cmds.setAttr(plug, value, type="string")
    elif isinstance(value, tuple):
        attr_type = cmds.getAttr(plug, type=True)
        cmds.setAttr(plug, *value, type=attr_type)
    else:
        cmds.setAttr(plug, value)


def _build_case_scene(cmds, silica, shader_type: str, roughness: float, angle_deg: float):
    cmds.file(new=True, force=True)
    globals_node = silica.ensure_globals_node()
    cmds.setAttr(f"{globals_node}.lightsVisibleInCamera", False)
    cmds.setAttr(f"{globals_node}.transparentBackground", False)

    cam, cam_shape = cmds.camera(name="DiffuseTestCam", orthographic=True, orthographicWidth=ORTHO_WIDTH)
    cmds.setAttr(f"{cam_shape}.horizontalFilmAperture", 36.0 / 25.4)
    cmds.setAttr(f"{cam_shape}.verticalFilmAperture", 36.0 / 25.4)
    cmds.setAttr(f"{cam_shape}.filmFit", 1)
    cmds.move(0.0, 0.0, 5.0, cam)

    sphere = cmds.polySphere(
        name="DiffuseSphere",
        radius=SPHERE_RADIUS,
        subdivisionsAxis=96,
        subdivisionsHeight=64,
        constructionHistory=False,
    )[0]

    material = cmds.shadingNode(shader_type, asShader=True, name="DiffuseMat")
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="DiffuseSG")
    cmds.connectAttr(f"{material}.outColor", f"{sg}.surfaceShader", force=True)
    cmds.sets(sphere, edit=True, forceElement=sg)

    if shader_type == "openPBRSurface":
        _set_attr(cmds, material, "baseWeight", 1.0)
        _set_attr(cmds, material, "baseColor", (0.5, 0.5, 0.5))
        _set_attr(cmds, material, "specularWeight", 0.0)
        _set_attr(cmds, material, "baseDiffuseRoughness", float(roughness))
    else:
        _set_attr(cmds, material, "base", 1.0)
        _set_attr(cmds, material, "baseColor", (0.5, 0.5, 0.5))
        _set_attr(cmds, material, "specular", 0.0)
        _set_attr(cmds, material, "diffuseRoughness", float(roughness))

    # Default directionalLight shines down -Z; rotating by +angle around Y puts the light vector at
    # (sin(angle), 0, cos(angle)), i.e. angle degrees from the +Z orthographic view axis.
    light_shape = cmds.directionalLight(name="DiffuseSun", intensity=1.0)
    light_shape = cmds.ls(light_shape, long=True)[0]
    light_xform = cmds.listRelatives(light_shape, parent=True, fullPath=True)[0]
    cmds.setAttr(f"{light_xform}.rotate", 0.0, float(angle_deg), 0.0, type="double3")
    cmds.setAttr(f"{light_shape}.aiAngle", 0.0)
    cmds.setAttr(f"{light_shape}.aiExposure", 0.0)
    cmds.setAttr(f"{light_shape}.color", 1.0, 1.0, 1.0, type="double3")

    return cam, cam_shape


def measure_case(cycles_rgb, kick_rgb) -> dict:
    """Compute Moldavite/kick mean luminance ratio and per-pixel luminance correlation on lit sphere interior."""
    import numpy as np

    h, w, _ = kick_rgb.shape
    cycles_luma = cycles_rgb.mean(axis=2)
    kick_luma = kick_rgb.mean(axis=2)

    j, i = np.meshgrid(np.arange(w), np.arange(h))
    x = (j + 0.5) / w * ORTHO_WIDTH - 0.5 * ORTHO_WIDTH
    y = 0.5 * ORTHO_WIDTH - (i + 0.5) / h * ORTHO_WIDTH
    inside = (x * x + y * y) < (SPHERE_RADIUS * INTERIOR_FRACTION) ** 2

    peak = float(kick_luma.max())
    mask = inside & (kick_luma > (peak * 0.05)) if peak > 1e-6 else inside

    c_vals = cycles_luma[mask]
    k_vals = kick_luma[mask]
    mean_cycles = float(c_vals.mean())
    mean_kick = float(k_vals.mean())
    mean_ratio = float(mean_cycles / mean_kick) if mean_kick > 1e-7 else None
    corr = float(np.corrcoef(c_vals, k_vals)[0, 1]) if c_vals.std() > 0.0 and k_vals.std() > 0.0 else None
    rel_rms = float(np.sqrt(np.mean((c_vals - k_vals) ** 2)) / mean_kick) if mean_kick > 1e-7 else None

    return {
        "lit_pixels": int(mask.sum()),
        "mean_luma_cycles": round(mean_cycles, 6),
        "mean_luma_kick": round(mean_kick, 6),
        "mean_luma_ratio": round(mean_ratio, 5) if mean_ratio is not None else None,
        "luma_corr": round(corr, 6) if corr is not None else None,
        "rel_rms": round(rel_rms, 5) if rel_rms is not None else None,
    }


def _cycles_cmd(install, usd: Path, report: dict, out: Path, device: str, ocio_config=None) -> list[str]:
    ocio = ["--ocio-config", str(ocio_config)] if ocio_config else []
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
        "--max-bounces", "0",
        "--diffuse-bounces", "0",
        "--glossy-bounces", "0",
        "--opaque",
        "--output", f"beauty={out}",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path)
    parser.add_argument("--device", choices=("CPU", "METAL"), default="METAL")
    parser.add_argument("--cases", default="", help="Comma-separated subset of cases to run")
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK", "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    args = parser.parse_args([a for a in sys.argv[1:] if not a.endswith(".py")])

    selected = tuple(c.strip() for c in args.cases.split(",") if c.strip()) if args.cases else ALL_CASES
    unknown = [c for c in selected if c not in CASES]
    if unknown:
        parser.error(f"Unknown case(s): {', '.join(unknown)}. Valid: {', '.join(ALL_CASES)}")

    scratch = None
    if args.out is None:
        scratch = TemporaryDirectory(prefix="silica-diffuse-roughness-")
        args.out = Path(scratch.name)
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)

    import maya.standalone

    maya.standalone.initialize(name="python")
    try:
        from maya import cmds

        import arnold_reference
        import cycles_render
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
            shader_type, roughness, angle_deg = CASES[case]
            case_dir = root / case
            case_dir.mkdir(parents=True, exist_ok=True)
            cam, cam_shape = _build_case_scene(cmds, silica, shader_type, roughness, angle_deg)

            usd = case_dir / f"{case}.usda"
            cycles_exr = case_dir / "cycles.exr"
            report = cycles_render.export_stage(cmds, usd, camera=cam, width=SIZE, height=SIZE, spp=SPP)
            with (case_dir / "cycles.log").open("w") as log:
                subprocess.run(
                    _cycles_cmd(install, usd, report, cycles_exr, args.device,
                                cycles_render.resolve_maya_ocio_config(cmds)[0]),
                    env=install.env(),
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )

            kick_exr = arnold_reference.export_and_render_ass(
                cmds,
                cam_shape,
                case_dir,
                width=SIZE,
                height=SIZE,
                aa=ARNOLD_AA,
                kick=args.kick,
                ass_name=f"{case}.ass",
                diffuse_depth=0,
                specular_depth=0,
                transmission_depth=0,
                total_depth=0,
            )

            cycles_rgb = read(oiiotool, cycles_exr, "R,G,B")
            kick_rgb = read(oiiotool, kick_exr, "R,G,B")
            metrics = measure_case(cycles_rgb, kick_rgb)
            record = {
                "case": case,
                "shader": shader_type,
                "roughness": roughness,
                "angle_deg": angle_deg,
                "warnings": report["warnings"],
                **metrics,
            }
            results[case] = record
            print(json.dumps(record), flush=True)

            ratio = metrics["mean_luma_ratio"]
            corr = metrics["luma_corr"]
            if ratio is None or not (RATIO_MIN <= ratio <= RATIO_MAX):
                failures.append(f"{case}: mean_luma_ratio={ratio} (expected [{RATIO_MIN}, {RATIO_MAX}])")
            if corr is None or corr < CORR_MIN:
                failures.append(f"{case}: luma_corr={corr} (expected >= {CORR_MIN})")

        # Sanity guard: at roughness 1.0 and 70 deg, Arnold qualitative ON must be substantially darker
        # than OpenPBR EON (and distinct from Lambert r=0) in both renderers.
        if "ai_r10_a70" in results and "openpbr_r10_a70" in results:
            ai_m = results["ai_r10_a70"]["mean_luma_cycles"]
            op_m = results["openpbr_r10_a70"]["mean_luma_cycles"]
            if ai_m >= 0.92 * op_m:
                failures.append(
                    f"model separation check failed: ai_r10_a70 ({ai_m}) is not clearly darker than "
                    f"openpbr_r10_a70 ({op_m})"
                )

        (root / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        assert not failures, "\n".join(failures)
        print(
            f"PASS all {len(selected)} diffuse roughness cases "
            f"(ratio within [{RATIO_MIN}, {RATIO_MAX}], corr >= {CORR_MIN})"
        )
    finally:
        maya.standalone.uninitialize()
        if scratch is not None:
            scratch.cleanup()


if __name__ == "__main__":
    main()
