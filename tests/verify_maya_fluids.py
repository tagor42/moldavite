"""Verify Maya Fluids (fluidShape -> OpenVDB -> UsdVol -> Cycles Principled Volume) vs Arnold kick.

Cases:
1. static_3d_sphere: Static 3D fluid container with a sphere of density.
2. temperature_incandescence: 3D fluid with density + temperature driving an incandescence ramp.
3. fluid_2d: 2D fluid container with density + color ramp.

Run with mayapy:
  mayapy tests/verify_maya_fluids.py [out_dir] [--device CPU|METAL] [--no-kick]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
sys.path.insert(0, str(PROJECT / "tests"))

SIZE = 160
SPP = 64
ARNOLD_AA = 4


def _base_scene(cmds, silica):
    cmds.file(new=True, force=True)
    globals_node = silica.ensure_globals_node()
    cmds.setAttr(f"{globals_node}.lightsVisibleInCamera", False)
    cmds.setAttr(f"{globals_node}.transparentBackground", False)

    cam, cam_shape = cmds.camera(name="FluidTestCam", focalLength=50.0)
    cmds.setAttr(f"{cam_shape}.horizontalFilmAperture", 36.0 / 25.4)
    cmds.setAttr(f"{cam_shape}.verticalFilmAperture", 36.0 / 25.4)
    cmds.move(0.0, 2.0, 18.0, cam)
    cmds.rotate(-6.0, 0.0, 0.0, cam)

    light_shape = cmds.directionalLight(name="KeyLight", intensity=2.5)
    light_shape = cmds.ls(light_shape, long=True)[0]
    light_xform = cmds.listRelatives(light_shape, parent=True, fullPath=True)[0]
    cmds.setAttr(f"{light_xform}.rotate", -35.0, 35.0, 0.0, type="double3")
    cmds.setAttr(f"{light_shape}.aiAngle", 0.0)
    cmds.setAttr(f"{light_shape}.aiExposure", 0.0)
    cmds.setAttr(f"{light_shape}.color", 1.0, 1.0, 1.0, type="double3")
    return cam, cam_shape


def _case_static_3d_sphere(cmds, mel, silica):
    cam, cam_shape = _base_scene(cmds, silica)
    fshape = mel.eval("create3DFluid 16 16 16 8 8 8")
    cmds.setAttr(f"{fshape}.densityMethod", 1)      # Static Grid
    cmds.setAttr(f"{fshape}.temperatureMethod", 0)  # Off
    cmds.setAttr(f"{fshape}.fuelMethod", 0)         # Off
    cmds.setAttr(f"{fshape}.velocityMethod", 1)     # Static Grid (writes vel too)
    cmds.setAttr(f"{fshape}.transparency", 0.15, 0.15, 0.15, type="double3")
    cmds.setAttr(f"{fshape}.color[0].color_Color", 0.85, 0.85, 0.9, type="double3")
    cmds.setAttr(f"{fshape}.incandescence[0].incandescence_Color", 0.0, 0.0, 0.0, type="double3")
    cmds.setAttr(f"{fshape}.incandescence[1].incandescence_Color", 0.0, 0.0, 0.0, type="double3")
    cmds.setAttr(f"{fshape}.incandescence[2].incandescence_Color", 0.0, 0.0, 0.0, type="double3")

    n = 16
    c = (n - 1) / 2.0
    r = n * 0.36
    for z in range(n):
        for y in range(n):
            for x in range(n):
                d = math.sqrt((x - c) ** 2 + (y - c) ** 2 + (z - c) ** 2)
                if d < r:
                    val = max(0.0, 1.0 - (d / r) ** 2) * 1.2
                    cmds.setFluidAttr(fshape, at="density", fv=val, xi=x, yi=y, zi=z)
                    cmds.setFluidAttr(fshape, at="velocity", vv=(0.0, 0.5, 0.0), xi=x, yi=y, zi=z)
    return cam, cam_shape, fshape


def _case_temperature_incandescence(cmds, mel, silica):
    cam, cam_shape = _base_scene(cmds, silica)
    fshape = mel.eval("create3DFluid 16 16 16 8 8 8")
    cmds.setAttr(f"{fshape}.densityMethod", 1)      # Static Grid
    cmds.setAttr(f"{fshape}.temperatureMethod", 1)  # Static Grid
    cmds.setAttr(f"{fshape}.fuelMethod", 0)
    cmds.setAttr(f"{fshape}.velocityMethod", 0)
    cmds.setAttr(f"{fshape}.transparency", 0.25, 0.25, 0.25, type="double3")
    cmds.setAttr(f"{fshape}.color[0].color_Color", 0.35, 0.35, 0.35, type="double3")
    cmds.setAttr(f"{fshape}.incandescenceInput", 6)  # Temperature
    cmds.setAttr(f"{fshape}.incandescenceInputBias", 0.0)
    cmds.setAttr(f"{fshape}.incandescence[0].incandescence_Position", 0.0)
    cmds.setAttr(f"{fshape}.incandescence[0].incandescence_Color", 0.0, 0.0, 0.0, type="double3")
    cmds.setAttr(f"{fshape}.incandescence[1].incandescence_Position", 0.5)
    cmds.setAttr(f"{fshape}.incandescence[1].incandescence_Color", 0.9, 0.25, 0.02, type="double3")
    cmds.setAttr(f"{fshape}.incandescence[2].incandescence_Position", 1.0)
    cmds.setAttr(f"{fshape}.incandescence[2].incandescence_Color", 1.8, 1.2, 0.3, type="double3")

    n = 16
    c = (n - 1) / 2.0
    r = n * 0.36
    for z in range(n):
        for y in range(n):
            for x in range(n):
                d = math.sqrt((x - c) ** 2 + (y - c) ** 2 + (z - c) ** 2)
                if d < r:
                    f = max(0.0, 1.0 - (d / r) ** 2)
                    cmds.setFluidAttr(fshape, at="density", fv=f * 0.9, xi=x, yi=y, zi=z)
                    cmds.setFluidAttr(fshape, at="temperature", fv=f * 1.1, xi=x, yi=y, zi=z)
    return cam, cam_shape, fshape


def _case_fluid_2d(cmds, mel, silica):
    cam, cam_shape = _base_scene(cmds, silica)
    fshape = mel.eval("create2DFluid 16 16 8 8 1")
    cmds.setAttr(f"{fshape}.densityMethod", 1)      # Static Grid
    cmds.setAttr(f"{fshape}.temperatureMethod", 0)
    cmds.setAttr(f"{fshape}.fuelMethod", 0)
    cmds.setAttr(f"{fshape}.velocityMethod", 0)
    cmds.setAttr(f"{fshape}.transparency", 0.1, 0.1, 0.1, type="double3")
    cmds.setAttr(f"{fshape}.colorInput", 5)         # Density
    cmds.setAttr(f"{fshape}.color[0].color_Position", 0.0)
    cmds.setAttr(f"{fshape}.color[0].color_Color", 0.2, 0.4, 0.85, type="double3")
    cmds.setAttr(f"{fshape}.color[1].color_Position", 1.0)
    cmds.setAttr(f"{fshape}.color[1].color_Color", 0.85, 0.9, 1.0, type="double3")
    cmds.setAttr(f"{fshape}.incandescence[0].incandescence_Color", 0.0, 0.0, 0.0, type="double3")
    cmds.setAttr(f"{fshape}.incandescence[1].incandescence_Color", 0.0, 0.0, 0.0, type="double3")
    cmds.setAttr(f"{fshape}.incandescence[2].incandescence_Color", 0.0, 0.0, 0.0, type="double3")

    n = 16
    c = (n - 1) / 2.0
    r = n * 0.36
    for y in range(n):
        for x in range(n):
            d = math.sqrt((x - c) ** 2 + (y - c) ** 2)
            if d < r:
                val = max(0.0, 1.0 - (d / r) ** 2) * 1.4
                cmds.setFluidAttr(fshape, at="density", fv=val, xi=x, yi=y)
    return cam, cam_shape, fshape


@dataclass(frozen=True)
class CaseSpec:
    builder: object
    ratio_min: float = 0.70
    ratio_max: float = 1.40
    corr_min: float = 0.92


CASES: dict[str, CaseSpec] = {
    "static_3d_sphere": CaseSpec(_case_static_3d_sphere, 0.75, 1.35, 0.95),
    "temperature_incandescence": CaseSpec(_case_temperature_incandescence, 0.70, 1.40, 0.92),
    "fluid_2d": CaseSpec(_case_fluid_2d, 0.70, 1.40, 0.92),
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
        "--max-bounces", "2",
        "--diffuse-bounces", "1",
        "--glossy-bounces", "1",
        "--volume-bounces", "0",
        "--opaque",
        "--output", f"beauty={out}",
    ]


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path)
    parser.add_argument("--device", choices=("CPU", "METAL"), default="METAL")
    parser.add_argument("--cases", default="")
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK", "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    parser.add_argument("--kick-ref-dir", type=Path, default=None,
                        help="Use pre-rendered <DIR>/<case>/arnold.exr instead of invoking kick")
    parser.add_argument("--no-kick", action="store_true")
    args = parser.parse_args([a for a in sys.argv[1:] if not a.endswith(".py")])

    selected = tuple(c.strip() for c in args.cases.split(",") if c.strip()) if args.cases else tuple(CASES)
    scratch = None
    if args.out is None:
        scratch = TemporaryDirectory(prefix="silica-maya-fluids-")
        args.out = Path(scratch.name)
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)

    import maya.standalone

    maya.standalone.initialize(name="python")
    try:
        from maya import cmds, mel
        import numpy as np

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
            spec = CASES[case]
            case_dir = root / case
            case_dir.mkdir(parents=True, exist_ok=True)
            cam, cam_shape, _ = spec.builder(cmds, mel, silica)

            usd = case_dir / f"{case}.usda"
            cycles_exr = case_dir / "cycles.exr"
            report = cycles_render.export_stage(cmds, usd, camera=cam, width=SIZE, height=SIZE, spp=SPP)
            with (case_dir / "cycles.log").open("w") as log:
                subprocess.run(
                    _cycles_cmd(install, usd, report, cycles_exr, args.device,
                                ocio_config=cycles_render.resolve_maya_ocio_config(cmds)[0]),
                    env=install.env(),
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )

            cycles_rgb = read(oiiotool, cycles_exr, "R,G,B")
            if not np.isfinite(cycles_rgb).all():
                failures.append(f"{case}: Cycles output contains NaN/Inf")

            # Verify fluidShape was NOT dropped with a scene warning
            raw_warnings = report.get("warnings") or {}
            flat_warnings = [
                str(m) for msgs in raw_warnings.values()
                for m in (msgs if isinstance(msgs, (list, tuple)) else [msgs])
            ] if isinstance(raw_warnings, dict) else [str(w) for w in raw_warnings]
            if any("omits the fluid volume" in w for w in flat_warnings):
                failures.append(f"{case}: fluidShape was still dropped ({flat_warnings})")

            h, w, _ = cycles_rgb.shape
            center_rgb = cycles_rgb[h // 2 - 8:h // 2 + 8, w // 2 - 8:w // 2 + 8, :].mean(axis=(0, 1))

            if args.no_kick:
                c_luma = cycles_rgb.mean(axis=2)
                metrics = {
                    "mean_luma_cycles": round(float(c_luma.mean()), 6),
                    "max_luma_cycles": round(float(c_luma.max()), 6),
                    "center_rgb_cycles": [round(float(v), 5) for v in center_rgb],
                    "kick_skipped": True,
                }
                if float(c_luma.max()) < 0.01:
                    failures.append(f"{case}: Cycles fluid render is black (max_luma={c_luma.max()})")
            else:
                if args.kick_ref_dir is not None:
                    kick_exr = Path(args.kick_ref_dir) / case / "arnold.exr"
                    if not kick_exr.is_file():
                        failures.append(f"{case}: missing kick reference {kick_exr}")
                        continue
                else:
                    kick_exr = arnold_reference.export_and_render_ass(
                        cmds, cam_shape, case_dir, width=SIZE, height=SIZE, aa=ARNOLD_AA,
                        kick=args.kick, ass_name=f"{case}.ass",
                        diffuse_depth=1, specular_depth=1, transmission_depth=1, total_depth=2,
                    )
                kick_rgb = read(oiiotool, kick_exr, "R,G,B")
                metrics = measure_rgb(cycles_rgb, kick_rgb)
                metrics["center_rgb_cycles"] = [round(float(v), 5) for v in center_rgb]
                ratio = metrics["mean_luma_ratio"]
                corr = metrics["luma_corr"]
                if ratio is None or not (spec.ratio_min <= ratio <= spec.ratio_max):
                    failures.append(f"{case}: mean_luma_ratio={ratio} (expected [{spec.ratio_min}, {spec.ratio_max}])")
                if corr is None or corr < spec.corr_min:
                    failures.append(f"{case}: luma_corr={corr} (expected >= {spec.corr_min})")

            record = {"case": case, "warnings": flat_warnings, **metrics}
            results[case] = record
            print(json.dumps(record), flush=True)

        (root / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        if failures:
            print(f"FAIL {len(failures)} maya fluid check(s): " + "; ".join(failures), flush=True)
            os._exit(1)
        print(f"PASS all {len(selected)} maya fluid cases", flush=True)
    finally:
        maya.standalone.uninitialize()
        if scratch is not None:
            scratch.cleanup()


if __name__ == "__main__":
    main()
