"""Compare Moldavite final-frame Arnold light filters (aiLightDecay, aiBarndoor, aiGobo) against kick.

Run with mayapy:
  mayapy tests/verify_light_filters.py [out_dir] [--device CPU|METAL] [--cases case1,case2]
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

SIZE = 192
SPP = 128
ARNOLD_AA = 6
PROFILE_BINS = 32
# Calibrated against kick 7.5.4 on 30 Nov 2026: decay 0.999-1.000, barndoor 1.000-1.005, gobo 1.013-1.032
# (texture filtering: Arnold's mip-mapped lookup against Cycles' linear one on a high-contrast slide).
RATIO_MIN = 0.97
RATIO_MAX = 1.03
GOBO_RATIO = (0.95, 1.05)


def ratio_bounds(case: str) -> tuple[float, float]:
    return GOBO_RATIO if case.startswith("gobo") else (RATIO_MIN, RATIO_MAX)

ALL_CASES = (
    "spot_none",  # baseline: the same spot without a filter, to see what each filter changes
    "decay_near",
    "decay_far",
    "decay_both",
    "barndoor_top_hard",
    "barndoor_top_soft",
    "barndoor_bottom_hard",
    "barndoor_bottom_soft",
    "barndoor_left_hard",
    "barndoor_left_soft",
    "barndoor_right_hard",
    "barndoor_right_soft",
    "barndoor_all_four",
    "gobo_plain",
    "gobo_rotated",
    "gobo_offset",
    "gobo_scaled",
    "decay_point",
    "decay_area",
)


def _set_attr(cmds, node: str, attr: str, value) -> None:
    plug = f"{node}.{attr}"
    if isinstance(value, str):
        cmds.setAttr(plug, value, type="string")
    elif isinstance(value, tuple):
        attr_type = cmds.getAttr(plug, type=True)
        cmds.setAttr(plug, *value, type=attr_type)
    else:
        cmds.setAttr(plug, value)


def _set_first_attr(cmds, node: str, candidates, value) -> str:
    for name in candidates:
        if cmds.attributeQuery(name, node=node, exists=True):
            _set_attr(cmds, node, name, value)
            return name
    raise RuntimeError(f"None of {candidates!r} exist on node {node!r} ({cmds.nodeType(node)})")


def _make_light(cmds, kind: str, name: str, **values) -> tuple[str, str]:
    node = cmds.shadingNode(kind, asLight=True, name=name)
    shape = (cmds.listRelatives(node, shapes=True, fullPath=True) or cmds.ls(node, long=True))[0]
    for attr, value in values.items():
        _set_attr(cmds, shape, attr, value)
    return shape.rsplit("|", 1)[0], shape


def _attach_filter(cmds, light_shape: str, node_type: str, name: str, index: int = 0) -> str:
    flt = cmds.shadingNode(node_type, asUtility=True, name=name)
    cmds.connectAttr(f"{flt}.message", f"{light_shape}.aiFilters[{index}]", force=True)
    return flt


def _build_base_scene(cmds, silica):
    cmds.file(new=True, force=True)
    globals_node = silica.ensure_globals_node()
    cmds.setAttr(f"{globals_node}.lightsVisibleInCamera", False)

    cam, cam_shape = cmds.camera(name="FilterTestCam", focalLength=35)
    cmds.setAttr(f"{cam_shape}.horizontalFilmAperture", 36.0 / 25.4)
    cmds.setAttr(f"{cam_shape}.verticalFilmAperture", 36.0 / 25.4)
    cmds.setAttr(f"{cam_shape}.filmFit", 1)
    cmds.move(0.0, 8.0, 12.0, cam)
    cmds.rotate(-28.0, 0.0, 0.0, cam)

    ground = cmds.polyPlane(name="Ground", width=20.0, height=20.0, subdivisionsX=1, subdivisionsY=1)[0]
    cmds.move(0.0, 0.0, 0.0, ground)
    wall = cmds.polyPlane(name="BackWall", width=20.0, height=10.0, axis=(0, 0, 1),
                          subdivisionsX=1, subdivisionsY=1)[0]
    cmds.move(0.0, 5.0, -6.0, wall)

    material = cmds.shadingNode("openPBRSurface", asShader=True, name="DiffuseReceiver")
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="ReceiverSG")
    cmds.connectAttr(f"{material}.outColor", f"{sg}.surfaceShader")
    cmds.sets([ground, wall], edit=True, forceElement=sg)
    cmds.setAttr(f"{material}.baseColor", 0.5, 0.5, 0.5, type="double3")
    cmds.setAttr(f"{material}.specularWeight", 0.0)
    return cam, cam_shape


def _build_spot(cmds):
    xform, shape = _make_light(
        cmds, "spotLight", "FilterSpot",
        intensity=40.0, coneAngle=60.0, penumbraAngle=0.0, aiNormalize=True, aiRadius=0.0, aiCastShadows=True,
    )
    cmds.setAttr(f"{shape}.dropoff", 0.0)
    cmds.move(0.0, 4.0, 2.0, xform)
    cmds.rotate(-35.0, 0.0, 0.0, xform)
    return xform, shape


def _build_case_scene(cmds, silica, case: str, gobo_path: Path):
    cam, cam_shape = _build_base_scene(cmds, silica)

    if case == "spot_none":
        _build_spot(cmds)
        return cam, cam_shape
    if case in ("decay_near", "decay_far", "decay_both"):
        _, shape = _build_spot(cmds)
        flt = _attach_filter(cmds, shape, "aiLightDecay", f"Decay_{case}")
        if case in ("decay_near", "decay_both"):
            _set_first_attr(cmds, flt, ("useNearAtten", "use_near_atten"), True)
            _set_first_attr(cmds, flt, ("nearStart", "near_start"), 4.5)
            _set_first_attr(cmds, flt, ("nearEnd", "near_end"), 6.5 if case == "decay_near" else 5.8)
        if case in ("decay_far", "decay_both"):
            _set_first_attr(cmds, flt, ("useFarAtten", "use_far_atten"), True)
            _set_first_attr(cmds, flt, ("farStart", "far_start"), 5.5 if case == "decay_far" else 6.8)
            _set_first_attr(cmds, flt, ("farEnd", "far_end"), 8.5)
    elif case.startswith("barndoor_"):
        _, shape = _build_spot(cmds)
        flt = _attach_filter(cmds, shape, "aiBarndoor", f"Barndoor_{case}")
        if case == "barndoor_top_hard":
            _set_first_attr(cmds, flt, ("barndoorTopLeft", "barndoor_top_left"), 0.35)
            _set_first_attr(cmds, flt, ("barndoorTopRight", "barndoor_top_right"), 0.35)
            _set_first_attr(cmds, flt, ("barndoorTopEdge", "barndoor_top_edge"), 0.0)
        elif case == "barndoor_top_soft":
            _set_first_attr(cmds, flt, ("barndoorTopLeft", "barndoor_top_left"), 0.30)
            _set_first_attr(cmds, flt, ("barndoorTopRight", "barndoor_top_right"), 0.30)
            _set_first_attr(cmds, flt, ("barndoorTopEdge", "barndoor_top_edge"), 0.20)
        elif case == "barndoor_bottom_hard":
            _set_first_attr(cmds, flt, ("barndoorBottomLeft", "barndoor_bottom_left"), 0.65)
            _set_first_attr(cmds, flt, ("barndoorBottomRight", "barndoor_bottom_right"), 0.65)
            _set_first_attr(cmds, flt, ("barndoorBottomEdge", "barndoor_bottom_edge"), 0.0)
        elif case == "barndoor_bottom_soft":
            _set_first_attr(cmds, flt, ("barndoorBottomLeft", "barndoor_bottom_left"), 0.70)
            _set_first_attr(cmds, flt, ("barndoorBottomRight", "barndoor_bottom_right"), 0.70)
            _set_first_attr(cmds, flt, ("barndoorBottomEdge", "barndoor_bottom_edge"), 0.20)
        elif case == "barndoor_left_hard":
            _set_first_attr(cmds, flt, ("barndoorLeftTop", "barndoor_left_top"), 0.35)
            _set_first_attr(cmds, flt, ("barndoorLeftBottom", "barndoor_left_bottom"), 0.35)
            _set_first_attr(cmds, flt, ("barndoorLeftEdge", "barndoor_left_edge"), 0.0)
        elif case == "barndoor_left_soft":
            _set_first_attr(cmds, flt, ("barndoorLeftTop", "barndoor_left_top"), 0.30)
            _set_first_attr(cmds, flt, ("barndoorLeftBottom", "barndoor_left_bottom"), 0.30)
            _set_first_attr(cmds, flt, ("barndoorLeftEdge", "barndoor_left_edge"), 0.20)
        elif case == "barndoor_right_hard":
            _set_first_attr(cmds, flt, ("barndoorRightTop", "barndoor_right_top"), 0.65)
            _set_first_attr(cmds, flt, ("barndoorRightBottom", "barndoor_right_bottom"), 0.65)
            _set_first_attr(cmds, flt, ("barndoorRightEdge", "barndoor_right_edge"), 0.0)
        elif case == "barndoor_right_soft":
            _set_first_attr(cmds, flt, ("barndoorRightTop", "barndoor_right_top"), 0.70)
            _set_first_attr(cmds, flt, ("barndoorRightBottom", "barndoor_right_bottom"), 0.70)
            _set_first_attr(cmds, flt, ("barndoorRightEdge", "barndoor_right_edge"), 0.20)
        elif case == "barndoor_all_four":
            for candidates, value in (
                (("barndoorTopLeft", "barndoor_top_left"), 0.25),
                (("barndoorTopRight", "barndoor_top_right"), 0.25),
                (("barndoorTopEdge", "barndoor_top_edge"), 0.08),
                (("barndoorBottomLeft", "barndoor_bottom_left"), 0.75),
                (("barndoorBottomRight", "barndoor_bottom_right"), 0.75),
                (("barndoorBottomEdge", "barndoor_bottom_edge"), 0.08),
                (("barndoorLeftTop", "barndoor_left_top"), 0.25),
                (("barndoorLeftBottom", "barndoor_left_bottom"), 0.25),
                (("barndoorLeftEdge", "barndoor_left_edge"), 0.08),
                (("barndoorRightTop", "barndoor_right_top"), 0.75),
                (("barndoorRightBottom", "barndoor_right_bottom"), 0.75),
                (("barndoorRightEdge", "barndoor_right_edge"), 0.08),
            ):
                _set_first_attr(cmds, flt, candidates, value)
        else:
            raise ValueError(f"Unknown barndoor case: {case}")
    elif case.startswith("gobo_"):
        _, shape = _build_spot(cmds)
        flt = _attach_filter(cmds, shape, "aiGobo", f"Gobo_{case}")
        fnode = cmds.shadingNode("file", asTexture=True, isColorManaged=True, name=f"GoboFile_{case}")
        cmds.setAttr(f"{fnode}.fileTextureName", str(gobo_path), type="string")
        # Maya's own default for an 8-bit PNG (its OCIO config name). The legacy short name "sRGB" is not in
        # Maya's OCIO config: Cycles reads it as linear while MtoA resolves it (tracked separately).
        cmds.connectAttr(f"{fnode}.outColor", f"{flt}.slidemap", force=True)
        if case == "gobo_rotated":
            cmds.setAttr(f"{flt}.rotate[0]", 35.0)  # multi attribute (Arnold FLOAT[])
        elif case == "gobo_offset":
            _set_first_attr(cmds, flt, ("offset",), (0.15, -0.10))
        elif case == "gobo_scaled":
            _set_first_attr(cmds, flt, ("sscale", "sScale"), 1.5)
            _set_first_attr(cmds, flt, ("tscale", "tScale"), 0.75)
        elif case != "gobo_plain":
            raise ValueError(f"Unknown gobo case: {case}")
    elif case == "decay_point":
        xform, shape = _make_light(
            cmds, "pointLight", "DecayPoint",
            intensity=40.0, aiNormalize=True, aiRadius=0.0, aiCastShadows=True,
        )
        cmds.move(0.0, 3.5, 0.0, xform)
        flt = _attach_filter(cmds, shape, "aiLightDecay", "Decay_Point")
        _set_first_attr(cmds, flt, ("useNearAtten", "use_near_atten"), True)
        _set_first_attr(cmds, flt, ("nearStart", "near_start"), 4.0)
        _set_first_attr(cmds, flt, ("nearEnd", "near_end"), 5.5)
        _set_first_attr(cmds, flt, ("useFarAtten", "use_far_atten"), True)
        _set_first_attr(cmds, flt, ("farStart", "far_start"), 6.5)
        _set_first_attr(cmds, flt, ("farEnd", "far_end"), 8.5)
    elif case == "decay_area":
        xform, shape = _make_light(
            cmds, "aiAreaLight", "DecayArea",
            aiTranslator="quad", intensity=40.0, aiNormalize=True, aiCastShadows=True,
        )
        cmds.scale(1.5, 1.5, 1.0, xform)
        cmds.move(0.0, 4.0, 2.0, xform)
        cmds.rotate(-35.0, 0.0, 0.0, xform)
        flt = _attach_filter(cmds, shape, "aiLightDecay", "Decay_Area")
        _set_first_attr(cmds, flt, ("useNearAtten", "use_near_atten"), True)
        _set_first_attr(cmds, flt, ("nearStart", "near_start"), 4.5)
        _set_first_attr(cmds, flt, ("nearEnd", "near_end"), 6.0)
        _set_first_attr(cmds, flt, ("useFarAtten", "use_far_atten"), True)
        _set_first_attr(cmds, flt, ("farStart", "far_start"), 7.0)
        _set_first_attr(cmds, flt, ("farEnd", "far_end"), 9.0)
    else:
        raise ValueError(f"Unknown case: {case}")

    return cam, cam_shape


def _downsample_1d(values, bins: int = PROFILE_BINS) -> list[float]:
    import numpy as np

    chunks = np.array_split(values, bins)
    return [round(float(chunk.mean()), 6) for chunk in chunks]


def measure_case(cycles_rgb, kick_rgb) -> dict:
    """Compute mean RGB ratio (Cycles/kick) and 1D ground/center profiles for ramp fitting."""
    import numpy as np

    h, w, _ = kick_rgb.shape
    kick_luma = kick_rgb.mean(axis=2)
    peak = float(kick_luma.max())
    mask = kick_luma > (peak * 0.05) if peak > 1e-6 else np.ones((h, w), dtype=bool)

    mean_cycles = cycles_rgb[mask].mean(axis=0)
    mean_kick = kick_rgb[mask].mean(axis=0)
    ratios = [float(c / k) if k > 1e-7 else None for c, k in zip(mean_cycles, mean_kick)]
    luma_cycles = float(mean_cycles.mean())
    luma_kick = float(mean_kick.mean())
    luma_ratio = float(luma_cycles / luma_kick) if luma_kick > 1e-7 else None

    # Horizontal 1D profile across the mid-ground row band (good for left/right barndoors and gobo).
    row_lo, row_hi = int(h * 0.62), int(h * 0.72)
    h_cycles = cycles_rgb[row_lo:row_hi, :, :].mean(axis=(0, 2))
    h_kick = kick_rgb[row_lo:row_hi, :, :].mean(axis=(0, 2))

    # Vertical 1D profile along the center column band across wall + ground (good for decay and top/bottom doors).
    col_lo, col_hi = int(w * 0.45), int(w * 0.55)
    v_cycles = cycles_rgb[:, col_lo:col_hi, :].mean(axis=(1, 2))
    v_kick = kick_rgb[:, col_lo:col_hi, :].mean(axis=(1, 2))

    return {
        "lit_pixels": int(mask.sum()),
        "mean_rgb_cycles": [round(float(v), 6) for v in mean_cycles],
        "mean_rgb_kick": [round(float(v), 6) for v in mean_kick],
        "mean_rgb_ratio": [round(r, 4) if r is not None else None for r in ratios],
        "mean_luma_ratio": round(luma_ratio, 4) if luma_ratio is not None else None,
        "ground_row_profile_cycles": _downsample_1d(h_cycles),
        "ground_row_profile_kick": _downsample_1d(h_kick),
        "center_col_profile_cycles": _downsample_1d(v_cycles),
        "center_col_profile_kick": _downsample_1d(v_kick),
    }


def _cycles_cmd(install, usd: Path, report: dict, out: Path, device: str, ocio_config=None) -> list[str]:
    # The final-frame path passes Maya's OCIO config (cycles_render: --ocio-config); without it Cycles knows
    # no Maya colour space names and reads tagged textures as linear.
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
    unknown = [c for c in selected if c not in ALL_CASES]
    if unknown:
        parser.error(f"Unknown case(s): {', '.join(unknown)}. Valid: {', '.join(ALL_CASES)}")

    scratch = None
    if args.out is None:
        scratch = TemporaryDirectory(prefix="silica-light-filters-")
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

        gobo_path = pipeline.generate_gobo_png(root / "gobo_window_blinds.png", pattern="window_blinds", res=512)

        results = {}
        failures = []
        baseline_sum = None
        for case in selected:
            case_dir = root / case
            case_dir.mkdir(parents=True, exist_ok=True)
            cam, cam_shape = _build_case_scene(cmds, silica, case, gobo_path)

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
            record = {"case": case, "warnings": report["warnings"], **metrics}
            results[case] = record
            print(json.dumps(record), flush=True)

            ratio = metrics["mean_luma_ratio"]
            # Guard against both renderers ignoring the filter: a spot-light filter must remove light.
            kick_sum = float(sum(metrics["mean_rgb_kick"])) * metrics["lit_pixels"]
            if case == "spot_none":
                baseline_sum = kick_sum
            elif case.startswith(("decay_near", "decay_far", "decay_both", "barndoor", "gobo")) and baseline_sum:
                if kick_sum > 0.98 * baseline_sum:
                    failures.append(f"{case}: the filter removes no light in kick ({kick_sum:.1f} vs {baseline_sum:.1f})")
            low, high = ratio_bounds(case)
            if ratio is None or not (low <= ratio <= high):
                failures.append(
                    f"{case}: mean_luma_ratio={ratio} (expected [{low}, {high}], "
                    f"mean_rgb_ratio={metrics['mean_rgb_ratio']})"
                )

        (root / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        assert not failures, "\n".join(failures)
        print(f"PASS all {len(selected)} light filter cases (decay/barndoor within [{RATIO_MIN}, {RATIO_MAX}], gobo within {list(GOBO_RATIO)})")
    finally:
        maya.standalone.uninitialize()
        if scratch is not None:
            scratch.cleanup()


if __name__ == "__main__":
    main()
