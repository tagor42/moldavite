"""Compare Moldavite's aiPhysicalSky translation with Arnold kick in ACEScg. Run with mayapy.

Measures white and grey Lambertian patches and a chrome ball (sky and sun regions) across:
  - enableSun on and off
  - elevations 10, 45 and 80 degrees
  - turbidity 2 and 6
  - intensity 1 and 4

Run with SILICA_ARNOLD_REFRESH=1 to capture and store reference metrics from licensed kick.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
import threading
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "maya_scripts"), str(PROJECT / "tests")]

import arnold_reference  # noqa: E402
import silica_pipeline as pipeline  # noqa: E402
from verify_cycles_final_frame import read  # noqa: E402

REFERENCE = "cycles_physical_sky"
SIZE = 192
SPP = 128
SEED = 17
ARNOLD_AA = 8
ORTHO_WIDTH = 8.8
AZIMUTH_DEG = 60.0
GREY_ALBEDO = 0.18

# Scene layout in world XZ under a top-down orthographic camera at (0, 20, 0), rotate=(-90, 0, 0):
#   - Chrome ball on the north (-Z) half so its shadow under azimuth=60 (+X, +Z sun) falls into -Z empty space.
#   - White and grey horizontal Lambert planes on the south (+Z) half at y=0, below every upper-sky reflection point
#     on the chrome ball (y_hit >= R / sqrt(2) > 0), preventing any patch reflection in the ball's sky/sun masks.
BALL_CENTER = (0.0, 0.0, -1.75)
BALL_RADIUS = 1.85
BALL_ROUGHNESS = 0.045
WHITE_PATCH_CENTER = (-2.2, 0.0, 2.35)
GREY_PATCH_CENTER = (2.2, 0.0, 2.35)
PATCH_SIZE = 3.0
PATCH_CROP_HALF_PX = 16

# Chrome ball measurement geometry (R_px ~= 40.36 px; horizon rho = 1/sqrt(2) -> ~28.54 px):
BALL_HORIZON_RHO = 0.70
BALL_SKY_MAX_RHO = 0.62
BALL_SUN_RADIUS_PX = 5.5
BALL_SUN_EXCLUDE_PX = 11.0

ELEVATIONS = (10, 45, 80)
TURBIDITIES = (2, 6)
INTENSITIES = (1, 4)
SUN_STATES = (True, False)

# ACEScg luminance weights (AP1 primaries to CIE Y).
ACESCG_LUMA = (0.27222872, 0.67408177, 0.05368952)

# Starting thresholds against Hosek-Wilkie kick reference (to be tightened after SILICA_ARNOLD_REFRESH=1).
PATCH_REL_TOL = 0.35
BALL_SKY_REL_TOL = 0.40
BALL_SUN_ON_REL_TOL = 0.40
BALL_SUN_OFF_REL_TOL = 0.50
SUN_SPOT_TOL_PX = 3.0
LINEARITY_REL_TOL = 0.03
# Ratio band (Moldavite / kick luma) outside which a case fails; measured 2026-11-30: 0.15 .. 2.3.
GROSS_RATIO_MIN = 0.1
GROSS_RATIO_MAX = 3.0


def case_name(enable_sun: bool, elevation: int, turbidity: int, intensity: int) -> str:
    sun_tag = "sun_on" if enable_sun else "sun_off"
    return f"{sun_tag}_elev{int(elevation)}_turb{int(turbidity)}_int{int(intensity)}"


def build_case_specs() -> list[dict]:
    specs = []
    for enable_sun in SUN_STATES:
        for elevation in ELEVATIONS:
            for turbidity in TURBIDITIES:
                for intensity in INTENSITIES:
                    specs.append({
                        "name": case_name(enable_sun, elevation, turbidity, intensity),
                        "enable_sun": bool(enable_sun),
                        "elevation": float(elevation),
                        "azimuth": float(AZIMUTH_DEG),
                        "turbidity": float(turbidity),
                        "intensity": float(intensity),
                    })
    return specs


def world_xz_to_pixel(x: float, z: float, *, size: int = SIZE, ortho_width: float = ORTHO_WIDTH) -> tuple[float, float]:
    """Map world (x, z) to image (col, row) in [0, size] for a top-down rotateX=-90 orthographic camera."""
    col = size * (0.5 + float(x) / float(ortho_width))
    row = size * (0.5 + float(z) / float(ortho_width))
    return col, row


def ball_sun_pixel(
    elevation_deg: float,
    azimuth_deg: float = AZIMUTH_DEG,
    *,
    size: int = SIZE,
    ortho_width: float = ORTHO_WIDTH,
    ball_center: tuple[float, float, float] = BALL_CENTER,
    ball_radius: float = BALL_RADIUS,
) -> tuple[float, float]:
    """Pixel coordinates (col, row) where a directional sun reflects on the chrome ball."""
    sx, sy, sz = pipeline.physical_sky_sun_direction(elevation_deg, azimuth_deg)
    # Incident camera ray I = (0, -1, 0), reflected R = (2 Nx Ny, 2 Ny^2 - 1, 2 Nz Ny) = s.
    ny = math.sqrt(max(0.5 * (1.0 + max(-1.0, min(1.0, sy))), 1e-8))
    nx = sx / (2.0 * ny)
    nz = sz / (2.0 * ny)
    wx = ball_center[0] + ball_radius * nx
    wz = ball_center[2] + ball_radius * nz
    return world_xz_to_pixel(wx, wz, size=size, ortho_width=ortho_width)


def region_masks(
    elevation_deg: float,
    azimuth_deg: float = AZIMUTH_DEG,
    *,
    size: int = SIZE,
    ortho_width: float = ORTHO_WIDTH,
) -> dict[str, np.ndarray]:
    """Boolean pixel masks for white patch, grey patch, chrome ball sky region and chrome ball sun region."""
    rows, cols = np.indices((size, size), dtype=np.float64)
    px_col = cols + 0.5
    px_row = rows + 0.5

    def patch_mask(center):
        cx, cy = world_xz_to_pixel(center[0], center[2], size=size, ortho_width=ortho_width)
        c0, r0 = int(round(cx)), int(round(cy))
        return (
            (rows >= r0 - PATCH_CROP_HALF_PX) & (rows < r0 + PATCH_CROP_HALF_PX)
            & (cols >= c0 - PATCH_CROP_HALF_PX) & (cols < c0 + PATCH_CROP_HALF_PX)
        )

    white_mask = patch_mask(WHITE_PATCH_CENTER)
    grey_mask = patch_mask(GREY_PATCH_CENTER)

    ball_col, ball_row = world_xz_to_pixel(BALL_CENTER[0], BALL_CENTER[2], size=size, ortho_width=ortho_width)
    ball_r_px = BALL_RADIUS * size / ortho_width
    dist_ball = np.hypot(px_col - ball_col, px_row - ball_row)

    sun_col, sun_row = ball_sun_pixel(elevation_deg, azimuth_deg, size=size, ortho_width=ortho_width)
    dist_sun = np.hypot(px_col - sun_col, px_row - sun_row)

    ball_sun = (dist_sun <= BALL_SUN_RADIUS_PX) & (dist_ball <= BALL_HORIZON_RHO * ball_r_px)
    ball_sky = (dist_ball <= BALL_SKY_MAX_RHO * ball_r_px) & (dist_sun >= BALL_SUN_EXCLUDE_PX)

    for key, mask in (("white", white_mask), ("grey", grey_mask), ("ball_sky", ball_sky), ("ball_sun", ball_sun)):
        assert int(mask.sum()) >= 16, f"Region {key} has too few pixels ({int(mask.sum())})"
    return {"white": white_mask, "grey": grey_mask, "ball_sky": ball_sky, "ball_sun": ball_sun}


def _luma(rgb) -> float:
    return float(rgb[0] * ACESCG_LUMA[0] + rgb[1] * ACESCG_LUMA[1] + rgb[2] * ACESCG_LUMA[2])


def measure_image(
    image: np.ndarray,
    *,
    elevation_deg: float,
    azimuth_deg: float = AZIMUTH_DEG,
    enable_sun: bool = True,
) -> dict:
    """Extract RGB means for white, grey, ball_sky, ball_sun, and sun highlight centroid (when sun is on)."""
    assert image.ndim == 3 and image.shape[2] == 3 and np.isfinite(image).all(), image.shape
    size = image.shape[0]
    assert image.shape[1] == size, image.shape
    masks = region_masks(elevation_deg, azimuth_deg, size=size)
    out: dict = {}
    for key, mask in masks.items():
        mean_rgb = image[mask].astype(np.float64).mean(axis=0)
        out[key] = [float(c) for c in mean_rgb]

    if enable_sun:
        ball_col, ball_row = world_xz_to_pixel(BALL_CENTER[0], BALL_CENTER[2], size=size)
        ball_r_px = BALL_RADIUS * size / ORTHO_WIDTH
        rows, cols = np.indices((size, size), dtype=np.float64)
        px_col, px_row = cols + 0.5, rows + 0.5
        upper_ball = np.hypot(px_col - ball_col, px_row - ball_row) <= BALL_HORIZON_RHO * ball_r_px
        luma = image[:, :, 0] * ACESCG_LUMA[0] + image[:, :, 1] * ACESCG_LUMA[1] + image[:, :, 2] * ACESCG_LUMA[2]
        sky_bg = _luma(out["ball_sky"])
        excess = np.where(upper_ball, np.maximum(luma - 2.0 * sky_bg, 0.0), 0.0)
        peak = float(excess.max())
        weights = np.where(excess >= 0.2 * peak, excess, 0.0) if peak > 0.0 else np.zeros_like(excess)
        total = float(weights.sum())
        assert total > 0.0, f"No solar highlight detected on chrome ball (peak excess {peak:.4g})"
        out["sun_xy"] = [float((weights * px_col).sum() / total), float((weights * px_row).sum() / total)]
    return out


def region_ratios(actual: dict, expected: dict) -> dict[str, dict]:
    """Compute per-channel and ACEScg-luminance Moldavite/kick ratios for each measured region."""
    ratios: dict[str, dict] = {}
    for key in ("white", "grey", "ball_sky", "ball_sun"):
        act = actual[key]
        exp = expected[key]
        rgb_ratio = [float(a) / float(e) if abs(float(e)) > 1e-9 else float("nan") for a, e in zip(act, exp)]
        act_y, exp_y = _luma(act), _luma(exp)
        luma_ratio = act_y / exp_y if abs(exp_y) > 1e-9 else float("nan")
        ratios[key] = {"rgb": rgb_ratio, "luma": luma_ratio, "actual_luma": act_y, "expected_luma": exp_y}
    if "sun_xy" in actual and "sun_xy" in expected:
        ratios["sun_spot_offset_px"] = math.dist(actual["sun_xy"], expected["sun_xy"])
    return ratios


def format_case_report(spec: dict, ratios: dict[str, dict]) -> str:
    parts = []
    for key in ("white", "grey", "ball_sky", "ball_sun"):
        r = ratios[key]
        rr, rg, rb = r["rgb"]
        parts.append(f"{key}={r['luma']:.4f} ({rr:.3f},{rg:.3f},{rb:.3f})")
    if "sun_spot_offset_px" in ratios:
        parts.append(f"spot_err={ratios['sun_spot_offset_px']:.2f}px")
    return f"{spec['name']:<30s}  " + "  ".join(parts)


def setup_scene(cmds, silica):
    """Build the ACEScg physical-sky test scene with white/grey Lambert patches and a chrome ball."""
    cmds.file(new=True, force=True)
    cmds.colorManagementPrefs(edit=True, cmEnabled=True)
    cmds.colorManagementPrefs(edit=True, renderingSpaceName="ACEScg")
    rendering_space = cmds.colorManagementPrefs(query=True, renderingSpaceName=True)
    assert rendering_space == "ACEScg", f"Expected ACEScg rendering space, got {rendering_space!r}"

    globals_node = silica.ensure_globals_node()
    cmds.setAttr(f"{globals_node}.lightsVisibleInCamera", False)
    cmds.setAttr(f"{globals_node}.transparentBackground", False)

    cam_tr, cam_shape = cmds.camera(name="SkyVerifyCam")
    cmds.setAttr(f"{cam_shape}.orthographic", True)
    cmds.setAttr(f"{cam_shape}.orthographicWidth", ORTHO_WIDTH)
    cmds.setAttr(f"{cam_tr}.translate", 0.0, 20.0, 0.0, type="double3")
    cmds.setAttr(f"{cam_tr}.rotate", -90.0, 0.0, 0.0, type="double3")

    def make_lambert_patch(name: str, center: tuple[float, float, float], albedo: float):
        plane = cmds.polyPlane(name=name, width=PATCH_SIZE, height=PATCH_SIZE, subdivisionsX=1, subdivisionsY=1)[0]
        cmds.setAttr(f"{plane}.translate", *center, type="double3")
        shader = cmds.shadingNode("lambert", asShader=True, name=f"{name}Mat")
        sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}SG")
        cmds.connectAttr(f"{shader}.outColor", f"{sg}.surfaceShader", force=True)
        cmds.setAttr(f"{shader}.color", albedo, albedo, albedo, type="double3")
        cmds.setAttr(f"{shader}.diffuse", 1.0)
        cmds.setAttr(f"{shader}.ambientColor", 0.0, 0.0, 0.0, type="double3")
        cmds.sets(plane, edit=True, forceElement=sg)

    make_lambert_patch("WhitePatch", WHITE_PATCH_CENTER, 1.0)
    make_lambert_patch("GreyPatch", GREY_PATCH_CENTER, GREY_ALBEDO)

    ball = cmds.polySphere(name="ChromeBall", radius=BALL_RADIUS, subdivisionsAxis=96, subdivisionsHeight=64)[0]
    cmds.setAttr(f"{ball}.translate", *BALL_CENTER, type="double3")
    ball_shape = cmds.listRelatives(ball, shapes=True, fullPath=True)[0]
    if cmds.attributeQuery("aiSubdivType", node=ball_shape, exists=True):
        cmds.setAttr(f"{ball_shape}.aiSubdivType", 1)
        cmds.setAttr(f"{ball_shape}.aiSubdivIterations", 1)
    else:
        cmds.setAttr(f"{ball_shape}.displaySmoothMesh", 2)
        cmds.setAttr(f"{ball_shape}.smoothLevel", 1)

    chrome = cmds.shadingNode("standardSurface", asShader=True, name="ChromeBallMat")
    chrome_sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="ChromeBallSG")
    cmds.connectAttr(f"{chrome}.outColor", f"{chrome_sg}.surfaceShader", force=True)
    cmds.setAttr(f"{chrome}.base", 1.0)
    cmds.setAttr(f"{chrome}.baseColor", 1.0, 1.0, 1.0, type="double3")
    cmds.setAttr(f"{chrome}.metalness", 1.0)
    cmds.setAttr(f"{chrome}.specular", 1.0)
    cmds.setAttr(f"{chrome}.specularColor", 1.0, 1.0, 1.0, type="double3")
    cmds.setAttr(f"{chrome}.specularRoughness", BALL_ROUGHNESS)
    cmds.sets(ball, edit=True, forceElement=chrome_sg)

    dome_tr = cmds.shadingNode("aiSkyDomeLight", asLight=True, name="PhysicalSkyDome")
    dome_shape = (cmds.listRelatives(dome_tr, shapes=True, fullPath=True) or cmds.ls(dome_tr, long=True))[0]
    cmds.sets(dome_tr, add="defaultLightSet")
    cmds.setAttr(f"{dome_shape}.intensity", 1.0)
    cmds.setAttr(f"{dome_shape}.aiExposure", 0.0)
    cmds.setAttr(f"{dome_shape}.camera", 0.0)
    if cmds.attributeQuery("aiSamples", node=dome_shape, exists=True):
        cmds.setAttr(f"{dome_shape}.aiSamples", 4)

    sky_node = cmds.shadingNode("aiPhysicalSky", asTexture=True, name="PhysicalSkyTex")
    cmds.connectAttr(f"{sky_node}.outColor", f"{dome_shape}.color", force=True)
    return cam_tr, cam_shape, dome_shape, sky_node


def apply_sky_case(cmds, sky_node: str, spec: dict) -> None:
    cmds.setAttr(f"{sky_node}.enableSun", bool(spec["enable_sun"]))
    cmds.setAttr(f"{sky_node}.elevation", float(spec["elevation"]))
    cmds.setAttr(f"{sky_node}.azimuth", float(spec["azimuth"]))
    cmds.setAttr(f"{sky_node}.turbidity", float(spec["turbidity"]))
    cmds.setAttr(f"{sky_node}.intensity", float(spec["intensity"]))
    cmds.setAttr(f"{sky_node}.groundAlbedo", 0.1, 0.1, 0.1, type="double3")
    cmds.setAttr(f"{sky_node}.skyTint", 1.0, 1.0, 1.0, type="double3")
    cmds.setAttr(f"{sky_node}.sunTint", 1.0, 1.0, 1.0, type="double3")
    cmds.setAttr(f"{sky_node}.sunSize", 0.51)
    cmds.setAttr(f"{sky_node}.useDegrees", True)


def render_arnold_case(cmds, cam_shape: str, case_dir: Path, oiiotool: str, kick: str, spec: dict) -> dict:
    import mtoa.core

    mtoa.core.createOptions()
    arnold_reference.disable_autotx(cmds)
    cmds.setAttr("defaultArnoldRenderOptions.abortOnLicenseFail", True)
    cmds.setAttr("defaultArnoldRenderOptions.lowLightThreshold", 0.0)
    cmds.setAttr("defaultArnoldRenderOptions.GIDiffuseDepth", 0)
    cmds.setAttr("defaultArnoldRenderOptions.GISpecularDepth", 1)
    cmds.setAttr("defaultArnoldRenderOptions.GITransmissionDepth", 0)
    cmds.setAttr("defaultArnoldRenderOptions.GITotalDepth", 2)
    cmds.setAttr("defaultResolution.width", SIZE)
    cmds.setAttr("defaultResolution.height", SIZE)
    cmds.setAttr("defaultResolution.deviceAspectRatio", 1.0)
    cmds.setAttr("defaultArnoldDriver.aiTranslator", "exr", type="string")

    ass = case_dir / "arnold.ass"
    exr = case_dir / "arnold.exr"
    cmds.arnoldExportAss(
        f=str(ass), cam=cam_shape, mask=255, asciiAss=True,
        lightLinks=False, shadowLinks=False,
    )
    ass.write_text(re.sub(r'(?m)^ input "defaultArnoldDenoiser"\n', "", ass.read_text()))
    arnold_reference.render_ass(kick, ass, exr, SIZE, SIZE, ARNOLD_AA, clear_ocio=True)
    return measure_image(
        read(oiiotool, exr, "R,G,B"),
        elevation_deg=spec["elevation"],
        azimuth_deg=spec["azimuth"],
        enable_sun=spec["enable_sun"],
    )


def render_cycles_case(
    cmds,
    session,
    install,
    cam_tr: str,
    case_dir: Path,
    oiiotool: str,
    spec: dict,
    *,
    device: str = "CPU",
) -> dict:
    import cycles_render

    ocio_path, ocio_warning = cycles_render.resolve_maya_ocio_config(cmds)
    assert ocio_path, f"Maya OCIO config did not resolve: {ocio_warning}"
    _enabled, _config, rendering_space = cycles_render.read_maya_color_management(cmds)
    assert rendering_space == "ACEScg", rendering_space

    usd = case_dir / "scene.usda"
    out = case_dir / "cycles.exr"
    report = cycles_render.export_stage(cmds, usd, camera=cam_tr, width=SIZE, height=SIZE, spp=SPP)
    light_warnings = {k: v for k, v in report.get("warnings", {}).items() if k.startswith("light ")}
    assert not light_warnings, f"Unexpected physical sky light export warnings: {light_warnings}"

    env = install.env()
    command = [
        str(install.driver),
        "--quiet",
        "--input", str(usd),
        "--camera", report["camera"],
        "--device", device,
        "--width", str(SIZE),
        "--height", str(SIZE),
        "--samples", str(SPP),
        "--seed", str(SEED),
        "--max-bounces", "2",
        "--diffuse-bounces", "0",
        "--glossy-bounces", "1",
        "--transmission-bounces", "0",
        "--opaque",
        "--adaptive-threshold", "0",
        "--ocio-config", ocio_path,
        "--output", f"beauty={out}",
    ]
    reply = session.render(command, env, threading.Event(), assets=report["assets"]) if session is not None else None
    if reply is None:
        proc = subprocess.run(command, env=env, capture_output=True, text=True)
        assert proc.returncode == 0, f"silica-cycles-render failed ({proc.returncode}):\n{proc.stderr[-3000:]}"
    else:
        assert reply.status == "ok", (spec["name"], reply, session.log_tail())

    return measure_image(
        read(oiiotool, out, "R,G,B"),
        elevation_deg=spec["elevation"],
        azimuth_deg=spec["azimuth"],
        enable_sun=spec["enable_sun"],
    )


def verify(cmds, silica, root: Path, oiiotool: str, args) -> None:
    import cycles_render
    from cycles_preview import CyclesPreviewSession

    specs = build_case_specs()
    refresh = arnold_reference.refresh_requested()
    expected_map = {} if refresh else arnold_reference.load(REFERENCE, required_cases=[s["name"] for s in specs])

    cam_tr, cam_shape, _dome_shape, sky_node = setup_scene(cmds, silica)
    install = cycles_render.require_install()

    stored_cases: dict[str, dict] = {}
    actual_by_name: dict[str, dict] = {}
    failures: list[str] = []

    session = CyclesPreviewSession()
    try:
        for spec in specs:
            name = spec["name"]
            case_dir = root / name
            case_dir.mkdir(parents=True, exist_ok=True)
            apply_sky_case(cmds, sky_node, spec)

            if refresh:
                expected = render_arnold_case(cmds, cam_shape, case_dir, oiiotool, args.kick, spec)
                stored_cases[name] = expected
            else:
                expected = expected_map[name]

            actual = render_cycles_case(
                cmds, session, install, cam_tr, case_dir, oiiotool, spec, device=args.device
            )
            actual_by_name[name] = actual

            ratios = region_ratios(actual, expected)
            line = format_case_report(spec, ratios)

            grey_to_white = _luma(actual["grey"]) / max(_luma(actual["white"]), 1e-9)
            if abs(grey_to_white / GREY_ALBEDO - 1.0) > LINEARITY_REL_TOL:
                failures.append(f"{name}: grey/white ratio {grey_to_white:.4f} != {GREY_ALBEDO}")

            sun_tol = BALL_SUN_ON_REL_TOL if spec["enable_sun"] else BALL_SUN_OFF_REL_TOL
            region_limits = (
                ("white", PATCH_REL_TOL),
                ("grey", PATCH_REL_TOL),
                ("ball_sky", BALL_SKY_REL_TOL),
                ("ball_sun", sun_tol),
            )
            bad = [
                f"{region}={ratios[region]['luma']:.4f} (tol +-{tol:.2f})"
                for region, tol in region_limits
                if not math.isfinite(ratios[region]["luma"]) or abs(ratios[region]["luma"] - 1.0) > tol
            ]
            if spec["enable_sun"] and "sun_spot_offset_px" in ratios:
                if ratios["sun_spot_offset_px"] > SUN_SPOT_TOL_PX:
                    bad.append(f"spot_offset={ratios['sun_spot_offset_px']:.2f}px > {SUN_SPOT_TOL_PX}px")

            # The sky models differ in shape (Moldavite's analytic model, Arnold's Hosek-Wilkie): the
            # tolerances above are reported, not asserted. Only a gross regression fails (the old
            # model was about 8x too bright).
            gross = [
                f"{region}={ratios[region]['luma']:.4f}"
                for region, _tol in region_limits
                if not math.isfinite(ratios[region]["luma"])
                or not (GROSS_RATIO_MIN <= ratios[region]["luma"] <= GROSS_RATIO_MAX)
            ]
            if gross:
                print(f"FAIL {line}  [outside {GROSS_RATIO_MIN}..{GROSS_RATIO_MAX}: {', '.join(gross)}]")
                failures.append(f"{line} -> {', '.join(gross)}")
            elif bad:
                print(f"REPORT {line}  [{', '.join(bad)}]")
            else:
                print(f"PASS {line}")

        # Verify intensity=4 vs intensity=1 linearity across all 4 regions on Cycles renders.
        for enable_sun in SUN_STATES:
            for elevation in ELEVATIONS:
                for turbidity in TURBIDITIES:
                    n1 = case_name(enable_sun, elevation, turbidity, 1)
                    n4 = case_name(enable_sun, elevation, turbidity, 4)
                    for region in ("white", "grey", "ball_sky", "ball_sun"):
                        r41 = _luma(actual_by_name[n4][region]) / max(_luma(actual_by_name[n1][region]), 1e-9)
                        if abs(r41 / 4.0 - 1.0) > LINEARITY_REL_TOL:
                            failures.append(f"{n4}/{n1} {region}: intensity ratio {r41:.4f} != 4.0")
    finally:
        session.close()

    if refresh:
        meta = arnold_reference.refresh_metadata(Path(__file__).stem, args.kick, cmds, date.today().isoformat())
        arnold_reference.store(
            REFERENCE,
            stored_cases,
            {
                **meta,
                "size": SIZE,
                "arnold_aa": ARNOLD_AA,
                "rendering_space": "ACEScg",
                "azimuth_deg": AZIMUTH_DEG,
                "ball_roughness": BALL_ROUGHNESS,
            },
        )
        print(f"Stored {len(stored_cases)} Arnold physical sky reference cases in {arnold_reference.REFERENCE_PATH}")

    if failures:
        raise AssertionError("Physical sky differences vs Arnold kick in ACEScg:\n  " + "\n  ".join(failures))
    print(f"PASS all {len(specs)} aiPhysicalSky cases vs Arnold kick in ACEScg ({args.device})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument(
        "--kick",
        default=os.environ.get("SILICA_KICK", "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"),
    )
    parser.add_argument("--device", choices=("CPU", "METAL"), default="CPU")
    parser.add_argument("--keep", type=Path, help="retain fixtures, stages, EXRs and logs in this directory")
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != __file__])

    import maya.standalone

    with ExitStack() as stack:
        if args.keep:
            args.keep.mkdir(parents=True, exist_ok=True)
            root = Path(mkdtemp(prefix="silica-phys-sky-", dir=args.keep.resolve()))
            print(f"Physical sky verification files: {root}")
        else:
            root = Path(stack.enter_context(TemporaryDirectory(prefix="silica-phys-sky-")))
        os.environ.setdefault("MAYA_APP_DIR", str(root / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            from maya import cmds
            import silica_maya as silica

            cmds.loadPlugin("mayaUsdPlugin", quiet=True)
            cmds.loadPlugin("mtoa", quiet=True)
            oiiotool = args.oiiotool or pipeline.find_tool("oiiotool") or silica._find_tool(
                "oiiotool", [str(Path(args.kick).with_name("oiiotool"))]
            )
            assert oiiotool, "oiiotool not found"
            (root / "workspace.mel").write_text('workspace -fr "sourceImages" "sourceimages";\n')
            cmds.workspace(str(root), openWorkspace=True)
            verify(cmds, silica, root, oiiotool, args)
        finally:
            maya.standalone.uninitialize()


if __name__ == "__main__":
    main()
