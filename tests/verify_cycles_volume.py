"""VDB stage 1 verification (MtoA aiVolume + aiStandardVolume through Cycles) against licensed
Arnold kick in ACEScg (mayapy).

Measures patch mean RGB (central patch and full volume silhouette), ACEScg luminance, and alpha
coverage across:
  - fog_sphere.vdb at several densities (0.35, 1.0, 3.0) and anisotropies (-0.5, 0.0, +0.5),
    plus Beer-Lambert coloured absorption
  - colored_fog.vdb (optional Cd vec3 colour grid, when present)
  - flame.vdb with blackbody emission from the temperature grid
  - anim_fog.####.vdb frame-token sequence resolution (when present)
lit by one area light and one dome light in ACEScg.

  mayapy tests/verify_cycles_volume.py [--vdb-dir DIR] [--keep DIR]
  SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_volume.py [--vdb-dir DIR] [--keep DIR]

Skips (exit 0) with a clear message if the test VDB files, Cycles driver, or MtoA are missing.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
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
DEFAULT_VDB_DIR = Path("/tmp/silica_test_vdb")
# Where make_test_vdb's output can also live ($SILICA_TEST_ASSETS/vdb/generated); used when DEFAULT_VDB_DIR is empty.
DEV_VDB_DIR = Path(os.environ.get("SILICA_TEST_ASSETS", "SILICA_TEST_ASSETS-not-set")) / "vdb" / "generated"
# World bounds of the active voxels in the EmberGen samples (OpenVDB evalActiveVoxelBoundingBox through
# the grid transform; both are Z-up, voxel size 1): fire frame 50 over flames and temperature, tornado
# frame 40 density.
FIRE_F50_BOUNDS = ((-56.5, -74.5, -128.5), (51.5, 25.5, -25.5))
TORNADO_0040_BOUNDS = ((-162.5, -157.5, -312.5), (162.5, 137.5, 132.5))
IMAGE_SIZE = 192
SPP = 64
ARNOLD_AA = 5
SEED = 17

# Measured 2026-11-30 (kick 7.5.4): every case 0.998-1.004 in centre luminance, alpha coverage within 0.25 %.
COVERAGE_ABS_LIMIT = 0.005
COVERAGE_REL_LIMIT = 0.03
FOG_RATIO_MIN = 0.95
FOG_RATIO_MAX = 1.05
FLAME_Y_RATIO_MIN = 0.95
FLAME_Y_RATIO_MAX = 1.05


def _resolve_vdb_dir(cli_dir: Path | None) -> Path:
    if cli_dir is not None:
        return cli_dir.expanduser().resolve()
    env_dir = os.environ.get("SILICA_TEST_VDB_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    if not (DEFAULT_VDB_DIR / "fog_sphere.vdb").is_file() and (DEV_VDB_DIR / "fog_sphere.vdb").is_file():
        return DEV_VDB_DIR
    return DEFAULT_VDB_DIR


def _luminance(rgb: list[float]) -> float:
    return 0.2722287 * rgb[0] + 0.6740818 * rgb[1] + 0.0536895 * rgb[2]  # ACEScg Y


def _configure_scene(cmds, silica) -> tuple[str, str]:
    """Reset Maya scene to ACEScg, configure Moldavite globals, camera, one area light, and one dome."""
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
    cmds.setAttr(f"{g}.maxGlossyDepth", 4)
    cmds.setAttr(f"{g}.maxMirrorDepth", 4)

    cam, cam_shape = cmds.camera(name="VolumeCam")
    cmds.setAttr(f"{cam_shape}.focalLength", 50.0)
    cmds.setAttr(f"{cam_shape}.nearClipPlane", 0.1)
    cmds.setAttr(f"{cam_shape}.farClipPlane", 1000.0)
    cmds.move(0.0, 0.05, 6.2, cam)

    # 1. Neutral dome light (camera=0 so alpha measures pure volume transmittance coverage).
    dome_xform = cmds.createNode("transform", name="VolumeDome")
    dome_shape = cmds.createNode("aiSkyDomeLight", name="VolumeDomeShape", parent=dome_xform)
    cmds.sets(dome_shape, add="defaultLightSet")
    cmds.setAttr(f"{dome_shape}.color", 0.88, 0.92, 1.0, type="double3")
    cmds.setAttr(f"{dome_shape}.intensity", 0.30)
    cmds.setAttr(f"{dome_shape}.camera", 0.0)

    # 2. Key area light (angled oblique-back-right so forward vs backward HG anisotropy separates clearly).
    area_xform = cmds.shadingNode("areaLight", asLight=True, name="VolumeKeyArea")
    area_shape = cmds.listRelatives(area_xform, shapes=True, fullPath=True)[0]
    cmds.move(3.6, 3.2, -3.4, area_xform)
    cmds.rotate(-34.0, 136.0, 0.0, area_xform)
    cmds.scale(2.2, 2.2, 1.0, area_xform)
    cmds.setAttr(f"{area_shape}.intensity", 28.0)
    cmds.setAttr(f"{area_shape}.color", 1.0, 0.97, 0.92, type="double3")
    if cmds.attributeQuery("aiNormalize", node=area_shape, exists=True):
        cmds.setAttr(f"{area_shape}.aiNormalize", True)

    return cam, cam_shape


def _build_volume_scene(cmds, silica, *, vdb_file: Path | str, grids: str,
                        shader_params: dict, volume_attrs: dict | None = None,
                        frame: int = 1, fit_size: float = 0.0, fit_bounds=None,
                        z_up: bool = False) -> tuple[str, str]:
    cam, cam_shape = _configure_scene(cmds, silica)
    cmds.currentTime(frame, edit=True)

    vol_xform = cmds.createNode("transform", name="TestVolume")
    vol_shape = cmds.createNode("aiVolume", name="TestVolumeShape", parent=vol_xform)
    vol_shape = cmds.ls(vol_shape, long=True)[0]
    cmds.setAttr(f"{vol_shape}.filename", str(vdb_file), type="string")
    cmds.setAttr(f"{vol_shape}.grids", grids, type="string")
    for attr, val in (volume_attrs or {}).items():
        if cmds.attributeQuery(attr, node=vol_shape, exists=True):
            cmds.setAttr(f"{vol_shape}.{attr}", val)
    if fit_size:
        _fit_volume(cmds, vol_xform, fit_bounds, fit_size, z_up=z_up)

    shader = cmds.shadingNode("aiStandardVolume", asShader=True, name="TestStdVolume")
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="TestStdVolumeSG")
    cmds.connectAttr(f"{shader}.outColor", f"{sg}.volumeShader", force=True)
    for attr, val in shader_params.items():
        if not cmds.attributeQuery(attr, node=shader, exists=True):
            continue
        if isinstance(val, str):
            cmds.setAttr(f"{shader}.{attr}", val, type="string")
        elif isinstance(val, tuple):
            cmds.setAttr(f"{shader}.{attr}", *val, type="double3")
        else:
            cmds.setAttr(f"{shader}.{attr}", val)

    cmds.sets(vol_shape, edit=True, forceElement=sg)
    return cam, cam_shape


def _measure_exr(exr_path: Path) -> dict:
    import silica_pipeline

    oiiotool = silica_pipeline.find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
    rgba = read(oiiotool, exr_path, "R,G,B,A")
    if not np.all(np.isfinite(rgba)):
        raise RuntimeError(f"Non-finite pixel values in {exr_path}")
    rgb = rgba[..., :3]
    alpha = np.clip(rgba[..., 3], 0.0, 1.0) if rgba.shape[2] >= 4 else np.any(rgb > 1e-6, axis=-1).astype(np.float32)

    h, w = alpha.shape
    cy0, cy1 = int(h * 0.32), int(h * 0.68)
    cx0, cx1 = int(w * 0.32), int(w * 0.68)
    center_rgb = [float(x) for x in rgb[cy0:cy1, cx0:cx1].mean(axis=(0, 1))]
    center_alpha = float(alpha[cy0:cy1, cx0:cx1].mean())

    sil_mask = alpha > 0.05
    sil_rgb = [float(x) for x in rgb[sil_mask].mean(axis=0)] if np.any(sil_mask) else [0.0, 0.0, 0.0]

    return {
        "center_rgb": [round(v, 6) for v in center_rgb],
        "silhouette_rgb": [round(v, 6) for v in sil_rgb],
        "center_alpha": round(center_alpha, 6),
        "alpha_coverage": round(float(alpha.mean()), 6),
        "alpha_hard_coverage": round(float(np.mean(alpha > 0.5)), 6),
        "alpha_max": round(float(alpha.max()), 6),
    }


def _inspect_usd_volume(usd_path: Path) -> dict:
    from pxr import Usd, UsdShade, UsdVol

    stage = Usd.Stage.Open(str(usd_path))
    volumes = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdVol.Volume):
            continue
        vol = UsdVol.Volume(prim)
        fields = {}
        for name, fpath in vol.GetFieldPaths().items():
            fprim = stage.GetPrimAtPath(fpath)
            asset = UsdVol.OpenVDBAsset(fprim)
            fields[name] = {
                "field_name": asset.GetFieldNameAttr().Get() if asset else None,
                "file": asset.GetFilePathAttr().Get().path if asset and asset.GetFilePathAttr().Get() else None,
            }
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        has_vol_out = bool(mat and mat.GetVolumeOutput("cycles") and mat.GetVolumeOutput("cycles").HasConnectedSource())
        volumes.append({"path": str(prim.GetPath()), "fields": fields, "has_volume_shader": has_vol_out})
    return {"count": len(volumes), "volumes": volumes}


def _render_case(cmds, silica, cycles_render, case_name: str, builder, root: Path, *,
                 kick: str | None, do_refresh: bool, frame: int = 1) -> tuple[dict, dict | None]:
    case_dir = root / case_name
    case_dir.mkdir(parents=True, exist_ok=True)
    cam, cam_shape = builder()

    usd_path = case_dir / "cycles.usda"
    cycles_exr = case_dir / "cycles.exr"
    report = cycles_render.export_stage(
        cmds, usd_path, camera=cam, width=IMAGE_SIZE, height=IMAGE_SIZE, spp=SPP,
    )
    assert not report["warnings"], f"{case_name}: unexpected export warnings: {report['warnings']}"

    install = cycles_render.require_install()
    ocio_path, _ocio_warning = cycles_render.resolve_maya_ocio_config(cmds)
    command = [
        str(install.driver), "--quiet", "--input", str(usd_path), "--camera", report["camera"],
        "--device", "METAL", "--width", str(IMAGE_SIZE), "--height", str(IMAGE_SIZE),
        "--samples", str(SPP), "--seed", str(SEED), "--adaptive-threshold", "0",
        "--max-bounces", "12", "--diffuse-bounces", "4", "--glossy-bounces", "4",
        "--transmission-bounces", "4", "--transparent",
        *(["--ocio-config", ocio_path] if ocio_path else []),
        "--output", f"beauty={cycles_exr}",
    ]
    proc = subprocess.run(command, env=install.env(), capture_output=True, text=True)
    assert proc.returncode == 0, f"silica-cycles-render failed ({proc.returncode}):\n{proc.stderr[-3000:]}"

    c_metrics = _measure_exr(cycles_exr)
    c_metrics["usd"] = _inspect_usd_volume(usd_path)

    a_metrics = None
    if do_refresh and kick:
        import mtoa.core

        mtoa.core.createOptions()
        if cmds.attributeQuery("GIVolumeDepth", node="defaultArnoldRenderOptions", exists=True):
            cmds.setAttr("defaultArnoldRenderOptions.GIVolumeDepth", 7)  # Match Cycles max_volume_bounce=7
        if cmds.attributeQuery("GIVolumeSamples", node="defaultArnoldRenderOptions", exists=True):
            cmds.setAttr("defaultArnoldRenderOptions.GIVolumeSamples", 4)

        a_exr = arnold_reference.export_and_render_ass(
            cmds, cam_shape, case_dir, width=IMAGE_SIZE, height=IMAGE_SIZE, aa=ARNOLD_AA,
            kick=kick, diffuse_depth=4, specular_depth=4, transmission_depth=4, total_depth=12,
            keep_rendering_space=True,
        )
        a_metrics = _measure_exr(a_exr)

    return c_metrics, a_metrics



def _fit_volume(cmds, vol_xform: str, bounds, size: float, *, z_up: bool) -> None:
    """Scale and move a production VDB (its own units and position) so its largest bounding-box side is size,
    centred at the origin like the generated test volumes; z_up turns a Z-up export (EmberGen) Y-up. Both
    renderers see the same transform. bounds are the world bounds of the active voxels, measured once with
    OpenVDB (MtoA's aiVolume reports an empty bounding box in mayapy, where it never draws)."""
    (x0, y0, z0), (x1, y1, z1) = bounds
    extent = max(x1 - x0, y1 - y0, z1 - z0)
    scale = size / extent
    cx, cy, cz = (x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5
    if z_up:
        cmds.setAttr(f"{vol_xform}.rotate", -90.0, 0.0, 0.0, type="double3")
        cx, cy, cz = cx, cz, -cy  # Rx(-90): (x, y, z) -> (x, z, -y)
    cmds.setAttr(f"{vol_xform}.scale", scale, scale, scale, type="double3")
    cmds.setAttr(f"{vol_xform}.translate", -cx * scale, -cy * scale, -cz * scale, type="double3")


def _build_cases(cmds, silica, vdb_dir: Path) -> list[tuple[str, object, int, str]]:
    fog_vdb = vdb_dir / "fog_sphere.vdb"
    flame_vdb = vdb_dir / "flame.vdb"
    cd_vdb = vdb_dir / "colored_fog.vdb"
    seq_vdb = vdb_dir / "anim_fog.0002.vdb"

    cases: list[tuple[str, object, int, str]] = [
        ("fog_density_035", lambda: _build_volume_scene(
            cmds, silica, vdb_file=fog_vdb, grids="density",
            shader_params={"density": 0.35, "scatterColor": (0.85, 0.85, 0.85),
                           "scatterAnisotropy": 0.0, "emissionMode": 0}), 1, "fog"),
        ("fog_density_100", lambda: _build_volume_scene(
            cmds, silica, vdb_file=fog_vdb, grids="density",
            shader_params={"density": 1.0, "scatterColor": (0.85, 0.85, 0.85),
                           "scatterAnisotropy": 0.0, "emissionMode": 0}), 1, "fog"),
        ("fog_density_300", lambda: _build_volume_scene(
            cmds, silica, vdb_file=fog_vdb, grids="density",
            shader_params={"density": 3.0, "scatterColor": (0.85, 0.85, 0.85),
                           "scatterAnisotropy": 0.0, "emissionMode": 0}), 1, "fog"),
        ("fog_aniso_neg05", lambda: _build_volume_scene(
            cmds, silica, vdb_file=fog_vdb, grids="density",
            shader_params={"density": 1.0, "scatterColor": (0.85, 0.85, 0.85),
                           "scatterAnisotropy": -0.5, "emissionMode": 0}), 1, "fog"),
        ("fog_aniso_pos05", lambda: _build_volume_scene(
            cmds, silica, vdb_file=fog_vdb, grids="density",
            shader_params={"density": 1.0, "scatterColor": (0.85, 0.85, 0.85),
                           "scatterAnisotropy": 0.5, "emissionMode": 0}), 1, "fog"),
        # Half size: Arnold's density is per world unit, so the sphere gets thinner (hdCycles' USD default
        # is object space; Moldavite authors cycles:volume:object_space = false).
        ("fog_scaled_half", lambda: _build_volume_scene(
            cmds, silica, vdb_file=fog_vdb, grids="density",
            shader_params={"density": 1.0, "scatterColor": (0.85, 0.85, 0.85),
                           "scatterAnisotropy": 0.0, "emissionMode": 0},
            fit_size=1.36, fit_bounds=((-1.36, -1.36, -1.36), (1.36, 1.36, 1.36))), 1, "fog"),
        ("fog_colored_absorption", lambda: _build_volume_scene(
            cmds, silica, vdb_file=fog_vdb, grids="density",
            shader_params={"density": 1.2, "scatter": 0.65, "scatterColor": (0.9, 0.85, 0.8),
                           "transparent": (0.78, 0.42, 0.16), "transparentDepth": 0.8,
                           "emissionMode": 0}), 1, "fog"),
        ("fog_missing_temperature", lambda: _build_volume_scene(
            cmds, silica, vdb_file=fog_vdb, grids="density temperature",
            shader_params={"density": 1.0, "scatterColor": (0.85, 0.85, 0.85),
                           "emissionMode": 3, "temperature": 1.0,
                           "temperatureChannel": "temperature",
                           "blackbodyKelvin": 3500.0, "blackbodyIntensity": 1.0}), 1, "fog"),
        ("flame_blackbody", lambda: _build_volume_scene(
            cmds, silica, vdb_file=flame_vdb, grids="density temperature",
            shader_params={"density": 0.8, "scatterColor": (0.35, 0.35, 0.35),
                           "emissionMode": 3, "temperature": 1.0,
                           "temperatureChannel": "temperature",
                           "blackbodyKelvin": 3500.0, "blackbodyIntensity": 1.0}), 1, "flame"),
    ]
    if cd_vdb.is_file():
        cases.append(("fog_cd_color", lambda: _build_volume_scene(
            cmds, silica, vdb_file=cd_vdb, grids="density Cd",
            shader_params={"density": 1.2, "scatterColor": (1.0, 1.0, 1.0),
                           "scatterColorChannel": "Cd", "emissionMode": 0}), 1, "fog"))
    if seq_vdb.is_file():
        seq_pattern = vdb_dir / "anim_fog.####.vdb"
        cases.append(("fog_sequence_f2", lambda: _build_volume_scene(
            cmds, silica, vdb_file=seq_pattern, grids="density",
            shader_params={"density": 1.0, "scatterColor": (0.85, 0.85, 0.85), "emissionMode": 0},
            volume_attrs={"useFrameExtension": True, "frame": 2, "frameOffset": 0},
            frame=2), 2, "fog"))
    # Real fire/tornado VDB samples (SILICA_REAL_VDB_DIR, default $SILICA_TEST_ASSETS/vdb): a fire
    # sequence (grids flames, temperature; frame numbers without padding, so MtoA's single '#') and a
    # density-only tornado. Both are voxel size 1 and fitted to 2.8 units (scale 0.027 and 0.0063);
    # density is per world unit, hence the large densities. The fire's temperature grid is noisy: Cycles
    # must sample it trilinearly (not stochastically) to match Arnold's blackbody.
    real_dir = Path(os.environ.get("SILICA_REAL_VDB_DIR", str(Path(os.environ.get("SILICA_TEST_ASSETS", "SILICA_TEST_ASSETS-not-set")) / "vdb"))).expanduser()
    fire_frame = real_dir / "fire" / "embergen_fire_a_50.vdb"
    tornado = real_dir / "tornado" / "tornado_0040.vdb"
    if fire_frame.is_file():
        cases.append(("embergen_fire_seq_f50", lambda: _build_volume_scene(
            cmds, silica, vdb_file=real_dir / "fire" / "embergen_fire_a_#.vdb", grids="flames temperature",
            shader_params={"density": 8.0, "densityChannel": "flames", "scatterColor": (0.2, 0.2, 0.2),
                           "emissionMode": 3, "temperature": 1.0, "temperatureChannel": "temperature",
                           "blackbodyKelvin": 3500.0, "blackbodyIntensity": 1.0},
            volume_attrs={"useFrameExtension": True, "frame": 50, "frameOffset": 0},
            frame=50, fit_size=2.8, fit_bounds=FIRE_F50_BOUNDS, z_up=True), 50, "flame"))
    if tornado.is_file():
        cases.append(("embergen_tornado", lambda: _build_volume_scene(
            cmds, silica, vdb_file=tornado, grids="density",
            shader_params={"density": 100.0, "scatterColor": (0.85, 0.85, 0.85),
                           "scatterAnisotropy": 0.3, "emissionMode": 0},
            fit_size=2.8, fit_bounds=TORNADO_0040_BOUNDS, z_up=True), 1, "fog"))
    return cases


def verify(root: Path, *, vdb_dir: Path, cases_filter: set[str] | None = None) -> None:
    from maya import cmds

    import cycles_render
    import silica_maya as silica

    if cycles_render.find_install() is None:
        print("SKIP verify_cycles_volume: no Cycles driver found")
        return
    try:
        if not cmds.pluginInfo("mtoa", query=True, loaded=True):
            cmds.loadPlugin("mtoa", quiet=True)
    except RuntimeError:
        print("SKIP verify_cycles_volume: MtoA plug-in not available")
        return

    do_refresh = arnold_reference.refresh_requested()
    kick = shutil.which("kick") or (
        "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"
        if Path("/Applications/Autodesk/Arnold/mtoa/2027/bin/kick").is_file() else None
    )
    if do_refresh and not kick:
        print("SKIP verify_cycles_volume: SILICA_ARNOLD_REFRESH=1 requested but kick not found")
        return

    cases = _build_cases(cmds, silica, vdb_dir)
    if cases_filter:
        cases = [c for c in cases if c[0] in cases_filter]

    ref_cases: dict = {} if do_refresh else arnold_reference.load(
        TEST, required_cases=[c[0] for c in cases],
    )

    failures: list[str] = []
    summary: dict = {}

    print("\n=== Cycles OpenVDB / Principled Volume vs Arnold kick (ACEScg) ===")
    for case_name, builder, frame_num, kind in cases:
        c_m, a_m = _render_case(
            cmds, silica, cycles_render, case_name, builder, root,
            kick=kick, do_refresh=do_refresh, frame=frame_num,
        )
        if a_m is not None:
            ref_cases[case_name] = a_m
        ref = ref_cases[case_name]

        c_y = _luminance(c_m["center_rgb"])
        a_y = _luminance(ref["center_rgb"])
        ratio = c_y / a_y if a_y > 1e-6 else (1.0 if c_y <= 1e-6 else float("inf"))
        cov_abs = abs(c_m["alpha_coverage"] - ref["alpha_coverage"])
        cov_rel = cov_abs / max(ref["alpha_coverage"], 1e-4)

        print(
            f"  {case_name:24s}  center_rgb={c_m['center_rgb']} / {ref['center_rgb']}  "
            f"Y={c_y:.4f}/{a_y:.4f} (ratio {ratio:.3f})  "
            f"alpha_cov={c_m['alpha_coverage']:.4f}/{ref['alpha_coverage']:.4f} "
            f"(abs {cov_abs:.4f}, rel {cov_rel:.2%})",
            flush=True,
        )
        summary[case_name] = {
            "cycles": c_m,
            "arnold": ref,
            "center_Y_ratio": round(ratio, 4),
            "alpha_coverage_abs_diff": round(cov_abs, 6),
            "alpha_coverage_rel_diff": round(cov_rel, 4),
        }

        if c_m["usd"]["count"] != 1 or not c_m["usd"]["volumes"][0]["has_volume_shader"]:
            failures.append(f"{case_name}: invalid USD volume export ({c_m['usd']})")
        if cov_abs > COVERAGE_ABS_LIMIT and cov_rel > COVERAGE_REL_LIMIT:
            failures.append(
                f"{case_name}: alpha_coverage {c_m['alpha_coverage']:.4f} vs {ref['alpha_coverage']:.4f} "
                f"(abs {cov_abs:.4f} > {COVERAGE_ABS_LIMIT}, rel {cov_rel:.2%} > {COVERAGE_REL_LIMIT:.0%})"
            )
        lo, hi = (FLAME_Y_RATIO_MIN, FLAME_Y_RATIO_MAX) if kind == "flame" else (FOG_RATIO_MIN, FOG_RATIO_MAX)
        if not (lo <= ratio <= hi):
            failures.append(f"{case_name}: center luminance ratio {ratio:.3f} outside [{lo}, {hi}]")
        if kind == "flame":
            cr_r, cr_g, cr_b = c_m["center_rgb"]
            if not (cr_r > cr_g > cr_b > 0.0):
                failures.append(f"{case_name}: expected warm blackbody ordering R > G > B, got {c_m['center_rgb']}")

    # Monotonic sanity checks across the fog sweep when all sweep cases ran.
    if {"fog_density_035", "fog_density_100", "fog_density_300"}.issubset(summary):
        cov_035 = summary["fog_density_035"]["cycles"]["alpha_coverage"]
        cov_100 = summary["fog_density_100"]["cycles"]["alpha_coverage"]
        cov_300 = summary["fog_density_300"]["cycles"]["alpha_coverage"]
        if not (0.0 < cov_035 < cov_100 < cov_300):
            failures.append(f"fog density alpha coverage not monotonic: {cov_035:.4f}, {cov_100:.4f}, {cov_300:.4f}")

    if {"fog_aniso_neg05", "fog_aniso_pos05"}.issubset(summary):
        # Key area light is behind-right of the volume toward the camera: forward scattering (g=+0.5)
        # must be brighter than backward scattering (g=-0.5) in both Cycles and Arnold.
        y_neg = _luminance(summary["fog_aniso_neg05"]["cycles"]["center_rgb"])
        y_pos = _luminance(summary["fog_aniso_pos05"]["cycles"]["center_rgb"])
        if not (y_pos > y_neg * 1.15):
            failures.append(
                f"anisotropy forward-scatter brightness check failed: g=+0.5 Y={y_pos:.4f} vs g=-0.5 Y={y_neg:.4f}"
            )

    if do_refresh and ref_cases and not cases_filter:
        meta = arnold_reference.refresh_metadata(TEST, kick, cmds, str(date.today()))
        meta["rendering_space"] = "ACEScg"
        arnold_reference.store(TEST, ref_cases, meta)
        print(f"\nStored {len(ref_cases)} Arnold volume reference cases in {arnold_reference.REFERENCE_PATH}")

    (root / "volume_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if failures:
        raise AssertionError("Cycles volume verification failed:\n  " + "\n  ".join(failures))
    print("\nPASS verify_cycles_volume")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vdb-dir", type=Path, default=None,
                        help="Directory holding fog_sphere.vdb and flame.vdb "
                             "(default: $SILICA_TEST_VDB_DIR, else /tmp/silica_test_vdb, else "
                             "$SILICA_TEST_ASSETS/vdb/generated)")
    parser.add_argument("--case", action="append", default=None,
                        help="Restrict to specific case name(s) (repeatable)")
    parser.add_argument("--keep", type=Path, default=None,
                        help="Directory to keep EXRs, USDs, ASS files, and volume_report.json")
    if argv is None:
        argv = [arg for arg in sys.argv[1:] if arg != __file__]
    args = parser.parse_args(argv)

    vdb_dir = _resolve_vdb_dir(args.vdb_dir)
    missing = [name for name in ("fog_sphere.vdb", "flame.vdb") if not (vdb_dir / name).is_file()]
    if missing:
        print(
            f"SKIP verify_cycles_volume: missing {', '.join(missing)} in {vdb_dir} "
            "(build and run tests/tools/make_test_vdb.cpp or set SILICA_TEST_VDB_DIR / --vdb-dir)"
        )
        return

    cases_filter = set(args.case) if args.case else None

    import maya.standalone

    with ExitStack() as stack:
        if args.keep is not None:
            root = args.keep.resolve()
            root.mkdir(parents=True, exist_ok=True)
        else:
            root = Path(stack.enter_context(TemporaryDirectory(prefix="silica-cycles-volume-")))
        os.environ.setdefault("MAYA_APP_DIR", str(Path(mkdtemp(dir=root, prefix="prefs-"))))
        maya.standalone.initialize(name="python")
        try:
            verify(root, vdb_dir=vdb_dir, cases_filter=cases_filter)
        finally:
            maya.standalone.uninitialize()


if __name__ == "__main__":
    main()
