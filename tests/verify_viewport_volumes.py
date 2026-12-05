"""Build and verify the 3 volume scenes for task/viewport-volumes (aiVolume VDB, Bifrost volume, Maya fluid).

Usage (via mayapy):
    mayapy tests/verify_viewport_volumes.py [--out-dir DIR] [--width W] [--height H] [--spp N]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = TESTS_DIR.parent / "maya_scripts"
for p in (str(SCRIPTS_DIR), str(TESTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Test scenes and VDB caches are not part of this repository: point SILICA_TEST_ASSETS at a folder holding
# viewport_volumes/scenes, bifrost/scenes/bifrost_volume.ma and vdb/fire/embergen_fire_a_#.vdb.
TEST_ASSETS = Path(os.environ.get("SILICA_TEST_ASSETS", "SILICA_TEST_ASSETS-not-set"))
SCENES_DIR = TEST_ASSETS / "viewport_volumes" / "scenes"
BIFROST_VOLUME_SCENE = TEST_ASSETS / "bifrost" / "scenes" / "bifrost_volume.ma"
VDB_FIRE_PATTERN = TEST_ASSETS / "vdb" / "fire" / "embergen_fire_a_#.vdb"
DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "silica-viewport-volumes-verify"
FIRE_F50_BOUNDS = ((-56.5, -74.5, -128.5), (51.5, 25.5, -25.5))


def _fit_volume(cmds, vol_xform: str, bounds, size: float, *, z_up: bool = True) -> None:
    (x0, y0, z0), (x1, y1, z1) = bounds
    extent = max(x1 - x0, y1 - y0, z1 - z0)
    scale = size / extent
    cx, cy, cz = (x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5
    if z_up:
        cmds.setAttr(f"{vol_xform}.rotate", -90.0, 0.0, 0.0, type="double3")
        cx, cy, cz = cx, cz, -cy
    cmds.setAttr(f"{vol_xform}.scale", scale, scale, scale, type="double3")
    cmds.setAttr(f"{vol_xform}.translate", -cx * scale, -cy * scale, -cz * scale, type="double3")


def build_aivolume_scene(cmds, path: Path) -> Path:
    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm")
    cmds.playbackOptions(minTime=1, maxTime=60, animationStartTime=1, animationEndTime=60)
    cmds.currentTime(50, edit=True)

    cam, cam_shape = cmds.camera(name="VolumeCam")
    cmds.setAttr(f"{cam_shape}.focalLength", 50.0)
    cmds.setAttr(f"{cam_shape}.renderable", 1)
    if cmds.objExists("perspShape"):
        cmds.setAttr("perspShape.renderable", 0)
    cmds.move(0.0, 0.2, 6.5, cam)
    cmds.rotate(-3.0, 0.0, 0.0, cam)

    # Ground plane for visual reference even if volume does not draw in viewport
    ground = cmds.polyPlane(name="Ground", width=12, height=12, sx=1, sy=1)[0]
    cmds.move(0.0, -1.6, 0.0, ground)

    dome_xf = cmds.createNode("transform", name="VolumeDome")
    dome_sh = cmds.createNode("aiSkyDomeLight", name="VolumeDomeShape", parent=dome_xf)
    cmds.sets(dome_sh, add="defaultLightSet")
    cmds.setAttr(f"{dome_sh}.intensity", 0.25)
    cmds.setAttr(f"{dome_sh}.camera", 0.0)

    area_xf = cmds.shadingNode("areaLight", asLight=True, name="VolumeKeyArea")
    area_sh = cmds.listRelatives(area_xf, shapes=True, fullPath=True)[0]
    cmds.move(3.6, 3.2, 3.4, area_xf)
    cmds.rotate(-34.0, 42.0, 0.0, area_xf)
    cmds.scale(2.2, 2.2, 1.0, area_xf)
    cmds.setAttr(f"{area_sh}.intensity", 24.0)

    vol_xf = cmds.createNode("transform", name="FireVolume")
    vol_sh = cmds.createNode("aiVolume", name="FireVolumeShape", parent=vol_xf)
    cmds.setAttr(f"{vol_sh}.filename", str(VDB_FIRE_PATTERN), type="string")
    cmds.setAttr(f"{vol_sh}.grids", "flames temperature", type="string")
    cmds.setAttr(f"{vol_sh}.useFrameExtension", True)
    cmds.setAttr(f"{vol_sh}.frame", 50)
    cmds.expression(name="FireVolumeFrameExpr", string=f"{vol_sh}.frame = frame;")
    _fit_volume(cmds, vol_xf, FIRE_F50_BOUNDS, 2.8, z_up=True)

    shader = cmds.shadingNode("aiStandardVolume", asShader=True, name="FireStdVolume")
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="FireStdVolumeSG")
    cmds.connectAttr(f"{shader}.outColor", f"{sg}.volumeShader", force=True)
    cmds.setAttr(f"{shader}.density", 8.0)
    cmds.setAttr(f"{shader}.densityChannel", "flames", type="string")
    cmds.setAttr(f"{shader}.scatterColor", 0.2, 0.2, 0.2, type="double3")
    cmds.setAttr(f"{shader}.emissionMode", 3)
    cmds.setAttr(f"{shader}.temperature", 1.0)
    cmds.setAttr(f"{shader}.temperatureChannel", "temperature", type="string")
    cmds.setAttr(f"{shader}.blackbodyKelvin", 3500.0)
    cmds.setAttr(f"{shader}.blackbodyIntensity", 1.0)
    cmds.sets(vol_sh, edit=True, forceElement=sg)

    path.parent.mkdir(parents=True, exist_ok=True)
    cmds.file(rename=str(path))
    cmds.file(save=True, type="mayaAscii", force=True)
    return path


def build_maya_fluid_scene(cmds, path: Path) -> Path:
    from maya import mel

    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm")
    cmds.playbackOptions(minTime=1, maxTime=30, animationStartTime=1, animationEndTime=30)
    cmds.currentTime(1, edit=True)

    cam, cam_shape = cmds.camera(name="FluidCam")
    cmds.setAttr(f"{cam_shape}.focalLength", 45.0)
    cmds.setAttr(f"{cam_shape}.renderable", 1)
    if cmds.objExists("perspShape"):
        cmds.setAttr("perspShape.renderable", 0)
    cmds.move(0.0, 2.5, 16.0, cam)
    cmds.rotate(-6.0, 0.0, 0.0, cam)

    ground = cmds.polyPlane(name="Ground", width=24, height=24, sx=1, sy=1)[0]
    cmds.move(0.0, -3.5, 0.0, ground)

    lt = cmds.directionalLight(name="FluidKey", intensity=3.0)
    lt_xf = cmds.listRelatives(lt, parent=True)[0]
    cmds.rotate(-40.0, 30.0, 0.0, lt_xf)

    fluid_sh = mel.eval("create3DFluid 24 24 24 6 6 6;")
    fluid_xf = cmds.listRelatives(fluid_sh, parent=True)[0]
    cmds.setAttr(f"{fluid_sh}.densityMethod", 2)  # Dynamic Grid
    cmds.setAttr(f"{fluid_sh}.velocityMethod", 2)
    cmds.setAttr(f"{fluid_sh}.temperatureMethod", 2)
    cmds.setAttr(f"{fluid_sh}.incandescenceInput", 5)  # Temperature
    cmds.setAttr(f"{fluid_sh}.buoyancy", 2.0)

    cmds.select(clear=True)
    emitter = cmds.fluidEmitter(type="omni", name="FluidEmitter")[0]
    cmds.connectDynamic(fluid_xf, emitters=emitter)
    cmds.move(0.0, -2.0, 0.0, emitter)
    cmds.setAttr(f"{emitter}.fluidDensityEmission", 2.5)
    cmds.setAttr(f"{emitter}.fluidHeatEmission", 1.5)

    for f in range(1, 16):
        cmds.currentTime(f, edit=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    cmds.file(rename=str(path))
    cmds.file(save=True, type="mayaAscii", force=True)
    return path


def exercise_scene_headless(cmds, label: str, scene_path: Path, out_dir: Path, *,
                            width: int, height: int, spp: int) -> dict:
    import cycles_render
    import production_scene_check as psc
    import silica_maya as silica
    import silica_pipeline as pipeline
    import silica_viewport as vp
    import silica_viewport_overrides as ov

    case_dir = out_dir / label
    case_dir.mkdir(parents=True, exist_ok=True)

    cmds.file(str(scene_path), open=True, force=True, executeScriptNodes=False, prompt=False, ignoreVersion=True)
    cam = silica.resolve_render_camera()
    start_frame = int(round(cmds.currentTime(q=True)))

    # 1. Exercise viewport scene_facts / notes_for and override evaluators across scrub + orbit.
    vp_errors = []
    facts = {}
    notes = []
    try:
        facts = vp.scene_facts()
        notes = vp.notes_for(facts)
    except Exception:
        vp_errors.append(f"scene_facts: {traceback.format_exc()}")

    override_counts = {}
    try:
        # Run pure override collectors (without requiring a live GUI modelPanel).
        override_counts["lights"] = len(ov.overrides_for(__import__("maya_usd_lights").maya_lights(cmds)))
        override_counts["cameras"] = len(ov.camera_overrides(cmds))
        override_counts["objects"] = len(ov.object_overrides(cmds))
        override_counts["curves"] = len(ov.render_curves(cmds))
        override_counts["shading_networks"] = len(ov.shading_networks(cmds))
        override_counts["displaced"] = len(ov.displaced_scene(cmds)[1])
    except Exception:
        vp_errors.append(f"overrides_init: {traceback.format_exc()}")

    # Scrub 10 frames and orbit camera 12 steps, invoking override collectors on each step.
    scrub_frames = [max(1, start_frame - 5 + i) for i in range(10)]
    for f in scrub_frames:
        try:
            cmds.currentTime(f, edit=True)
            ov.camera_overrides(cmds)
            ov.object_overrides(cmds)
            ov.shading_networks(cmds)
        except Exception:
            vp_errors.append(f"scrub_f{f}: {traceback.format_exc()}")
            break
    cmds.currentTime(start_frame, edit=True)

    cam_tr = cmds.listRelatives(cam, parent=True, fullPath=True)[0] if cmds.nodeType(cam) == "camera" else cam
    saved_rot = cmds.getAttr(f"{cam_tr}.rotate")[0]
    for step in range(12):
        try:
            cmds.rotate(0.0, 15.0, 0.0, cam_tr, relative=True, worldSpace=True, pivot=(0.0, 0.0, 0.0))
            ov.camera_overrides(cmds)
        except Exception:
            vp_errors.append(f"orbit_{step}: {traceback.format_exc()}")
            break
    cmds.setAttr(f"{cam_tr}.rotate", *saved_rot, type="double3")

    # Check what volume shapes exist in the scene and whether silica_viewport_overrides tracks any of them.
    volume_nodes = {}
    for ntype in ("aiVolume", "bifrostGraphShape", "fluidShape"):
        try:
            volume_nodes[ntype] = cmds.ls(type=ntype, long=True) or []
        except RuntimeError:
            volume_nodes[ntype] = []

    # 2. Final-frame Cycles render on this branch (main baseline).
    final_result = {"ok": False, "error": None, "mean_rgb": None, "nonzero_frac": None, "warnings": None}
    try:
        exr = case_dir / f"{label}_final.exr"
        cycles_render.render_cycles_exr(
            output_exr=str(exr), width=width, height=height, spp=spp,
            camera=cam, denoise_png=False, keep_usd=True, keep_exr=True,
            write_preview=False, write_aov_previews=False,
        )
        oiiotool = pipeline.find_tool("oiiotool")
        rgb = psc.read_rgb(oiiotool, exr, case_dir)
        final_result["ok"] = True
        final_result["mean_rgb"] = [round(float(v), 5) for v in rgb.mean(axis=(0, 1))]
        final_result["nonzero_frac"] = round(float((rgb.sum(axis=2) > 1e-4).mean()), 4)
    except Exception as exc:
        final_result["error"] = f"{type(exc).__name__}: {exc}"

    return {
        "case": label,
        "scene": str(scene_path),
        "camera": cam,
        "start_frame": start_frame,
        "volume_nodes": volume_nodes,
        "viewport_override_counts": override_counts,
        "viewport_notes": notes,
        "viewport_errors": vp_errors,
        "final_frame": final_result,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--width", type=int, default=240)
    parser.add_argument("--height", type=int, default=135)
    parser.add_argument("--spp", type=int, default=16)
    args = parser.parse_args(argv)

    import maya.standalone
    maya.standalone.initialize(name="python")
    import maya.cmds as cmds
    for plugin in ("mtoa", "mayaUsdPlugin", "bifrostGraph"):
        try:
            cmds.loadPlugin(plugin, quiet=True)
        except RuntimeError:
            pass

    ai_vol_scene = build_aivolume_scene(cmds, SCENES_DIR / "aivolume_vdb.ma")
    fluid_scene = build_maya_fluid_scene(cmds, SCENES_DIR / "maya_fluid.ma")

    cases = [
        ("aivolume_vdb", ai_vol_scene),
        ("bifrost_volume", BIFROST_VOLUME_SCENE),
        ("maya_fluid", fluid_scene),
    ]
    results = []
    for label, path in cases:
        res = exercise_scene_headless(cmds, label, path, args.out_dir, width=args.width, height=args.height, spp=args.spp)
        results.append(res)
        print(f"[{'PASS' if not res['viewport_errors'] else 'FAIL'}] {label:16s}: "
              f"vp_errors={len(res['viewport_errors'])} final_ok={res['final_frame']['ok']} "
              f"final_rgb={res['final_frame']['mean_rgb']} final_err={res['final_frame']['error']}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0 if all(not r["viewport_errors"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
