"""Cycles final-frame motion blur from Moldavite's Render Settings (mayapy + silica-cycles-render).

The native motion blur fixture and measurements (tests/verify_native_motion_blur.py): a 1x1 plane moves 4
units per frame along X. With a 0.5-frame shutter the blur covers 1 + 2 = 3 plane widths, the
peak coverage drops to about 0.5 and the coverage centroid follows the shutter midpoint.
Cases, each rendered with motion blur off and on:

  transform  the plane's translateX keyed
  deform     the plane still, a cluster on all its vertices keyed (deformation blur: points)
  camera     the plane still, the camera keyed the other way (camera blur)
  still      nothing animated: motion blur on changes nothing (the time-sampled export, Moldavite's
             static values over MayaUSD's samples)
  hard edges a hard-edged cube moved by its transform and the same cube moved by a cluster on all
             its points blur alike: a deforming mesh keeps its corner normals (Cycles drops corner
             normals without motion steps on a deforming mesh, and its hard edges went smooth)

The transform case must match the licensed Arnold render (motion blur "Center On Frame", 0.5 frames)
stored in tests/arnold_reference.json. To refresh it with MtoA and kick:

  SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_motion_blur.py [--keep DIR]

When MtoA loads, an aiMeshLight emitter on a moving light gets the light's matrix at the shutter's
start, middle and end in the exported stage.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

# The suite runs each test through runpy.run_path, which does not put the test's folder on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import arnold_reference  # noqa: E402

WIDTH, HEIGHT = 320, 180
SHUTTER = 0.5
KICK = "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"
TEST = Path(__file__).stem


def scene(cmds, case: str):
    cmds.file(new=True, force=True)
    plane = cmds.polyPlane(name="MBPlane", width=1.0, height=1.0, sx=1, sy=1)[0]
    cmds.setAttr(f"{plane}.rotateX", 90.0)  # face the camera on +Z
    cam, _shape = cmds.camera(name="MBCam", focalLength=35.0, horizontalFilmAperture=1.417)
    cmds.setAttr(f"{cam}.translateZ", 20.0)
    cmds.directionalLight(name="MBKey", intensity=1.0)

    def keys(node, attr, a, b):
        cmds.setKeyframe(node, attribute=attr, time=0, value=2 * a - b)
        cmds.setKeyframe(node, attribute=attr, time=1, value=a)
        cmds.setKeyframe(node, attribute=attr, time=2, value=b)
        cmds.keyTangent(node, attribute=attr, inTangentType="linear", outTangentType="linear")

    if case == "transform":
        keys(plane, "translateX", -2.0, 2.0)
    elif case == "deform":
        cmds.setAttr(f"{plane}.translateX", -2.0)
        handle = cmds.cluster(f"{plane}.vtx[*]")[1]
        keys(handle, "translateX", 0.0, 4.0)
    elif case == "camera":
        cmds.setAttr(f"{plane}.translateX", -2.0)
        keys(cam, "translateX", 0.0, -4.0)  # the camera moves left: the plane moves right in the image
    else:
        cmds.setAttr(f"{plane}.translateX", -2.0)
    cmds.currentTime(1, edit=True)
    return cam


def render(cmds, root: Path, name: str, cam: str, motion_blur: bool) -> Path:
    import cycles_render
    import silica_maya as silica

    g = silica.ensure_globals_node()
    cmds.setAttr(f"{g}.enableMotionBlur", motion_blur)
    cmds.setAttr(f"{g}.motionBlurShutter", SHUTTER)
    cmds.setAttr(f"{g}.enableDenoise", False)
    exr = root / f"{name}.exr"
    out = cycles_render.render_cycles_exr(output_exr=str(exr), width=WIDTH, height=HEIGHT, spp=64, camera=cam,
                                          denoise_png=False, export_aovs=False, export_light_groups=False,
                                          keep_exr=True, write_aov_previews=False)
    return Path(out)


def read_rgb(oiiotool: str, exr: Path) -> np.ndarray:
    from silica_pipeline import read_exr_pixels

    return read_exr_pixels(exr, oiiotool).astype(np.float64)


def cube(cmds, deform: bool) -> str:
    """A hard-edged cube turned to show three faces, moving 4 units per frame."""
    cmds.file(new=True, force=True)
    box = cmds.polyCube(name="Box", width=1.0, height=1.0, depth=1.0)[0]
    cmds.setAttr(f"{box}.rotate", 25.0, 35.0, 0.0, type="double3")
    cam, _shape = cmds.camera(name="MBCam", focalLength=35.0, horizontalFilmAperture=1.417)
    cmds.setAttr(f"{cam}.translateZ", 12.0)
    key = cmds.directionalLight(name="MBKey", intensity=1.0)
    cmds.rotate(-40, 30, 0, cmds.listRelatives(key, parent=True)[0])
    target = cmds.cluster(f"{box}.vtx[*]")[1] if deform else box
    cmds.setKeyframe(target, attribute="translateX", time=0, value=-6.0)
    cmds.setKeyframe(target, attribute="translateX", time=1, value=-2.0)
    cmds.setKeyframe(target, attribute="translateX", time=2, value=2.0)
    cmds.keyTangent(target, attribute="translateX", inTangentType="linear", outTangentType="linear")
    cmds.currentTime(1, edit=True)
    return cam


def blur(static: dict, blurred: dict) -> dict:
    plane = static["extent_half"]
    return {"plane_px": plane, "extent_ratio": round(blurred["extent_any"] / plane, 3),
            "shift_ratio": round((blurred["centroid_x"] - static["centroid_x"]) / plane, 3),
            "peak": round(blurred["peak"], 3)}


def check_blur(case: str, m: dict, midpoint: float) -> None:
    assert 8.0 <= m["plane_px"] <= 40.0, f"{case}: unexpected plane width {m}"
    assert 2.6 <= m["extent_ratio"] <= 3.3, f"{case}: blur length is wrong (expected ~3 plane widths): {m}"
    assert 0.38 <= m["peak"] <= 0.62, f"{case}: peak coverage should be ~0.5 for a 2-unit sweep: {m}"
    assert abs(m["shift_ratio"] - 4.0 * midpoint) <= 0.15, f"{case}: blur missed the shutter midpoint: {m}"


def render_arnold(cmds, root: Path, cam: str) -> Path | None:
    """The transform case rendered by Arnold with the same window, or None without MtoA / kick."""
    if not Path(KICK).is_file():
        return None
    try:
        cmds.loadPlugin("mtoa", quiet=True)
        import mtoa.core
    except (RuntimeError, ImportError):
        return None
    mtoa.core.createOptions()
    for plug, value in (("motion_blur_enable", True), ("mb_objects_enable", True), ("mb_object_deform_enable", True),
                        ("mb_camera_enable", True), ("motion_steps", 3), ("range_type", 1),
                        ("motion_frames", SHUTTER), ("AASamples", 8), ("abortOnLicenseFail", True)):
        cmds.setAttr(f"defaultArnoldRenderOptions.{plug}", value)
    shape = (cmds.listRelatives(cam, shapes=True) or [cam])[0]
    ass = root / "arnold.ass"
    cmds.arnoldExportAss(f=str(ass), cam=shape, mask=255, asciiAss=True)
    ass.write_text(re.sub(r'(?m)^ input "defaultArnoldDenoiser"\n', "", ass.read_text()))
    exr = root / "arnold.exr"
    arnold_reference.run_kick(
        [KICK, "-dw", "-dp", "-i", str(ass), "-o", str(exr), "-r", str(WIDTH), str(HEIGHT), "-v", "1"],
        root / "kick.log", root)
    return exr


def check_emitter(cmds, root: Path) -> str:
    """An aiMeshLight on a keyed light: the emitter prim gets the light's matrix over the shutter."""
    try:
        cmds.loadPlugin("mtoa", quiet=True)
    except RuntimeError:
        return "skipped (no MtoA)"
    import cycles_render
    import silica_maya as silica
    from pxr import Usd, UsdGeom

    import mtoa.utils

    cam = scene(cmds, "still")
    source = cmds.polyPlane(name="LampSource", width=1.0, height=1.0)[0]
    cmds.select(source)
    mtoa.utils.createMeshLight()
    cmds.setKeyframe(source, attribute="translateY", time=0, value=-4.0)
    cmds.setKeyframe(source, attribute="translateY", time=1, value=0.0)
    cmds.setKeyframe(source, attribute="translateY", time=2, value=4.0)
    cmds.keyTangent(source, attribute="translateY", inTangentType="linear", outTangentType="linear")
    cmds.currentTime(1, edit=True)
    usd = root / "emitter.usda"
    g = silica.ensure_globals_node()
    cmds.setAttr(f"{g}.enableMotionBlur", True)
    cmds.setAttr(f"{g}.motionBlurShutter", SHUTTER)
    offset, shutter = cycles_render.motion_window(silica.read_render_settings())
    cycles_render.export_stage(cmds, usd, camera=cam, width=64, height=36, spp=1,
                               shutter=shutter, shutter_offset=offset)
    stage = Usd.Stage.Open(str(usd))
    root_prim = stage.GetPrimAtPath("/SilicaMeshLights")
    emitters = [p for p in (root_prim.GetChildren() if root_prim else []) if p.IsA(UsdGeom.Mesh)]
    assert emitters, "no aiMeshLight emitter in the stage"
    op = UsdGeom.Xformable(emitters[0]).GetOrderedXformOps()[0]
    times = [1 + sample for sample in cycles_render.shutter_sample_offsets(offset, shutter)]
    assert op.GetAttr().GetTimeSamples() == times, f"emitter not sampled: {op.GetAttr().GetTimeSamples()}"
    ys = [round(op.GetAttr().Get(t)[3][1], 4) for t in times]
    assert abs(ys[1] - ys[0] - 1.0) < 1e-3 and abs(ys[2] - ys[0] - 2.0) < 1e-3, f"emitter matrices: {ys}"
    return f"emitter translateY over the shutter {ys}"


def verify(root: Path) -> None:
    from maya import cmds

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cycles_render
    import silica_maya as silica
    import verify_native_motion_blur as ref

    cmds.loadPlugin("mayaUsdPlugin", quiet=True)
    oiiotool = silica._find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
    assert oiiotool, "oiiotool not found"
    refresh = arnold_reference.refresh_requested()
    reference = {} if refresh else arnold_reference.load(TEST, required_cases=("transform",))
    arnold_note = "Arnold reference skipped (no MtoA or kick)" if refresh else "Arnold reference stored"
    results = {}
    for case in ("transform", "deform", "camera", "still"):
        cam = scene(cmds, case)
        static = ref.coverage_stats(ref.read_alpha(oiiotool, render(cmds, root, f"{case}-off", cam, False)))
        blurred = ref.coverage_stats(ref.read_alpha(oiiotool, render(cmds, root, f"{case}-on", cam, True)))
        assert static["peak"] > 0.95, f"{case}: {static}"
        results[case] = blur(static, blurred)
        if case == "still":
            m = results[case]
            assert blurred["extent_half"] == static["extent_half"] and abs(m["shift_ratio"]) < 0.01 \
                and m["peak"] > 0.95, f"still: motion blur on changed a still scene: {m}"
        else:
            offset, shutter = cycles_render.motion_window(silica.read_render_settings())
            check_blur(case, results[case], offset + shutter / 2)
        if case == "transform":
            if refresh:
                exr = render_arnold(cmds, root, cam)
                if exr is None:
                    continue
                reference[case] = ref.coverage_stats(ref.read_alpha(oiiotool, exr))
                meta = arnold_reference.refresh_metadata(TEST, KICK, cmds, date.today().isoformat())
                arnold_reference.store(TEST, reference, meta)
                arnold_note = "Arnold reference refreshed"
            theirs = blur(static, reference[case])
            results["arnold"] = theirs
            ours = results["transform"]
            assert abs(theirs["extent_ratio"] - ours["extent_ratio"]) <= 0.15 \
                and abs(theirs["shift_ratio"] - ours["shift_ratio"]) <= 0.08 \
                and abs(theirs["peak"] - ours["peak"]) <= 0.08, f"Cycles {ours} vs Arnold {theirs}"
    # Hard edges: the deforming cube against the moving one, both blurred.
    images = {}
    for name, deform in (("moved", False), ("deformed", True)):
        cam = cube(cmds, deform)
        images[name] = read_rgb(oiiotool, render(cmds, root, f"cube-{name}", cam, True))
    lit = images["moved"].sum(axis=2) > 1e-3
    diff = float(np.abs(images["deformed"] - images["moved"])[lit].mean() / max(images["moved"][lit].mean(), 1e-9))
    results["hard_edges"] = {"relative_difference": round(diff, 4), "pixels": int(lit.sum())}
    assert diff < 0.05, f"the deforming cube does not blur like the moving one (hard edges lost?): {results['hard_edges']}"
    results["emitter"] = check_emitter(cmds, root)
    print(f"PASS Cycles motion blur ({arnold_note}) {results}")


if __name__ == "__main__":
    import maya.standalone

    args = sys.argv[1:]
    keep = Path(args[args.index("--keep") + 1]).resolve() if "--keep" in args else None
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-cycles-mb-") as tmp:
        root = keep or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        os.environ["MAYA_APP_DIR"] = str(Path(tmp) / "prefs")
        maya.standalone.initialize(name="python")
        try:
            verify(root)
        finally:
            maya.standalone.uninitialize()
