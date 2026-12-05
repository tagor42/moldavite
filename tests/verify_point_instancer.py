"""Maya 2027 mayapy regression for motion and visibility on USD PointInstancer (Cycles; the proxy file is read at
the frame Maya shows: cycles_render._retime_proxy_references and the driver's --time)."""

import json
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_cycles_final_frame import read

WIDTH, HEIGHT = 320, 180


def coverage(tool, path):
    return read(tool, path, "A") > 0.08


def row_bounds(mask, columns):
    rows = mask[:, columns].nonzero()[0]
    assert rows.size, "missing instance"
    return rows.min(), rows.max()


def await_queue(job):
    for _ in range(120):
        status = json.loads(Path(job["status_path"]).read_text())
        if status["state"] in ("completed", "error"):
            break
        time.sleep(0.2)
    assert status["state"] == "completed" and status["frames_completed"] == 1, status


def verify(root):
    from maya import cmds
    from pxr import Gf, Usd, UsdGeom
    import cycles_render
    import silica_maya as silica

    cmds.currentUnit(time="ntsc")
    globals_node = silica.ensure_globals_node()
    frame = 1
    offset, shutter = cycles_render.motion_window({**silica.read_render_settings(), "enable_motion_blur": True})
    first_time, last_time = frame + offset, frame + offset + shutter
    asset = root / "point.usda"
    stage = Usd.Stage.CreateNew(str(asset))
    stage.SetTimeCodesPerSecond(30)
    points = UsdGeom.PointInstancer.Define(stage, "/Asset/Points")
    mesh = UsdGeom.Mesh.Define(stage, "/Asset/Points/Prototype")
    mesh.CreatePointsAttr([(-0.55, -0.3, 0), (0.55, -0.3, 0), (0.55, 0.3, 0), (-0.55, 0.3, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDisplayColorPrimvar().Set([Gf.Vec3f(0.04, 0.7, 0.12)])
    points.CreatePrototypesRel().SetTargets([mesh.GetPath()])
    points.CreateProtoIndicesAttr([0, 0, 0, 0])
    ids = points.CreateIdsAttr()
    ids.Set([123, 5000000002, -31, 18], first_time)
    ids.Set([123, 5000000002, -31, 18], last_time)
    positions = points.CreatePositionsAttr()
    positions.Set([(-2.2, 0, 0), (0, 0, 0), (2.2, 0, 0), (3.5, 0, 0)], first_time)
    positions.Set([(-2.2, 1, 0), (0, -1, 0), (2.2, 0, 0), (3.5, 0, 0)], last_time)
    points.CreateInvisibleIdsAttr([18])
    stage.GetRootLayer().Save()
    proxy = cmds.createNode("mayaUsdProxyShape", name="PointsProxy")
    cmds.setAttr(proxy + ".filePath", str(asset), type="string")
    cmds.connectAttr("time1.outTime", proxy + ".time", force=True)
    camera, _ = cmds.camera(name="ProbeCam")
    cmds.setAttr(camera + ".translateZ", 10)
    cmds.directionalLight(name="Key", intensity=1.3)
    cmds.setAttr(f"{globals_node}.transparentBackground", True)
    # Compare the swept coverage with the instance silhouettes at the shutter opening.
    cmds.setAttr(f"{globals_node}.enableMotionBlur", False)
    cmds.currentTime(first_time, edit=True)
    tool = silica._find_tool("oiiotool")
    assert tool
    options = dict(width=WIDTH, height=HEIGHT, spp=64, camera=camera, adaptive=False,
                   denoise_png=False, export_aovs=False, image_format="exr")
    sharp = silica.render_frame(str(root / "sharp.exr"), **options)
    cmds.setAttr(f"{globals_node}.enableMotionBlur", True)
    cmds.currentTime(frame, edit=True)
    motion = silica.render_frame(str(root / "motion.exr"), **options)
    assert cmds.currentTime(q=True) == frame
    sharp_mask, motion_mask = coverage(tool, sharp), coverage(tool, motion)

    # Derive the three projected instance locations from the sharp frame.
    import numpy as np

    edges = np.flatnonzero(np.diff(np.r_[False, sharp_mask.any(axis=0), False]))
    assert len(edges) == 6, edges  # hidden ID has no silhouette
    windows = [slice(a, b) for a, b in zip(edges[::2], edges[1::2])]
    first, second, third = windows
    assert row_bounds(sharp_mask, first)[0] - row_bounds(motion_mask, first)[0] >= 5
    assert row_bounds(motion_mask, second)[1] - row_bounds(sharp_mask, second)[1] >= 5
    assert all(abs(a - b) <= 1 for a, b in zip(row_bounds(sharp_mask, third), row_bounds(motion_mask, third)))

    def queued_frame(folder):
        job = silica.submit_background_sequence(
            str(root / folder), name="points", start_frame=frame, end_frame=frame, camera=camera,
            width=WIDTH, height=HEIGHT, spp=64, denoise=False, export_aovs=False, make_video=False,
            adaptive=False, enable_motion_blur=True, image_format="exr",
        )
        await_queue(job)
        return coverage(tool, root / folder / f"points.{frame:04d}.exr")

    queued = queued_frame("queue")
    assert row_bounds(sharp_mask, first)[0] - row_bounds(queued, first)[0] >= 5

    # The driver reads proxy USD from disk. Use a fresh asset path for the affine samples.
    affine_stage = Usd.Stage.CreateNew(str(root / "affine.usda"))
    affine_stage.GetRootLayer().TransferContent(stage.GetRootLayer())
    affine_points = UsdGeom.PointInstancer.Get(affine_stage, "/Asset/Points")
    affine_points.GetPositionsAttr().Set([(-2.2, 0, 0), (0, 0, 0), (2.2, 0, 0), (3.5, 0, 0)], last_time)
    identity = Gf.Quath(1)
    quarter_turn = Gf.Quath(0.70710678, Gf.Vec3h(0, 0, 0.70710678))
    rotations = affine_points.CreateOrientationsAttr()
    rotations.Set([identity] * 4, first_time)
    rotations.Set([quarter_turn, identity, identity, identity], last_time)
    scales = affine_points.CreateScalesAttr()
    scales.Set([(1, 1, 1)] * 4, first_time)
    scales.Set([(1, 1, 1), (1, 3, 1), (1, 1, 1), (1, 1, 1)], last_time)
    affine_stage.GetRootLayer().Save()
    cmds.setAttr(proxy + ".filePath", str(root / "affine.usda"), type="string")
    affine = coverage(tool, silica.render_frame(str(root / "affine.exr"), **options))
    assert cmds.currentTime(q=True) == frame
    affine_queue = queued_frame("affine-queue")
    lo, hi = row_bounds(sharp_mask, first)
    centre_x = (first.start + first.stop - 1) / 2
    centre_y = (lo + hi) / 2
    half_height = (hi - lo) / 2
    for candidate in (affine, affine_queue):
        for window in (first, second):
            lo, hi = row_bounds(sharp_mask, window)
            new_lo, new_hi = row_bounds(candidate, window)
            assert new_lo < lo and new_hi > hi, (lo, hi, new_lo, new_hi)
        assert all(abs(a - b) <= 1 for a, b in zip(row_bounds(candidate, third), row_bounds(sharp_mask, third)))
        y, x = candidate[:, first].nonzero()
        # Beyond both endpoint outlines: an intermediate rotation sweeps diagonally here.
        assert np.any((abs(x + first.start - centre_x) > half_height + 1)
                      & (abs(y - centre_y) > half_height + 1))
    print("PASS Cycles USD PointInstancer translation, rotation, scale, invisibility and queue")


if __name__ == "__main__":
    import maya.standalone

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-points-") as tmp:
        os.environ["MAYA_APP_DIR"] = str(Path(tmp) / "prefs")
        maya.standalone.initialize(name="python")
        try:
            from maya import cmds

            cmds.loadPlugin("mayaUsdPlugin", quiet=True)
            verify(Path(tmp))
        finally:
            maya.standalone.uninitialize()
