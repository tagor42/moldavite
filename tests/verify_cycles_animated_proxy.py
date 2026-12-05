"""mayapy: an animated USD proxy renders in Moldavite's Cycles final frame at the frame Maya shows.

A 30 time-codes-per-second asset in a 24 fps Maya scene. MayaUSD shows the proxy's file at time code = Maya's frame
number; the final frame must read it there too. Before 25 Nov 2026 a frame without motion blur gave the driver no
--time (the file's time-sampled values were missing or at their defaults) and the exported root layer read a
30 tcps reference at frame * 1.25. Checked at two frames, for a time-sampled transform ("Mover"), time-sampled
points ("Stretch", a quad whose height changes) and, with motion blur, a fast mover's smear over the shutter; then the
same frames through render_sequence. (Replaces the animated-proxy coverage verify_headless_usd gave MoonRay.)

Then proxies whose time does not follow the frame, each compared with MayaUSD's own exactWorldBoundingBox at two
frames: time = frame + 5 and frame * 0.5 (expressions), and a proxy whose time is not connected (code 0).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify_cycles_final_frame import read  # noqa: E402

W, H = 320, 180
DISTANCE = 10.0
UNITS_PER_PIXEL = 2 * DISTANCE * 18 / 35 / W  # 35 mm lens, 36 mm film: half width 10 * 18 / 35 at z = 0
FRAMES = (10.0, 20.0)


def mover_x(code):  # the asset's own time code
    return -4.0 + 0.15 * code


def stretch_height(code):
    return 0.2 + 0.04 * code


def fast_x(code):
    return -4.0 + (code - 20.0)


def quad(half_w, bottom, top, x=0.0, y=0.0):
    return [(x - half_w, y + bottom, 0), (x + half_w, y + bottom, 0), (x + half_w, y + top, 0), (x - half_w, y + top, 0)]


def write_asset(path: Path) -> None:
    from pxr import Gf, Usd, UsdGeom, Vt

    stage = Usd.Stage.CreateNew(str(path))
    stage.SetTimeCodesPerSecond(30)
    stage.SetFramesPerSecond(30)
    stage.SetMetadata("metersPerUnit", 0.01)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    root = UsdGeom.Xform.Define(stage, "/Asset")
    stage.SetDefaultPrim(root.GetPrim())

    def mesh(path, points):
        prim = UsdGeom.Mesh.Define(stage, path)
        prim.CreateFaceVertexCountsAttr([4])
        prim.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        prim.CreateSubdivisionSchemeAttr("none")
        prim.CreateDisplayColorAttr([Gf.Vec3f(0.8, 0.1, 0.1)])
        if points is not None:
            prim.CreatePointsAttr(points)
        return prim

    mover = UsdGeom.Xform.Define(stage, "/Asset/Mover")
    mesh("/Asset/Mover/Card", quad(0.3, -0.3, 0.3))
    mover_op = mover.AddTranslateOp()
    fast = UsdGeom.Xform.Define(stage, "/Asset/Fast")
    mesh("/Asset/Fast/Card", quad(0.3, -0.3, 0.3))
    fast_op = fast.AddTranslateOp()
    stretch = mesh("/Asset/Stretch", None)
    points = stretch.CreatePointsAttr()
    # Time samples only (no default), every half code from 0 to 40.
    for step in range(0, 81):
        code = step / 2.0
        mover_op.Set(Gf.Vec3d(mover_x(code), -1.2, 0), code)
        fast_op.Set(Gf.Vec3d(fast_x(code), 1.4, 0), code)
        points.Set(Vt.Vec3fArray([Gf.Vec3f(*p) for p in quad(0.3, -1.0, -1.0 + stretch_height(code), x=2.5)]), code)
    stage.GetRootLayer().Save()


def measure(oiiotool, exr, threshold=0.5):
    # threshold 0.5 for sharp edges; a smear's 0.5 level is as wide as the card, so the blur check uses a low one.
    alpha = read(oiiotool, Path(exr), "A") > threshold  # row 0 is the top
    out = {}
    split = int(W * 0.6)  # Mover and Fast stay left of it, Stretch (x = 2.5) right of it
    for name, rows in (("fast", slice(0, H // 3)), ("mover", slice(2 * H // 3, H))):
        cols = np.flatnonzero(alpha[rows, :split].any(axis=0))
        out[name] = (int(cols.min()), int(cols.max())) if cols.size else None
    rows = np.flatnonzero(alpha[:, split:].any(axis=1))
    out["stretch_rows"] = (int(rows.min()), int(rows.max())) if rows.size else None
    return out


def to_px(x):
    return x / UNITS_PER_PIXEL + W / 2


def card_x(code):  # the retimed proxies' asset: a card at x = -3 + 0.1 * code
    return -3.0 + 0.1 * code


def write_card_asset(path: Path) -> None:
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.CreateNew(str(path))
    stage.SetTimeCodesPerSecond(30)
    stage.SetFramesPerSecond(30)
    stage.SetMetadata("metersPerUnit", 0.01)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    root = UsdGeom.Xform.Define(stage, "/Asset")
    stage.SetDefaultPrim(root.GetPrim())
    card = UsdGeom.Mesh.Define(stage, "/Asset/Card")
    card.CreateFaceVertexCountsAttr([4])
    card.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    card.CreateSubdivisionSchemeAttr("none")
    card.CreatePointsAttr(quad(0.25, -0.25, 0.25))
    op = card.AddTranslateOp()
    for code in range(0, 41):
        op.Set(Gf.Vec3d(card_x(code), 0, 0), code)
    stage.GetRootLayer().Save()


def verify_retimed_proxies(root: Path, oiiotool, options) -> dict:
    """Three proxies of the card asset, rows y = 1.2, 0, -1.2: time = frame + 5, frame * 0.5, not connected."""
    from maya import cmds
    import mayaUsd.ufe
    import silica_maya as silica

    asset = root / "card30.usda"
    write_card_asset(asset)
    rows = {}
    for name, y, expression in (("Plus5", 1.2, "{shape}.time = frame + 5;"), ("Half", 0.0, "{shape}.time = frame * 0.5;"),
                                ("Still", -1.2, None)):
        shape = cmds.createNode("mayaUsdProxyShape", name=f"{name}Shape")
        transform = cmds.listRelatives(shape, parent=True, fullPath=True)[0]
        cmds.setAttr(f"{shape}.filePath", str(asset), type="string")
        cmds.setAttr(f"{transform}.translateY", y)
        if expression:
            cmds.expression(string=expression.format(shape=shape), name=f"{name}Time")
        rows[name] = (transform, y)
    result = {}
    for frame in FRAMES:
        cmds.currentTime(frame, edit=True)
        alpha = read(oiiotool, Path(silica.render_frame(str(root / f"retimed_{int(frame)}.exr"), **options)), "A") > 0.5
        for name, (transform, y) in rows.items():
            shape = cmds.listRelatives(transform, shapes=True, fullPath=True)[0]
            cmds.getAttr(f"{shape}.outTime")  # pull the time through the expression, as a viewport draw does
            code = mayaUsd.ufe.getTime(shape).GetValue()  # the time code MayaUSD shows the file at
            bbox = cmds.exactWorldBoundingBox(transform)  # MayaUSD's own evaluation of the proxy at that time
            maya_x = (bbox[0] + bbox[3]) / 2
            assert abs(maya_x - card_x(code)) < 1e-3, (name, frame, code, maya_x)
            row = int(round(H / 2 - y / UNITS_PER_PIXEL))
            cols = np.flatnonzero(alpha[row - 3:row + 4].any(axis=0))
            assert cols.size, (name, frame, "not rendered")
            centre = (cols.min() + cols.max()) / 2
            result[f"{name}_{int(frame)}"] = {"maya_code": code, "maya_x": round(maya_x, 4), "rendered_px": centre,
                                              "maya_px": round(to_px(maya_x), 1)}
            assert abs(centre - to_px(maya_x)) <= 3, (name, frame, result)
    # Reading a retimed proxy's time rate moves the scene's time (Maya sends timeChanged) only for a stage
    # with motion samples, and Moldavite's listeners can tell (cycles_render.probing_time); a sharp export does not.
    import maya.api.OpenMaya as om2
    import cycles_render

    offset, shutter = cycles_render.motion_window({**silica.read_render_settings(), "enable_motion_blur": True})
    seen = []
    callback = om2.MEventMessage.addEventCallback("timeChanged", lambda *_: seen.append(cycles_render.probing_time()))
    try:
        camera = cmds.ls(type="camera")[0]
        cycles_render.export_stage(cmds, root / "sharp_probe.usd", camera=camera, width=32, height=18, spp=1)
        sharp_events = len(seen)
        report = cycles_render.export_stage(cmds, root / "blur_probe.usd", camera=camera, width=32, height=18, spp=1,
                                            shutter=shutter, shutter_offset=offset)
    finally:
        om2.MMessage.removeCallback(callback)
    assert sharp_events == 0, seen
    assert seen and all(seen), seen  # every event of the blurred export came while it moved the time
    assert report["time"] == cmds.currentTime(q=True) == FRAMES[-1], report["time"]
    result["time_events"] = {"sharp_export": sharp_events, "blurred_export": len(seen) - sharp_events}

    # The blurred stage moves each retimed proxy across the shutter as MayaUSD shows it at those times. Until
    # this check the rate came from currentTime -update false, which read a stale outTime for an expression:
    # rate 0, the proxy frozen at the frame (no motion blur, no motion vectors for it).
    from pxr import Usd, UsdGeom

    frame = FRAMES[-1]
    stage = Usd.Stage.Open(str(root / "blur_probe.usd"))
    shutter_times = [frame + sample for sample in cycles_render.shutter_sample_offsets(offset, shutter)]
    blurred = {}
    for name, (transform, _y) in rows.items():
        shape = cmds.listRelatives(transform, shapes=True, fullPath=True)[0]
        prim = stage.GetPrimAtPath(cycles_render._usd_path_of(cmds, shape))
        assert prim, (name, cycles_render._usd_path_of(cmds, shape))
        for t in shutter_times:
            cmds.currentTime(t, edit=True)
            cmds.getAttr(f"{shape}.outTime")
            code = mayaUsd.ufe.getTime(shape).GetValue()
            box = UsdGeom.BBoxCache(Usd.TimeCode(t), [UsdGeom.Tokens.default_]).ComputeWorldBound(prim)
            span = box.ComputeAlignedRange()
            stage_x = (span.GetMin()[0] + span.GetMax()[0]) / 2
            blurred[f"{name}_{t}"] = {"maya_code": code, "stage_x": round(stage_x, 4),
                                      "maya_x": round(card_x(code), 4)}
            assert abs(stage_x - card_x(code)) < 1e-3, (name, t, blurred)
    cmds.currentTime(frame, edit=True)
    for name, speed in (("Plus5", 0.1), ("Half", 0.05), ("Still", 0.0)):  # x = -3 + 0.1 * code
        moved = blurred[f"{name}_{shutter_times[-1]}"]["stage_x"] - blurred[f"{name}_{shutter_times[0]}"]["stage_x"]
        assert abs(moved - speed * shutter) < 1e-3, (name, moved, blurred)
    result["blurred_proxies"] = blurred

    # MayaUSD's own times: +5, half the frame, and 0 for the unconnected proxy.
    assert abs(result["Plus5_20"]["maya_x"] - card_x(25)) < 1e-3, result
    assert abs(result["Half_20"]["maya_x"] - card_x(10)) < 1e-3, result
    assert abs(result["Still_10"]["maya_x"] - card_x(0)) < 1e-3, result
    assert result["Still_20"]["maya_x"] == result["Still_10"]["maya_x"], result
    return result


def verify(root: Path) -> dict:
    from maya import cmds
    import cycles_render
    import silica_maya as silica

    cmds.currentUnit(time="film")  # 24 fps
    cmds.loadPlugin("mayaUsdPlugin", quiet=True)
    asset = root / "animated30.usda"
    write_asset(asset)
    proxy = cmds.createNode("mayaUsdProxyShape", name="AnimatedProxy")
    cmds.setAttr(f"{proxy}.filePath", str(asset), type="string")
    cmds.connectAttr("time1.outTime", f"{proxy}.time", force=True)
    camera, _ = cmds.camera(name="AnimCam", focalLength=35, horizontalFilmAperture=36 / 25.4,
                            verticalFilmAperture=36 / 25.4 * H / W)
    cmds.setAttr(f"{camera}.translateZ", DISTANCE)
    cmds.directionalLight(name="Key", intensity=1.5)
    g = silica.ensure_globals_node()
    cmds.setAttr(f"{g}.transparentBackground", True)
    oiiotool = silica._find_tool("oiiotool")
    assert oiiotool
    options = dict(width=W, height=H, spp=8, camera=camera, adaptive=False, denoise_png=False,
                   export_aovs=False, image_format="exr")
    result = {}

    def check(found, code, label):
        lo, hi = found["mover"]
        centre = (lo + hi) / 2
        assert abs(centre - to_px(mover_x(code))) <= 3, (label, "mover", centre, to_px(mover_x(code)), found)
        top, bottom = found["stretch_rows"]
        height_px = bottom - top + 1
        assert abs(height_px - stretch_height(code) / UNITS_PER_PIXEL) <= 3, (label, "stretch", height_px, found)

    for frame in FRAMES:
        cmds.currentTime(frame, edit=True)
        found = measure(oiiotool, silica.render_frame(str(root / f"still_{int(frame)}.exr"), **options))
        check(found, frame, f"still {frame}")
        result[f"still_{int(frame)}"] = found

    # Motion blur at frame 20 over half a frame: the fast card (one unit per code) smears 0.5 units.
    cmds.currentTime(20, edit=True)
    sharp = measure(oiiotool, root / "still_20.exr", 0.05)["fast"]
    cmds.setAttr(f"{g}.enableMotionBlur", True)
    cmds.setAttr(f"{g}.motionBlurShutter", 0.5)
    offset, shutter = cycles_render.motion_window(silica.read_render_settings())
    blurred = measure(oiiotool, silica.render_frame(str(root / "blur_20.exr"), **options), 0.05)["fast"]
    cmds.setAttr(f"{g}.enableMotionBlur", False)
    widened = (blurred[1] - blurred[0]) - (sharp[1] - sharp[0])
    assert abs(widened - shutter / UNITS_PER_PIXEL) <= 4, (sharp, blurred)
    assert abs(blurred[0] - sharp[0] - offset / UNITS_PER_PIXEL) <= 3, (sharp, blurred)
    result["blur_20"] = {"sharp": sharp, "blurred": blurred, "widened_px": widened}

    # The same frames through a sequence (each frame exports its own stage and frame).
    seq = silica.render_sequence(str(root / "seq"), name="anim", start_frame=10, end_frame=20, by_frame=10,
                                 width=W, height=H, spp=8, camera=camera, show_progress=False, denoise=False,
                                 adaptive=False, make_video=False, export_aovs=False, image_format="exr")
    assert seq["frames_rendered_now"] == 2, seq
    for frame in FRAMES:
        found = measure(oiiotool, root / "seq" / f"anim.{int(frame):04d}.exr")
        check(found, frame, f"sequence {frame}")
        result[f"sequence_{int(frame)}"] = found

    cmds.setAttr(f"{cmds.listRelatives(proxy, parent=True, fullPath=True)[0]}.visibility", False)
    result["retimed"] = verify_retimed_proxies(root, oiiotool, options)
    return result


if __name__ == "__main__":
    import maya.standalone

    sys.path.insert(0, str(HERE.parent / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-animated-proxy-") as tmp:
        os.environ.setdefault("MAYA_APP_DIR", str(Path(tmp) / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            found = verify(Path(tmp))
            print("PASS Cycles animated USD proxy " + json.dumps(found))
        finally:
            maya.standalone.uninitialize()
