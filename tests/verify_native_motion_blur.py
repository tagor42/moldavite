"""Pixel test for native Maya motion blur timing (mayapy + Cycles).

A 1x1 plane moves along X by 4 units per frame (linear keys). With a 0.5-frame shutter the
blur must cover 1 + 2 = 3 plane widths, peak alpha must drop to about 0.5 (the plane covers
each point for at most half the shutter), and the coverage centroid must match the shutter
midpoint for each position. The plane width in pixels is measured from a render without motion blur, so the test
does not depend on camera projection details.

"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

WIDTH, HEIGHT = 320, 180


def read_alpha(oiiotool: str, exr: Path) -> np.ndarray:
    from silica_pipeline import read_exr_pixels

    return read_exr_pixels(exr, oiiotool, ("A",))[:, :, 0].astype(np.float64)


def coverage_stats(alpha: np.ndarray) -> dict:
    """Horizontal coverage of the plane: extents at two thresholds, centroid and peak."""
    column = alpha.max(axis=0)
    xs = np.arange(alpha.shape[1], dtype=np.float64)

    def extent(threshold: float) -> float:
        cols = np.nonzero(column > threshold)[0]
        assert cols.size, f"no pixels above alpha {threshold}"
        return float(cols[-1] - cols[0] + 1)

    weights = alpha.sum(axis=0)
    return {
        "extent_half": extent(0.5),
        "extent_any": extent(0.02),
        "centroid_x": float((weights * xs).sum() / weights.sum()),
        "peak": float(alpha.max()),
    }


def verify(root: Path) -> None:
    from maya import cmds
    import cycles_render
    import silica_maya as silica

    plane = cmds.polyPlane(name="MBPlane", width=1.0, height=1.0, sx=1, sy=1)[0]
    cmds.setAttr(f"{plane}.rotateX", 90.0)  # face the camera on +Z
    cmds.setKeyframe(plane, attribute="translateX", time=0, value=-6.0)
    cmds.setKeyframe(plane, attribute="translateX", time=1, value=-2.0)
    cmds.setKeyframe(plane, attribute="translateX", time=2, value=2.0)
    cmds.keyTangent(plane, attribute="translateX", inTangentType="linear", outTangentType="linear")

    cam, cam_shape = cmds.camera(name="MBCam", focalLength=35.0, horizontalFilmAperture=1.417)
    cmds.setAttr(f"{cam}.translateZ", 20.0)
    cmds.directionalLight(name="MBKey", intensity=1.0)
    cmds.currentTime(1, edit=True)

    g = silica.ensure_globals_node()
    cmds.setAttr(f"{g}.motionBlurShutter", 0.5)
    assert silica.read_render_settings()["shutter_position"] == "center"
    oiiotool = silica._find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
    assert oiiotool, "oiiotool not found"
    exec_mode = os.environ.get("SILICA_TEST_EXEC_MODE", "metal")

    def render(name: str, motion_blur: bool) -> dict:
        exr = root / f"{name}.exr"
        cmds.setAttr(f"{g}.enableMotionBlur", motion_blur)
        silica.render_frame(str(exr), width=WIDTH, height=HEIGHT, spp=64, camera=cam, denoise_png=False,
                       adaptive=False, export_aovs=False,
                       exec_mode=exec_mode)
        return coverage_stats(read_alpha(oiiotool, exr))

    static = render("static", False)
    plane_px = static["extent_half"]
    assert 8.0 <= plane_px <= 40.0, f"unexpected plane width {plane_px} px"
    assert static["peak"] > 0.95, static

    for index, position in enumerate(("start", "center", "end")):
        cmds.setAttr(f"{g}.motionBlurPosition", index)
        blurred = render(f"blurred-{position}", True)
        cfg = silica.read_render_settings()
        assert cfg["shutter_position"] == position, cfg["shutter_position"]
        offset, shutter = cycles_render.motion_window(cfg)
        expected_shift = 4.0 * (offset + shutter / 2)
        extent_ratio = blurred["extent_any"] / plane_px
        shift_ratio = (blurred["centroid_x"] - static["centroid_x"]) / plane_px
        summary = (f"{position}: plane={plane_px:.1f}px static={static} blurred={blurred} "
                   f"extent_ratio={extent_ratio:.3f} shift_ratio={shift_ratio:.3f}, expected {expected_shift:g}")
        assert 2.6 <= extent_ratio <= 3.3, f"blur length is wrong (expected ~3 plane widths): {summary}"
        assert 0.38 <= blurred["peak"] <= 0.62, f"peak coverage should be ~0.5 for a 2-unit sweep: {summary}"
        assert abs(shift_ratio - expected_shift) <= 0.15, f"blur missed the shutter midpoint: {summary}"
        print(f"PASS native motion blur ({summary})")


if __name__ == "__main__":
    import maya.standalone

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-native-mb-") as tmp:
        os.environ["MAYA_APP_DIR"] = str(Path(tmp) / "prefs")
        maya.standalone.initialize(name="python")
        try:
            verify(Path(tmp))
        finally:
            maya.standalone.uninitialize()
