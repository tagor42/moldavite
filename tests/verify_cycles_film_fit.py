"""Cycles Film Fit (mayapy): the final-frame camera frames the image as Arnold does.

A camera looks down -Z at small lit squares (markers) at known view angles, 10 units away. Every
case renders with the camera's overscan at 1.3, which only widens Maya's viewport and must not
change the image. Cases: each Film Fit mode (Fill, Horizontal, Vertical, Overscan) in a landscape
and a portrait image (the 36x24 film is wider than the portrait image and narrower than the
landscape one, so Fill and Overscan take both branches); cameraScale with film offsets; the film
back's preScale, postScale and filmTranslate with offsets; orthographic cameras (orthographicWidth
is the fitted side, cameraScale and offsets are ignored). For each case it checks:

- cycles_render.film_window against the projection maths below and, when MtoA loads, against the
  camera arnoldExportAss writes;
- the exported USD camera: apertures with the image's aspect (hdCycles' conform policy leaves them
  alone) and the same window (GfCamera frustum, which hdCycles renders);
- the Cycles render: each marker's centroid within 0.5 px of where the expected window puts it and
  no other blobs; within 0.5 px of the same marker in the licensed Arnold render stored in
  tests/arnold_reference.json.

  mayapy tests/verify_cycles_film_fit.py [--keep DIR]
  SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_film_fit.py [--keep DIR]

Skips (exit 0) when the Cycles driver is not built. The live camera check requires MtoA, and
refreshing the Arnold marker centroids requires MtoA and kick.
"""

from __future__ import annotations

import json
import math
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

PROJECT = Path(__file__).resolve().parents[1]
KICK = Path("/Applications/Autodesk/Arnold/mtoa/2027/bin/kick")
TEST = Path(__file__).stem
HFA, VFA, FOCAL = 1.417, 0.945, 35.0  # inches, inches, mm: a 36 x 24 mm film
DISTANCE = 10.0
HALF_MARKER = 0.012  # half the marker's side, in view-angle tangents at DISTANCE
MARKERS = [(0.0, 0.0), (0.13, 0.0), (-0.06, 0.2), (0.0, -0.12)]  # tangents (x right, y up)
ORTHO_WIDTH = 6.0
SPP = 32
TOLERANCE_PX = 0.5
LANDSCAPE, PORTRAIT = (240, 135), (135, 240)
FIT_NAMES = ("fill", "horizontal", "vertical", "overscan")
CASES = [(f"{name}-{orient}", size, {"filmFit": fit})
         for fit, name in enumerate(FIT_NAMES) for orient, size in (("landscape", LANDSCAPE), ("portrait", PORTRAIT))]
CASES += [
    ("scale-offsets-landscape", LANDSCAPE,
     {"filmFit": 1, "cameraScale": 1.25, "horizontalFilmOffset": 0.06, "verticalFilmOffset": -0.04}),
    ("filmback-portrait", PORTRAIT,
     {"filmFit": 0, "horizontalFilmOffset": 0.03, "verticalFilmOffset": 0.05, "preScale": 1.1, "postScale": 0.95,
      "filmTranslateH": 0.1, "filmTranslateV": -0.05}),
    ("ortho-fill-portrait", PORTRAIT,
     {"orthographic": True, "orthographicWidth": ORTHO_WIDTH, "filmFit": 0, "cameraScale": 2.0,
      "horizontalFilmOffset": 0.2}),
    ("ortho-vertical-landscape", LANDSCAPE,
     {"orthographic": True, "orthographicWidth": ORTHO_WIDTH, "filmFit": 2}),
]


def expected_window(attrs: dict, width: int, height: int) -> tuple[float, float, float, float]:
    """Maya's projection maths (left, right, bottom, top): tangents for a perspective camera, scene
    units for an orthographic one. Fill fits the film's narrower side to the image (the image
    lies inside the film), Overscan the wider one (the film lies inside the image)."""
    aspect = width / height
    film_aspect = HFA / VFA
    fit = attrs.get("filmFit", 1)
    horizontal = {0: film_aspect <= aspect, 1: True, 2: False, 3: film_aspect > aspect}[fit]
    if attrs.get("orthographic"):
        half = attrs["orthographicWidth"] / 2
        half_w, half_h = (half, half / aspect) if horizontal else (half * aspect, half)
        return -half_w, half_w, -half_h, half_h
    scale = attrs.get("cameraScale", 1.0)
    film_w, film_h = HFA * 25.4 * scale / FOCAL / 2, VFA * 25.4 * scale / FOCAL / 2
    half_w, half_h = (film_w, film_w / aspect) if horizontal else (film_h * aspect, film_h)
    centre_x = attrs.get("horizontalFilmOffset", 0.0) * 25.4 * scale / FOCAL
    centre_y = attrs.get("verticalFilmOffset", 0.0) * 25.4 * scale / FOCAL
    # The film back as MtoA applies it (measured): translate in half widths over preScale, then
    # pre- and post-scale shrink the window around its centre.
    pre, post = attrs.get("preScale", 1.0), attrs.get("postScale", 1.0)
    centre_x += attrs.get("filmTranslateH", 0.0) * half_w / pre
    centre_y += attrs.get("filmTranslateV", 0.0) * half_w / pre
    half_w, half_h = half_w / (pre * post), half_h / (pre * post)
    return centre_x - half_w, centre_x + half_w, centre_y - half_h, centre_y + half_h


def marker_pixels(window, width: int, height: int, ortho: bool) -> list[tuple[float, float]]:
    """Image positions (x right, y down, pixel edges at integers) of the marker centres."""
    left, right, bottom, top = window
    unit = DISTANCE if ortho else 1.0  # orthographic markers sit at tangent * DISTANCE
    return [((x * unit - left) / (right - left) * width, (top - y * unit) / (top - bottom) * height)
            for x, y in MARKERS]


def read_luminance(oiiotool: str, exr: Path) -> np.ndarray:
    from silica_pipeline import read_exr_pixels

    return read_exr_pixels(exr, oiiotool).mean(axis=2, dtype=np.float64)


def blobs(image: np.ndarray) -> list[tuple[float, float]]:
    """Luminance-weighted centroids (x, y, pixel edges at integers) of the bright blobs; each blob's
    box grows by a pixel so its anti-aliased edge counts too."""
    mask = image > 0.3 * image.max()
    seen = np.zeros_like(mask)
    centres = []
    ys, xs = np.indices(image.shape)
    for start in zip(*np.nonzero(mask)):
        if seen[start]:
            continue
        stack, pixels = [start], []
        seen[start] = True
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1] and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        rows, cols = zip(*pixels)
        box = (slice(max(0, min(rows) - 1), max(rows) + 2), slice(max(0, min(cols) - 1), max(cols) + 2))
        weight = image[box]
        centres.append((float((weight * (xs[box] + 0.5)).sum() / weight.sum()),
                        float((weight * (ys[box] + 0.5)).sum() / weight.sum())))
    return centres


def match(found, expected, what: str) -> list[float]:
    """Pair every expected marker with its nearest blob; returns the distances in pixels."""
    assert len(found) == len(expected), f"{what}: {len(found)} blobs {found}, expected {len(expected)} at {expected}"
    errors = []
    for ex, ey in expected:
        fx, fy = min(found, key=lambda p: math.hypot(p[0] - ex, p[1] - ey))
        error = math.hypot(fx - ex, fy - ey)
        assert error < TOLERANCE_PX, f"{what}: marker expected at ({ex:.2f}, {ey:.2f}), nearest blob ({fx:.2f}, {fy:.2f})"
        errors.append(error)
    return errors


def arnold_window(ass: Path, shape_name: str, width: int, height: int) -> tuple[float, float, float, float]:
    """The window an exported Arnold camera renders, in film_window's units: screen_window spans
    -1..1 over the image on both axes; a persp_camera's fov is horizontal."""
    text = ass.read_text()
    for kind, body in re.findall(r"(persp_camera|ortho_camera)\s*\{(.*?)\n\}", text, re.S):
        if re.search(rf"^\s*name\s+{re.escape(shape_name)}\s*$", body, re.M):
            values = dict(re.findall(r"^\s*(fov|screen_window_min|screen_window_max)\s+(.*)$", body, re.M))
            lo = [float(v) for v in values["screen_window_min"].split()]
            hi = [float(v) for v in values["screen_window_max"].split()]
            scale = math.tan(math.radians(float(values["fov"])) / 2) if kind == "persp_camera" else 1.0
            aspect = width / height
            return lo[0] * scale, hi[0] * scale, lo[1] * scale / aspect, hi[1] * scale / aspect
    raise AssertionError(f"no camera {shape_name} in {ass}")


def build_scene(cmds) -> None:
    for i, (x, y) in enumerate(MARKERS):
        side = 2 * HALF_MARKER * DISTANCE
        marker = cmds.polyPlane(name=f"Marker{i}", width=side, height=side, axis=(0, 0, 1), sx=1, sy=1)[0]
        cmds.move(x * DISTANCE, y * DISTANCE, -DISTANCE, marker)
    cmds.directionalLight(name="Key", intensity=1.0)  # shines down -Z onto the markers' fronts


def make_camera(cmds, name: str, attrs: dict) -> tuple[str, str]:
    cam, shape = cmds.camera(name=name, focalLength=FOCAL, horizontalFilmAperture=HFA, verticalFilmAperture=VFA)
    shape = cmds.ls(shape, long=True)[0]
    cmds.setAttr(f"{shape}.overscan", 1.3)
    for attr, value in attrs.items():
        cmds.setAttr(f"{shape}.{attr}", value)
    return cam, shape


def verify(root: Path) -> None:
    from maya import cmds
    from pxr import Usd, UsdGeom

    import cycles_render
    import silica_maya as silica

    if cycles_render.find_install() is None:
        print("SKIP Cycles Film Fit: silica-cycles-render is not built")
        return
    refresh = arnold_reference.refresh_requested()
    reference = {} if refresh else arnold_reference.load(TEST, required_cases=(name for name, _, _ in CASES))
    oiiotool = silica._find_tool("oiiotool")
    assert oiiotool, "oiiotool not found"
    build_scene(cmds)
    try:
        cmds.loadPlugin("mtoa", quiet=True)
        import mtoa.core
    except (RuntimeError, ImportError) as error:
        print(f"NOTE Cycles Film Fit: Arnold camera check skipped ({error})")
        arnold = False
    else:
        arnold = True
        mtoa.core.createOptions()

    refresh_arnold = refresh and arnold and KICK.is_file()
    if refresh_arnold:
        cmds.setAttr("defaultArnoldRenderOptions.AASamples", 4)
        cmds.setAttr("defaultArnoldRenderOptions.abortOnLicenseFail", True)

    report = {}
    marker_checks = {}
    for name, (width, height), attrs in CASES:
        out = root / name
        out.mkdir(parents=True, exist_ok=True)
        cam, shape = make_camera(cmds, name.replace("-", "_"), attrs)
        ortho = bool(attrs.get("orthographic"))
        expected = expected_window(attrs, width, height)
        window = cycles_render.film_window(cmds, shape, width, height)
        assert np.allclose(window, expected, atol=1e-6), f"{name}: film_window {window} != maths {expected}"
        positions = marker_pixels(expected, width, height, ortho)
        half_px = HALF_MARKER * (DISTANCE if ortho else 1.0) / (expected[1] - expected[0]) * width
        for x, y in positions:  # every marker lies inside the frame with 2 px to spare
            pad = 2 + half_px
            assert pad < x < width - pad and pad < y < height - pad, f"{name}: marker at ({x:.1f}, {y:.1f}) off frame"

        # Cycles: the exported camera and the render
        exr = out / "cycles.exr"
        cycles_render.render_cycles_exr(str(exr), width=width, height=height, spp=SPP, camera=cam, keep_exr=True,
                                        keep_usd=True, export_aovs=False, export_light_groups=False,
                                        denoise_png=False, image_format="exr", adaptive=False)
        state = silica._LAST_RENDER_STATE["cycles"]
        stage = Usd.Stage.Open(str(state["usd"]))
        gf = UsdGeom.Camera(stage.GetPrimAtPath(state["camera"])).GetCamera(Usd.TimeCode.Default())
        aperture_aspect = gf.horizontalAperture / gf.verticalAperture
        assert abs(aperture_aspect - width / height) < 1e-5, f"{name}: aperture aspect {aperture_aspect} != image"
        frustum = gf.frustum.GetWindow()
        usd_window = (frustum.GetMin()[0], frustum.GetMax()[0], frustum.GetMin()[1], frustum.GetMax()[1])
        assert np.allclose(usd_window, expected, atol=1e-5), f"{name}: USD camera window {usd_window} != {expected}"
        cycles_blobs = blobs(read_luminance(oiiotool, exr))
        errors = match(cycles_blobs, positions, f"{name} Cycles vs maths")
        result = {"window": [round(v, 5) for v in expected], "cycles_px": round(max(errors), 3)}
        marker_checks[name] = (positions, cycles_blobs)

        # Check the camera MtoA exports even when using stored render measurements.
        if arnold:
            cmds.setAttr("defaultResolution.width", width)
            cmds.setAttr("defaultResolution.height", height)
            cmds.setAttr("defaultResolution.deviceAspectRatio", width / height)
            ass = out / "arnold.ass"
            cmds.arnoldExportAss(f=str(ass), cam=shape, mask=255, asciiAss=True, lightLinks=False, shadowLinks=False)
            # The driver points at Maya's denoiser node, which is not exported (as in calibrate_cycles_lights).
            ass.write_text(re.sub(r'(?m)^ input "defaultArnoldDenoiser"\n', "", ass.read_text()))
            arnold_win = arnold_window(ass, shape.split("|")[-1], width, height)
            assert np.allclose(arnold_win, window, atol=1e-5), f"{name}: Arnold window {arnold_win} != {window}"
            if refresh_arnold:
                arnold_exr = out / "arnold.exr"
                arnold_reference.run_kick([str(KICK), "-dw", "-dp", "-i", str(ass), "-o", str(arnold_exr), "-v", "1"],
                                         out / "kick.log", out)
                reference[name] = blobs(read_luminance(oiiotool, arnold_exr))
        report[name] = result
        cmds.delete(cam)

    if refresh_arnold:
        meta = arnold_reference.refresh_metadata(TEST, KICK, cmds, date.today().isoformat())
        arnold_reference.store(TEST, reference, meta)
    if reference:
        for name, (positions, cycles_blobs) in marker_checks.items():
            arnold_blobs = reference[name]
            match(arnold_blobs, positions, f"{name} Arnold vs maths")
            errors = match(cycles_blobs, arnold_blobs, f"{name} Cycles vs Arnold")
            report[name]["cycles_vs_arnold_px"] = round(max(errors), 3)
        arnold_note = "Arnold reference refreshed" if refresh_arnold else "Arnold reference stored"
    else:
        arnold_note = "Arnold reference skipped (no MtoA or kick)"
    print(f"PASS Cycles Film Fit ({arnold_note}) " + json.dumps({"arnold_camera": arnold, "cases": report}))


if __name__ == "__main__":
    import maya.standalone

    args = sys.argv[1:]
    keep = Path(args[args.index("--keep") + 1]).resolve() if "--keep" in args else None
    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-cycles-film-fit-") as tmp:
        root = keep or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MAYA_APP_DIR", str(Path(tmp) / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            verify(root)
        finally:
            maya.standalone.uninitialize()
