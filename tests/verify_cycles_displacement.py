"""Displacement in the Cycles final frame, against Arnold and the expected geometry (mayapy).

The scene: grey planes (polyPlane, in XZ: tangent +X, normal +Y, bitangent -Z; V runs from the
front edge to the back) under a long-lens camera (123 mm at 60 units, so nearly orthographic) tilted
20 degrees down, so a plane's front edge shows how far it moved (on screen: up = dy cos 20 -
dz sin 20, right = dx):

- Step: a height map split along U (left half 0, right half 1), scale 0.5, through outAlpha with
  alphaIsLuminance (Maya's usual wiring): the right half rises 0.5 along the normal, the left stays;
- StepV: a height map split along V (V 0..0.5 is 1, the rest 0), scale 0.5, MtoA's Scalar Zero
  Value 0.5, on a plane turned 90 degrees about Y so that V runs across the screen (V 0 on the
  right): the right half rises 0.25 and the left sinks 0.25 (a V flip would swap them, an ignored
  zero value give 0.5 and 0). (A plane's edges are where the map wraps: Maya's file node repeats,
  so an edge samples the mean of both ends of the map, in Cycles and Arnold alike.)
- TanY: a constant tangent-space vector map (0.3, 0.5, 0): 0.3 along the tangent, 0.5 along the
  normal (Maya's and Cycles' tangent space: X tangent, Y normal, Z bitangent);
- TanZ: (0.3, 0, 0.5) in tangent space with yIsUp off: 0.5 along the bitangent (-Z), as Arnold
  renders it (yIsUp is ignored);
- Signed: (0.65, 0.75, 0.5) in tangent space with Signed Encoding: (0.3, 0.5, 0);
- ObjRot / WldRot: (0.3, 0.3, 0.5) in object / world space on planes turned 180 degrees about Y:
  the object-space move turns with the plane (-0.3, 0.3, -0.5), the world-space one does not.

The planes' moves are measured from alpha with and without the displacement shaders (true
displacement moves the silhouette, bump would not). Cycles' moves match the expected ones and
the licensed Arnold measurements stored in tests/arnold_reference.json. The Arnold renders use
linear subdivision, 2 iterations, as Moldavite's level 2, and bounds padding.

Also checked:
- MtoA's Auto Bump ("both": true displacement plus bump): the silhouettes stay, and a close-up of a
  plane whose height stripes are finer than its tessellation shows them only with bump;
- the exported stage: displaced planes subdivided (bilinear, level 2, four segments per edge),
  the materials' cycles displacement output with Moldavite's method and the map's space, no
  displacement warning; MtoA's subdivision on the planes followed when available; the
  clay override exports no displacement subdivision;
- Auto-IPR (the driver's serve mode): doubling a displacement scale, turning Auto Bump on and the
  scale back update the kept session like a per-process render, and the step's rise follows.


  mayapy tests/verify_cycles_displacement.py [--keep DIR]
  SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_displacement.py [--keep DIR]

Skips (exit 0) when the Cycles driver is not built. Refreshing the Arnold moves requires MtoA and kick.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import threading
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tests"))

import arnold_reference  # noqa: E402
from verify_cycles_final_frame import read  # noqa: E402

KICK = "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"
TEST = Path(__file__).stem
W, H = 800, 200
CYCLES_SPP = 16
TILT = 20.0
DISTANCE, FOCAL = 60.0, 123.0  # about 17.5 units across the 36 mm film
STEP_SCALE = 0.5
STEP_WIDTH, PLANE_WIDTH, GAP = 2.0, 1.4, 0.8
SPACES = {"world": 0, "object": 1, "tangent": 2}  # Maya's vectorSpace enum
# name: (map value, yIsUp, space, signed encoding, turned 180 degrees about Y, the move in world space)
VECTORS = {
    "TanY": ((0.3, 0.5, 0.0), True, "tangent", False, False, (0.3, 0.5, 0.0)),
    "TanZ": ((0.3, 0.0, 0.5), False, "tangent", False, False, (0.3, 0.0, -0.5)),
    "Signed": ((0.65, 0.75, 0.5), True, "tangent", True, False, (0.3, 0.5, 0.0)),
    "ObjRot": ((0.3, 0.3, 0.5), True, "object", False, True, (-0.3, 0.3, -0.5)),
    "WldRot": ((0.3, 0.3, 0.5), True, "world", False, True, (0.3, 0.3, 0.5)),
}
STEP_V_RISE = 0.25  # (1 - zero value 0.5) * scale 0.5; the other half (0 - 0.5) * 0.5 sinks as much
PLANES = ("Step", "StepV", *VECTORS)
FINE_X = 40.0  # the bump close-up plane, out of the main camera's view


def _positions() -> dict:
    """Plane centres along X, left to right, centred on the camera."""
    widths = [STEP_WIDTH, PLANE_WIDTH] + [PLANE_WIDTH] * len(VECTORS)
    total = sum(widths) + GAP * (len(widths) - 1)
    x, out = -total / 2, {}
    for name, width in zip(PLANES, widths):
        out[name] = x + width / 2
        x += width + GAP
    return out


POSITIONS = _positions()


def _grey(cmds, name):
    shader = cmds.shadingNode("openPBRSurface", asShader=True, name=name)
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}SG")
    cmds.connectAttr(f"{shader}.outColor", f"{sg}.surfaceShader")
    cmds.setAttr(f"{shader}.baseColor", 0.6, 0.6, 0.6, type="double3")
    cmds.setAttr(f"{shader}.specularWeight", 0.0)
    return sg


def _file(cmds, name, path):
    node = cmds.shadingNode("file", asTexture=True, name=name)
    place = cmds.shadingNode("place2dTexture", asUtility=True, name=f"{name}Place")
    cmds.connectAttr(f"{place}.outUV", f"{node}.uvCoord")
    cmds.setAttr(f"{node}.fileTextureName", str(path), type="string")
    cmds.setAttr(f"{node}.colorSpace", "Raw", type="string")
    cmds.setAttr(f"{node}.ignoreColorSpaceFileRules", True)
    return node


def _plane(cmds, name, width, x, subdivisions=(8, 4)):
    plane = cmds.polyPlane(name=name, width=width, height=1.0, subdivisionsX=subdivisions[0],
                           subdivisionsY=subdivisions[1])[0]
    cmds.move(x, 0, 0, plane)
    sg = _grey(cmds, f"{name}Mtl")
    cmds.sets(plane, edit=True, forceElement=sg)
    disp = cmds.shadingNode("displacementShader", asShader=True, name=f"{name}Disp")
    cmds.connectAttr(f"{disp}.displacement", f"{sg}.displacementShader", force=True)
    return plane, disp


def _height_map(cmds, disp, name, path, scale):
    tex = _file(cmds, f"{name}Map", path)
    cmds.setAttr(f"{tex}.alphaIsLuminance", True)
    cmds.connectAttr(f"{tex}.outAlpha", f"{disp}.displacement")
    cmds.setAttr(f"{disp}.scale", scale)


def _set_arnold_attr(cmds, node, attr, value, kind):
    """Set an MtoA attribute, adding it for Cycles when MtoA is unavailable."""
    if not cmds.attributeQuery(attr, node=node, exists=True):
        cmds.addAttr(node, longName=attr, attributeType=kind)
    cmds.setAttr(f"{node}.{attr}", value)


def build_scene(cmds, oiiotool: str, root: Path) -> tuple[str, str]:
    """The planes, a sun, the main camera and the bump close-up camera (FineCam)."""
    def image(path, *args):
        subprocess.run([oiiotool, *args, "-d", "float", "-o", str(path)], check=True, capture_output=True)

    image(root / "step_u.exr", "--pattern", "constant:color=0", "64x32", "1", "--fill:color=1", "32x32+32+0")
    # Image rows run top-down, V bottom-up: the bottom rows are the front half (V 0..0.5).
    image(root / "step_v.exr", "--pattern", "constant:color=0", "32x64", "1", "--fill:color=1", "32x32+0+32")
    # 32 stripes along U: a level 2 dice of 4 faces puts every vertex on a stripe edge (all 0.5),
    # so true displacement keeps the plane flat and only bump shows the stripes.
    image(root / "fine.exr", "--pattern", "checker:width=8:height=4096:color1=1:color2=0", "256x16", "1")

    _plane_, disp = _plane(cmds, "Step", STEP_WIDTH, POSITIONS["Step"], subdivisions=(24, 8))
    _height_map(cmds, disp, "Step", root / "step_u.exr", STEP_SCALE)
    # Object +Z (V 0) turns to world +X: V runs from the right of the screen to the left.
    plane = cmds.polyPlane(name="StepV", width=1.0, height=PLANE_WIDTH, subdivisionsX=8, subdivisionsY=8)[0]
    cmds.rotate(0, 90, 0, plane)
    cmds.move(POSITIONS["StepV"], 0, 0, plane)
    sg = _grey(cmds, "StepVMtl")
    cmds.sets(plane, edit=True, forceElement=sg)
    disp = cmds.shadingNode("displacementShader", asShader=True, name="StepVDisp")
    cmds.connectAttr(f"{disp}.displacement", f"{sg}.displacementShader", force=True)
    _height_map(cmds, disp, "StepV", root / "step_v.exr", STEP_SCALE)
    _set_arnold_attr(cmds, disp, "aiDisplacementZeroValue", 0.5, "float")

    for name, (value, y_is_up, space, signed, turned, _move) in VECTORS.items():
        path = root / f"{name}.exr"
        image(path, "--pattern", "constant:color=" + ",".join(str(v) for v in value), "16x16", "3")
        plane, disp = _plane(cmds, name, PLANE_WIDTH, POSITIONS[name])
        if turned:
            cmds.rotate(0, 180, 0, plane)
        tex = _file(cmds, f"{name}Map", path)
        cmds.connectAttr(f"{tex}.outColor", f"{disp}.vectorDisplacement")
        cmds.setAttr(f"{disp}.vectorSpace", SPACES[space])
        cmds.setAttr(f"{disp}.vectorEncoding", 1 if signed else 0)  # Floating-Point Absolute:Signed Encoding
        cmds.setAttr(f"{disp}.yIsUp", y_is_up)

    _plane_, disp = _plane(cmds, "Fine", 2.0, FINE_X, subdivisions=(4, 1))
    _height_map(cmds, disp, "Fine", root / "fine.exr", 0.02)

    sun = cmds.directionalLight(name="Sun", intensity=2.0)
    cmds.rotate(-40, 70, 0, cmds.listRelatives(sun, parent=True)[0])  # grazing across U: shows bump
    cam, shape = cmds.camera(name="SideCam", focalLength=FOCAL)
    cmds.move(0, 0.2 + DISTANCE * math.sin(math.radians(TILT)), DISTANCE * math.cos(math.radians(TILT)), cam)
    cmds.rotate(-TILT, 0, 0, cam)
    cmds.setAttr(f"{shape}.nearClipPlane", 0.1)
    cmds.setAttr(f"{shape}.farClipPlane", 1000.0)
    fine_cam, _fine_shape = cmds.camera(name="FineCam", focalLength=50.0)
    cmds.move(FINE_X, 3.0, 0.0, fine_cam)
    cmds.rotate(-90, 0, 0, fine_cam)  # straight down onto the plane
    cmds.select(clear=True)
    return cam, fine_cam


def measure(alpha: np.ndarray) -> dict:
    """The planes' columns (runs of alpha, left to right) and, per run, the front edge (lowest alpha
    row) of its left and right quarter, in pixels (rows grow downwards)."""
    mask = alpha > 0.5
    width = mask.shape[1]
    runs, start = [], None
    for x in range(width + 1):
        on = x < width and mask[:, x].any()
        if on and start is None:
            start = x
        elif not on and start is not None:
            if runs and start - runs[-1][1] <= 2:  # a split plane's edge-on wall: a seam, not a gap
                runs[-1] = (runs[-1][0], x)
            else:
                runs.append((start, x))
            start = None
    if len(runs) != len(PLANES):
        return {"error": f"expected {len(PLANES)} planes, found column runs {runs}"}

    def front(a, b):
        return float(np.median([np.where(mask[:, x])[0].max() for x in range(a, b)]))

    found = {}
    for name, (a, b) in zip(PLANES, runs):
        quarter = max(2, (b - a) // 4)
        found[name] = {"left": a, "right": b, "front_left": front(a + 1, a + quarter),
                       "front_right": front(b - quarter, b - 1)}
    return found


def moves(flat: dict, displaced: dict) -> dict:
    """How far each plane moved on screen between the render without and with displacement (pixels;
    rise upwards, shift to the right)."""
    if "error" in flat or "error" in displaced:
        return {"error": flat.get("error") or displaced.get("error")}
    out = {"ppu": (flat["Step"]["right"] - flat["Step"]["left"]) / STEP_WIDTH}
    for name in ("Step", "StepV"):  # split maps: each half's front edge
        f, d = flat[name], displaced[name]
        out[name] = {"rise_left": f["front_left"] - d["front_left"], "rise_right": f["front_right"] - d["front_right"]}
    for name in PLANES[2:]:
        f, d = flat[name], displaced[name]
        out[name] = {"rise": (f["front_left"] + f["front_right"] - d["front_left"] - d["front_right"]) / 2,
                     "shift": (d["left"] + d["right"] - f["left"] - f["right"]) / 2,
                     "width_change": (d["right"] - d["left"]) - (f["right"] - f["left"])}
    return out


def expected_moves(ppu: float) -> dict:
    """Each plane's front-edge move on screen, projected through the pinhole camera (pixels; rise
    upwards, shift to the right). ppu, the step plane's measured pixels per unit at its depth, sets
    the focal length in pixels."""
    t = math.radians(TILT)
    eye = np.array([0.0, 0.2 + DISTANCE * math.sin(t), DISTANCE * math.cos(t)])
    forward = np.array([0.0, -math.sin(t), -math.cos(t)])
    up = np.array([0.0, math.cos(t), -math.sin(t)])
    focal = ppu * float((np.array([POSITIONS["Step"], 0.0, 0.5]) - eye) @ forward)

    def screen(point):
        d = np.asarray(point, dtype=float) - eye
        depth = float(d @ forward)
        return focal * d[0] / depth, focal * float(d @ up) / depth

    def move(point, by):
        (x0, y0), (x1, y1) = screen(point), screen(np.add(point, by))
        return {"rise": y1 - y0, "shift": x1 - x0}

    cos = math.cos(t)
    out = {}
    for name, width, left, right in (("Step", STEP_WIDTH, 0.0, STEP_SCALE),
                                     ("StepV", PLANE_WIDTH, -STEP_V_RISE, STEP_V_RISE)):
        x = POSITIONS[name]
        out[name] = {"rise_left": move((x - 0.3 * width, 0.0, 0.5), (0.0, left, 0.0))["rise"],
                     "rise_right": move((x + 0.3 * width, 0.0, 0.5), (0.0, right, 0.0))["rise"]}
    for name, (*_rest, by) in VECTORS.items():
        out[name] = move((POSITIONS[name], 0.0, 0.5), by)
    assert abs(out["Step"]["rise_right"] - STEP_SCALE * cos * ppu) < 0.05 * STEP_SCALE * cos * ppu, out  # nearly orthographic
    return out


def compare(got: dict, want: dict, label: str) -> None:
    """Moves within 1.5 px or 6 %, whichever is larger; widths kept within 2 px."""
    assert "error" not in got, (label, got)
    for name, keys in want.items():
        for key, value in keys.items():
            tolerance = max(1.5, 0.06 * abs(value))
            assert abs(got[name][key] - value) <= tolerance, (label, name, key, got[name][key], value)
        if "width_change" in got[name]:
            assert abs(got[name]["width_change"]) <= 2, (label, name, "width", got[name])


def render_arnold(cmds, root: Path, cam: str, name: str) -> Path:
    """Render one reference image after confirming MtoA and kick are available."""
    import mtoa.core

    mtoa.core.createOptions()
    cmds.setAttr("defaultArnoldRenderOptions.AASamples", 4)
    cmds.setAttr("defaultArnoldRenderOptions.abortOnLicenseFail", True)
    for node in cmds.ls(type="displacementShader"):
        # Arnold clips displaced geometry to the bounds grown by this padding (Cycles needs none).
        cmds.setAttr(f"{node}.aiDisplacementPadding", 1.0)
    shape = (cmds.listRelatives(cam, shapes=True) or [cam])[0]
    folder = root / "arnold" / name
    folder.mkdir(parents=True, exist_ok=True)
    ass = folder / "scene.ass"
    cmds.arnoldExportAss(f=str(ass), cam=shape, mask=255, asciiAss=True)
    ass.write_text(re.sub(r'(?m)^ input "defaultArnoldDenoiser"\n', "", ass.read_text()))
    exr = folder / "shot.exr"
    arnold_reference.run_kick([KICK, "-dw", "-dp", "-i", str(ass), "-o", str(exr), "-r", str(W), str(H), "-v", "1"],
                             folder / "kick.log", folder)
    return exr


def bump_detail(rgb: np.ndarray, alpha: np.ndarray) -> float:
    """Standard deviation of the luminance inside the close-up plane (3 pixels off its edges)."""
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
    inner = alpha > 0.99
    for _ in range(3):
        grown = inner.copy()
        grown[1:-1, 1:-1] = inner[1:-1, 1:-1] & inner[:-2, 1:-1] & inner[2:, 1:-1] & inner[1:-1, :-2] & inner[1:-1, 2:]
        grown[0, :] = grown[-1, :] = False
        grown[:, 0] = grown[:, -1] = False
        inner = grown
    assert inner.sum() > 1000, f"the close-up plane covers only {inner.sum()} pixels"
    return float(lum[inner].std())


def verify(root: Path) -> dict:
    from maya import cmds
    from pxr import Usd, UsdGeom, UsdShade

    import cycles_render
    import silica_maya as silica

    install = cycles_render.find_install()
    if install is None:
        print("SKIP Cycles displacement: silica-cycles-render is not built")
        return {}
    refresh = arnold_reference.refresh_requested()
    reference = {} if refresh else arnold_reference.load(TEST, required_cases=PLANES)
    oiiotool = silica._find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
    assert oiiotool, "oiiotool not found"
    # MtoA's state is set here, not left to the environment: its displacementShader attributes
    # (Scalar Zero Value, Auto Bump on by default) exist only once it is loaded.
    try:
        cmds.loadPlugin("mtoa", quiet=True)
        mtoa = bool(cmds.pluginInfo("mtoa", q=True, loaded=True))
    except RuntimeError:
        mtoa = False
    cam, fine_cam = build_scene(cmds, oiiotool, root)
    shaders = cmds.ls(type="displacementShader")

    def auto_bump(on: bool):
        for node in shaders:
            _set_arnold_attr(cmds, node, "aiDisplacementAutoBump", on, "bool")

    auto_bump(False)
    g = silica.ensure_globals_node()
    for attr, value in (("aovAlbedo", False), ("aovNormal", False), ("aovDepth", False), ("aovCryptomatte", False),
                        ("exportLightGroups", False), ("enableDenoise", False), ("adaptiveSampling", False)):
        cmds.setAttr(f"{g}.{attr}", value)
    shading_groups = [f"{plane}MtlSG" for plane in (*PLANES, "Fine")]
    plugs = {sg: cmds.listConnections(f"{sg}.displacementShader", plugs=True)[0] for sg in shading_groups}

    def displaced(on: bool):
        for sg, plug in plugs.items():
            connected = bool(cmds.listConnections(f"{sg}.displacementShader"))
            if on and not connected:
                cmds.connectAttr(plug, f"{sg}.displacementShader")
            elif not on and connected:
                cmds.disconnectAttr(plug, f"{sg}.displacementShader")

    def cycles(name: str, camera: str = cam, width: int = W, height: int = H):
        out = root / "cycles" / name / "shot.exr"
        cycles_render.render_cycles_exr(str(out), width=width, height=height, spp=CYCLES_SPP, camera=camera,
                                        keep_exr=True, export_aovs=False, export_light_groups=False,
                                        denoise_png=False, image_format="exr", adaptive=False, keep_usd=True)
        return out, dict(silica._LAST_RENDER_STATE)

    # Cycles without and with displacement
    displaced(False)
    flat, _ = cycles("flat")
    displaced(True)
    shot, state = cycles("displaced")
    found = {"cycles": moves(measure(read(oiiotool, flat, "A")), measure(read(oiiotool, shot, "A")))}
    assert "error" not in found["cycles"], found
    want = expected_moves(found["cycles"]["ppu"])
    if mtoa:
        # The later Cycles renders also check how they follow MtoA's subdivision.
        for plane in PLANES:
            shape = cmds.listRelatives(plane, shapes=True)[0]
            cmds.setAttr(f"{shape}.aiSubdivType", 2)  # linear: Moldavite's bilinear level 2
            cmds.setAttr(f"{shape}.aiSubdivIterations", 2)

    arnold_note = "Arnold reference skipped (no MtoA or kick)" if refresh else "Arnold reference stored"
    if refresh and mtoa and Path(KICK).is_file():
        displaced(False)
        a_flat = render_arnold(cmds, root, cam, "flat")
        displaced(True)
        a_shot = render_arnold(cmds, root, cam, "displaced")
        reference = moves(measure(read(oiiotool, a_flat, "A")), measure(read(oiiotool, a_shot, "A")))
        assert "error" not in reference, ("arnold", reference)
        meta = arnold_reference.refresh_metadata(TEST, KICK, cmds, date.today().isoformat())
        arnold_reference.store(TEST, reference, meta)
        arnold_note = "Arnold reference refreshed"
    if reference:
        found["arnold"] = reference
    print(f"displacement moves (px), {arnold_note}: " + json.dumps({"expected": want, **found}, default=str))
    compare(found["cycles"], want, "cycles")
    if "arnold" in found:
        theirs = found["arnold"]
        compare(theirs, want, "arnold")  # the reference is where Maya says it is
        compare(found["cycles"], {name: {k: v for k, v in theirs[name].items() if k != "width_change"}
                                  for name in PLANES}, "cycles vs arnold")

    # The exported stage
    warnings = state["cycles"]["warnings"]
    assert not any("displacement" in str(w) for w in warnings.values()), warnings
    stage = Usd.Stage.Open(state["cycles"]["usd"])
    for name in (*PLANES, "Fine"):
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"/{name}"))
        assert mesh.GetSubdivisionSchemeAttr().Get() == UsdGeom.Tokens.bilinear, name
        level = UsdGeom.PrimvarsAPI(mesh).GetPrimvar(cycles_render.SUBDIVISION_LEVEL_PRIMVAR).Get()
        assert level == 2, (name, level)

    def displacement_node(stage, name):
        material = next(p for p in stage.Traverse() if p.GetName() == f"{name}MtlSG")
        output = UsdShade.Material(material).GetDisplacementOutput("cycles")
        assert output and output.HasConnectedSource(), name
        return UsdShade.Shader(output.GetConnectedSources()[0][0].source.GetPrim())

    for name in ("Step", "StepV"):
        node = displacement_node(stage, name)
        assert node.GetIdAttr().Get() == "cycles:displacement", name
        assert node.GetInput("silica:displacement_method").Get() == "true", name
        assert abs(node.GetInput("scale").Get() - STEP_SCALE) < 1e-6, name
    assert abs(displacement_node(stage, "StepV").GetInput("midlevel").Get() - 0.5) < 1e-6
    for name, (_value, _up, space, signed, _turned, _move) in VECTORS.items():
        node = displacement_node(stage, name)
        assert node.GetIdAttr().Get() == "cycles:vector_displacement", name
        assert node.GetInput("space").Get() == space, (name, node.GetInput("space").Get())
        assert abs(node.GetInput("midlevel").Get() - (0.5 if signed else 0.0)) < 1e-6, name
    del stage

    # Auto Bump ("both"): the silhouettes stay; bump shows the stripes true displacement cannot.
    detail = {}
    for on in (False, True):
        auto_bump(on)
        out, close_state = cycles(f"fine_{'both' if on else 'true'}", camera=fine_cam, width=320, height=320)
        stage = Usd.Stage.Open(close_state["cycles"]["usd"])
        method = displacement_node(stage, "Fine").GetInput("silica:displacement_method").Get()
        assert method == ("both" if on else "true"), method
        del stage
        detail["both" if on else "true"] = bump_detail(read(oiiotool, out, "R,G,B"), read(oiiotool, out, "A"))
    print("bump detail (luminance std inside the close-up): " + json.dumps(detail))
    assert detail["both"] > 4 * detail["true"], f"bump does not show the fine stripes: {detail}"
    shot, both_state = cycles("displaced_both")
    found["cycles_both"] = moves(measure(read(oiiotool, flat, "A")), measure(read(oiiotool, shot, "A")))
    compare(found["cycles_both"], {name: {k: v for k, v in found["cycles"][name].items() if k != "width_change"}
                                   for name in PLANES}, "both vs true")
    if mtoa:
        # Moldavite follows MtoA's linear subdivision (2 iterations) on the planes without a warning.
        notes = both_state["cycles"]["warnings"].get("meshes", [])
        assert not any("Arnold" in n for n in notes), notes
        stage = Usd.Stage.Open(both_state["cycles"]["usd"])
        for name in PLANES:
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"/{name}"))
            assert mesh.GetSubdivisionSchemeAttr().Get() == UsdGeom.Tokens.bilinear, name
            assert UsdGeom.PrimvarsAPI(mesh).GetPrimvar(cycles_render.SUBDIVISION_LEVEL_PRIMVAR).Get() == 2, name
        del stage
    auto_bump(False)

    # The clay override replaces the materials and so their displacement: no displacement subdivision.
    # Turn off MtoA's subdivision on the planes, which otherwise still applies in clay mode.
    for name in PLANES:
        shape = cmds.listRelatives(name, shapes=True)[0]
        if cmds.attributeQuery("aiSubdivType", node=shape, exists=True):
            cmds.setAttr(f"{shape}.aiSubdivType", 0)
    clay_usd = root / "clay" / "clay.usd"
    clay_usd.parent.mkdir(parents=True, exist_ok=True)
    cycles_render.export_stage(cmds, clay_usd, camera=cam, width=W, height=H, spp=4, shading_mode="clay_override")
    stage = Usd.Stage.Open(str(clay_usd))
    for name in PLANES:
        scheme = UsdGeom.Mesh(stage.GetPrimAtPath(f"/{name}")).GetSubdivisionSchemeAttr().Get()
        assert scheme != UsdGeom.Tokens.bilinear, (name, scheme)
    del stage

    # Auto-IPR (serve mode): displacement edits update the kept session like a per-process render.
    from cycles_preview import CyclesPreviewSession

    session = CyclesPreviewSession()
    served = {}
    steps = (("baseline", lambda: None),
             ("scale_doubled", lambda: cmds.setAttr("StepDisp.scale", 2 * STEP_SCALE)),
             ("auto_bump_on", lambda: cmds.setAttr("StepDisp.aiDisplacementAutoBump", True)),
             ("scale_back", lambda: cmds.setAttr("StepDisp.scale", STEP_SCALE)))
    try:
        for step, (label, edit) in enumerate(steps):
            edit()
            workspace = TemporaryDirectory(dir=root)
            _cmd, env, meta = cycles_render.prepare_cycles_job(
                str(Path(workspace.name) / "ipr.exr"), width=W // 2, height=H // 2, spp=4, camera=cam,
                adaptive=False, denoise_png=False, export_aovs=False, export_light_groups=False, warn_once=True,
                keep_usd=True, usd_path=session.stage_path())
            try:
                kept, single = Path(workspace.name) / "kept.exr", Path(workspace.name) / "single.exr"
                reply = session.render(cycles_render.command_for(meta, exr=kept), env, threading.Event(),
                                       assets=meta["cycles"]["assets"])
                assert reply is not None and reply.status == "ok", (label, reply, session.log_tail())
                assert reply.updated == (step > 0), (label, reply)
                subprocess.run(cycles_render.command_for(meta, exr=single), env=env, check=True, capture_output=True)
                a, b = read(oiiotool, kept, "R,G,B"), read(oiiotool, single, "R,G,B")
                diff = float(np.abs(a - b).max())
                m = measure(read(oiiotool, kept, "A"))
                served[label] = {"max_diff_vs_single": diff, "measured": m}
                assert diff < 1e-4 * max(1.0, float(b.max())), (label, diff)
                assert "error" not in m, (label, m)
            finally:
                Path(meta["usd"]).unlink(missing_ok=True)
                workspace.cleanup()
    finally:
        session.close()
    rise = {k: v["measured"]["Step"]["front_left"] - v["measured"]["Step"]["front_right"] for k, v in served.items()}
    half = want["Step"]["rise_right"] / 2  # at half the resolution
    print("served step rise (px): " + json.dumps(rise))
    assert abs(rise["baseline"] - half) <= max(1.5, 0.1 * half), (rise, half)
    assert abs(rise["scale_doubled"] - 2 * half) <= max(1.5, 0.1 * half), (rise, half)
    assert abs(rise["auto_bump_on"] - rise["scale_doubled"]) <= 1, rise
    assert abs(rise["scale_back"] - rise["baseline"]) <= 1, rise
    return {"moves": found, "expected": want, "bump_detail": detail,
            "serve": {k: {"max_diff_vs_single": v["max_diff_vs_single"], "step_rise": rise[k]} for k, v in served.items()},
            "arnold": arnold_note}


if __name__ == "__main__":
    import maya.standalone

    args = sys.argv[1:]
    keep = Path(args[args.index("--keep") + 1]).resolve() if "--keep" in args else None
    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-cycles-displacement-") as tmp:
        root = keep or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MAYA_APP_DIR", str(Path(tmp) / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            found = verify(root)
            if found:
                print(f"PASS Cycles displacement ({found['arnold']}) " + json.dumps(found, default=str))
        finally:
            maya.standalone.uninitialize()
