"""MtoA's subdivision and displacement settings on mesh shapes in the Cycles final frame (mayapy).

Moldavite follows them as Arnold does (cycles_render.arnold_subdivision / apply_arnold_shape_displacement):
Arnold displaces a height map by ((map - shader zero) * scale - aiDispZeroValue) * aiDispHeight,
leaves vector maps alone with these two, and subdivides with aiSubdivType / aiSubdivIterations.

The scene: a row of grey planes with constant maps (so a plane's front edge moves as a whole) under
the displacement test's long-lens camera, and a cube:

- H2: height 1, scale 0.5, aiDispHeight 2: rises 1.0;
- Z03: scale 0.5, aiDispZeroValue 0.3: rises 0.2;
- HZ: both: rises 0.4;
- Full: the shader's zero value 0.2 too, scale 0.5, aiDispHeight 3, aiDispZeroValue 0.3: rises
  ((1 - 0.2) * 0.5 - 0.3) * 3 = 0.3;
- VecHZ: a tangent-space vector map (0, 0.5, 0) with aiDispHeight 2 and aiDispZeroValue 0.3: rises 0.5
  (Arnold ignores both for vector maps);
- MixA / MixB: one material (height 1, scale 0.3) on two planes with (aiDispHeight, aiDispZeroValue)
  (1, 0.1) and (2.5, 0.05): rise 0.2 and 0.625 (per-mesh values read from constant primvars);
- Cube: no displacement, aiSubdivType catclark with 2 iterations: rounded as Arnold rounds it.

The planes have aiSubdivType linear, 2 iterations (Moldavite's level 2) and Auto Bump off; H2's Auto Bump
on its shape makes its material "both". Cycles' front-edge moves (pixels) match the expected ones
(each plane's raised front edge projected through the camera) and the licensed Arnold measurements
stored in tests/arnold_reference.json. The cube's silhouette area matches Arnold's within 2 % and
is well under the unsubdivided cube's. The stage checks cover the subdivision schemes and levels,
the folded midlevel / scale, the per-mesh primvars, and the absence of warnings about these settings.

  mayapy tests/verify_cycles_arnold_settings.py [--keep DIR]
  SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_arnold_settings.py [--keep DIR]

Skips (exit 0) without the Cycles driver. Refresh mode also skips without MtoA or kick.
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

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tests"))

import arnold_reference  # noqa: E402
from verify_cycles_displacement import DISTANCE, FOCAL, KICK, TILT, _file, _grey, _set_arnold_attr  # noqa: E402
from verify_cycles_final_frame import read  # noqa: E402

TEST = Path(__file__).stem
W, H = 1600, 400  # one pixel is about 0.011 units at the planes
SPP = 16
WIDTH, GAP = 1.4, 0.7
# name: (map, vector?, shader scale, aiDispHeight, aiDispZeroValue, expected rise along the normal)
PLANES = {
    "H2": (1.0, False, 0.5, 2.0, 0.0, 1.0),
    "Z03": (1.0, False, 0.5, 1.0, 0.3, 0.2),
    "HZ": (1.0, False, 0.5, 2.0, 0.3, 0.4),
    "Full": (1.0, False, 0.5, 3.0, 0.3, 0.3),
    "VecHZ": ((0.0, 0.5, 0.0), True, 1.0, 2.0, 0.3, 0.5),
    "MixA": (1.0, False, 0.3, 1.0, 0.1, 0.2),
    "MixB": (1.0, False, 0.3, 2.5, 0.05, 0.625),
}
SHADER_ZERO = {"Full": 0.2}  # MtoA's Scalar Zero Value on the displacement shader
NAMES = (*PLANES, "Cube")


def positions() -> dict:
    total = len(NAMES) * WIDTH + (len(NAMES) - 1) * GAP
    return {name: -total / 2 + WIDTH / 2 + i * (WIDTH + GAP) for i, name in enumerate(NAMES)}


def build_scene(cmds, oiiotool: str, root: Path) -> str:
    x = positions()
    shared = None
    for name, (value, vector, scale, height, zero, _rise) in PLANES.items():
        plane = cmds.polyPlane(name=name, width=WIDTH, height=1.0, subdivisionsX=4, subdivisionsY=2)[0]
        cmds.move(x[name], 0, 0, plane)
        shape = cmds.listRelatives(plane, shapes=True)[0]
        for attr, setting, kind in (("aiSubdivType", 2, "long"), ("aiSubdivIterations", 2, "long"),
                                    ("aiDispHeight", height, "float"), ("aiDispZeroValue", zero, "float"),
                                    ("aiDispAutobump", name == "H2", "bool")):
            _set_arnold_attr(cmds, shape, attr, setting, kind)  # not "value": the map value below
        if name == "MixB":
            cmds.sets(plane, edit=True, forceElement=shared)
            continue
        sg = _grey(cmds, f"{name}Mtl")
        cmds.sets(plane, edit=True, forceElement=sg)
        shared = sg if name == "MixA" else shared
        path = root / f"{name}.exr"
        if vector:
            subprocess.run([oiiotool, "--pattern", "constant:color=" + ",".join(map(str, value)), "8x8", "3",
                            "-d", "float", "-o", str(path)], check=True, capture_output=True)
        else:
            subprocess.run([oiiotool, "--pattern", f"constant:color={value}", "8x8", "1", "-d", "float", "-o",
                            str(path)], check=True, capture_output=True)
        disp = cmds.shadingNode("displacementShader", asShader=True, name=f"{name}Disp")
        tex = _file(cmds, f"{name}Map", path)
        if vector:
            cmds.connectAttr(f"{tex}.outColor", f"{disp}.vectorDisplacement")
            cmds.setAttr(f"{disp}.vectorSpace", 2)
        else:
            cmds.setAttr(f"{tex}.alphaIsLuminance", True)
            cmds.connectAttr(f"{tex}.outAlpha", f"{disp}.displacement")
        cmds.setAttr(f"{disp}.scale", scale)
        _set_arnold_attr(cmds, disp, "aiDisplacementZeroValue", SHADER_ZERO.get(name, 0.0), "float")
        _set_arnold_attr(cmds, disp, "aiDisplacementAutoBump", False, "bool")
        _set_arnold_attr(cmds, disp, "aiDisplacementPadding", 2.0, "float")  # Arnold clips to these bounds
        cmds.connectAttr(f"{disp}.displacement", f"{sg}.displacementShader", force=True)
    cube = cmds.polyCube(name="Cube", width=1.0, height=1.0, depth=1.0)[0]
    cmds.move(x["Cube"], 0.5, 0, cube)
    cmds.sets(cube, edit=True, forceElement=_grey(cmds, "CubeMtl"))
    shape = cmds.listRelatives(cube, shapes=True)[0]
    _set_arnold_attr(cmds, shape, "aiSubdivType", 1, "long")  # catclark
    _set_arnold_attr(cmds, shape, "aiSubdivIterations", 2, "long")
    sun = cmds.directionalLight(name="Sun", intensity=2.0)
    cmds.rotate(-45, 30, 0, cmds.listRelatives(sun, parent=True)[0])
    cam, camera_shape = cmds.camera(name="RowCam", focalLength=FOCAL)
    t = math.radians(TILT)
    cmds.move(0, 0.2 + DISTANCE * math.sin(t), DISTANCE * math.cos(t), cam)
    cmds.rotate(-TILT, 0, 0, cam)
    cmds.setAttr(f"{camera_shape}.farClipPlane", 1000.0)
    cmds.select(clear=True)
    return cam


def measure(alpha: np.ndarray) -> dict:
    """Column runs of the alpha, left to right: each plane's front edge (median lowest alpha row over
    its middle half) and the cube's covered pixels."""
    mask = alpha > 0.5
    runs, start = [], None
    for x in range(mask.shape[1] + 1):
        on = x < mask.shape[1] and mask[:, x].any()
        if on and start is None:
            start = x
        elif not on and start is not None:
            runs.append((start, x))
            start = None
    if len(runs) != len(NAMES):
        return {"error": f"expected {len(NAMES)} objects, found column runs {runs}"}
    out = {}
    for name, (a, b) in zip(NAMES, runs):
        quarter = max(2, (b - a) // 4)
        out[name] = {"left": a, "right": b,
                     "front": float(np.median([np.where(mask[:, c])[0].max() for c in range(a + quarter, b - quarter)])),
                     "area": float(alpha[:, a:b].sum())}
    return out


def render_arnold(cmds, root: Path, cam: str, name: str) -> Path:
    import mtoa.core

    mtoa.core.createOptions()
    cmds.setAttr("defaultArnoldRenderOptions.AASamples", 4)
    cmds.setAttr("defaultArnoldRenderOptions.abortOnLicenseFail", True)
    folder = root / "arnold" / name
    folder.mkdir(parents=True, exist_ok=True)
    ass = folder / "scene.ass"
    cmds.arnoldExportAss(f=str(ass), cam=cmds.listRelatives(cam, shapes=True)[0], mask=255, asciiAss=True)
    ass.write_text(re.sub(r'(?m)^ input "defaultArnoldDenoiser"\n', "", ass.read_text()))
    exr = folder / "shot.exr"
    arnold_reference.run_kick([KICK, "-dw", "-dp", "-i", str(ass), "-o", str(exr), "-r", str(W), str(H), "-v", "1"],
                             folder / "kick.log", folder)
    return exr


def verify(root: Path) -> dict:
    from maya import cmds
    from pxr import Usd, UsdGeom, UsdShade

    import cycles_render
    import silica_maya as silica

    if cycles_render.find_install() is None:
        print("SKIP Cycles Arnold settings: silica-cycles-render is not built")
        return {}
    refresh = arnold_reference.refresh_requested()
    if refresh and not Path(KICK).is_file():
        print("SKIP Cycles Arnold settings: no kick")
        return {}
    try:
        cmds.loadPlugin("mtoa", quiet=True)
    except RuntimeError:
        if refresh:
            print("SKIP Cycles Arnold settings: MtoA does not load")
            return {}
    reference = {} if refresh else arnold_reference.load(TEST, required_cases=("moves", "ppu"))
    oiiotool = silica._find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
    cam = build_scene(cmds, oiiotool, root)
    g = silica.ensure_globals_node()
    for attr, value in (("aovAlbedo", False), ("aovNormal", False), ("aovDepth", False), ("aovCryptomatte", False),
                        ("exportLightGroups", False), ("enableDenoise", False), ("adaptiveSampling", False)):
        cmds.setAttr(f"{g}.{attr}", value)
    plugs = {sg: cmds.listConnections(f"{sg}.displacementShader", plugs=True)[0]
             for sg in (f"{n}MtlSG" for n in PLANES if n != "MixB")}
    cube_shape = cmds.listRelatives("Cube", shapes=True)[0]

    def state(displaced: bool, cube_subdivided: bool):
        for sg, plug in plugs.items():
            connected = bool(cmds.listConnections(f"{sg}.displacementShader"))
            if displaced and not connected:
                cmds.connectAttr(plug, f"{sg}.displacementShader")
            elif not displaced and connected:
                cmds.disconnectAttr(plug, f"{sg}.displacementShader")
        cmds.setAttr(f"{cube_shape}.aiSubdivType", 1 if cube_subdivided else 0)

    def cycles(name: str):
        out = root / "cycles" / name / "shot.exr"
        cycles_render.render_cycles_exr(str(out), width=W, height=H, spp=SPP, camera=cam, keep_exr=True,
                                        export_aovs=False, export_light_groups=False, denoise_png=False,
                                        image_format="exr", adaptive=False, keep_usd=True)
        return out, dict(silica._LAST_RENDER_STATE)

    shots, states = {}, {}
    render_engines = ("cycles", "arnold") if refresh else ("cycles",)
    for engine in render_engines:
        for name, displaced in (("flat", False), ("set", True)):
            state(displaced, cube_subdivided=displaced)
            if engine == "cycles":
                out, states[name] = cycles(name)
            else:
                out = render_arnold(cmds, root, cam, name)
            shots[(engine, name)] = measure(read(oiiotool, out, "A"))
            assert "error" not in shots[(engine, name)], (engine, name, shots[(engine, name)])

    measurements = {}
    for engine in render_engines:
        flat, moved = shots[(engine, "flat")], shots[(engine, "set")]
        ppu = (flat["H2"]["right"] - flat["H2"]["left"]) / WIDTH
        moves = {name: flat[name]["front"] - moved[name]["front"] for name in PLANES}
        moves["cube_area_ratio"] = round(moved["Cube"]["area"] / flat["Cube"]["area"], 4)
        measurements[engine] = {"ppu": ppu, "moves": moves}
    if refresh:
        reference = measurements["arnold"]
        meta = arnold_reference.refresh_metadata(TEST, KICK, cmds, date.today().isoformat())
        arnold_reference.store(TEST, reference, meta)
    else:
        measurements["arnold"] = reference

    # Expected moves in pixels: each plane's front-edge centre raised along the normal, projected
    # through the pinhole camera (the focal length in pixels from H2's measured width at its depth).
    t = math.radians(TILT)
    eye = np.array([0.0, 0.2 + DISTANCE * math.sin(t), DISTANCE * math.cos(t)])
    forward, up = np.array([0.0, -math.sin(t), -math.cos(t)]), np.array([0.0, math.cos(t), -math.sin(t)])
    x = positions()

    def screen_up(point, focal):
        d = np.asarray(point, dtype=float) - eye
        return focal * float(d @ up) / float(d @ forward)

    found, expected = {}, {}
    for engine, measured in measurements.items():
        focal = measured["ppu"] * float((np.array([x["H2"], 0.0, 0.5]) - eye) @ forward)
        found[engine] = measured["moves"]
        expected[engine] = {name: screen_up((x[name], values[-1], 0.5), focal) - screen_up((x[name], 0.0, 0.5), focal)
                            for name, values in PLANES.items()}
    print("front-edge rise (px): " + json.dumps({"expected": expected["cycles"], **found}, default=lambda v: round(v, 2)))
    # Against the formula: both engines land the same few per cent under the projection (the edge
    # measurement), while a wrong formula is far off (zero before scale: 32 px instead of 18 on Z03).
    for engine in ("cycles", "arnold"):
        for name, want in expected[engine].items():
            assert abs(found[engine][name] - want) <= max(3.0, 0.10 * want), (engine, name, found[engine][name], want)
    for name in PLANES:
        a, b = found["cycles"][name], found["arnold"][name]
        assert abs(a - b) <= max(2.0, 0.05 * b), (name, a, b)
    assert found["cycles"]["cube_area_ratio"] < 0.97, found  # rounded: smaller than the cube
    assert abs(found["cycles"]["cube_area_ratio"] - found["arnold"]["cube_area_ratio"]) < 0.02, found

    # The stage
    warnings = states["set"]["cycles"]["warnings"]
    assert not any("Arnold" in str(w) or "aiDisp" in str(w) for w in warnings.values()), warnings
    stage = Usd.Stage.Open(states["set"]["cycles"]["usd"])
    for name in PLANES:
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"/{name}"))
        assert mesh.GetSubdivisionSchemeAttr().Get() == UsdGeom.Tokens.bilinear, name
        assert UsdGeom.PrimvarsAPI(mesh).GetPrimvar(cycles_render.SUBDIVISION_LEVEL_PRIMVAR).Get() == 2, name
    cube = UsdGeom.Mesh(stage.GetPrimAtPath("/Cube"))
    assert cube.GetSubdivisionSchemeAttr().Get() == UsdGeom.Tokens.catmullClark
    assert UsdGeom.PrimvarsAPI(cube).GetPrimvar(cycles_render.SUBDIVISION_LEVEL_PRIMVAR).Get() == 2

    def node(material):
        prim = next(p for p in stage.Traverse() if p.GetName() == material)
        output = UsdShade.Material(prim).GetDisplacementOutput("cycles")
        return UsdShade.Shader(output.GetConnectedSources()[0][0].source.GetPrim())

    hz = node("HZMtlSG")  # ((v - 0) * 0.5 - 0.3) * 2 = (v - 0.6) * 1.0
    assert abs(hz.GetInput("midlevel").Get() - 0.6) < 1e-6 and abs(hz.GetInput("scale").Get() - 1.0) < 1e-6
    full = node("FullMtlSG")  # ((v - 0.2) * 0.5 - 0.3) * 3 = (v - 0.8) * 1.5
    assert abs(full.GetInput("midlevel").Get() - 0.8) < 1e-6 and abs(full.GetInput("scale").Get() - 1.5) < 1e-6
    assert node("H2MtlSG").GetInput("silica:displacement_method").Get() == "both"  # the shape's Auto Bump
    assert node("Z03MtlSG").GetInput("silica:displacement_method").Get() == "true"
    mix = node("MixAMtlSG")

    def source(shader, name):
        return shader.GetInput(name).GetConnectedSources()[0][0].source

    assert source(mix, "scale").GetPrim().GetName().startswith("DispHeight")
    assert abs(mix.GetInput("midlevel").Get()) < 1e-9
    less = UsdShade.Shader(source(mix, "height").GetPrim())  # (... * s) - the mesh's zero value
    assert less.GetInput("math_type").Get() == "subtract", less.GetPath()
    zero = UsdShade.Shader(source(less, "value2").GetPrim())
    assert zero.GetInput("attribute").Get() == cycles_render.DISP_ZERO_PRIMVAR, zero.GetPath()
    for name in ("MixA", "MixB"):
        height, zero_value = PLANES[name][3], PLANES[name][4]
        api = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(f"/{name}"))
        for primvar_name, value in ((cycles_render.DISP_HEIGHT_PRIMVAR, height), (cycles_render.DISP_ZERO_PRIMVAR, zero_value)):
            primvar = api.GetPrimvar(primvar_name)
            assert primvar and [round(v, 6) for v in primvar.Get()] == [value], (name, primvar_name)  # one-element arrays
    return {"rise_px": found, "expected_px": expected["cycles"],
            "arnold": "Arnold reference refreshed" if refresh else "Arnold reference stored"}


if __name__ == "__main__":
    import maya.standalone

    args = sys.argv[1:]
    keep = Path(args[args.index("--keep") + 1]).resolve() if "--keep" in args else None
    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-cycles-arnold-settings-") as tmp:
        root = keep or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MAYA_APP_DIR", str(Path(tmp) / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            found = verify(root)
            if found:
                print(f"PASS Cycles Arnold settings ({found['arnold']}) " + json.dumps(found))
        finally:
            maya.standalone.uninitialize()
