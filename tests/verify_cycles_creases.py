"""Maya edge and vertex creases in the Cycles final frame, against Arnold (mayapy).

Scene: an orthographic front-view grid of 1x1x1 grey cubes lit by a directional light:
- Rows 0..2: MtoA Catmull-Clark (aiSubdivType=1) at aiSubdivIterations 1, 2 and 3, across
  top-edge sharpness {0, 0.5, 1, 2, 4, 10} on the four top edges (18 cubes);
- Row 3 (extra cubes):
  - Cube_Vtx3: MtoA Catmull-Clark level 2 with only a vertex crease of 3.0 at the top-right corner;
  - Cube_SmoothPreview_Crease2 / Cube_SmoothPreview_NoCrease: Maya smooth mesh preview at level 2
    with no MtoA subdivision (edge creases 2.0 vs none). Moldavite refines them uniformly to the
    level-2 OpenSubdiv cage (cycles:subdivision:uniform = 1) to match Arnold's smoothed cage.

Measured per cube on both engines:
- silhouette area from alpha;
- an alpha row slicing horizontally across the creased top-edge region (y_center + 0.42).

  mayapy tests/verify_cycles_creases.py [--keep DIR]
  SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_creases.py [--keep DIR]

Skips (exit 0) without the Cycles driver. Refresh mode also skips without MtoA or kick.
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tests"))

import arnold_reference  # noqa: E402
from verify_cycles_displacement import KICK, _grey, _set_arnold_attr  # noqa: E402
from verify_cycles_final_frame import read  # noqa: E402

TEST = Path(__file__).stem
W, H = 1150, 750
ORTHO_WIDTH = 11.5  # 100 px per world unit (horizontal fit)
PPU = W / ORTHO_WIDTH
SPP = 16
PITCH = 1.8
ITERATIONS = (1, 2, 3)
SHARPNESSES = (0.0, 0.5, 1.0, 2.0, 4.0, 10.0)
EDGE_PROFILE_Y = 0.42  # world offset above cube centre, slicing through the creased top edge
TILE_HALF = 55  # half-width/height in pixels around each cube centre (cube is 100x100)


def _sharpness_tag(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value).replace(".", "p")


def _cube_specs() -> list[dict]:
    """Grid layout: (name, row, col, kind, iterations, edge_sharpness, vertex_sharpness)."""
    specs = []
    for r, it in enumerate(ITERATIONS):
        for c, sharp in enumerate(SHARPNESSES):
            specs.append({
                "name": f"Cube_I{it}_S{_sharpness_tag(sharp)}",
                "row": r, "col": c, "kind": "mtoa_edge",
                "iterations": it, "edge_sharpness": sharp, "vertex_sharpness": 0.0,
            })
    specs.append({
        "name": "Cube_Vtx3", "row": 3, "col": 0, "kind": "mtoa_vertex",
        "iterations": 2, "edge_sharpness": 0.0, "vertex_sharpness": 3.0,
    })
    specs.append({
        "name": "Cube_SmoothPreview_Crease2", "row": 3, "col": 1, "kind": "smooth_preview",
        "iterations": 2, "edge_sharpness": 2.0, "vertex_sharpness": 0.0,
    })
    specs.append({
        "name": "Cube_SmoothPreview_NoCrease", "row": 3, "col": 2, "kind": "smooth_preview",
        "iterations": 2, "edge_sharpness": 0.0, "vertex_sharpness": 0.0,
    })
    return specs


SPECS = _cube_specs()


def _cube_world_xy(row: int, col: int) -> tuple[float, float]:
    return (col - 2.5) * PITCH, (1.5 - row) * PITCH


def _top_edges(shape: str) -> list[int]:
    import maya.api.OpenMaya as om2

    sel = om2.MSelectionList()
    sel.add(shape)
    fn = om2.MFnMesh(sel.getDagPath(0))
    pts = fn.getPoints(om2.MSpace.kObject)
    return [eid for eid in range(fn.numEdges) if all(pts[v].y > 0.25 for v in fn.getEdgeVertices(eid))]


def _top_right_vertex(shape: str) -> int:
    import maya.api.OpenMaya as om2

    sel = om2.MSelectionList()
    sel.add(shape)
    fn = om2.MFnMesh(sel.getDagPath(0))
    pts = fn.getPoints(om2.MSpace.kObject)
    return max(range(len(pts)), key=lambda i: pts[i].x + pts[i].y + pts[i].z)


def build_scene(cmds) -> str:
    sg = _grey(cmds, "CreaseGrey")
    for spec in SPECS:
        cube = cmds.polyCube(name=spec["name"], width=1.0, height=1.0, depth=1.0)[0]
        x, y = _cube_world_xy(spec["row"], spec["col"])
        cmds.move(x, y, 0.0, cube)
        cmds.sets(cube, edit=True, forceElement=sg)
        shape = cmds.listRelatives(cube, shapes=True, fullPath=True)[0]
        if spec["kind"] in ("mtoa_edge", "mtoa_vertex"):
            _set_arnold_attr(cmds, shape, "aiSubdivType", 1, "long")  # catclark
            _set_arnold_attr(cmds, shape, "aiSubdivIterations", spec["iterations"], "long")
        else:
            _set_arnold_attr(cmds, shape, "aiSubdivType", 0, "long")  # none
            cmds.setAttr(f"{shape}.displaySmoothMesh", 2)
            cmds.setAttr(f"{shape}.smoothLevel", spec["iterations"])
        if spec["edge_sharpness"] > 0.0:
            edges = [f"{cube}.e[{eid}]" for eid in _top_edges(shape)]
            cmds.polyCrease(*edges, value=spec["edge_sharpness"])
        if spec["vertex_sharpness"] > 0.0:
            vid = _top_right_vertex(shape)
            cmds.polyCrease(f"{cube}.vtx[{vid}]", vertexValue=spec["vertex_sharpness"])

    sun = cmds.directionalLight(name="Sun", intensity=2.0)
    cmds.rotate(-30, 25, 0, cmds.listRelatives(sun, parent=True)[0])
    cam, cam_shape = cmds.camera(name="CreaseCam")
    cmds.move(0.0, 0.0, 20.0, cam)
    cmds.setAttr(f"{cam_shape}.orthographic", True)
    cmds.setAttr(f"{cam_shape}.orthographicWidth", ORTHO_WIDTH)
    cmds.setAttr(f"{cam_shape}.filmFit", 1)  # Horizontal: width = ORTHO_WIDTH exactly
    cmds.setAttr(f"{cam_shape}.farClipPlane", 1000.0)
    cmds.select(clear=True)
    return cam


def measure(alpha: np.ndarray) -> dict:
    """Silhouette area and top-edge alpha row profile for each cube in the orthographic grid."""
    half_w = ORTHO_WIDTH / 2.0
    half_h = half_w * H / W
    out = {}
    for spec in SPECS:
        wx, wy = _cube_world_xy(spec["row"], spec["col"])
        cx = int(round((wx + half_w) * PPU))
        cy = int(round((half_h - wy) * PPU))
        x0, x1 = cx - TILE_HALF, cx + TILE_HALF
        y0, y1 = cy - TILE_HALF, cy + TILE_HALF
        tile = alpha[y0:y1, x0:x1]
        edge_row = cy - int(round(EDGE_PROFILE_Y * PPU))
        row_slice = alpha[edge_row, x0:x1]
        out[spec["name"]] = {
            "area": round(float(tile.sum()), 2),
            "edge_row_sum": round(float(row_slice.sum()), 2),
            "edge_profile": [round(float(v), 3) for v in row_slice[::5]],
        }
    return out


def render_arnold(cmds, root: Path, cam: str) -> Path:
    import mtoa.core

    mtoa.core.createOptions()
    cmds.setAttr("defaultArnoldRenderOptions.AASamples", 4)
    cmds.setAttr("defaultArnoldRenderOptions.abortOnLicenseFail", True)
    folder = root / "arnold"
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
    from pxr import Usd, UsdGeom

    import cycles_render
    import silica_maya as silica

    if cycles_render.find_install() is None:
        print("SKIP Cycles creases: silica-cycles-render is not built")
        return {}
    refresh = arnold_reference.refresh_requested()
    if refresh and not Path(KICK).is_file():
        print("SKIP Cycles creases: no kick")
        return {}
    try:
        cmds.loadPlugin("mtoa", quiet=True)
    except RuntimeError:
        if refresh:
            print("SKIP Cycles creases: MtoA does not load")
            return {}
    required = tuple(spec["name"] for spec in SPECS)
    reference = {} if refresh else arnold_reference.load(TEST, required_cases=required)
    oiiotool = silica._find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
    assert oiiotool, "oiiotool not found"
    cam = build_scene(cmds)
    g = silica.ensure_globals_node()
    for attr, value in (("aovAlbedo", False), ("aovNormal", False), ("aovDepth", False), ("aovCryptomatte", False),
                        ("exportLightGroups", False), ("enableDenoise", False), ("adaptiveSampling", False)):
        cmds.setAttr(f"{g}.{attr}", value)

    out = root / "cycles" / "shot.exr"
    cycles_render.render_cycles_exr(str(out), width=W, height=H, spp=SPP, camera=cam, keep_exr=True,
                                    export_aovs=False, export_light_groups=False, denoise_png=False,
                                    image_format="exr", adaptive=False, keep_usd=True)
    state = dict(silica._LAST_RENDER_STATE)
    cycles_measured = measure(read(oiiotool, out, "A"))

    if refresh:
        arnold_exr = render_arnold(cmds, root, cam)
        reference = measure(read(oiiotool, arnold_exr, "A"))
        meta = arnold_reference.refresh_metadata(TEST, KICK, cmds, date.today().isoformat())
        arnold_reference.store(TEST, reference, meta)

    # Print every cube's silhouette area, kick ratio and top-edge profile.
    ratios = {}
    for spec in SPECS:
        name = spec["name"]
        cy, ar = cycles_measured[name], reference[name]
        ratio = round(cy["area"] / ar["area"], 4) if ar["area"] else float("nan")
        ratios[name] = ratio
        print(f"{name:28s}  cycles_area={cy['area']:7.2f}  arnold_area={ar['area']:7.2f}  "
              f"ratio={ratio:.4f}  edge_sum={cy['edge_row_sum']:6.2f}/{ar['edge_row_sum']:6.2f}  "
              f"profile={cy['edge_profile']}")

    # Edge creases match kick within 0.04 % on 28 Nov 2026 (sharpness above the level written infinite).
    for spec in SPECS:
        if spec["kind"] != "mtoa_edge":
            continue
        name = spec["name"]
        assert abs(ratios[name] - 1.0) <= 0.002, (name, cycles_measured[name], reference[name], ratios[name])
    # Smooth-preview cubes use the uniform level-2 OpenSubdiv cage to match Arnold's smoothed cage.
    for spec in SPECS:
        if spec["kind"] != "smooth_preview":
            continue
        name = spec["name"]
        assert abs(ratios[name] - 1.0) <= 0.002, (name, cycles_measured[name], reference[name], ratios[name])
    # Known difference, measured 28 Nov 2026: an infinitely sharp corner alone renders 2.25 % smaller than
    # Arnold (0.9775). The corner must still sharpen the cube against the uncreased one.
    assert 0.96 <= ratios["Cube_Vtx3"] <= 1.0, ratios["Cube_Vtx3"]
    assert cycles_measured["Cube_Vtx3"]["area"] > cycles_measured["Cube_I2_S0"]["area"] * 1.05

    # Monotonicity sanity checks across sharpness on Cycles' own renders.
    for it in ITERATIONS:
        a0 = cycles_measured[f"Cube_I{it}_S0"]["area"]
        a2 = cycles_measured[f"Cube_I{it}_S2"]["area"]
        a10 = cycles_measured[f"Cube_I{it}_S10"]["area"]
        # Kick plateaus at level 1 (sharpness 2 and 10 give the same silhouette), so a2 may equal a10.
        assert a0 < a2 <= a10 * 1.002, (it, a0, a2, a10)

    # Stage checks: Catmull-Clark scheme, level, and authored OpenSubdiv crease tags.
    warnings = state["cycles"]["warnings"]
    assert not any("crease" in str(w).lower() for w in warnings.values()), warnings
    stage = Usd.Stage.Open(state["cycles"]["usd"])
    for spec in SPECS:
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"/{spec['name']}"))
        assert mesh.GetSubdivisionSchemeAttr().Get() == UsdGeom.Tokens.catmullClark, spec["name"]
        api = UsdGeom.PrimvarsAPI(mesh)
        level = api.GetPrimvar(cycles_render.SUBDIVISION_LEVEL_PRIMVAR).Get()
        assert level == spec["iterations"], (spec["name"], level)
        uniform = api.GetPrimvar(cycles_render.SUBDIVISION_UNIFORM_PRIMVAR)
        if spec["kind"] == "smooth_preview":
            assert uniform and uniform.Get() == 1, (spec["name"], uniform and uniform.Get())
        else:
            assert not uniform or not uniform.HasAuthoredValueOpinion(), (spec["name"], uniform and uniform.Get())
        lengths = list(mesh.GetCreaseLengthsAttr().Get() or [])
        sharpnesses = list(mesh.GetCreaseSharpnessesAttr().Get() or [])
        corners = list(mesh.GetCornerIndicesAttr().Get() or [])
        corner_sharpnesses = list(mesh.GetCornerSharpnessesAttr().Get() or [])
        if spec["edge_sharpness"] > 0.0:
            assert lengths == [2, 2, 2, 2], (spec["name"], lengths)
            expected = cycles_render.uniform_level_sharpness([spec["edge_sharpness"]], level)[0]
            assert all(abs(s - expected) < 1e-5 for s in sharpnesses), (spec["name"], sharpnesses, expected)
        else:
            assert not lengths and not sharpnesses, (spec["name"], lengths, sharpnesses)
        if spec["vertex_sharpness"] > 0.0:
            expected = cycles_render.uniform_level_sharpness([spec["vertex_sharpness"]], level)[0]
            assert len(corners) == 1 and abs(corner_sharpnesses[0] - expected) < 1e-5, (
                spec["name"], corners, corner_sharpnesses, expected)
        else:
            assert not corners and not corner_sharpnesses, (spec["name"], corners, corner_sharpnesses)

    return {
        "cycles": cycles_measured,
        "arnold": reference,
        "ratios": ratios,
        "reference_mode": "Arnold reference refreshed" if refresh else "Arnold reference stored",
    }


if __name__ == "__main__":
    import maya.standalone

    args = sys.argv[1:]
    keep = Path(args[args.index("--keep") + 1]).resolve() if "--keep" in args else None
    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-cycles-creases-") as tmp:
        root = keep or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MAYA_APP_DIR", str(Path(tmp) / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            found = verify(root)
            if found:
                print(f"PASS Cycles creases ({found['reference_mode']}) " + json.dumps(found["ratios"]))
        finally:
            maya.standalone.uninitialize()
