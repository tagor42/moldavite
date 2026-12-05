"""Maya smooth mesh preview (uniform OpenSubdiv cage) in Cycles vs Arnold (mayapy).

Scene: three UV-mapped toruses with a high-contrast checker file texture under an orthographic
front camera, all with Maya's smooth mesh preview on and no MtoA subdivision (aiSubdivType=0):
- Torus_L1: smoothLevel 1;
- Torus_L2: smoothLevel 2;
- Torus_Deform_L2: smoothLevel 2 with a vertex group deformed by a cluster keyed on frames 1 and 2
  (scaleY 1.0 -> 1.6), rendered at frame 2.

Measured per torus on both engines:
- silhouette area from alpha (ratio to Arnold within 0.5 %);
- Pearson correlation of a 24x24 interior luminance grid across the checker pattern (>= 0.98).

  mayapy tests/verify_cycles_smooth_preview.py [--keep DIR]
  SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_smooth_preview.py [--keep DIR]

Skips (exit 0) without the Cycles driver. Refresh mode also skips without MtoA or kick.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tests"))

import arnold_reference  # noqa: E402
from verify_cycles_displacement import KICK, _file, _set_arnold_attr  # noqa: E402
from verify_cycles_final_frame import read  # noqa: E402

TEST = Path(__file__).stem
W, H = 900, 300
ORTHO_WIDTH = 9.0  # 100 px per world unit (horizontal fit)
PPU = W / ORTHO_WIDTH
SPP = 16
TILE_HALF = 135  # 270x270 tile around each torus centre
GRID = 24  # 24x24 cells over each tile for interior checker correlation

SPECS = (
    {"name": "Torus_L1", "x": -2.9, "level": 1, "deform": False},
    {"name": "Torus_L2", "x": 0.0, "level": 2, "deform": False},
    {"name": "Torus_Deform_L2", "x": 2.9, "level": 2, "deform": True},
)


def _checker_material(cmds, oiiotool: str, root: Path) -> str:
    tex = root / "checker.png"
    subprocess.run(
        [
            oiiotool,
            "--pattern", "checker:width=32:height=32:color1=0.9,0.85,0.15:color2=0.1,0.15,0.7",
            "256x256", "3", "-d", "uint8", "-o", str(tex),
        ],
        check=True,
        capture_output=True,
    )
    lam = cmds.shadingNode("lambert", asShader=True, name="SmoothCheckerMtl")
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="SmoothCheckerMtlSG")
    cmds.connectAttr(f"{lam}.outColor", f"{sg}.surfaceShader")
    cmds.setAttr(f"{lam}.diffuse", 1.0)
    file_node = _file(cmds, "SmoothCheckerFile", tex)  # Raw: a black/white checker reads the same either way
    place = f"{file_node}Place"  # _file already connects its own place2dTexture
    cmds.setAttr(f"{place}.repeatU", 4.0)
    cmds.setAttr(f"{place}.repeatV", 2.0)
    cmds.connectAttr(f"{file_node}.outColor", f"{lam}.color", force=True)
    return sg


def _upper_vertices(shape: str) -> list[int]:
    import maya.api.OpenMaya as om2

    sel = om2.MSelectionList()
    sel.add(shape)
    fn = om2.MFnMesh(sel.getDagPath(0))
    pts = fn.getPoints(om2.MSpace.kObject)
    return [i for i, p in enumerate(pts) if p.y > 0.1]


def build_scene(cmds, oiiotool: str, root: Path) -> str:
    sg = _checker_material(cmds, oiiotool, root)
    for spec in SPECS:
        torus = cmds.polyTorus(
            name=spec["name"],
            radius=0.65,
            sectionRadius=0.25,
            subdivisionsAxis=12,
            subdivisionsHeight=8,
            axis=(0, 0, 1),
        )[0]
        cmds.move(spec["x"], 0.0, 0.0, torus)
        cmds.sets(torus, edit=True, forceElement=sg)
        shape = cmds.listRelatives(torus, shapes=True, fullPath=True)[0]
        _set_arnold_attr(cmds, shape, "aiSubdivType", 0, "long")  # none -> smooth preview cage
        cmds.setAttr(f"{shape}.displaySmoothMesh", 2)
        cmds.setAttr(f"{shape}.smoothLevel", spec["level"])
        if spec["deform"]:
            vtx = [f"{torus}.vtx[{i}]" for i in _upper_vertices(shape)]
            _cluster, handle = cmds.cluster(vtx, name=f"{spec['name']}_Cluster")
            cmds.setKeyframe(handle, attribute="scaleY", time=1, value=1.0)
            cmds.setKeyframe(handle, attribute="scaleY", time=2, value=1.6)

    sun = cmds.directionalLight(name="Sun", intensity=2.0)
    cmds.rotate(-25, 20, 0, cmds.listRelatives(sun, parent=True)[0])
    cam, cam_shape = cmds.camera(name="SmoothCam")
    cmds.move(0.0, 0.0, 20.0, cam)
    cmds.setAttr(f"{cam_shape}.orthographic", True)
    cmds.setAttr(f"{cam_shape}.orthographicWidth", ORTHO_WIDTH)
    cmds.setAttr(f"{cam_shape}.filmFit", 1)  # Horizontal: width = ORTHO_WIDTH exactly
    cmds.setAttr(f"{cam_shape}.farClipPlane", 1000.0)
    cmds.currentTime(2, edit=True)
    cmds.select(clear=True)
    return cam


def measure(rgb: np.ndarray, alpha: np.ndarray) -> dict:
    """Silhouette area and 24x24 interior luminance grid for each torus."""
    half_w = ORTHO_WIDTH / 2.0
    half_h = half_w * H / W
    luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    out = {}
    for spec in SPECS:
        cx = int(round((spec["x"] + half_w) * PPU))
        cy = int(round(half_h * PPU))
        x0, x1 = cx - TILE_HALF, cx + TILE_HALF
        y0, y1 = cy - TILE_HALF, cy + TILE_HALF
        tile_a = alpha[y0:y1, x0:x1]
        tile_l = luma[y0:y1, x0:x1]
        ys = np.linspace(0, tile_a.shape[0], GRID + 1, dtype=int)
        xs = np.linspace(0, tile_a.shape[1], GRID + 1, dtype=int)
        grid = []
        for r in range(GRID):
            row = []
            for c in range(GRID):
                ca = tile_a[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
                cl = tile_l[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
                inside = ca > 0.95
                row.append(round(float(cl[inside].mean()), 5) if inside.mean() > 0.5 else None)
            grid.append(row)
        out[spec["name"]] = {
            "area": round(float(tile_a.sum()), 2),
            "checker_grid": grid,
        }
    return out


def _checker_corr(cy_grid: list, ar_grid: list) -> float:
    cy_vals, ar_vals = [], []
    for cy_row, ar_row in zip(cy_grid, ar_grid):
        for cv, av in zip(cy_row, ar_row):
            if cv is not None and av is not None:
                cy_vals.append(cv)
                ar_vals.append(av)
    a = np.asarray(cy_vals, dtype=np.float64)
    b = np.asarray(ar_vals, dtype=np.float64)
    assert len(a) >= 20 and a.std() > 0 and b.std() > 0, (len(a), a.std(), b.std())
    return float(np.corrcoef(a, b)[0, 1])


def verify(root: Path) -> dict:
    from maya import cmds
    from pxr import Usd, UsdGeom

    import cycles_render
    import silica_maya as silica

    if cycles_render.find_install() is None:
        print("SKIP Cycles smooth preview: silica-cycles-render is not built")
        return {}
    refresh = arnold_reference.refresh_requested()
    if refresh and not Path(KICK).is_file():
        print("SKIP Cycles smooth preview: no kick")
        return {}
    try:
        cmds.loadPlugin("mtoa", quiet=True)
    except RuntimeError:
        if refresh:
            print("SKIP Cycles smooth preview: MtoA does not load")
            return {}
    required = tuple(spec["name"] for spec in SPECS)
    reference = {} if refresh else arnold_reference.load(TEST, required_cases=required)
    oiiotool = silica._find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
    assert oiiotool, "oiiotool not found"
    cam = build_scene(cmds, oiiotool, root)
    g = silica.ensure_globals_node()
    for attr, value in (("aovAlbedo", False), ("aovNormal", False), ("aovDepth", False), ("aovCryptomatte", False),
                        ("exportLightGroups", False), ("enableDenoise", False), ("adaptiveSampling", False),
                        ("enableMotionBlur", False)):
        cmds.setAttr(f"{g}.{attr}", value)

    out = root / "cycles" / "shot.exr"
    cycles_render.render_cycles_exr(
        str(out), width=W, height=H, spp=SPP, camera=cam, keep_exr=True,
        export_aovs=False, export_light_groups=False, denoise_png=False,
        image_format="exr", adaptive=False, keep_usd=True,
    )
    state = dict(silica._LAST_RENDER_STATE)
    cycles_measured = measure(read(oiiotool, out, "R,G,B"), read(oiiotool, out, "A"))

    if refresh:
        cam_shape = cmds.listRelatives(cam, shapes=True, fullPath=True)[0]
        arnold_dir = root / "arnold"
        arnold_dir.mkdir(parents=True, exist_ok=True)
        arnold_exr = arnold_reference.export_and_render_ass(
            cmds, cam_shape, arnold_dir, width=W, height=H,
            aa=arnold_reference.aa_samples(SPP), kick=KICK,
            diffuse_depth=0, specular_depth=0, transmission_depth=0, total_depth=0,
        )
        reference = measure(read(oiiotool, arnold_exr, "R,G,B"), read(oiiotool, arnold_exr, "A"))
        meta = arnold_reference.refresh_metadata(TEST, KICK, cmds, date.today().isoformat())
        arnold_reference.store(TEST, reference, meta)

    summary = {}
    for spec in SPECS:
        name = spec["name"]
        cy, ar = cycles_measured[name], reference[name]
        ratio = round(cy["area"] / ar["area"], 4) if ar["area"] else float("nan")
        corr = round(_checker_corr(cy["checker_grid"], ar["checker_grid"]), 4)
        summary[name] = {"area_ratio": ratio, "checker_corr": corr}
        print(f"{name:18s}  cycles_area={cy['area']:8.2f}  arnold_area={ar['area']:8.2f}  "
              f"ratio={ratio:.4f}  checker_corr={corr:.4f}")
        # Measured 28 Nov 2026: area ratios 0.9999-1.0000, checker correlation 0.9985-0.9987.
        assert abs(ratio - 1.0) <= 0.002, (name, cy["area"], ar["area"], ratio)
        assert corr >= 0.995, (name, corr)

    # Frame-2 cluster scaleY=1.6 must visibly enlarge the deformed torus relative to Torus_L2.
    assert cycles_measured["Torus_Deform_L2"]["area"] > cycles_measured["Torus_L2"]["area"] * 1.05, (
        cycles_measured["Torus_Deform_L2"]["area"], cycles_measured["Torus_L2"]["area"],
    )

    # Stage checks: Catmull-Clark scheme, level, uniform=1, and no authored normals.
    stage = Usd.Stage.Open(state["cycles"]["usd"])
    for spec in SPECS:
        prim = stage.GetPrimAtPath(f"/{spec['name']}")
        mesh = UsdGeom.Mesh(prim)
        assert mesh.GetSubdivisionSchemeAttr().Get() == UsdGeom.Tokens.catmullClark, spec["name"]
        api = UsdGeom.PrimvarsAPI(mesh)
        assert api.GetPrimvar(cycles_render.SUBDIVISION_LEVEL_PRIMVAR).Get() == spec["level"], spec["name"]
        assert api.GetPrimvar(cycles_render.SUBDIVISION_UNIFORM_PRIMVAR).Get() == 1, spec["name"]
        # normals is a schema property of every mesh, so check for an authored value, not the property.
        assert not any(prim.GetAttribute(n) and prim.GetAttribute(n).HasAuthoredValue()
                       for n in ("normals", "primvars:normals")), spec["name"]

    return {
        "summary": summary,
        "reference_mode": "Arnold reference refreshed" if refresh else "Arnold reference stored",
    }


if __name__ == "__main__":
    import maya.standalone

    args = sys.argv[1:]
    keep = Path(args[args.index("--keep") + 1]).resolve() if "--keep" in args else None
    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-cycles-smooth-preview-") as tmp:
        root = keep or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MAYA_APP_DIR", str(Path(tmp) / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            found = verify(root)
            if found:
                print(f"PASS Cycles smooth preview ({found['reference_mode']}) " + json.dumps(found["summary"]))
        finally:
            maya.standalone.uninitialize()
