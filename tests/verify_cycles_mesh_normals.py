"""Maya's hard edges and smooth mesh preview in Cycles (mayapy).

The scene: three grey diffuse objects in a row on a black background, lit by a directional light
from the upper left front, and a camera at their height:

- Hard: a polyCube turned 45 degrees about Y in the image centre; its edges are hard (Maya's
  default), so two flat faces meet at a vertical hard edge on the centre column;
- Smooth: the same cube with the smooth mesh preview on (displaySmoothMesh 2, smoothLevel 2), which
  both engines subdivide: a rounded blob;
- Soft: a polySphere with every edge softened (polySoftEdge 180): smooth shading, no facets.

Measured the same way on both engines (objects found as column runs of the alpha):

- Hard: each face is flat (its left, middle and right thirds are equally bright) and the shading
  steps at the edge as much as the two faces differ; the face ratio follows the key angle;
- Smooth: its silhouette is smaller than the hard cube's (it is subdivided),
  and its shading has no step;
- Soft: no step across the brightness profile;
- a thin glass slab (1.6 x 1.0 x 0.08, the object flags test's lens) in front of a striped backdrop
  shows the stripes as without it (flat glass at normal incidence), not magnified;
- the exported stage: polygon meshes with Maya's face-varying normals and subdivisionScheme none,
  the smooth-preview mesh Catmull-Clark without normals and with its subdivision level primvar;
- normals as other USD writers store them (per face, or an indexed primvars:normals) render the
  hard cube like Maya's; a smooth-preview mesh with holes stays a polygon mesh, with a warning;
- the driver's serve mode (Auto-IPR): softening the cube's edges (only its normals change) and
  turning on its smooth preview in place give the per-process image.

  mayapy tests/verify_cycles_mesh_normals.py [--keep DIR]

Skips (exit 0) when the Cycles driver is not built.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tests"))

from verify_cycles_final_frame import read  # noqa: E402

W, H = 360, 120
CYCLES_SPP = 64
MARGIN = 3  # pixels kept off silhouettes and edges


def _openpbr(cmds, name, color, rough=0.6, **attrs):
    shader = cmds.shadingNode("openPBRSurface", asShader=True, name=name)
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}SG")
    cmds.connectAttr(f"{shader}.outColor", f"{sg}.surfaceShader")
    cmds.setAttr(f"{shader}.baseColor", *color, type="double3")
    cmds.setAttr(f"{shader}.specularRoughness", rough)
    for attr, value in attrs.items():
        cmds.setAttr(f"{shader}.{attr}", value)
    return sg


def build_scene(cmds, oiiotool: str, root: Path) -> str:
    grey = _openpbr(cmds, "GreyMtl", (0.5, 0.5, 0.5), specularWeight=0.0)
    hard = cmds.polyCube(name="Hard")[0]
    cmds.rotate(0, 45, 0, hard)
    smooth = cmds.polyCube(name="Smooth")[0]
    cmds.rotate(0, 45, 0, smooth)
    cmds.move(-2.6, 0, 0, smooth)
    cmds.setAttr("SmoothShape.displaySmoothMesh", 2)
    cmds.setAttr("SmoothShape.smoothLevel", 2)
    soft = cmds.polySphere(name="Soft", radius=0.6, sx=12, sy=8)[0]
    cmds.move(2.6, 0, 0, soft)
    cmds.polySoftEdge(soft, angle=180)
    cmds.sets(hard, smooth, soft, edit=True, forceElement=grey)

    # The glass shot: a thin slab in front of a backdrop with vertical stripes (hidden until then).
    stripes = root / "stripes.png"
    subprocess.run([oiiotool, "--pattern", "checker:width=16:height=256:color1=0.9,0.9,0.9:color2=0.1,0.1,0.1",
                    "256x256", "3", "-d", "uint8", "-o", str(stripes)], check=True, capture_output=True)
    backdrop = cmds.polyPlane(name="Backdrop", width=12, height=6, sx=1, sy=1)[0]
    cmds.rotate(90, 0, 0, backdrop)
    cmds.move(0, 0, -2, backdrop)
    lam = cmds.shadingNode("lambert", asShader=True, name="StripeMtl")
    lam_sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="StripeMtlSG")
    cmds.connectAttr(f"{lam}.outColor", f"{lam_sg}.surfaceShader")
    texture = cmds.shadingNode("file", asTexture=True, name="Stripes")
    place = cmds.shadingNode("place2dTexture", asUtility=True, name="StripesPlace")
    cmds.connectAttr(f"{place}.outUV", f"{texture}.uvCoord")
    cmds.setAttr(f"{place}.repeatU", 4.0)
    cmds.setAttr(f"{texture}.fileTextureName", str(stripes), type="string")
    cmds.connectAttr(f"{texture}.outColor", f"{lam}.color", force=True)
    cmds.sets(backdrop, edit=True, forceElement=lam_sg)
    glass = cmds.polyCube(name="Glass", width=1.6, height=1.0, depth=0.08)[0]
    cmds.move(0, 0, 2, glass)
    cmds.sets(glass, edit=True, forceElement=_openpbr(cmds, "GlassMtl", (1.0, 1.0, 1.0), rough=0.0,
                                                     transmissionWeight=1.0))
    cmds.setAttr("GlassShape.castsShadows", False)
    for node in (backdrop, glass):
        cmds.setAttr(f"{node}.visibility", False)

    sun = cmds.directionalLight(name="Sun", intensity=2.0)
    cmds.rotate(-20, -25, 0, cmds.listRelatives(sun, parent=True)[0])  # from the upper left front
    cam, _ = cmds.camera(name="EdgeCam", focalLength=50.0)
    cmds.move(0, 0, 10, cam)
    cmds.select(clear=True)
    return cam


def luminance(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.2126, 0.7152, 0.0722])


def eroded(mask: np.ndarray, m: int = MARGIN) -> np.ndarray:
    """Pixels whose (2m+1)^2 neighbourhood is all in the mask."""
    out = mask.copy()
    for dy in range(-m, m + 1):
        for dx in range(-m, m + 1):
            out &= np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
    out[:m], out[-m:], out[:, :m], out[:, -m:] = False, False, False, False
    return out


def column_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    cols = np.concatenate([[False], mask.any(axis=0), [False]])
    edges = np.flatnonzero(cols[1:] != cols[:-1])
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def profile(lum: np.ndarray, inner: np.ndarray, a: int, b: int) -> np.ndarray:
    """Mean brightness per column over the object's middle rows (NaN where no pixel is inside)."""
    rows = np.flatnonzero(inner[:, (a + b) // 2])
    if len(rows) == 0:
        return np.full(b - a, np.nan)
    lo, hi = rows[0], rows[-1] + 1
    band = slice(lo + (hi - lo) // 3, hi - (hi - lo) // 3)
    block, keep = lum[band, a:b], inner[band, a:b]
    with np.errstate(invalid="ignore"):
        return np.where(keep.any(axis=0), (block * keep).sum(axis=0) / keep.sum(axis=0), np.nan)


def largest_step(p: np.ndarray) -> float:
    """The largest change between neighbouring columns, relative to the brightest column."""
    p = p[~np.isnan(p)]
    return float(np.abs(np.diff(p)).max() / p.max()) if len(p) > 2 else float("nan")


def measure(frame: dict) -> dict:
    lum, alpha = luminance(frame["rgb"]), frame["alpha"]
    runs = column_runs(alpha > 0.5)
    assert len(runs) == 3, f"expected three objects in a row, found column runs {runs}"
    inner = eroded(alpha > 0.99)
    result = {}
    for name, (a, b) in zip(("smooth", "hard", "soft"), runs):
        p = profile(lum, inner, a, b)
        result[name] = {"area": float(alpha[:, a:b].sum()), "columns": [a, b], "step": largest_step(p),
                        "profile": p}
    # Hard: the faces left and right of the centre column, each in thirds.
    a, b = runs[1]
    centre = W // 2
    faces = {}
    for side, cols in (("left", (a, centre - MARGIN)), ("right", (centre + MARGIN, b))):
        region = np.zeros_like(inner)
        region[:, cols[0]:cols[1]] = True
        region &= inner
        xs = np.flatnonzero(region.any(axis=0))
        thirds = np.array_split(xs, 3)
        means = [float(lum[:, t][region[:, t]].mean()) for t in thirds]
        faces[side] = {"mean": float(lum[region].mean()), "spread": (max(means) - min(means)) / float(np.mean(means))}
    strip = {side: float(lum[:, cols][inner[:, cols]].mean())
             for side, cols in (("left", slice(centre - 4, centre - 1)), ("right", slice(centre + 1, centre + 4)))}
    result["hard"].update(faces=faces, face_ratio=faces["left"]["mean"] / faces["right"]["mean"],
                          edge_ratio=strip["left"] / strip["right"])
    return result


def centre_step(rgb: np.ndarray, alpha: np.ndarray) -> float:
    """Brightness left of the centre column over the brightness right of it (the hard edge)."""
    inner, centre = eroded(alpha > 0.99, 2), rgb.shape[1] // 2
    lum = luminance(rgb)
    left, right = (lum[:, cols][inner[:, cols]].mean() for cols in (slice(centre - 4, centre - 1),
                                                                     slice(centre + 1, centre + 4)))
    return float(left / right)


def glass_correlation(with_glass: np.ndarray, without: np.ndarray) -> float:
    """Normalised correlation of the backdrop seen through the slab's middle with the backdrop."""
    cy, cx = H // 2, W // 2
    window = (slice(cy - 14, cy + 14), slice(cx - 36, cx + 36))
    a, b = luminance(with_glass)[window], luminance(without)[window]
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def verify(root: Path) -> dict:
    from maya import cmds
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt

    import cycles_render
    import silica_maya as silica

    install = cycles_render.find_install()
    if install is None:
        print("SKIP Cycles mesh normals: silica-cycles-render is not built")
        return {}
    oiiotool = silica._find_tool("oiiotool")
    assert oiiotool, "oiiotool not found"
    cam = build_scene(cmds, oiiotool, root)
    g = silica.ensure_globals_node()
    for attr, value in (("aovAlbedo", False), ("aovNormal", False), ("aovDepth", False), ("aovCryptomatte", False),
                        ("exportLightGroups", False), ("enableDenoise", False), ("adaptiveSampling", False)):
        cmds.setAttr(f"{g}.{attr}", value)

    def render(name: str, *, keep_usd: bool = False) -> dict:
        out = root / "cycles" / name / "shot.exr"
        cycles_render.render_cycles_exr(str(out), width=W, height=H, spp=CYCLES_SPP, camera=cam, keep_exr=True,
                                        export_aovs=False, export_light_groups=False, denoise_png=False,
                                        image_format="exr", adaptive=False, keep_usd=keep_usd)
        return {"rgb": read(oiiotool, out, "R,G,B"), "alpha": read(oiiotool, out, "A"),
                "state": dict(silica._LAST_RENDER_STATE)}

    frames = {"cycles": render("objects", keep_usd=True)}
    found = {engine: measure(frame) for engine, frame in frames.items()}
    result = {engine: {name: {k: v for k, v in m.items() if k != "profile"} for name, m in obj.items()}
              for engine, obj in found.items()}
    for engine, m in found.items():
        hard, smooth, soft = m["hard"], m["smooth"], m["soft"]
        for side, face in hard["faces"].items():
            assert face["spread"] < 0.06, (f"{engine}: the hard cube's {side} face is not flat", hard)
        assert hard["face_ratio"] > 1.8, (f"{engine}: the hard cube's faces are not lit differently", hard)
        assert hard["edge_ratio"] > 0.8 * hard["face_ratio"], (f"{engine}: no step at the hard edge", hard)
        assert smooth["area"] < 0.85 * hard["area"], (f"{engine}: the smooth-preview cube is not subdivided", m)
        assert smooth["step"] < 0.12 and soft["step"] < 0.12, (f"{engine}: a smooth surface has a step", m)
    # A Lambertian cube's face ratio follows the dot products of the key direction
    # and the two hard normals. The angular steps and silhouette are checked above.
    from maya.api import OpenMaya as om

    selection = om.MSelectionList()
    selection.add("Sun")
    sun = -om.MVector(0, 0, -1) * selection.getDagPath(0).inclusiveMatrix()
    cosine = sorted(max(0.0, (om.MVector(x, 0, z).normal() * sun.normal()))
                    for x, z in ((-1, 1), (1, 1)))
    assert cosine[0] > 0
    expected = cosine[1] / cosine[0]
    assert abs(found["cycles"]["hard"]["face_ratio"] / expected - 1.0) < 0.2, (expected, result)
    for name in ("smooth", "soft"):
        profile_values = found["cycles"][name]["profile"]
        assert np.isfinite(profile_values).sum() > 20 and np.nanmax(profile_values) > np.nanmin(profile_values)

    # The exported stage.
    stage = Usd.Stage.Open(frames["cycles"]["state"]["cycles"]["usd"])
    meshes = {}
    for name in ("Hard", "Smooth", "Soft"):
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"/{name}"))
        level = UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar(cycles_render.SUBDIVISION_LEVEL_PRIMVAR)
        normals = mesh.GetNormalsAttr()
        meshes[name] = {"scheme": str(mesh.GetSubdivisionSchemeAttr().Get()),
                        "normals": len(normals.Get() or []) if normals.HasAuthoredValue() else 0,
                        "interpolation": str(mesh.GetNormalsInterpolation()) if normals.HasAuthoredValue() else None,
                        "level": level.Get() if level else None,
                        "corners": len(mesh.GetFaceVertexIndicesAttr().Get())}
    del stage
    result["stage"] = meshes
    for name in ("Hard", "Soft"):
        m = meshes[name]
        assert m["scheme"] == "none" and m["interpolation"] == "faceVarying" and m["normals"] == m["corners"], meshes
        assert m["level"] is None, meshes
    assert meshes["Smooth"] == {**meshes["Smooth"], "scheme": "catmullClark", "normals": 0, "level": 2}, meshes

    # Other USD writers: per-face (uniform) normals, and indexed face-varying primvars:normals (the
    # shared values plus one index per corner). The hard cube rewritten either way renders like
    # Maya's face-varying normals.
    def uniform(mesh, corners, firsts):
        mesh.GetNormalsAttr().Set([corners[int(i)] for i in firsts])
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.uniform)

    def indexed(mesh, corners, firsts):
        values = sorted({tuple(n) for n in corners})
        mesh.GetPrim().RemoveProperty("normals")
        primvar = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
            "normals", Sdf.ValueTypeNames.Normal3fArray, UsdGeom.Tokens.faceVarying)
        primvar.Set([Gf.Vec3f(*v) for v in values])
        primvar.SetIndices(Vt.IntArray([values.index(tuple(n)) for n in corners]))

    cy = found["cycles"]  # the exported normals' frame: the reference for the rewritten normals
    result["other_normals"] = {}
    for label, rewrite in (("uniform", uniform), ("indexed_primvar", indexed)):
        workspace = TemporaryDirectory(dir=root)
        try:
            _cmd, env, meta = cycles_render.prepare_cycles_job(
                str(Path(workspace.name) / "variant.exr"), width=W, height=H, spp=CYCLES_SPP, camera=cam,
                adaptive=False, denoise_png=False, export_aovs=False, export_light_groups=False, warn_once=True,
                keep_usd=True)
            stage = Usd.Stage.Open(meta["usd"])
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Hard"))
            corners, counts = mesh.GetNormalsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get()
            rewrite(mesh, corners, np.cumsum([0, *counts[:-1]]))
            stage.GetRootLayer().Save()
            del stage, mesh
            out = Path(workspace.name) / "variant_out.exr"
            subprocess.run(cycles_render.command_for(meta, exr=out), env=env, check=True, capture_output=True)
            found = measure({"rgb": read(oiiotool, out, "R,G,B"), "alpha": read(oiiotool, out, "A")})["hard"]
        finally:
            workspace.cleanup()
        result["other_normals"][label] = {k: v for k, v in found.items() if k != "profile"}
        for side in ("left", "right"):
            face, ref = found["faces"][side], cy["hard"]["faces"][side]
            assert face["spread"] < 0.06 and abs(face["mean"] / ref["mean"] - 1.0) < 0.02, (label, side, found)

    # A smooth-preview mesh with holes (polyHole) subdivides while keeping its holeIndices.
    holed = cmds.polyCube(name="Holed")[0]
    cmds.setAttr("HoledShape.displaySmoothMesh", 2)
    cmds.polyHole(f"{holed}.f[1]", assignHole=True)
    try:
        usd = root / "holed.usda"
        report = cycles_render.export_stage(cmds, usd, camera=cam, width=8, height=8, spp=1)
        stage = Usd.Stage.Open(str(usd))
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Holed"))
        holed_state = {"holes": list(mesh.GetHoleIndicesAttr().Get() or []),
                       "scheme": str(mesh.GetSubdivisionSchemeAttr().Get()),
                       "normals": len(mesh.GetNormalsAttr().Get() or []),
                       "warnings": report["warnings"].get("meshes", []), "subdivided": report["subdivided_meshes"]}
        del stage, mesh
    finally:
        cmds.delete(holed)
    result["holed"] = holed_state
    assert holed_state["holes"] == [1] and holed_state["scheme"] == "catmullClark" and holed_state["normals"] == 0, holed_state
    assert holed_state["warnings"] == [], holed_state
    assert holed_state["subdivided"] == 2, holed_state  # both Smooth and Holed subdivide

    # The thin glass slab: flat glass shows the backdrop as it is.
    for node in ("Hard", "Smooth", "Soft"):
        cmds.setAttr(f"{node}.visibility", False)
    cmds.setAttr("Backdrop.visibility", True)
    backdrop = {"cycles": render("backdrop")}
    cmds.setAttr("Glass.visibility", True)
    slab = {"cycles": render("glass")}
    result["glass_correlation"] = corr = {e: glass_correlation(slab[e]["rgb"], backdrop[e]["rgb"]) for e in slab}
    assert min(corr.values()) > 0.9, ("the thin glass slab distorts the backdrop", corr)
    for node in ("Glass", "Backdrop"):
        cmds.setAttr(f"{node}.visibility", False)
    for node in ("Hard", "Smooth", "Soft"):
        cmds.setAttr(f"{node}.visibility", True)

    # Serve mode (Auto-IPR): normals and subdivision changed in place match per-process renders.
    from cycles_preview import CyclesPreviewSession

    session = CyclesPreviewSession()
    served = {}
    steps = (
        ("baseline", lambda: None),
        ("softened", lambda: cmds.polySoftEdge("Hard", angle=180)),  # only the normals change
        ("smooth_preview", lambda: cmds.setAttr("HardShape.displaySmoothMesh", 2)),
        ("smooth_level_1", lambda: cmds.setAttr("HardShape.smoothLevel", 1)),
        ("preview_off", lambda: cmds.setAttr("HardShape.displaySmoothMesh", 0)),
    )
    try:
        for step, (label, edit) in enumerate(steps):
            edit()
            workspace = TemporaryDirectory(dir=root)
            cmd, env, meta = cycles_render.prepare_cycles_job(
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
                assert diff < 1e-4 * max(1.0, float(b.max())), (label, diff)
                alpha = read(oiiotool, kept, "A")
                served[label] = {"max_diff_vs_single": diff, "area": float((alpha > 0.5).sum()),
                                 "centre_step": centre_step(a, alpha)}
            finally:
                Path(meta["usd"]).unlink(missing_ok=True)
                workspace.cleanup()
    finally:
        session.close()
    # The served images changed with the edits: softened, the hard edge is gone; subdivided, the cube
    # covers less of the image.
    assert served["baseline"]["centre_step"] > 2.0 and served["softened"]["centre_step"] < 1.3, served
    assert served["smooth_preview"]["area"] < served["softened"]["area"] - 20, served
    assert served["smooth_level_1"]["area"] != served["smooth_preview"]["area"], served
    assert abs(served["preview_off"]["area"] - served["softened"]["area"]) <= 3, served
    result["serve"] = served
    return result


if __name__ == "__main__":
    import maya.standalone

    args = sys.argv[1:]
    keep = Path(args[args.index("--keep") + 1]).resolve() if "--keep" in args else None
    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-cycles-normals-") as tmp:
        root = keep or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MAYA_APP_DIR", str(Path(tmp) / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            found = verify(root)
            if found:
                print("PASS Cycles mesh normals " + json.dumps(found, default=str))
        finally:
            maya.standalone.uninitialize()
