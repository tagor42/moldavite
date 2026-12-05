"""mayapy: USD implicit surfaces in a proxy render in Moldavite's Cycles final frame.

hdCycles has no rprims for UsdGeom Sphere, Cube, Cone, Cylinder, Capsule or Plane; until 25 Nov 2026 the final-frame
driver (and the Cycles viewport) dropped them. The driver's chain now meshes them with
HdsiImplicitSurfaceSceneIndex, as Storm does; the viewport's silicaSceneIndex does the same (checked in the GUI by
tests/verify_release_gui.py). Each of the six types sits in its own column; every column must be covered.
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

W, H = 480, 160
KINDS = ("Sphere", "Cube", "Cone", "Cylinder", "Capsule", "Plane")


def write_stage(path: Path) -> None:
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.CreateNew(str(path))
    stage.SetMetadata("metersPerUnit", 0.01)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    for index, kind in enumerate(KINDS):
        prim = getattr(UsdGeom, kind).Define(stage, f"/World/{kind.lower()}")
        if kind == "Cube":
            prim.CreateSizeAttr(0.9)
        elif kind == "Plane":
            prim.CreateWidthAttr(0.9)
            prim.CreateLengthAttr(0.9)  # axis Z (default): faces the camera
        else:
            prim.CreateRadiusAttr(0.45)
            if kind in ("Cone", "Cylinder", "Capsule"):
                prim.CreateHeightAttr(0.6)
        prim.CreateDisplayColorAttr([Gf.Vec3f(0.8, 0.1, 0.1)])
        UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(-3.75 + 1.5 * index, 0, 0))
    stage.GetRootLayer().Save()


def verify(root: Path) -> dict:
    from maya import cmds
    import silica_maya as silica

    cmds.loadPlugin("mayaUsdPlugin", quiet=True)
    asset = root / "implicit.usda"
    write_stage(asset)
    proxy = cmds.createNode("mayaUsdProxyShape", name="ImplicitProxy")
    cmds.setAttr(f"{proxy}.filePath", str(asset), type="string")
    camera, _ = cmds.camera(name="ImplicitCam", focalLength=35, horizontalFilmAperture=1.417,
                            verticalFilmAperture=1.417 * H / W)
    cmds.setAttr(f"{camera}.translateZ", 10)
    cmds.directionalLight(name="Key", intensity=1.5)
    g = silica.ensure_globals_node()
    cmds.setAttr(f"{g}.transparentBackground", True)
    oiiotool = silica._find_tool("oiiotool")
    assert oiiotool
    exr = silica.render_frame(str(root / "implicit.exr"), width=W, height=H, spp=4, camera=camera, adaptive=False,
                              denoise_png=False, export_aovs=False, image_format="exr")
    covered = read(oiiotool, Path(exr), "A") > 0.5
    # Camera at z = 10, 35 mm lens on a 36 mm film: the half width at z = 0 is 10 * 18 / 35 units.
    half_width = 10 * 18 / 35
    result = {}
    for index, kind in enumerate(KINDS):
        x = -3.75 + 1.5 * index
        centre = int(round((x / half_width * 0.5 + 0.5) * W))
        window = covered[:, max(0, centre - 6):centre + 6]
        result[kind] = int(window.sum())
    assert all(count > 20 for count in result.values()), result
    return result


if __name__ == "__main__":
    import maya.standalone

    sys.path.insert(0, str(HERE.parent / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-implicit-") as tmp:
        os.environ.setdefault("MAYA_APP_DIR", str(Path(tmp) / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            found = verify(Path(tmp))
            print("PASS Cycles USD implicit surfaces " + json.dumps(found))
        finally:
            maya.standalone.uninitialize()
