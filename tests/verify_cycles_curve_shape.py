"""Cycles export keeps Maya's curve shape (mayapy): the BasisCurves points MayaUSD + cycles_render author
for a NURBS curve lie on the curve Maya evaluates (MFnNurbsCurve.getPointAtParam), and the widths follow
maya_scene.curve_radii_at. No Cycles build is needed, only MayaUSD.

  mayapy tests/verify_cycles_curve_shape.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[1]
TOLERANCE = 2e-3  # world units; the S-bend CVs sit ~0.1 off the curve, so CV-through-keys would fail by 30x


def verify(root: Path) -> None:
    import maya.api.OpenMaya as om2
    from maya import cmds
    from pxr import Usd, UsdGeom

    import cycles_render
    import maya_scene

    cmds.file(new=True, force=True)
    cmds.polyCube(name="Dummy")
    cam, _ = cmds.camera(name="Cam")
    cmds.move(0, 0, 8, cam)
    specs = {
        "S": dict(degree=3, point=[(0, -1, 0), (0.1, -0.3, 0), (-0.1, 0.3, 0.1), (0, 0.9, 0.2)]),
        "Long": dict(degree=3, point=[(0, 0, 0), (1, 2, 0), (2, -1, 1), (3, 1, 0), (4, 0, 2), (5, 2, 1)]),
        "Line": dict(degree=1, point=[(0, 0, 0), (1, 1, 0), (2, 0, 0)]),
    }
    shapes = {}
    for name, kw in specs.items():
        tr = cmds.curve(name=name, **kw)
        # Standalone curves render only when asked (as in Arnold).
        cmds.addAttr(cmds.listRelatives(tr, shapes=True, fullPath=True)[0], longName="silicaRenderCurve",
                     attributeType="bool", defaultValue=True)
        cmds.move(1.0, 0.5, 0.0, tr, relative=True)
        cmds.rotate(0, 30, 0, tr)
        shapes[name] = cmds.listRelatives(tr, shapes=True, fullPath=True)[0]
    usd_path = root / "curves.usda"
    cycles_render.export_stage(cmds, usd_path, camera=cam, width=64, height=36, spp=1)
    stage = Usd.Stage.Open(str(usd_path))
    for name, shape in shapes.items():
        prim = stage.GetPrimAtPath(cycles_render._usd_path_of(cmds, shape))
        assert prim.IsA(UsdGeom.BasisCurves), f"{name}: {prim.GetTypeName()}"
        curves = UsdGeom.BasisCurves(prim)
        assert curves.GetTypeAttr().Get() == UsdGeom.Tokens.linear
        points, widths = curves.GetPointsAttr().Get(), curves.GetWidthsAttr().Get()
        counts = list(curves.GetCurveVertexCountsAttr().Get())
        assert counts == [len(points)] and len(widths) == len(points), (name, counts, len(points), len(widths))
        sel = om2.MSelectionList()
        sel.add(shape)
        fn = om2.MFnNurbsCurve(sel.getDagPath(0))
        lo, hi = fn.knotDomain
        # Each key must lie on Maya's curve: distance to the evaluated polyline of the curve.
        dense = [fn.getPointAtParam(lo + (hi - lo) * i / 4000, om2.MSpace.kObject) for i in range(4001)]
        worst = 0.0
        for p in points:
            worst = max(worst, min((p[0] - q.x) ** 2 + (p[1] - q.y) ** 2 + (p[2] - q.z) ** 2 for q in dense) ** 0.5)
        assert worst < TOLERANCE, f"{name}: keys are up to {worst:.4f} off Maya's curve"
        expected = [2.0 * r for r in maya_scene.curve_radii_at(shape, shape.rsplit("|", 1)[0], [0.0, 1.0])]
        assert abs(widths[0] - expected[0]) < 1e-6 and abs(widths[-1] - expected[1]) < 1e-6, (widths[0], widths[-1])
        print(f"  {name}: {len(points)} keys, max distance to Maya's curve {worst:.5f}")
    print("PASS Cycles curve shape")


if __name__ == "__main__":
    import maya.standalone

    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-cycles-curves-") as tmp:
        os.environ.setdefault("MAYA_APP_DIR", str(Path(tmp) / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            verify(Path(tmp))
        finally:
            maya.standalone.uninitialize()
