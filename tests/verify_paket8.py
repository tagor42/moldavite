"""Check Cycles mesh emitters, IES spots, curve taper and the Frame Buffer/queue APIs."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


SAMPLE_IES = """IESNA:LM-63-2002
[TEST] Moldavite Test Spot IES
TILT=NONE
1 1000 1.0 5 1 1 2 0.1 0.1 0.1
1.0 1.0 10.0
0 20 40 60 90
0
1000 800 400 100 0
"""


def verify(root: Path) -> None:
    from maya import cmds
    import silica_maya as silica
    import silica_render_view as rv

    # 1. MeshLight (tavan neon/panel isigi)
    panel = cmds.polyPlane(name="NeonPanel", w=2.5, h=0.6, sx=1, sy=1)[0]
    cmds.move(0.0, 2.5, 0.0, panel)
    cmds.rotate(180, 0, 0, panel)
    cmds.select(panel, replace=True)
    ml_done = silica.make_selected_mesh_light(intensity=4.0, exposure=0.5, color=(1.0, 0.85, 0.7))
    assert len(ml_done) == 1

    # 2. SpotLight + IES profili
    ies_file = root / "test_downlight.ies"
    ies_file.write_text(SAMPLE_IES)
    spot = cmds.spotLight(name="IesSpot", coneAngle=65.0, intensity=3.0)
    spot_tr = cmds.listRelatives(spot, parent=True)[0]
    cmds.move(-2.0, 3.0, 1.0, spot_tr)
    cmds.rotate(-65, -20, 0, spot_tr)
    cmds.select(spot_tr, replace=True)
    ies_done = silica.assign_ies_profile(str(ies_file))
    assert len(ies_done) == 1

    # 3. NURBS curve taper
    crv = cmds.curve(
        name="GoldenHair",
        d=3,
        p=[(0.0, -1.0, 0.0), (0.2, 0.0, 0.0), (-0.1, 1.0, 0.0), (0.3, 2.0, 0.0)],
    )
    crv_sh = cmds.listRelatives(crv, shapes=True, fullPath=True)[0]
    cmds.addAttr(crv_sh, longName="silicaCurveRadius", attributeType="double", defaultValue=0.16)
    cmds.addAttr(crv_sh, longName="silicaRenderCurve", attributeType="bool", defaultValue=True)
    cmds.addAttr(crv_sh, longName="silicaCurveTaper", attributeType="double", defaultValue=0.25)
    # Zemin
    floor = cmds.polyPlane(name="Floor", w=10, h=10, sx=1, sy=1)[0]
    cmds.move(0, -1.2, 0, floor)

    cam, _ = cmds.camera(name="P8Cam")
    cmds.setAttr(f"{cam}.translateZ", 9.0)
    cmds.setAttr(f"{cam}.translateY", 0.8)

    out_exr = root / "paket8_test.exr"
    silica.render_frame(
        str(out_exr),
        width=320,
        height=180,
        spp=4,
        camera=cam,
        denoise_png=False,
        adaptive=False,
        keep_scene=True,
        exec_mode=os.environ.get("SILICA_TEST_EXEC_MODE", "metal"),
    )
    assert out_exr.exists() and out_exr.stat().st_size > 0, "Paket 8 EXR cikmadi"

    from pxr import Usd, UsdGeom, UsdShade

    stage = Usd.Stage.Open(str(out_exr.with_suffix(".cycles.usd")))
    emitter, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath("/NeonPanel")).ComputeBoundMaterial()
    assert emitter.GetSurfaceOutput("cycles").HasConnectedSource()
    spots = [p for p in stage.Traverse() if p.HasAttribute("inputs:shaping:ies:file")]
    assert any(Path(p.GetAttribute("inputs:shaping:ies:file").Get().path).name == ies_file.name for p in spots)
    strand, = (UsdGeom.BasisCurves(p) for p in stage.Traverse() if p.IsA(UsdGeom.BasisCurves))
    widths = strand.GetWidthsAttr().Get()
    assert len(widths) == 13 and abs(widths[0] - 0.32) < 1e-5 and abs(widths[-1] - 0.08) < 1e-5, widths
    # 4. Auto-IPR ve Queue Monitor siniflari mevcut mu
    assert hasattr(rv.SilicaFrameBuffer, "_on_auto_ipr_toggled")
    assert hasattr(rv, "SilicaQueueMonitor") and hasattr(rv, "show_queue_monitor")
    print("PASS Paket 8 (MeshLight, IES profile, Curve Taper, Auto-IPR & QueueMonitor OK)")


if __name__ == "__main__":
    import maya.standalone

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-paket8-") as tmp:
        os.environ["MAYA_APP_DIR"] = str(Path(tmp) / "prefs")
        maya.standalone.initialize(name="python")
        try:
            verify(Path(tmp))
        finally:
            maya.standalone.uninitialize()
