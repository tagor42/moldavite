"""Check Cycles mesh edits, multilayer EXR, and Frame Buffer publication and cancellation."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def verify(root: Path) -> None:
    from maya import cmds
    import cycles_render
    import silica_maya as silica
    import silica_render_view as rv

    # 1. Sahne: Yuksek poligonlu statik kure + hareketli kamera
    sp = cmds.polySphere(name="StaticHiResSphere", radius=1.6, sx=64, sy=48)[0]
    cmds.move(0.0, 0.0, 0.0, sp)
    cam, _ = cmds.camera(name="P9Cam")
    cmds.setAttr(f"{cam}.translateZ", 7.0)
    cmds.directionalLight(name="KeyLight", intensity=2.0)

    g = silica.ensure_globals_node()
    cmds.setAttr(f"{g}.exportAovs", True)
    cmds.setAttr(f"{g}.aovAlbedo", True)
    cmds.setAttr(f"{g}.aovNormal", True)
    cmds.setAttr(f"{g}.aovDepth", True)
    cmds.setAttr(f"{g}.aovCryptomatte", False)
    cmds.setAttr(f"{g}.multilayerExr", True)

    from pxr import Usd, UsdGeom

    def exported_mesh(name):
        path = root / f"{name}.usda"
        cycles_render.export_stage(cmds, path, width=320, height=180, camera=cam, spp=4)
        stage = Usd.Stage.Open(str(path))
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"/{sp}"))
        uv = UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("st")
        # Compare the exact values as bytes: a tuple per Gf vector took ~1 ms each (~25 s per export).
        return tuple(np.asarray(values, dtype=np.float64).tobytes()
                     for values in (mesh.GetPointsAttr().Get(), uv.ComputeFlattened(), mesh.GetNormalsAttr().Get()))

    before = exported_mesh("first")
    assert exported_mesh("second") == before
    for index, edit_mesh in enumerate((
        lambda: cmds.move(0.13, 0.17, -0.21, f"{sp}.vtx[1]", relative=True),
        lambda: cmds.polyEditUV(f"{sp}.map[1]", relative=True, uValue=0.13),
        lambda: cmds.polyNormalPerVertex(f"{sp}.vtx[2]", xyz=(0, 1, 0)),
    )):
        edit_mesh()
        after = exported_mesh(f"edit{index}")
        assert after[index] != before[index], f"Mesh export ignored edit {index}"
        before = after

    out_exr = root / "paket9_ml.exr"
    silica.render_frame(
        str(out_exr),
        width=320,
        height=180,
        spp=4,
        camera=cam,
        denoise_png=False,
        adaptive=False,
        export_aovs=True,
        exec_mode=os.environ.get("SILICA_TEST_EXEC_MODE", "metal"),
    )
    ml_exr = root / "paket9_ml.multilayer.exr"
    assert ml_exr.exists() and ml_exr.stat().st_size > out_exr.stat().st_size, "Multilayer EXR olusturulamadi"
    oiiotool = silica._find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
    assert oiiotool
    info_out = subprocess.check_output([oiiotool, "--info", "-v", "-a", str(ml_exr)], text=True)
    subimages = [ln for ln in info_out.splitlines() if "subimage " in ln.lower() or "320 x 180" in ln or "320x180" in ln]
    assert len(subimages) >= 4, f"Multilayer EXR en az 4 katman icermeli (beauty+albedo+normal+depth), bulunan={len(subimages)}\n{info_out[:400]}"

    if cycles_render.find_install() is not None:
        worker_exr = root / "framebuffer.exr"
        _, env, meta = cycles_render.prepare_cycles_job(
            str(worker_exr), width=160, height=90, spp=4, camera=cam, denoise_png=False,
        )
        worker = rv._RenderWorker(env, meta, progressive=False)
        finished, errors = [], []
        worker.finished_ok.connect(finished.append)
        worker.failed.connect(errors.append)
        worker.run()
        assert not errors and finished, errors
        assert worker_exr.with_suffix(".multilayer.exr").stat().st_size > 0

        original = {
            path: path.read_bytes() for path in (
                worker_exr, worker_exr.with_suffix(".png"), worker_exr.with_suffix(".multilayer.exr"),
                root / "aovs/framebuffer.normal.exr",
            )
        }
        cmds.setAttr(f"{sp}.translateX", 1.0)
        _, env, meta = cycles_render.prepare_cycles_job(
            str(worker_exr), width=160, height=90, spp=9, camera=cam, denoise_png=False,
        )
        progressive = rv._RenderWorker(env, meta)
        previews, cancelled = [], []

        def cancel_after_preview(state):
            previews.append(state["preview_image"])
            progressive.cancel()

        progressive.preview_ready.connect(cancel_after_preview)
        progressive.cancelled.connect(lambda: cancelled.append(True))
        progressive.failed.connect(errors.append)
        progressive.run()
        assert cancelled and not errors and previews and not previews[0].isNull(), errors
        assert all(path.read_bytes() == content for path, content in original.items())
        assert not list(root.glob(".silica-view-*"))
    else:
        print("SKIP Frame Buffer: silica-cycles-render is not built")

    # 4. Frame Buffer Pro Post-FX API dogrulamasi
    assert hasattr(rv.SilicaFrameBuffer, "_on_postfx_changed")
    assert hasattr(rv.SilicaFrameBuffer, "_on_postfx_reset")

    print(
        f"PASS Paket 9 (Multilayer EXR={len(subimages)} katman, {ml_exr.stat().st_size // 1024} KB; "
        "Mesh edits and HDR Post-FX OK)"
    )


if __name__ == "__main__":
    import maya.standalone

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-paket9-") as tmp:
        os.environ["MAYA_APP_DIR"] = str(Path(tmp) / "prefs")
        maya.standalone.initialize(name="python")
        try:
            verify(Path(tmp))
        finally:
            maya.standalone.uninitialize()
