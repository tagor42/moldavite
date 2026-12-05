"""Check Cycles texture color roles, ray visibility, cameras, Bezier curves and depth previews."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def _write_png(path: Path, rgb: np.ndarray, ffmpeg: str) -> Path:
    h, w, _ = rgb.shape
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-i", "pipe:0", str(path)],
        input=rgb.astype(np.uint8).tobytes(),
        check=True,
    )
    return path


def verify(root: Path) -> None:
    from maya import cmds
    import silica_maya as silica

    ffmpeg = silica._find_tool("ffmpeg")
    assert ffmpeg

    # 1. sRGB Albedo + colorCorrect ara dugumu + Raw Roughness
    albedo_png = _write_png(root / "albedo_srgb.png", np.full((64, 64, 3), [180, 90, 40], dtype=np.uint8), ffmpeg)
    rough_png = _write_png(root / "rough_raw.png", np.full((64, 64, 3), [128, 128, 128], dtype=np.uint8), ffmpeg)

    cube1 = cmds.polyCube(name="CcCube", w=1.5, h=1.5, d=1.5)[0]
    cmds.move(-2.0, 0.0, 0.0, cube1)
    sh1 = cmds.shadingNode("openPBRSurface", asShader=True, name="CcMat")
    sg1 = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="CcSG")
    cmds.connectAttr(f"{sh1}.outColor", f"{sg1}.surfaceShader", force=True)
    cmds.sets(cube1, e=True, forceElement=sg1)

    f_alb = cmds.shadingNode("file", asTexture=True, name="AlbFile")
    cmds.setAttr(f"{f_alb}.fileTextureName", str(albedo_png), type="string")
    cmds.setAttr(f"{f_alb}.colorSpace", "sRGB", type="string")
    cc = cmds.shadingNode("gammaCorrect", asUtility=True, name="AlbCC")
    cmds.setAttr(f"{cc}.gamma", 1.35, 1.35, 1.35, type="double3")
    cmds.connectAttr(f"{f_alb}.outColor", f"{cc}.value", force=True)
    cmds.connectAttr(f"{cc}.outValue", f"{sh1}.baseColor", force=True)

    f_rgh = cmds.shadingNode("file", asTexture=True, name="RghFile")
    cmds.setAttr(f"{f_rgh}.fileTextureName", str(rough_png), type="string")
    cmds.setAttr(f"{f_rgh}.colorSpace", "Raw", type="string")
    cmds.connectAttr(f"{f_rgh}.outAlpha", f"{sh1}.specularRoughness", force=True)

    # 2. Render Stats bayraklari (kamerada gizli, golge atmayan yansima nesnesi)
    cube2 = cmds.polyCube(name="StatsCube", w=1.2, h=1.2, d=1.2)[0]
    cmds.move(1.5, 0.0, 0.0, cube2)
    c2_sh = cmds.listRelatives(cube2, shapes=True, fullPath=True)[0]
    cmds.setAttr(f"{c2_sh}.primaryVisibility", False)
    cmds.setAttr(f"{c2_sh}.castsShadows", False)
    cmds.setAttr(f"{c2_sh}.visibleInReflections", False)

    # 3. Independent curve prims
    for i in range(3):
        strand = cmds.curve(
            name=f"Strand_{i}",
            d=3,
            p=[(i * 0.4, -1.0, 0.0), (i * 0.4 + 0.1, 0.0, 0.0), (i * 0.4, 1.0, 0.0), (i * 0.4 + 0.1, 2.0, 0.0)],
        )
        cmds.addAttr(cmds.listRelatives(strand, shapes=True, fullPath=True)[0], longName="silicaRenderCurve",
                     attributeType="bool", defaultValue=True)
    # EP egrisi: 3 span, esit olmayan knot'lar (eski uniform B-spline yolu bu egriyi yanlis ciziyordu)
    strand_eps = [(1.4, -1.1, 0.2), (1.6, -0.2, 0.3), (1.3, 0.7, 0.2), (1.5, 1.9, 0.1)]
    ep_curve = cmds.curve(name="Strand_ep", ep=strand_eps)
    cmds.addAttr(cmds.listRelatives(ep_curve, shapes=True, fullPath=True)[0], longName="silicaRenderCurve",
                 attributeType="bool", defaultValue=True)

    # 4. Kamera filmOffset (lens-shift)
    cam, cam_sh = cmds.camera(name="ShiftCam")
    cmds.setAttr(f"{cam}.translateZ", 9.0)
    cmds.setAttr(f"{cam_sh}.horizontalFilmOffset", 0.2)
    cmds.setAttr(f"{cam_sh}.verticalFilmOffset", -0.15)
    cmds.directionalLight(name="KeyLight", intensity=2.0)

    g = silica.ensure_globals_node()
    cmds.setAttr(f"{g}.aovAlbedo", False)
    cmds.setAttr(f"{g}.aovNormal", False)
    cmds.setAttr(f"{g}.aovDepth", True)
    cmds.setAttr(f"{g}.aovCryptomatte", False)

    out_exr = root / "paket10_test.exr"
    silica.render_frame(
        str(out_exr),
        width=320,
        height=180,
        spp=4,
        camera=cam,
        denoise_png=False,
        export_aovs=True,
        keep_scene=True,
        exec_mode=os.environ.get("SILICA_TEST_EXEC_MODE", "metal"),
    )
    assert out_exr.exists() and out_exr.stat().st_size > 0
    from pxr import Usd, UsdGeom
    import cycles_render

    stage = Usd.Stage.Open(str(out_exr.with_suffix(".cycles.usd")))
    import cycles_materials

    material = cycles_materials.read_material(cmds, sh1)
    albedo = material.textures["base_color"]
    roughness = material.textures["roughness"]
    # gammaCorrect is a native Cycles graph since texture networks batch B: no image path, no bypass warning.
    assert albedo.path == "" and albedo.signal is not None, albedo
    assert Path(roughness.path) == rough_png and roughness.colorspace == cycles_materials.DATA, roughness
    assert not any("bypasses gammaCorrect" in warning for warning in material.warnings), material.warnings
    meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    for ray in ("camera", "shadow", "glossy"):
        assert any(p.GetAttribute("primvars:" + cycles_render.VISIBILITY_PRIMVAR.format(ray)).Get() is False
                   for p in meshes), ray
    camera = stage.GetPrimAtPath(silica._LAST_RENDER_STATE["cycles"]["camera"])
    assert all(camera.GetAttribute(a).Get() for a in ("horizontalApertureOffset", "verticalApertureOffset"))
    curves = [UsdGeom.BasisCurves(p) for p in stage.Traverse() if p.IsA(UsdGeom.BasisCurves)]
    counts = sorted(int(n) for c in curves for n in c.GetCurveVertexCountsAttr().Get())
    assert counts == [13, 13, 13, 37], counts
    assert all(c.GetTypeAttr().Get() == "linear" for c in curves)
    # Bezier spans meet at each interpolated edit point.
    joins = [p for c in curves for p in c.GetPointsAttr().Get()[::12]]
    assert all(any(sum((a - b) ** 2 for a, b in zip(p, ep)) < 1e-8 for p in joins) for ep in strand_eps)

    depth_png = root / "aovs" / "paket10_test.depth.png"
    assert depth_png.exists() and depth_png.stat().st_size > 0, "Otomatik normalize Z-Depth PNG uretilmedi"

    # 5. Ortografik kamera kontrolu
    ocam, ocam_sh = cmds.camera(name="OrthoCam")
    cmds.setAttr(f"{ocam}.translateZ", 10.0)
    cmds.setAttr(f"{ocam_sh}.orthographic", True)
    cmds.setAttr(f"{ocam_sh}.orthographicWidth", 8.0)
    ortho_exr = root / "paket10_ortho.exr"
    silica.render_frame(str(ortho_exr), width=160, height=90, spp=1, camera=ocam, denoise_png=False, export_aovs=False, keep_scene=True)
    ortho_stage = Usd.Stage.Open(str(ortho_exr.with_suffix(".cycles.usd")))
    assert ortho_exr.is_file()
    assert any(UsdGeom.Camera(p).GetProjectionAttr().Get() == "orthographic"
               for p in ortho_stage.Traverse() if p.IsA(UsdGeom.Camera))

    print("PASS Paket 10 (sRGB/Raw, file texture, Render Stats, Lens-Shift/Ortho, Bezier curves, Auto-Depth & Alpha OK)")


if __name__ == "__main__":
    import maya.standalone

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-paket10-") as tmp:
        os.environ["MAYA_APP_DIR"] = str(Path(tmp) / "prefs")
        maya.standalone.initialize(name="python")
        try:
            verify(Path(tmp))
        finally:
            maya.standalone.uninitialize()
