"""Check Cycles normal maps, opacity, animated texture baking and display conversion in Maya."""

from __future__ import annotations

import array
import os
import subprocess
import sys
import time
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
    assert ffmpeg, "ffmpeg bulunamadi"

    # 1. Bump height texture (dikey cizgiler) & Alpha cutout texture (ortasi beyaz, kenarlari siyah)
    yy, xx = np.mgrid[0:128, 0:128]
    bump_gray = ((np.sin(xx * 0.35) * 0.5 + 0.5) * 255.0).astype(np.uint8)
    bump_png = _write_png(root / "height_bump.png", np.repeat(bump_gray[:, :, None], 3, axis=2), ffmpeg)

    tangent_rgb = np.zeros((128, 128, 3), dtype=np.uint8)
    tangent_rgb[:, :, 0] = 128
    tangent_rgb[:, :, 1] = 128
    tangent_rgb[:, :, 2] = 255
    tangent_png = _write_png(root / "tangent_nrm.png", tangent_rgb, ffmpeg)

    dist = np.sqrt((xx - 64) ** 2 + (yy - 64) ** 2)
    mask = np.where(dist < 42, 255, 0).astype(np.uint8)
    alpha_png = _write_png(root / "cutout_alpha.png", np.repeat(mask[:, :, None], 3, axis=2), ffmpeg)

    # Sahne: 3 nesne (Bump, Tangent Normal + Opacity Cutout, Prosedurel Checker)
    p1 = cmds.polyPlane(name="BumpPlane", w=2.0, h=2.0, sx=2, sy=2)[0]
    cmds.move(-2.5, 0.0, 0.0, p1)
    cmds.rotate(90, 0, 0, p1)
    sh1 = cmds.shadingNode("openPBRSurface", asShader=True, name="BumpMat")
    sg1 = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="BumpSG")
    cmds.connectAttr(f"{sh1}.outColor", f"{sg1}.surfaceShader", force=True)
    cmds.sets(p1, e=True, forceElement=sg1)
    bnode1 = cmds.shadingNode("bump2d", asUtility=True, name="Bump2dHeight")
    cmds.setAttr(f"{bnode1}.bumpInterp", 0)  # 0 = Bump (Height)
    cmds.setAttr(f"{bnode1}.bumpDepth", 1.2)
    f_bump = cmds.shadingNode("file", asTexture=True, name="BumpFile")
    cmds.setAttr(f"{f_bump}.fileTextureName", str(bump_png), type="string")
    cmds.connectAttr(f"{f_bump}.outAlpha", f"{bnode1}.bumpValue", force=True)
    cmds.connectAttr(f"{bnode1}.outNormal", f"{sh1}.normalCamera", force=True)

    p2 = cmds.polyPlane(name="CutoutPlane", w=2.0, h=2.0, sx=2, sy=2)[0]
    cmds.move(0.0, 0.0, 0.0, p2)
    cmds.rotate(90, 0, 0, p2)
    sh2 = cmds.shadingNode("openPBRSurface", asShader=True, name="CutoutMat")
    cmds.setAttr(f"{sh2}.baseColor", 0.2, 0.8, 0.3, type="double3")
    sg2 = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="CutoutSG")
    cmds.connectAttr(f"{sh2}.outColor", f"{sg2}.surfaceShader", force=True)
    cmds.sets(p2, e=True, forceElement=sg2)
    f_op = cmds.shadingNode("file", asTexture=True, name="OpacityFile")
    cmds.setAttr(f"{f_op}.fileTextureName", str(alpha_png), type="string")
    cmds.connectAttr(f"{f_op}.outAlpha", f"{sh2}.geometryOpacity", force=True)
    bnode2 = cmds.shadingNode("bump2d", asUtility=True, name="Bump2dTangent")
    cmds.setAttr(f"{bnode2}.bumpInterp", 1)  # 1 = Tangent Space Normal
    f_tan = cmds.shadingNode("file", asTexture=True, name="TangentFile")
    cmds.setAttr(f"{f_tan}.fileTextureName", str(tangent_png), type="string")
    cmds.connectAttr(f"{f_tan}.outAlpha", f"{bnode2}.bumpValue", force=True)
    cmds.connectAttr(f"{bnode2}.outNormal", f"{sh2}.normalCamera", force=True)

    p3 = cmds.polyPlane(name="ProcPlane", w=2.0, h=2.0, sx=2, sy=2)[0]
    cmds.move(2.5, 0.0, 0.0, p3)
    cmds.rotate(90, 0, 0, p3)
    sh3 = cmds.shadingNode("openPBRSurface", asShader=True, name="ProcMat")
    sg3 = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="ProcSG")
    cmds.connectAttr(f"{sh3}.outColor", f"{sg3}.surfaceShader", force=True)
    cmds.sets(p3, e=True, forceElement=sg3)
    chk = cmds.shadingNode("checker", asTexture=True, name="ProcChecker")
    cmds.connectAttr(f"{chk}.outColor", f"{sh3}.baseColor", force=True)
    cmds.setKeyframe(chk, attribute="color1R", time=1, value=0.1)
    cmds.setKeyframe(chk, attribute="color1R", time=2, value=0.9)
    import cycles_materials
    import cycles_textures

    cmds.currentTime(1, edit=True)
    texture1 = Path(cycles_textures._bake_procedural_plug(f"{chk}.outColor", "resume-test", 64) or "")
    original_pixels = texture1.read_bytes()
    original_mtime = texture1.stat().st_mtime_ns
    cmds.currentTime(2, edit=True)
    texture2 = Path(cycles_textures._bake_procedural_plug(f"{chk}.outColor", "resume-test", 64) or "")
    assert texture2 != texture1 and texture2.read_bytes() != original_pixels
    assert texture1.read_bytes() == original_pixels
    cmds.currentTime(1, edit=True)
    assert cycles_textures._bake_procedural_plug(f"{chk}.outColor", "resume-test", 64) == str(texture1)
    assert texture1.stat().st_mtime_ns == original_mtime

    cam, _ = cmds.camera(name="P7Cam")
    cmds.setAttr(f"{cam}.translateZ", 11.0)
    cmds.directionalLight(name="KeyLight", intensity=2.0)

    cmds.currentTime(1, edit=True)
    out_exr = root / "paket7_test.exr"
    silica.render_frame(
        str(out_exr),
        width=320,
        height=180,
        spp=4,
        camera=cam,
        denoise_png=False,
        adaptive=False,
        exec_mode=os.environ.get("SILICA_TEST_EXEC_MODE", "metal"),
    )
    assert out_exr.exists() and out_exr.stat().st_size > 0, "EXR cikmadi"

    bump = cycles_materials.read_material(cmds, sh1)
    cutout = cycles_materials.read_material(cmds, sh2)
    # A height bump2d is a native Cycles bump node (cycles_graph_procedural), no converted normal map.
    signal = bump.normal_map.signal if bump.normal_map else None
    assert signal and signal.node.id == "cycles:bump" and abs(dict(signal.node.inputs)["distance"] - 1.2) < 1e-6, bump
    assert cutout.normal_map and Path(cutout.normal_map.path).name == tangent_png.name, cutout
    assert Path(cutout.textures["alpha"].path).name == alpha_png.name, cutout
    procedural = cycles_materials.read_material(cmds, sh3)
    # The keyed checker is a native Cycles graph now; the bake check above still covers the cache.
    checker = procedural.textures["base_color"].signal
    assert checker is not None and procedural.animated_graph, procedural
    # Animated procedural plugs cache each distinct evaluated value.
    # 5. NumPy HDR tonemap hiz testi (1280x720)
    w, h = 1280, 720
    arr = np.linspace(0.0, 4.0, w * h * 3, dtype=np.float32)
    hdr_buf = array.array("f")
    hdr_buf.frombytes(arr.tobytes())
    t0 = time.perf_counter()
    pixels = np.frombuffer(hdr_buf, dtype=np.float32).reshape(h, w, 3)[::-1]
    u8 = silica.pipeline.display_rgb8_np(pixels, tonemap="aces", exposure=0.65, gamma=2.2, postfx=None)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert u8.shape == (h, w, 3) and dt_ms < 250.0, f"NumPy HDR tonemap beklenenden yavas: {dt_ms:.1f} ms"

    print(f"PASS Paket 7 (Cycles normals, cutout, animated bake, NumPy HDR={dt_ms:.1f}ms @ 720p)")


if __name__ == "__main__":
    import maya.standalone

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-paket7-") as tmp:
        os.environ["MAYA_APP_DIR"] = str(Path(tmp) / "prefs")
        maya.standalone.initialize(name="python")
        try:
            verify(Path(tmp))
        finally:
            maya.standalone.uninitialize()
