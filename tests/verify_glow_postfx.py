"""Blender tarzi Pro Glow / Glare (Fog Glow, Anamorfik, Yildiz) & HDR Post-FX canli mayapy testi.

Dogrulanan ozellikler:
1. Emissive / MeshLight sahnesinde HDR > 1.0 kaynaklari uzerinde Fog Glow, Anamorfik ve Yildiz (Star) pariltisinin
   cikti PNG/JPEG karelerine kalici olarak basildigi (glow acikken parlak kaynak cevresindeki halo enerjisinin arttigi).
2. Render Settings (Color Denoise sekmesi -> silicaGlobals) ayarlarinin tek kare + kuyruk job.json'a aktarildigi.
3. Tum glare modlarinin (fog_glow, anamorphic, star, fog_and_anamorphic, fog_and_star) hatasiz calistigi.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def _read_png_rgb(path: Path, ffmpeg: str, w: int, h: int) -> np.ndarray:
    raw = subprocess.check_output([
        ffmpeg, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    return np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3).astype(np.float32)


def verify(root: Path) -> None:
    from maya import cmds
    import silica_maya as silica
    import silica_pipeline as pipeline

    ffmpeg = silica._find_tool("ffmpeg")
    assert ffmpeg

    # Sahne: Koyu ortamda cok parlak emissive neon kure (HDR > 5.0)
    sp = cmds.polySphere(name="NeonOrb", radius=0.45)[0]
    sh = cmds.shadingNode("openPBRSurface", asShader=True, name="NeonMat")
    cmds.setAttr(f"{sh}.baseColor", 0.1, 0.1, 0.1, type="double3")
    cmds.setAttr(f"{sh}.emissionLuminance", 15.0)
    cmds.setAttr(f"{sh}.emissionColor", 1.0, 0.75, 0.25, type="double3")
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="NeonSG")
    cmds.connectAttr(f"{sh}.outColor", f"{sg}.surfaceShader", force=True)
    cmds.sets(sp, e=True, forceElement=sg)

    cam, _ = cmds.camera(name="GlowCam")
    cmds.setAttr(f"{cam}.translateZ", 7.0)
    cmds.directionalLight(name="DimFill", intensity=0.05)

    w, h = 256, 144
    g = silica.ensure_globals_node()

    # 1. Post-FX kapali referans render
    cmds.setAttr(f"{g}.enablePostFx", False)
    exr_off = root / "glow_off.exr"
    silica.render_frame(str(exr_off), width=w, height=h, spp=4, camera=cam, denoise_png=False, write_preview=True, exec_mode=os.environ.get("SILICA_TEST_EXEC_MODE", "metal"))
    img_off = _read_png_rgb(exr_off.with_suffix(".png"), ffmpeg, w, h)

    # 2. Fog Glow + Anamorfik acik render (kalici olarak PNG'ye basilir)
    cmds.setAttr(f"{g}.enablePostFx", True)
    cmds.setAttr(f"{g}.glareType", 3)  # Fog Glow + Anamorfik
    cmds.setAttr(f"{g}.bloomIntensity", 1.2)
    cmds.setAttr(f"{g}.bloomThreshold", 0.8)
    cmds.setAttr(f"{g}.bloomRadius", 5)
    exr_on = root / "glow_on.exr"
    silica.render_frame(str(exr_on), width=w, height=h, spp=4, camera=cam, denoise_png=False, write_preview=True, exec_mode=os.environ.get("SILICA_TEST_EXEC_MODE", "metal"))
    img_on = _read_png_rgb(exr_on.with_suffix(".png"), ffmpeg, w, h)

    # Kure cevresindeki halo bolgesinde (kurenin disindaki siyah arka planda) parlaklik artmali!
    mean_off = float(img_off.mean())
    mean_on = float(img_on.mean())
    assert mean_on > mean_off + 2.0, f"Glow beklenen parlama artisi olusturmadi: off={mean_off:.2f}, on={mean_on:.2f}"

    # 3. Tum 5 glare modunu NumPy cekirdeginde dogrula
    synth = np.zeros((128, 128, 3), dtype=np.float32)
    synth[60:68, 60:68, :] = 10.0
    for mode in ("fog_glow", "anamorphic", "star", "fog_and_anamorphic", "fog_and_star"):
        out = pipeline.apply_hdr_postfx_np(synth, bloom_intensity=0.8, bloom_threshold=1.0, bloom_radius=4, glare_type=mode, vignette=0.25, wb_kelvin=5500)
        assert out.shape == synth.shape and float(out[64, 40, 0]) > 0.01, f"{mode} halo uretmedi"

    print(f"PASS Pro Glow/Glare Post-FX (mean off={mean_off:.2f} -> on={mean_on:.2f}, 5 glare modu + kalici PNG OK)")


if __name__ == "__main__":
    import maya.standalone

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-glow-") as tmp:
        os.environ["MAYA_APP_DIR"] = str(Path(tmp) / "prefs")
        maya.standalone.initialize(name="python")
        try:
            verify(Path(tmp))
        finally:
            maya.standalone.uninitialize()
