"""Render a masked layered shader and check both colors in the Cycles display image."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "maya_scripts"))

import maya.standalone

maya.standalone.initialize(name="python")

from maya import cmds
import silica_maya as silica
import silica_pipeline as pipeline


def verify(tmp: Path) -> None:
    cmds.file(new=True, force=True)
    cam_tr, cam_sh = cmds.camera(name="LayerChkCam")
    cmds.setAttr(f"{cam_tr}.translate", 0.0, 0.0, 3.2)
    cmds.setAttr(f"{cam_sh}.renderable", 1)

    plane = cmds.polyPlane(name="MaskedPlane", width=2.4, height=2.4, sx=1, sy=1)[0]
    cmds.setAttr(f"{plane}.rotateX", 90.0)

    # Top layer = Red, Base layer = Blue, Mask = procedural checker connected to transparency
    top_mat = cmds.shadingNode("openPBRSurface", asShader=True, name="TopRedMat")
    cmds.setAttr(f"{top_mat}.baseColor", 0.95, 0.05, 0.05, type="double3")
    cmds.setAttr(f"{top_mat}.specularRoughness", 0.5)

    base_mat = cmds.shadingNode("openPBRSurface", asShader=True, name="BaseBlueMat")
    cmds.setAttr(f"{base_mat}.baseColor", 0.05, 0.1, 0.95, type="double3")
    cmds.setAttr(f"{base_mat}.specularRoughness", 0.5)

    checker = cmds.shadingNode("checker", asTexture=True, name="LayerMaskChecker")
    cmds.setAttr(f"{checker}.color1", 0.0, 0.0, 0.0, type="double3")
    cmds.setAttr(f"{checker}.color2", 1.0, 1.0, 1.0, type="double3")

    lshader = cmds.shadingNode("layeredShader", asShader=True, name="MaskedLayeredMat")
    cmds.connectAttr(f"{top_mat}.outColor", f"{lshader}.inputs[0].color", force=True)
    cmds.connectAttr(f"{checker}.outColor", f"{lshader}.inputs[0].transparency", force=True)
    cmds.connectAttr(f"{base_mat}.outColor", f"{lshader}.inputs[1].color", force=True)
    cmds.setAttr(f"{lshader}.inputs[1].transparency", 0.0, 0.0, 0.0, type="double3")

    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="MaskedLayeredSG")
    cmds.connectAttr(f"{lshader}.outColor", f"{sg}.surfaceShader", force=True)
    cmds.sets(plane, edit=True, forceElement=sg)

    light = cmds.directionalLight(name="FrontLight", intensity=2.2)
    l_tr = cmds.listRelatives(light, parent=True)[0]
    cmds.setAttr(f"{l_tr}.rotate", 0.0, 0.0, 0.0)

    # Render masked layeredShader with Cycles and verify both Red and Blue tiles exist in output PNG
    exr1 = tmp / "masked_layer.exr"
    silica.render_frame(
        output_exr=str(exr1), width=256, height=256, spp=4, camera=cam_sh,
        denoise_png=False, write_preview=True, export_aovs=False, image_format="png", keep_exr=True,
    )
    png1 = exr1.with_suffix(".png")
    assert exr1.is_file() and png1.is_file()
    ffmpeg = silica._find_tool("ffmpeg")
    raw = pipeline._load_rgb_bytes(png1, 128, ffmpeg)
    assert raw is not None
    red_px = sum(1 for i in range(0, len(raw), 3) if raw[i] > 140 and raw[i] > raw[i + 2] * 1.8)
    blue_px = sum(1 for i in range(0, len(raw), 3) if raw[i + 2] > 140 and raw[i + 2] > raw[i] * 1.8)
    assert red_px > 500 and blue_px > 500, f"Expected both red and blue masked tiles (red={red_px}, blue={blue_px})"

    print(f"PASS Cycles masked layers ({red_px} red, {blue_px} blue pixels)")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="silica_layer_ckpt_") as d:
        verify(Path(d))
    maya.standalone.uninitialize()
