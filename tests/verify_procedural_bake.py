"""Verify that a cold Maya ramp and a checker bake identically on the first two passes."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

# The suite invokes this file with runpy.run_path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))


def verify(root):
    from maya import cmds

    import cycles_textures

    cmds.file(new=True, force=True)
    shader = cmds.shadingNode("phong", asShader=True)
    ramp = cmds.shadingNode("ramp", asTexture=True)
    cmds.setAttr(f"{ramp}.type", 0)  # V ramp
    cmds.setAttr(f"{ramp}.interpolation", 1)  # Linear
    cmds.setAttr(f"{ramp}.alphaIsLuminance", True)
    for index in cmds.getAttr(f"{ramp}.colorEntryList", multiIndices=True) or []:
        if index not in (0, 1):
            cmds.removeMultiInstance(f"{ramp}.colorEntryList[{index}]")
    for index in (0, 1):
        entry = f"{ramp}.colorEntryList[{index}]"
        cmds.setAttr(f"{entry}.position", index)
        cmds.setAttr(f"{entry}.color", index, index, index, type="double3")
    cmds.connectAttr(f"{ramp}.outAlpha", f"{shader}.reflectivity")
    checker = cmds.shadingNode("checker", asTexture=True)
    cmds.connectAttr(f"{checker}.outColor", f"{shader}.color")

    def bake(cache):
        outputs = []
        # Separate caches make both passes encode the actual samples.
        with patch.dict(os.environ, SILICA_TEXTURE_CACHE_DIR=str(cache)):
            for attr, source in (("reflectivity", f"{ramp}.outAlpha"), ("color", f"{checker}.outColor")):
                trace = {}
                result = cycles_textures._find_connected_tex_info(
                    shader, attr, is_data=attr == "reflectivity", diagnostics=trace,
                )
                assert result is not None and trace.get("baked") == source, (attr, trace)
                path = Path(result["path"])
                assert path.parent == cache, path
                outputs.append(path)
        return outputs

    size = 64
    with patch.object(cycles_textures, "_PROCEDURAL_BAKE_RES", size):
        first, second = bake(root / "first"), bake(root / "second")
    for label, a, b in zip(("ramp", "checker"), first, second):
        assert a.read_bytes() == b.read_bytes(), f"{label} changed between the first and second bake"

    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    pixels = subprocess.check_output([
        ffmpeg, "-v", "error", "-i", str(first[0]), "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    assert len(pixels) == size * size * 3, len(pixels)
    reds = set(pixels[::3])
    assert len(reds) > 2 and min(reds) < 32 and max(reds) > 223, sorted(reds)
    print("PASS cold ramp gradient and byte-identical ramp and checker bakes")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="silica-procedural-bake-") as directory:
        root = Path(directory)
        with patch.dict(os.environ, MAYA_APP_DIR=str(root / "prefs")):
            import maya.standalone

            maya.standalone.initialize(name="python")
            try:
                verify(root)
            finally:
                maya.standalone.uninitialize()
