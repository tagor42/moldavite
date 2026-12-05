"""Check saved MaterialX assignments, Cycles diagnostics and OCIO output settings in Maya."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "maya_scripts"))

import maya.standalone
maya.standalone.initialize(name="python")

from maya import cmds
import silica_maya as silica


def main() -> None:
    cmds.file(new=True, force=True)
    with tempfile.TemporaryDirectory(prefix="silica_p12_") as tmp:
        td = Path(tmp)

        # 1. MaterialX (.mtlx) + lambert uzerinde silicaMtlxFile
        mtlx = td / "gold.mtlx"
        mtlx.write_text(
            '<?xml version="1.0"?>\n'
            '<materialx version="1.38">\n'
            '  <open_pbr_surface name="gold" type="surfaceshader">\n'
            '    <input name="base_color" type="color3" value="0.95, 0.72, 0.25" />\n'
            '    <input name="base_metalness" type="float" value="0.95" />\n'
            '    <input name="specular_roughness" type="float" value="0.18" />\n'
            '  </open_pbr_surface>\n'
            '</materialx>\n',
            encoding="utf-8",
        )
        sph = cmds.polySphere(name="mtlxSphere", r=1.0)[0]
        sh = cmds.shadingNode("openPBRSurface", asShader=True, name="mtlxHolder")
        cmds.select(sh, replace=True)
        silica.assign_mtlx_file(str(mtlx))
        sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="mtlxSG")
        cmds.connectAttr(f"{sh}.outColor", f"{sg}.surfaceShader", force=True)
        cmds.sets(sph, edit=True, forceElement=sg)

        # 2. OCIO ayarlari
        g = silica.ensure_globals_node()
        cmds.setAttr(f"{g}.ocioConfigPath", "", type="string")
        cmds.setAttr(f"{g}.ocioDisplay", "sRGB", type="string")
        cmds.setAttr(f"{g}.ocioView", "ACES 1.0 - SDR Video", type="string")
        cfg = silica.read_render_settings()
        assert cfg["ocio_display"] == "sRGB", cfg
        assert cfg["ocio_view"] == "ACES 1.0 - SDR Video", cfg

        # 3. Cycles render
        cmds.directionalLight(name="sun", intensity=2.0)
        cam, _ = cmds.camera(name="P12Cam")
        cmds.setAttr(f"{cam}.translate", 0, 0, 6)
        exr = silica.render_frame(output_exr=str(td / "p12.exr"), width=256, height=192, spp=4, camera=cam, denoise_png=True)
        warnings = str(silica._LAST_RENDER_STATE["cycles"]["warnings"])
        assert "silicaMtlxFile" in warnings and "MaterialX" in warnings, warnings
        assert exr.is_file() and exr.stat().st_size > 1000
        assert exr.with_suffix(".png").is_file()
        print("PASS: Paket 12 (MaterialX + OCIO + Cycles) dogrulandi.")


if __name__ == "__main__":
    main()
