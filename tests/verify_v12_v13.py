"""Canli Maya 2027 + Cycles v1.2/v1.3/v1.4 Entegrasyon Testi:
- Seffaf Arka Plan (RGBA PNG, color_type==6, arka plan alpha=0, obje alpha=255)
- Clay Override & Direct Lighting Only (No GI) modlari
- Gobo Spotlight + Bokeh kamera
- Lookdev Studio (Cyclorama + Chrome/Gray18 + 24-patch ColorChecker)
- set_dof_focus_to_selected() & run_scene_doctor()
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

def _read_png_color_type(png_path: Path) -> int:
    raw = png_path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Gecersiz PNG: {png_path}"
    return raw[25]


def run() -> None:
    from maya import cmds
    import silica_maya as silica
    from silica_library import create_light_rig

    cmds.file(new=True, force=True)
    g = silica.ensure_globals_node()

    with tempfile.TemporaryDirectory(prefix="silica-v12v13-") as tmpd:
        out_dir = Path(tmpd)
        cmds.workspace(str(out_dir), newWorkspace=True)
        cmds.workspace(str(out_dir), openWorkspace=True)

        # 1. Transparent Background (RGBA32 PNG) + Bokeh + Focus Picker
        sphere = cmds.polySphere(name="HeroSphere", radius=1.2, sx=24, sy=16)[0]
        cmds.setAttr(f"{sphere}.translate", 0.0, 1.2, 0.0, type="double3")
        gobo = silica.create_gobo_spotlight("window_blinds")
        assert cmds.objExists(gobo)
        rig = create_light_rig("three_point_product")
        assert len(cmds.listRelatives(rig, allDescendents=True, type="areaLight")) == 3

        cmds.select(sphere, replace=True)
        focus_info = silica.set_dof_focus_to_selected(f_stop=2.8)
        assert focus_info["focus_distance"] > 0.1, f"Focus distance hatasi: {focus_info}"
        cam_shape = "perspShape"
        if not cmds.attributeQuery("silicaBokeh", node=cam_shape, exists=True):
            cmds.addAttr(cam_shape, longName="silicaBokeh", attributeType="bool", defaultValue=True)
        cmds.setAttr(f"{cam_shape}.silicaBokeh", True)

        cmds.setAttr(f"{g}.transparentBackground", True)
        cmds.setAttr(f"{g}.shadingMode", 0)
        exr_rgba = out_dir / "rgba_test.exr"
        silica.render_frame(output_exr=str(exr_rgba), width=256, height=144, spp=4, denoise_png=True, write_preview=True)
        png_rgba = exr_rgba.with_suffix(".png")
        assert png_rgba.is_file() and png_rgba.stat().st_size > 1000, "RGBA PNG uretilmedi"
        ct = _read_png_color_type(png_rgba)
        assert ct == 6, f"RGBA PNG (color_type=6) bekleniyordu, gelen: {ct}"

        tool = silica._find_tool("oiiotool")
        assert tool
        from verify_cycles_final_frame import read

        alpha = read(tool, exr_rgba, "A")
        assert alpha.min() == 0.0 and alpha.max() == 1.0

        # 2. Clay Override + Direct Lighting Only (No GI)
        cmds.setAttr(f"{g}.transparentBackground", False)
        cmds.setAttr(f"{g}.shadingMode", 2)  # Clay Override
        exr_clay = out_dir / "clay_test.exr"
        silica.render_frame(output_exr=str(exr_clay), width=256, height=144, spp=4, denoise_png=True, write_preview=True)
        assert exr_clay.with_suffix(".png").is_file()

        cmds.setAttr(f"{g}.shadingMode", 1)  # Direct Only
        exr_direct = out_dir / "direct_test.exr"
        silica.render_frame(output_exr=str(exr_direct), width=256, height=144, spp=4, denoise_png=True, write_preview=True)
        assert exr_direct.with_suffix(".png").is_file()
        cmds.setAttr(f"{g}.shadingMode", 0)

        # 3. Lookdev Studio + Scene Doctor
        cmds.file(new=True, force=True)
        silica.ensure_globals_node()
        studio = silica.create_lookdev_studio()
        assert cmds.objExists(studio["group"])
        findings = silica.run_scene_doctor(auto_fix=True)
        assert len(findings) >= 4, f"Scene Doctor bulgulari eksik: {findings}"

        exr_lookdev = out_dir / "lookdev_test.exr"
        silica.render_frame(output_exr=str(exr_lookdev), width=256, height=144, spp=4,
                       denoise_png=True, write_preview=True)
        assert exr_lookdev.with_suffix(".png").is_file()
        print(
            f"PASS v1.2/v1.3/v1.4 (RGBA PNG color_type={ct}, Clay & Direct OK, "
            f"Gobo/Bokeh OK, Lookdev Studio & SceneDoctor={len(findings)} checks)"
        )


if __name__ == "__main__":
    import maya.standalone

    project = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(project / "maya_scripts"), str(Path(__file__).resolve().parent)]
    with tempfile.TemporaryDirectory(prefix="silica-v14-prefs-") as prefs:
        os.environ["MAYA_APP_DIR"] = prefs
        maya.standalone.initialize()
        try:
            run()
        finally:
            maya.standalone.uninitialize()
