"""Paket 11 canli mayapy + Cycles dogrulama testi.

Dogrulanan ozellikler:
1. Studio Presetleri (urun_studyosu / mimari_ic_mekan / hizli_animasyon) + JSON Preset Kaydet/Yukle
2. Light Groups (assign_light_group -> label + LPE Light AOV EXR uretimi: lg_key.exr, lg_rim.exr)
3. Sistem Tanilama (run_system_diagnostics) & Gecici Doku Onbellek Temizleme (clear_baked_cache)
4. Maya Batch CLI rendererDesc/silicaRenderer.xml dogrulamasi
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory



def verify(root: Path) -> None:
    from maya import cmds
    import cycles_render
    import silica_maya as silica
    from silica_render_view import _RenderWorker

    # 1. XML Renderer Description kontrolu
    xml_path = silica.PROJECT_DIR / "rendererDesc" / "silicaRenderer.xml"
    assert xml_path.is_file(), "silicaRenderer.xml eksik"
    ET.parse(xml_path)

    # 2. Studio Preset + JSON Preset round-trip
    cfg_u = silica.apply_studio_preset("urun_studyosu")
    assert cfg_u["spp"] == 16 and cfg_u["postfx"]["enabled"] is True
    preset_json = root / "my_studio.json"
    silica.save_settings_preset(str(preset_json))
    assert preset_json.is_file()
    silica.apply_studio_preset("hizli_animasyon")
    assert silica.read_render_settings()["spp"] == 4
    cfg_restored = silica.load_settings_preset(str(preset_json))
    assert cfg_restored["spp"] == 16

    # 3. Light Groups (key + rim) -> LPE AOV EXR uretimi
    cmds.polySphere(name="HeroSphere", radius=1.2)
    l1 = cmds.directionalLight(name="KeyL", intensity=2.0)
    cmds.select(l1, replace=True)
    silica.assign_light_group("key")
    l2 = cmds.pointLight(name="RimL", intensity=3.0)
    l2_tr = cmds.listRelatives(l2, parent=True)[0]
    cmds.move(-3, 2, -2, l2_tr)
    cmds.select(l2_tr, replace=True)
    silica.assign_light_group("rim")

    mesh = cmds.polyPlane(name="FillMesh", width=2, height=2)[0]
    cmds.move(0, 3, 1, mesh)
    cmds.select(mesh, replace=True)
    silica.make_selected_mesh_light()
    silica.assign_light_group("fill")

    cam, _ = cmds.camera(name="P11Cam")
    cmds.setAttr(f"{cam}.translateZ", 7.0)

    g = silica.ensure_globals_node()
    cmds.setAttr(f"{g}.exportLightGroups", True)
    out_exr = root / "paket11_lg.exr"
    silica.render_frame(
        str(out_exr),
        width=256,
        height=144,
        spp=4,
        camera=cam,
        denoise_png=False,
        export_aovs=False,
        exec_mode=os.environ.get("SILICA_TEST_EXEC_MODE", "metal"),
    )
    assert set(silica._LAST_RENDER_STATE["light_group_paths"]) == {"fill", "key", "rim"}
    for path in silica._LAST_RENDER_STATE["light_group_paths"].values():
        assert Path(path).stat().st_size > 0, path

    cmds.setAttr(f"{g}.multilayerExr", True)
    sequence_args = dict(output_dir=str(root), start_frame=1, end_frame=1, camera=cam, width=160, height=90,
                         spp=4, denoise=False, export_aovs=False, make_video=False, image_format="exr")

    def background_render():
        info = silica.submit_background_sequence(**sequence_args, name="group_queue")
        status_path = Path(info["status_path"])
        for _ in range(150):
            status = json.loads(status_path.read_text())
            if status["state"] in ("completed", "error", "cancelled"):
                assert status["state"] == "completed", status
                return
            time.sleep(0.1)
        raise AssertionError(f"Queue timed out: {info['log_path']}")

    result = silica.render_sequence(**sequence_args, name="group_sync")
    assert result["frames_rendered_now"] == 1
    background_render()
    stems = ["group_sync.0001", "group_queue.0001"]
    if cycles_render.find_install() is not None:
        _, env, meta = cycles_render.prepare_cycles_job(
            str(root / "group_buffer.0001.exr"), camera=cam, width=160, height=90,
            spp=4, denoise_png=False, export_aovs=False, image_format="exr",
        )
        worker = _RenderWorker(env, meta)
        errors, states = [], []
        worker.failed.connect(errors.append)
        worker.finished_ok.connect(states.append)
        worker.run()
        assert states and not errors and set(states[0]["light_group_paths"]) == {"fill", "key", "rim"}, errors
        stems.append("group_buffer.0001")
    else:
        print("SKIP Frame Buffer: silica-cycles-render is not built")

    for stem in stems:
        for group in ("fill", "key", "rim"):
            assert (root / "aovs" / f"{stem}.lg_{group}.exr").stat().st_size > 0
        multilayer = root / f"{stem}.multilayer.exr"
        inspected = subprocess.check_output([silica._find_tool("oiiotool"), "--info", "-v", "-a", str(multilayer)], text=True)
        assert all(f"lg_{group}" in inspected for group in ("fill", "key", "rim")), inspected

    beauty = root / "group_queue.0001.exr"
    before = beauty.stat().st_mtime_ns
    (root / "group_queue.0001.multilayer.exr").unlink()
    background_render()
    assert beauty.stat().st_mtime_ns == before
    assert (root / "group_queue.0001.multilayer.exr").stat().st_size > 0
    missing = root / "aovs/group_queue.0001.lg_rim.exr"
    missing.unlink()
    background_render()
    assert missing.stat().st_size > 0 and beauty.stat().st_mtime_ns != before

    # 4. Diagnostics + Cache Clear
    diag = silica.run_system_diagnostics()
    assert len(diag) >= 8
    silica.clear_baked_cache()
    print(f"PASS Paket 11 (Presets/JSON, LPE Light Groups key+rim EXR, Diagnostics={len(diag)} checks, Batch XML OK)")


if __name__ == "__main__":
    import maya.standalone

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-paket11-") as tmp:
        os.environ["MAYA_APP_DIR"] = str(Path(tmp) / "prefs")
        maya.standalone.initialize(name="python")
        try:
            verify(Path(tmp))
        finally:
            maya.standalone.uninitialize()
