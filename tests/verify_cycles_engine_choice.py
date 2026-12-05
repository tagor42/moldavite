"""Cycles as the render engine of the Frame Buffer, Auto-IPR, sequences and the background queue.

Builds the scene of verify_cycles_final_frame and checks:
- the engine setting: Cycles by default, set_render_engine / read_render_settings / render_frame;
- a Frame Buffer render (_RenderWorker on a cycles_render.prepare_cycles_job) writes the files
  render_cycles_exr writes, with the same beauty pixels, removes its stage and leaves no staging;
- the progressive preview and both Auto-IPR passes (1 spp, 4 spp + OIDN) come from Cycles at the
  target size and remove their workspace;
- a render region: inside it the pixels of the full frame, outside black and transparent;
- stopping a running Cycles render leaves no output and no stage;
- a two-frame Cycles sequence renders, a second run reuses both frames, a material edit re-renders;
- the background queue renders a Cycles job (stages exported in Maya, rendered by the worker
  process) to the same files;
- a pending Auto-IPR update starts when the previous render worker finishes;
- Clay Override and Direct Lighting Only reach Cycles; unsupported scene features are reported;
- without a camera or panel (batch, mayapy) Cycles uses the renderable camera;
- saved engine migration and the error when the Cycles build is missing.

Run with mayapy: mayapy tests/verify_cycles_engine_choice.py [--keep DIR]
"""

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import json
import os
import sys
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tests"))
from verify_cycles_final_frame import build_scene, check_denoised_exr, read  # noqa: E402

W, H, SPP = 320, 180, 16
REGION = (40, 30, 200, 120)


def files_under(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def run_worker(worker) -> dict:
    frames, previews, errors = [], [], []
    worker.finished_ok.connect(frames.append)
    worker.preview_ready.connect(previews.append)
    worker.failed.connect(errors.append)
    worker.run()
    assert len(frames) == 1 and not errors, errors
    return {"state": frames[0], "previews": previews}


def verify(root: Path) -> dict:
    from maya import cmds
    from PySide6 import QtCore

    import cycles_render
    import silica_maya as silica
    import silica_pipeline as pipeline
    from silica_render_view import _RenderWorker

    assert not cmds.objExists(silica.GLOBALS_NODE)
    assert silica.render_engine(ensure=False) == "cycles" and not cmds.objExists(silica.GLOBALS_NODE)
    g = silica.ensure_globals_node()
    assert cmds.getAttr(f"{g}.renderEngine") == 1
    # Open a scene written with the old enum value and check the migration happens once.
    old = root / "old_engine.ma"
    cmds.setAttr(f"{g}.renderEngine", 0)
    cmds.file(rename=str(old))
    cmds.file(save=True, type="mayaAscii", force=True)
    notice = StringIO()
    with redirect_stdout(notice):
        cmds.file(str(old), open=True, force=True)
        assert silica.render_engine() == "cycles"
        assert silica.set_render_engine("cycles") == "cycles"
    line = "[Moldavite] This scene was saved with MoonRay and now renders with Cycles."
    assert notice.getvalue().splitlines().count(line) == 1, notice.getvalue()
    assert cmds.getAttr(f"{g}.renderEngine") == 1
    try:
        silica.set_render_engine("moonray")
    except ValueError as exc:
        assert str(exc) == "MoonRay was removed. Moldavite renders with Cycles."
    else:
        raise AssertionError("The removed engine was accepted")

    try:
        silica.render_frame(engine="arnold")
    except ValueError as exc:
        assert str(exc) == "MoonRay was removed. Moldavite renders with Cycles."
    else:
        raise AssertionError("render_frame accepted an unsupported engine")

    missing = root / "no-cycles"
    missing.mkdir()
    with patch.dict(os.environ, SILICA_CYCLES_DIR=str(missing)):
        assert "not built: Moldavite cannot render" in silica._cycles_status_text()
        try:
            silica.render_frame(str(root / "missing.exr"))
        except RuntimeError as exc:
            assert str(exc) == (
                f"Moldavite cannot render: cycles_render.find_install did not find a usable Cycles build at "
                f"{missing / 'install-maya' / cycles_render.DRIVER}. "
                "Set $SILICA_CYCLES_DIR to a Cycles build or build it with spike/cycles/build-cycles-maya.zsh."
            ), exc
        else:
            raise AssertionError("Render with no Cycles build succeeded")
    assert not (root / "missing.exr").exists()
    if cycles_render.find_install() is None:
        print("PASS engine migration and missing-build error. SKIP live renders: no Cycles build.")
        return {}
    cmds.file(new=True, force=True)
    oiiotool = silica._find_tool("oiiotool")
    cam = build_scene(cmds, silica, root)
    g = silica.ensure_globals_node()
    for attr, value in (("exportAovs", True), ("aovAlbedo", True), ("aovNormal", True), ("aovDepth", True),
                        ("aovCryptomatte", True), ("aovMotionvec", True), ("exportLightGroups", True),
                        ("enableDenoise", True), ("adaptiveSampling", False), ("enableMotionBlur", False)):
        cmds.setAttr(f"{g}.{attr}", value)
    result: dict = {}

    renderable = {c: cmds.getAttr(f"{c}.renderable") for c in cmds.ls(type="camera", long=True)}
    hero_shape = cmds.listRelatives(cam, shapes=True, type="camera", fullPath=True)[0]
    for shape in renderable:
        cmds.setAttr(f"{shape}.renderable", shape == hero_shape)
    resolved = silica.resolve_render_camera()
    assert resolved == cmds.ls(cam, long=True)[0], (resolved, cam)
    assert silica.single_frame_meta()[1]["camera"] == resolved

    # 2. render_frame follows the setting; the Frame Buffer worker writes the same frame.
    direct = root / "direct" / "shot.0001.exr"
    silica.render_frame(str(direct), width=W, height=H, spp=SPP, camera=cam, keep_exr=True)
    direct_state = dict(silica._LAST_RENDER_STATE)
    assert direct_state["engine"] == "cycles" and direct_state["mode"] == "metal", direct_state
    assert not direct_state["cycles"]["warnings"].get("aovs"), direct_state["cycles"]
    assert Path(direct_state["aov_exr_paths"]["motionvec"]).is_file(), direct_state
    assert Path(direct_state["aov_pngs"]["motionvec"]).is_file(), direct_state

    staged = root / "worker" / "shot.0001.exr"
    t = time.perf_counter()
    cmd, env, meta = cycles_render.prepare_cycles_job(str(staged), width=W, height=H, spp=SPP, camera=cam,
                                                      keep_exr=True)
    export_sec = time.perf_counter() - t
    assert meta["engine"] == "cycles" and Path(meta["usd"]).is_file() and "motionvec" in meta["aov_paths"]
    assert "--motion-pass" in cmd and "--shutter" not in cmd, cmd
    out = run_worker(_RenderWorker(env, meta, progressive=True, export_sec=export_sec))
    state = out["state"]
    result["frame_buffer_sec"] = state["elapsed_sec"]
    assert state["engine"] == "cycles" and state["cycles"]["device"] == "METAL", state
    assert Path(state["aov_exr_paths"]["motionvec"]).is_file(), state
    assert Path(state["aov_pngs"]["motionvec"]).is_file(), state
    assert out["previews"] and out["previews"][0]["engine"] == "cycles", "no progressive Cycles preview"
    assert not Path(meta["usd"]).exists(), "the Frame Buffer left its stage"
    assert not list(staged.parent.glob(".silica-view-*")), "staging directory left behind"
    direct_files, worker_files = files_under(direct.parent), files_under(staged.parent)
    assert direct_files == worker_files, (sorted(set(direct_files) ^ set(worker_files)))
    a, b = read(oiiotool, direct, "R,G,B"), read(oiiotool, staged, "R,G,B")
    result["worker_vs_direct_max_diff"] = float(np.abs(a - b).max())
    assert result["worker_vs_direct_max_diff"] < 1e-4, result
    for name, path in state["light_group_paths"].items():
        assert Path(path).is_file(), name
    assert Path(state["light_group_rest"]).is_file()
    assert state["denoised_exr"] == str(pipeline.denoised_exr_path(staged))
    check_denoised_exr(oiiotool, staged, Path(state["denoised_exr"]), 100)
    a, b = (read(oiiotool, Path(s["denoised_exr"]), "R,G,B") for s in (direct_state, state))
    # OIDN on Metal is not bit-reproducible across processes (CPU OIDN is, to 1e-6). Measured here
    # (25 Nov 2026, two runs): max 3.8e-3, mean 5-7e-5 apart.
    result["worker_vs_direct_denoised"] = {"max": float(np.abs(a - b).max()), "mean": float(np.abs(a - b).mean())}
    assert result["worker_vs_direct_denoised"]["max"] < 8e-3, result
    assert result["worker_vs_direct_denoised"]["mean"] < 2e-4, result

    # 3. Auto-IPR: the fast and the refine pass.
    ipr = {}
    for refine in (False, True):
        workspace = TemporaryDirectory(dir=root)
        t = time.perf_counter()
        _, env, meta = cycles_render.prepare_cycles_job(
            str(Path(workspace.name) / "preview.exr"), width=W, height=H, spp=4 if refine else 1, camera=cam,
            adaptive=False, denoise_png=False, export_aovs=False, export_light_groups=False,
        )
        export = time.perf_counter() - t
        frame = run_worker(_RenderWorker(env, meta, preview_workspace=workspace, export_sec=export,
                                         preview_spp_sqrt=2 if refine else 1, preview_denoise=refine))["state"]
        image = frame["preview_image"]
        assert frame["ipr_only"] and frame["engine"] == "cycles" and frame["spp"] == (4 if refine else 1), frame
        expected = (W, H) if frame["metalfx_upscaled"] else pipeline.preview_resolution(W, H)
        assert (image.width(), image.height()) == tuple(expected), ((image.width(), image.height()), expected)
        assert not Path(workspace.name).exists(), "the IPR workspace was left behind"
        ipr["refine" if refine else "fast"] = {"export_sec": round(export, 3),
                                                "render_sec": round(frame["render_sec"], 3),
                                                "total_sec": frame["elapsed_sec"]}
    result["ipr"] = ipr

    # 4. Render region.
    region_exr = root / "region" / "shot.0001.exr"
    cmd, env, meta = cycles_render.prepare_cycles_job(str(region_exr), width=W, height=H, spp=SPP, camera=cam,
                                                      keep_exr=True, region=REGION)
    assert "--region" in cmd
    run_worker(_RenderWorker(env, meta, progressive=False))
    full = read(oiiotool, staged, "R,G,B")
    part, alpha = read(oiiotool, region_exr, "R,G,B"), read(oiiotool, region_exr, "A")
    x0, y0, x1, y1 = REGION
    inside = np.zeros(part.shape[:2], bool)
    inside[y0:y1, x0:x1] = True
    diff = np.abs(part[inside] - full[inside]).max(axis=-1)
    # The same samples as the full frame; a few pixels differ in the last digits (GPU scheduling).
    result["region_inside"] = {"max_diff": float(diff.max()), "pixels_over_1e-5": float((diff > 1e-5).mean())}
    assert diff.max() < 1e-2 and (diff > 1e-5).mean() < 0.005, result
    assert float(np.abs(part[~inside]).max()) == 0.0 and float(alpha[~inside].max()) == 0.0

    # 5. Stop a running render.
    cancel_exr = root / "cancel" / "shot.0001.exr"
    _, env, meta = cycles_render.prepare_cycles_job(str(cancel_exr), width=960, height=540, spp=4096, camera=cam)
    worker = _RenderWorker(env, meta, progressive=False)
    stopped, done, errors = [], [], []
    direct = QtCore.Qt.DirectConnection  # emitted from the render thread; mayapy runs no event loop
    worker.cancelled.connect(lambda: stopped.append(True), direct)
    worker.finished_ok.connect(done.append, direct)
    worker.failed.connect(errors.append, direct)
    thread = threading.Thread(target=worker.run)
    thread.start()
    deadline = time.monotonic() + 20
    while worker._proc is None and time.monotonic() < deadline:
        time.sleep(0.02)
    time.sleep(0.5)
    worker.cancel()
    thread.join(30)
    assert not thread.is_alive() and stopped and not done and not errors, (stopped, done, errors)
    assert not cancel_exr.exists() and not Path(meta["usd"]).exists(), files_under(cancel_exr.parent)
    assert not list(cancel_exr.parent.glob(".silica-view-*"))

    # 6. A Cycles sequence in Maya, reused on the second run, re-rendered after an edit.
    seq = dict(output_dir=str(root / "seq"), name="cyc", start_frame=1, end_frame=2, width=160, height=90,
               spp=4, make_video=False, denoise=True, camera=cam, export_aovs=True, skip_existing=True,
               adaptive=False)
    first = silica.render_sequence(**seq)
    assert first["engine"] == "cycles" and first["frames_rendered_now"] == 2, first
    for frame in (1, 2):
        stem = f"cyc.{frame:04d}"
        for rel in (f"{stem}.exr", f"{stem}.png", f"aovs/{stem}.albedo.exr", f"aovs/{stem}.cryptomatte.exr",
                    f"aovs/{stem}.motionvec.exr", f"aovs/{stem}.lg_key.exr", f"aovs/{stem}.lightgroups_rest.exr"):
            assert (root / "seq" / rel).is_file(), rel
    assert not list((root / "seq").glob("*.cycles.usd")), "sequence stages left behind"
    second = silica.render_sequence(**seq)
    assert second["frames_skipped_resume"] == 2, ("an identical Cycles frame was rendered again", second)
    cmds.setAttr("HeroMtl.baseColor", 0.1, 0.3, 0.9, type="double3")
    third = silica.render_sequence(**seq)
    assert third["frames_rendered_now"] == 2, ("a material edit did not re-render", third)
    cmds.setAttr("HeroMtl.baseColor", 0.8, 0.25, 0.1, type="double3")
    try:
        silica.render_sequence(**{**seq, "engine": "renderman"})
    except ValueError:
        pass
    else:
        raise AssertionError("a sequence accepted an unknown engine")

    # 7. The background queue. A submit that fails while exporting leaves no stages behind.
    failing_dir = root / "queue_fail"
    export_frame = silica._export_sequence_frame

    def export_then_fail(job, frame, panel, camera):
        if frame == 2:
            raise RuntimeError("export failed on purpose")
        return export_frame(job, frame, panel, camera)

    silica._export_sequence_frame = export_then_fail
    try:
        silica.submit_background_sequence(output_dir=str(failing_dir), name="fail", start_frame=1, end_frame=2,
                                       width=64, height=36, spp=1, make_video=False, camera=cam)
    except RuntimeError:
        pass
    else:
        raise AssertionError("the failing export did not raise")
    finally:
        silica._export_sequence_frame = export_frame
    assert not list(failing_dir.glob("*.cycles.usd")), list(failing_dir.iterdir())
    queue_dir = root / "queue"
    info = silica.submit_background_sequence(output_dir=str(queue_dir), name="cycq", start_frame=1, end_frame=2,
                                          width=160, height=90, spp=4, make_video=False, camera=None,
                                          export_aovs=True, denoise=True)
    assert info["engine"] == "cycles" and info["frames_exported"] == 2, info
    job = json.loads(Path(info["job_path"]).read_text())
    assert job["engine"] == "cycles" and all(item.get("usd") for item in job["frames"]), job["frames"]
    assert all(item["camera_prim"] == "/" + cam for item in job["frames"]), [i["camera_prim"] for i in job["frames"]]
    assert "motionvec" in job["aov_names"], job["aov_names"]
    assert [item["time"] for item in job["frames"]] == [1.0, 2.0], job["frames"]
    status_path = Path(info["status_path"])
    deadline = time.monotonic() + 180
    status = {}
    while time.monotonic() < deadline:
        status = json.loads(status_path.read_text()) if status_path.is_file() else {}
        if status.get("state") in ("completed", "error", "cancelled"):
            break
        time.sleep(0.2)
    assert status.get("state") == "completed", (status, Path(info["log_path"]).read_text()[-2000:])
    for frame in (1, 2):
        stem = f"cycq.{frame:04d}"
        for rel in (f"{stem}.exr", f"{stem}.png", f"aovs/{stem}.depth.exr", f"aovs/{stem}.motionvec.exr",
                    f"aovs/{stem}.lg_sun.exr"):
            assert (queue_dir / rel).is_file(), rel
    assert not list(queue_dir.glob("*.cycles.usd")), "queue stages left behind"
    result["queue_sec"] = status.get("elapsed_sec")

    # 8. An Auto-IPR update arriving while the worker is finishing.
    result["pending_ipr"] = verify_pending_ipr()

    # 9. Clay Override and Direct Lighting Only reach Cycles; unsupported features are reported.
    cmds.setAttr(f"{g}.shadingMode", 2)
    # Per-face assignments (USD GeomSubsets) on the hero: clay must win on those faces too.
    faces = cmds.polyEvaluate("Hero", face=True)
    cmds.sets(f"Hero.f[1:{faces - 1}]", edit=True, forceElement="WallMtlSG")
    clay = root / "clay" / "shot.0001.exr"
    silica.render_frame(str(clay), width=W, height=H, spp=4, camera=cam, keep_exr=True, engine="cycles")
    albedo = read(oiiotool, Path(silica._LAST_RENDER_STATE["aov_exr_paths"]["albedo"]), "R,G,B")
    hero = albedo[H // 2, W // 2]
    result["clay_albedo"] = [round(float(v), 3) for v in hero]
    assert np.allclose(hero, 0.45, atol=0.03), hero
    cmds.sets("Hero", edit=True, forceElement="HeroMtlSG")
    cmds.setAttr(f"{g}.shadingMode", 1)
    cmds.setAttr(f"{g}.enableCheckpoint", True)
    cmds.setAttr(f"{g}.roughnessClamping", 0.2)
    cmd, _env, meta = cycles_render.prepare_cycles_job(str(root / "direct_only" / "shot.exr"), camera=cam,
                                                       width=64, height=36, spp=1)
    Path(meta["usd"]).unlink()
    assert cmd[cmd.index("--max-bounces") + 1] == "0", cmd
    cmds.setAttr(f"{g}.shadingMode", 0)
    # Settings Cycles ignores lost their controls with MoonRay: no per-render warning, only the migration line.
    assert "render settings" not in meta["cycles"]["warnings"], meta["cycles"]["warnings"]
    assert cycles_render.ignored_settings(cmds, g) == ["enableCheckpoint=True", "roughnessClamping=0.2"], \
        cycles_render.ignored_settings(cmds, g)
    cmds.setAttr(f"{g}.enableCheckpoint", False)
    cmds.setAttr(f"{g}.roughnessClamping", 0.0)

    def scene_warnings():
        _cmd, _env, meta = cycles_render.prepare_cycles_job(str(root / "features" / "shot.exr"), camera=cam,
                                                            width=64, height=36, spp=1)
        Path(meta["usd"]).unlink()
        return " | ".join(meta["cycles"]["warnings"].get("scene", []))

    assert scene_warnings() == ""
    volume = silica.create_vdb_volume(str(root / "smoke.vdb"))
    cmds.select(clear=True)
    catcher = silica.create_shadow_catcher()
    cmds.select("StdMtl", replace=True)
    silica.assign_mtlx_file(str(root / "look.mtlx"))
    found = scene_warnings()
    assert "OpenVDB" in found and "MaterialX" in found, found
    assert "shadow catcher" not in found, found  # Cycles renders it (verify_cycles_object_flags.py)
    cmds.delete(volume, catcher)
    cmds.deleteAttr("StdMtl.silicaMtlxFile")
    # A USD proxy renders from its saved file: unsaved edits are reported.
    from pxr import Usd, UsdGeom

    asset = root / "asset.usda"
    stage = Usd.Stage.CreateNew(str(asset))
    UsdGeom.Sphere.Define(stage, "/Asset/Ball")
    stage.GetRootLayer().Save()
    proxy = cmds.createNode("mayaUsdProxyShape", parent=cmds.createNode("transform", name="AssetProxy"))
    cmds.setAttr(f"{proxy}.filePath", str(asset), type="string")
    assert scene_warnings() == "", scene_warnings()
    import mayaUsd.ufe

    live = mayaUsd.ufe.getStage(cmds.ls(proxy, long=True)[0])
    UsdGeom.Cube.Define(live, "/Asset/Unsaved")
    assert "saved files" in scene_warnings()
    cmds.delete("AssetProxy")
    assert scene_warnings() == ""
    for shape, value in renderable.items():
        cmds.setAttr(f"{shape}.renderable", value)
    return result


def verify_pending_ipr() -> str:
    import silica_render_view as render_view

    # An IPR update that arrives while the previous worker thread is still finishing is kept and
    # rendered when the thread ends.
    class Worker:
        running = True

        def isRunning(self):
            return self.running

        def deleteLater(self):
            pass

    class Timer:
        started = []

        def start(self, ms):
            Timer.started.append(ms)

    class Ipr:
        _auto_ipr, _ipr_dirty, _ipr_timer, _worker = True, False, Timer(), Worker()
        _resume_pending_ipr = render_view.SilicaFrameBuffer._resume_pending_ipr

        def sender(self):
            return self._worker

    ipr = Ipr()
    render_view.SilicaFrameBuffer.start_async_render(ipr, ipr=True)
    assert ipr._ipr_dirty and not Timer.started
    ipr._worker.running = False
    render_view.SilicaFrameBuffer._on_worker_finished(ipr)
    assert ipr._worker is None and not ipr._ipr_dirty and Timer.started == [15], (ipr._ipr_dirty, Timer.started)
    return "ok"


if __name__ == "__main__":
    import maya.standalone

    args = sys.argv[1:]
    keep = Path(args[args.index("--keep") + 1]).resolve() if "--keep" in args else None
    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-cycles-engine-") as tmp:
        root = keep or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MAYA_APP_DIR", str(Path(tmp) / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            print(json.dumps(verify(root), indent=2))
        finally:
            maya.standalone.uninitialize()
