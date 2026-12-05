"""Cycles Auto-IPR in a kept driver process (cycles_preview.CyclesPreviewSession: the driver's serve mode).

Builds the scene of verify_cycles_final_frame and runs the Frame Buffer's IPR passes through
_RenderWorker, with the kept process and with the per-process driver, and checks:
- the first update, material edits, camera moves and the refine pass come from one kept process;
  the edits update its scene in place; each displayed image is the per-process one; the kept
  process hands the beauty back as pixels (a PFM, no EXR) and the refine pass denoises them with
  the kept OIDN helper (silica_oidn), the per-process driver goes through the EXR and a fresh helper;
- the pixels path shows the EXR path's image to the 8-bit value: one render writes the beauty as
  a PFM and as an EXR, and the PFM's floats tonemapped (with the kept OIDN for 4 spp) give
  denoise_exr_to_png's image of the EXR (with the same Cycles OIDN library);
- the same requests sent straight to the session write the per-process EXRs (float rounding),
  also after a cancelled render and after a 4 spp request (the sample count shapes the pattern);
- Stop: worker.cancel() ends a long served pass in well under a second, nothing is written, the
  process stays and the next pass renders;
- a killed process is started again by the next pass; a changed texture and forget_scene()
  populate the scene anew, and the new texture shows;
- without a kept process the worker falls back to the per-process driver;
- the Frame Buffer forgets the kept scene when Maya's scene is replaced and ends the process when
  Auto-IPR goes off.
Records the latency of each pass with the per-process driver ("before") and the kept process
("after").

Run with mayapy: mayapy tests/verify_cycles_ipr_session.py [--json FILE] [--rounds N]
"""

from __future__ import annotations

import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tests"))
from verify_cycles_final_frame import build_scene, read  # noqa: E402

W, H = 320, 180


def image_array(image) -> np.ndarray:
    from PySide6 import QtGui

    rgb = image.convertToFormat(QtGui.QImage.Format_RGB888)
    data = np.frombuffer(bytes(rgb.constBits()), np.uint8, count=rgb.sizeInBytes())
    return data.reshape(rgb.height(), rgb.bytesPerLine())[:, : rgb.width() * 3].reshape(rgb.height(), rgb.width(), 3)


class Ipr:
    """The Frame Buffer's IPR passes: export (start_async_render), then _RenderWorker."""

    def __init__(self, root: Path, cam: str):
        self.root, self.cam = root, cam

    def job(self, session, *, refine=False, keep_usd=False, region=None):
        import cycles_render

        workspace = TemporaryDirectory(dir=self.root)
        t = time.perf_counter()
        cmd, env, meta = cycles_render.prepare_cycles_job(
            str(Path(workspace.name) / "preview.exr"), width=W, height=H, spp=4 if refine else 1, camera=self.cam,
            adaptive=False, denoise_png=False, export_aovs=False, export_light_groups=False, warn_once=True,
            keep_usd=keep_usd, usd_path=session.stage_path() if session is not None else None, region=region,
        )
        return workspace, cmd, env, meta, time.perf_counter() - t

    def worker(self, session, *, refine=False, spp_sqrt=None):
        from silica_render_view import _RenderWorker

        workspace, _, env, meta, export = self.job(session, refine=refine)
        worker = _RenderWorker(env, meta, preview_workspace=workspace, export_sec=export,
                               metalfx_upscale=False, preview_spp_sqrt=spp_sqrt or (2 if refine else 1),
                               preview_denoise=refine, cycles_session=session)
        return worker, workspace, meta

    def run(self, session, *, refine=False) -> dict:
        worker, workspace, meta = self.worker(session, refine=refine)
        frames, errors, stopped = [], [], []
        worker.finished_ok.connect(frames.append)
        worker.failed.connect(errors.append)
        worker.cancelled.connect(lambda: stopped.append(True))
        worker.run()
        assert len(frames) == 1 and not errors and not stopped, (errors, stopped)
        assert not Path(workspace.name).exists(), "the IPR workspace was left behind"
        assert not Path(meta["usd"]).exists(), "the IPR stage was left behind"
        state = frames[0]
        assert state["ipr_only"] and state["engine"] == "cycles", state
        state["pixels"] = image_array(state.pop("preview_image"))
        return state


def image_diff(a: dict, b: dict) -> tuple[int, float]:
    assert a["pixels"].shape == b["pixels"].shape
    diff = np.abs(a["pixels"].astype(int) - b["pixels"].astype(int))
    return int(diff.max()), float((diff > 0).mean())


def same_image(a: dict, b: dict, label: str, share: float = 0.001, levels: int = 1) -> None:
    # The EXRs differ by float rounding (below 1e-6): the 8-bit display images are the same but
    # for a level in a few values. OIDN (the refine pass) spreads that further (share).
    level, part = image_diff(a, b)
    assert level <= levels and part < share, (label, level, part)


def served_exr(ipr: Ipr, session, root: Path, name: str, *, spp=1, size=(W, H), event=None, region=None):
    """One request straight to the session and the same command per process: both EXRs."""
    import cycles_render

    workspace, _cmd, env, meta, _export = ipr.job(session, keep_usd=True, region=region)
    try:
        served, single = root / f"{name}.served.exr", root / f"{name}.single.exr"
        command = cycles_render.command_for(meta, exr=served, size=size, spp=spp, adaptive=False)
        reply = session.render(command, env, event or threading.Event(), assets=meta["cycles"]["assets"])
        assert reply is not None and reply.status == "ok", (name, reply, session.last_error, session.log_tail())
        single_cmd = cycles_render.command_for(meta, exr=single, size=size, spp=spp, adaptive=False)
        subprocess.run(single_cmd, env=env, check=True, capture_output=True)
        return reply, served, single
    finally:
        Path(meta["usd"]).unlink(missing_ok=True)
        workspace.cleanup()


def verify(root: Path, rounds: int) -> dict:
    from maya import cmds

    import cycles_render
    import silica_maya as silica
    from cycles_preview import CyclesPreviewSession
    from silica_oidn import library_for

    if cycles_render.find_install() is None:
        print("SKIP Cycles IPR session: silica-cycles-render is not built")
        return {}
    library = library_for()
    assert library is not None, "Cycles OIDN library is missing from the driver install"
    oiiotool = silica._find_tool("oiiotool")
    cam = build_scene(cmds, silica, root)
    silica.ensure_globals_node()
    silica.set_render_engine("cycles")
    ipr = Ipr(root, cam)
    result: dict = {"size": [W, H], "rounds": rounds}
    timings = {"before": {}, "after": {}}

    def record(which, kind, state):
        timings[which].setdefault(kind, []).append({
            "total_sec": state["elapsed_sec"], "export_sec": round(state["export_sec"], 4),
            "render_sec": round(state["render_sec"], 4), "image_sec": round(state["image_sec"], 4),
        })

    def edit(kind, i):
        if kind == "material":
            colors = ((0.1, 0.3, 0.9), (0.8, 0.25, 0.1))
            cmds.setAttr("HeroMtl.baseColor", *colors[i % 2], type="double3")
        else:
            cmds.move(0.6 if i % 2 == 0 else 0.0, 0.3 if i % 2 == 0 else 0.0, 8, cam, absolute=True)

    # MayaUSD loads with the first export: not part of any pass below.
    workspace, _cmd, _env, meta, _export = ipr.job(None)
    Path(meta["usd"]).unlink(missing_ok=True)
    workspace.cleanup()

    # 1. Latency and pixels: per process (before) and kept process (after), the same scene states.
    session = CyclesPreviewSession()
    pid = None
    try:
        for cold in range(2):  # the first update starts the process
            session.close()
            after = ipr.run(session)
            before = ipr.run(None)
            assert after["preview_backend"] == "session" and not after["preview_scene_reused"], after
            assert after["cycles_pixels"], after
            assert before["preview_backend"] == "cli" and not before["cycles_pixels"], before
            same_image(after, before, "first update")
            record("after", "first_update", after)
            record("before", "first_update", before)
        pid = session._process.pid
        for i in range(rounds):
            for kind in ("material", "camera"):
                edit(kind, i)
                after = ipr.run(session)
                before = ipr.run(None)
                assert after["preview_backend"] == "session" and after["preview_scene_reused"], (kind, after)
                assert after["cycles_pixels"], (kind, after)
                same_image(after, before, kind)
                record("after", kind + "_edit", after)
                record("before", kind + "_edit", before)
            after = ipr.run(session, refine=True)
            before = ipr.run(None, refine=True)
            assert after["preview_scene_reused"] and after["spp"] == 4, after
            assert after["cycles_pixels"] and after["preview_denoiser"] == "kept", after
            assert before["preview_denoiser"] == "helper", before
            result.setdefault("refine_image_diff", []).append({
                "served_vs_single": image_diff(after, before),
                "single_vs_single": image_diff(before, ipr.run(None, refine=True)),
            })
            # OIDN alone varies up to ~1% (refine_image_diff). With an ACEScg scene the display conversion to
            # Rec.709 runs in numpy for the served pixels and in oiiotool for the per-process still, so a few
            # denoised values land two levels apart (0.56 % of pixels, 28 Nov 2026).
            same_image(after, before, "refine", share=0.02, levels=2)
            record("after", "refine", after)
            record("before", "refine", before)
        assert session._process.pid == pid, "the IPR passes did not share one process"
        result["latency"] = {
            which: {kind: {"median_total_sec": round(statistics.median(r["total_sec"] for r in runs), 3),
                           "median_render_sec": round(statistics.median(r["render_sec"] for r in runs), 3),
                           "runs": runs}
                    for kind, runs in kinds.items()}
            for which, kinds in timings.items()
        }

        # 2. The driver's own output against the per-process driver, EXR to EXR.
        exr = {}
        for name, change, spp, region in (("base", None, 1, None), ("material", "material", 1, None),
                                          ("camera", "camera", 1, None), ("refine", None, 4, None),
                                          ("after_refine", None, 1, None), ("region", None, 1, (40, 30, 200, 120))):
            if change:
                edit(change, 0)
            reply, served, single = served_exr(ipr, session, root, name, spp=spp, region=region)
            diff = np.abs(read(oiiotool, served, "R,G,B") - read(oiiotool, single, "R,G,B")).max()
            exr[name] = {"max_diff": float(diff), "updated": reply.updated}
            assert diff < 1e-5, (name, float(diff))
            assert reply.updated, (name, reply)
        result["served_vs_single_exr"] = exr

        result["pixels_vs_exr_path"] = pixels_vs_exr_path(ipr, session, root)

        # A dead driver falls back to EXR conversion and still uses the session's OIDN helper.
        with patch.object(session, "render", return_value=None):
            fallback = ipr.run(session, refine=True)
            assert fallback["preview_backend"] == "cli" and fallback["preview_denoiser"] == "kept", fallback
            warning = StringIO()
            with patch.object(session.denoiser, "denoise", return_value=None), redirect_stdout(warning):
                for _ in range(2):
                    raw = ipr.run(session, refine=True)
                    assert raw["preview_denoiser"] is None, raw
            assert warning.getvalue().count("showing the raw render") == 1, warning.getvalue()

        # 3. Stop a long served pass (4096 spp).
        worker, workspace, meta = ipr.worker(session, spp_sqrt=64)
        stopped, done, errors = [], [], []
        direct = __import__("PySide6.QtCore", fromlist=["Qt"]).Qt.DirectConnection
        worker.cancelled.connect(lambda: stopped.append(True), direct)
        worker.finished_ok.connect(done.append, direct)
        worker.failed.connect(errors.append, direct)
        thread = threading.Thread(target=worker.run)
        thread.start()
        deadline = time.monotonic() + 20
        while session._current is None and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.3)
        assert thread.is_alive(), "the long pass ended before it could be stopped"
        t = time.perf_counter()
        worker.cancel()
        thread.join(10)
        result["stop_sec"] = round(time.perf_counter() - t, 3)
        assert not thread.is_alive() and stopped and not done and not errors, (stopped, done, errors)
        assert result["stop_sec"] < 1.0, result["stop_sec"]
        assert not Path(workspace.name).exists() and not Path(meta["usd"]).exists()
        assert session.running() and session._process.pid == pid, "Stop ended the kept process"
        after = ipr.run(session)
        assert after["preview_backend"] == "session" and after["preview_scene_reused"], after
        reply, served, single = served_exr(ipr, session, root, "after_stop")
        diff = float(np.abs(read(oiiotool, served, "R,G,B") - read(oiiotool, single, "R,G,B")).max())
        assert diff < 1e-5, diff
        result["after_stop_max_diff"] = diff

        # 4. A killed process is started again; a changed texture and forget_scene populate anew.
        os.kill(session._process.pid, signal.SIGKILL)
        session._process.wait(5)
        after = ipr.run(session)
        assert after["preview_backend"] == "session" and not after["preview_scene_reused"], after
        assert session._process.pid != pid
        reused = ipr.run(session)
        assert reused["preview_scene_reused"], reused
        time.sleep(0.01)
        subprocess.run([oiiotool, "--pattern", "checker:width=32:height=32:color1=0.2,0.9,0.3:color2=0.9,0.1,0.6",
                        "256x256", "3", "-d", "uint8", "-o", str(root / "checker.png")], check=True, capture_output=True)
        texture = ipr.run(session)
        assert not texture["preview_scene_reused"], "a changed texture updated the kept scene in place"
        assert np.abs(texture["pixels"].astype(int) - reused["pixels"].astype(int)).max() > 20, "the new texture does not show"
        same_image(texture, ipr.run(None), "changed texture")
        assert ipr.run(session)["preview_scene_reused"]
        session.forget_scene()
        assert not ipr.run(session)["preview_scene_reused"]

        # 5. Without a kept process the worker renders per process.
        class NoServe(CyclesPreviewSession):
            def render(self, *args, **kwargs):
                return None

        fallback_session = NoServe()
        try:
            fallback = ipr.run(fallback_session)
        finally:
            fallback_session.close()
        assert fallback["preview_backend"] == "cli" and not fallback["cycles_pixels"], fallback
        same_image(fallback, ipr.run(session), "fallback")

        # 6. The Frame Buffer: a replaced Maya scene keeps the process, Auto-IPR off ends it.
        verify_frame_buffer(session)
        assert not session.running()
    finally:
        session.close()
    return result


def pixels_vs_exr_path(ipr: Ipr, session, root: Path) -> dict:
    """One render writes the beauty as a PFM and as an EXR: the Frame Buffer's two image paths
    must show the same 8-bit image, including when they use different helper processes."""
    from PySide6 import QtGui

    import cycles_render
    import silica_maya as silica
    from cycles_preview import read_pfm
    from silica_oidn import KeptDenoiser, library_for

    out = {}
    for spp, denoise in ((1, False), (4, True)):
        workspace, _cmd, env, meta, _export = ipr.job(None, refine=spp > 1)
        try:
            exr, pfm = root / f"paths{spp}.exr", root / f"paths{spp}.pfm"
            command = cycles_render.command_for(meta, exr=exr, size=(W, H), spp=spp, adaptive=False)
            subprocess.run([*command, "--output", f"beauty={pfm}"], env=env, check=True, capture_output=True)
            settings = {"tonemap": meta["tonemap"], "exposure": meta["exposure"],
                        "gamma": float(meta.get("gamma", 2.2)), "postfx": meta.get("postfx")}
            # The render's scene-linear space (ACEScg in a default scene), as the Frame Buffer passes it.
            fast_settings = {**settings, "rendering_space": str(meta.get("rendering_space", "")),
                             "render_ocio_config": str(meta.get("render_ocio_config", ""))}
            linear = read_pfm(pfm)
            assert linear is not None and linear.shape == (H, W, 3), pfm
            exr_floats = read(silica._find_tool("oiiotool"), exr, "R,G,B")
            assert np.array_equal(linear, exr_floats.reshape(H, W, 3)), "the PFM is not the EXR's beauty"
            library = library_for(cycles_render.CyclesInstall.at(meta["cycles"]["root"]))
            if denoise:
                kept = session.denoiser.denoise(linear, "balanced", library=library)
                assert kept is not None, "the kept OIDN did not denoise"
                linear = kept
            fast = silica.pipeline.display_rgb8_np(linear, **fast_settings)
            png = root / f"paths{spp}.png"
            helper = KeptDenoiser()

            def denoise_rgb(pixels):
                result = helper.denoise(pixels, "balanced", library=library)
                assert result is not None, "the EXR fallback helper did not denoise"
                return result

            try:
                silica.denoise_exr_to_png(exr, png, use_oidn=denoise, denoise_rgb=denoise_rgb, **settings)
            finally:
                helper.close()
            slow = image_array(QtGui.QImage(str(png)))
            level = int(np.abs(fast.astype(int) - slow.astype(int)).max())
            out[f"{spp}spp{'_oidn' if denoise else ''}"] = level
            # Rec.709 renders: the two paths are identical. With a conversion from the rendering space (ACEScg),
            # numpy (float64) and oiiotool (float32) apply the matrix and a value can round one level apart.
            converted = not silica.pipeline.is_rec709_space(fast_settings["rendering_space"])
            assert level <= (1 if converted else 0), (spp, denoise, level)
        finally:
            Path(meta["usd"]).unlink(missing_ok=True)
            workspace.cleanup()
    return out


def verify_frame_buffer(session) -> None:
    import silica_render_view as render_view

    calls = []

    class Stub:
        def __getattr__(self, name):
            return lambda *args, **kwargs: calls.append(name)

    class Fb:
        _worker = None
        _auto_ipr = True
        _ipr_dirty = False
        _ipr_timer = _ipr_refine_timer = _info_lbl = Stub()
        _cycles_session = session

        def _clear_ipr_node_callbacks(self):
            pass

        def _clear_ipr_jobs(self):
            pass

        def _schedule_ipr_update(self):
            calls.append("schedule")

    fb = Fb()
    with session._lock:
        session._fresh = False
    render_view.SilicaFrameBuffer._on_ipr_scene_replaced(fb)
    assert session.running() and session._fresh and "schedule" in calls, calls
    render_view.SilicaFrameBuffer._on_auto_ipr_toggled(fb, False)
    assert not session.running() and session._stage_dir is None


def main() -> None:
    import maya.standalone

    args = sys.argv[1:]
    out = Path(args[args.index("--json") + 1]).resolve() if "--json" in args else None
    rounds = int(args[args.index("--rounds") + 1]) if "--rounds" in args else 2
    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-cycles-ipr-session-") as tmp:
        os.environ.setdefault("MAYA_APP_DIR", str(Path(tmp) / "prefs"))
        # Cycles compiles specialised Metal kernels in the background and switches to them when ready, so a kept
        # session and a fresh process can render with different kernel variants under load (up to 2e-5 at 1 spp,
        # measured 28 Nov 2026). Generic kernels only, so the served and per-process images compare exactly.
        os.environ.setdefault("CYCLES_METAL_SPECIALIZATION_LEVEL", "0")
        maya.standalone.initialize(name="python")
        try:
            result = verify(Path(tmp), rounds)
        finally:
            maya.standalone.uninitialize()
    if result:
        summary = {which: {kind: v["median_total_sec"] for kind, v in kinds.items()}
                   for which, kinds in result["latency"].items()}
        print(json.dumps({"latency_median_total_sec": summary, "stop_sec": result["stop_sec"],
                          "served_vs_single_exr": result["served_vs_single_exr"],
                          "pixels_vs_exr_path": result["pixels_vs_exr_path"],
                          "refine_image_diff": result["refine_image_diff"]}, indent=1))
        if out is not None:
            out.write_text(json.dumps(result, indent=1) + "\n")
    print("verify_cycles_ipr_session: OK")


if __name__ == "__main__":
    main()
