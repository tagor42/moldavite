"""Run in a fresh interactive Maya with SILICA_TEST_OUTPUT set to an empty directory.

The USD proxy stage is tests/fixtures/release_viewport.usda (SILICA_VIEWPORT_STAGE overrides it): a red
UsdGeom Sphere left of the Maya sphere that every step keeps in view.
"""

import hashlib
import json
import os
import statistics
import time
import traceback
from tempfile import TemporaryDirectory
from pathlib import Path

from maya import OpenMaya, OpenMayaUI, cmds, utils
from PySide6 import QtCore, QtGui, QtWidgets

import silica_maya as silica
import silica_render_view as render_view



OUTPUT = Path(os.environ["SILICA_TEST_OUTPUT"])
MARKER = OUTPUT / "gui-result.json"


def viewport_stage():
    stage = os.environ.get("SILICA_VIEWPORT_STAGE")
    return Path(stage or Path(silica.PROJECT_DIR) / "tests" / "fixtures" / "release_viewport.usda").resolve(strict=True)


def until(predicate, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QtWidgets.QApplication.processEvents()
        value = predicate()
        if value:
            return value
        time.sleep(0.02)
    raise TimeoutError("Maya GUI condition did not complete")


def click(widget):
    assert widget.isVisible() and widget.isEnabled(), widget
    local = widget.rect().center()
    screen = widget.mapToGlobal(local)
    button = QtCore.Qt.LeftButton
    for kind, buttons in ((QtCore.QEvent.MouseButtonPress, button),
                          (QtCore.QEvent.MouseButtonRelease, QtCore.Qt.NoButton)):
        event = QtGui.QMouseEvent(kind, QtCore.QPointF(local), QtCore.QPointF(screen),
                                  button, buttons, QtCore.Qt.NoModifier)
        QtCore.QCoreApplication.sendEvent(widget, event)


def hashes(paths):
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def make_scene():
    sphere = cmds.polySphere(name="releaseSphere", radius=1.5, sx=32, sy=20)[0]
    shader = cmds.shadingNode("openPBRSurface", asShader=True, name="releaseOpenPBR")
    cmds.setAttr(f"{shader}.baseColor", 0.69, 0.09, 0.04, type="double3")
    group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True)
    cmds.connectAttr(f"{shader}.outColor", f"{group}.surfaceShader", force=True)
    cmds.sets(sphere, e=True, forceElement=group)
    cmds.directionalLight(name="releaseLight", intensity=2)
    panel = silica.get_active_model_panel()
    cam, shape = cmds.camera(name="releaseCamera")
    cmds.setAttr(f"{cam}.translateZ", 8)
    cmds.lookThru(panel, cam)
    cmds.setAttr(f"{shape}.renderable", True)
    return sphere, panel, cam


def verify_settings():
    from maya import mel

    assert cmds.menu(silica.MENU_NAME, exists=True), "Moldavite menu did not load at startup"
    assert cmds.renderer(silica.RENDERER_NAME, query=True, exists=True)
    silica.open_render_settings()
    expected = {"Common", "Moldavite", "Color Denoise", "AOVs Video"}
    last_refresh = [time.monotonic()]
    seen_labels = []

    def tabs():
        seen_labels.clear()
        for tab in cmds.lsUI(type="tabLayout", long=True) or ():
            labels = cmds.tabLayout(tab, q=True, tabLabel=True) or ()
            if labels:
                seen_labels.append(list(labels))
            if expected.issubset(labels):
                for label in expected:
                    cmds.tabLayout(tab, e=True, selectTabIndex=labels.index(label) + 1)
                    QtWidgets.QApplication.processEvents()
                return list(labels)
        if time.monotonic() - last_refresh[0] > 1.5:
            last_refresh[0] = time.monotonic()
            for cmd in (
                f'setCurrentRenderer("{silica.RENDERER_NAME}");',
                f'addRendererTabsToGlobalsWindow("{silica.RENDERER_NAME}");',
                "updateCurrentRendererTabs;",
            ):
                try:
                    mel.eval(cmd)
                except Exception:
                    pass
        return None

    try:
        result = until(tabs, timeout=20)
    except TimeoutError as exc:
        raise TimeoutError(f"Render Settings tabs not found (seen={seen_labels})") from exc
    enum_labels = {cmds.attrEnumOptionMenuGrp(control, q=True, label=True)
                   for control in cmds.lsUI(type="attrEnumOptionMenuGrp", long=True) or ()}
    assert "Render Engine" not in enum_labels and "Render Device" in enum_labels, enum_labels

    for widget in QtWidgets.QApplication.topLevelWidgets():
        if widget.isVisible() and "Render Settings" in widget.windowTitle():
            widget.grab().save(str(OUTPUT / "render-settings.png"))
            widget.hide()
    return result


def verify_framebuffer(sphere, camera, output):
    window = render_view.show_frame_buffer()
    window.raise_()
    window.activateWindow()
    click(window._btn_render)
    until(lambda: window._btn_render.isEnabled())
    assert window._info["engine"] == "cycles" and silica.render_engine() == "cycles"
    output_paths = [output / "gui.0001.exr", output / "gui.0001.png", output / "aovs/gui.0001.normal.exr"]
    original = hashes(output_paths)
    window.grab().save(str(OUTPUT / "frame-buffer.png"))
    cmds.setAttr(f"{sphere}.translateX", 1.0)
    click(window._btn_render)
    window._worker.preview_ready.connect(lambda _state: click(window._btn_stop))
    until(lambda: window._btn_render.isEnabled())
    assert "cancelled" in window._info_lbl.text().lower(), window._info_lbl.text()
    assert hashes(output_paths) == original
    click(window._btn_auto_ipr)
    until(lambda: window._info.get("ipr_only") and window._btn_render.isEnabled())
    assert window._info["engine"] == "cycles"
    assert not window._info["metalfx_upscaled"]
    assert (window._orig_image.width(), window._orig_image.height()) == (960, 540)
    assert window._side_tabs.count() == 2 and window._hist_list.count() >= 1
    lib_dlg = silica.show_studio_library()
    assert lib_dlg.isVisible()
    lib_dlg.hide()
    session = window._cycles_session._process
    assert session is not None and session.poll() is None
    assert window._info["preview_backend"] == "session"
    edit_times = {}
    edit_stages = {}
    edits = {
        "camera": lambda: cmds.setAttr(f"{camera}.translateX", 0.4),
        "light": lambda: cmds.setAttr("releaseLight.intensity", 0.4),
        "material": lambda: cmds.setAttr("releaseOpenPBR.baseColor", 0.04, 0.3, 0.8, type="double3"),
    }
    for kind, edit in edits.items():
        previous = hashlib.sha256(window._orig_image.constBits()).digest()
        start = time.monotonic()
        edit()
        until(lambda: window._btn_render.isEnabled() and hashlib.sha256(window._orig_image.constBits()).digest() != previous)
        edit_times[kind] = round(time.monotonic() - start, 3)
        edit_stages[kind] = {
            key: round(window._info[key], 4) for key in ("export_sec", "render_sec", "image_sec")
        }
        assert window._cycles_session._process is session
        assert window._info["preview_backend"] == "session"
        assert window._info["preview_scene_reused"], kind
    until(lambda: window._info.get("ipr_refined") and window._btn_render.isEnabled())
    assert window._info["spp"] == 4
    denoiser = window._info["preview_denoiser"]
    if os.environ.get("SILICA_REQUIRE_NATIVE_OIDN") == "1":
        assert denoiser == "kept"
    assert window._cycles_session._process is session and window._info["preview_scene_reused"]
    if silica.pipeline.metalfx_upscale_path().is_file():
        assert window._info["metalfx_upscaled"]
        assert (window._orig_image.width(), window._orig_image.height()) == (1280, 720)
    click(window._btn_auto_ipr)
    assert session.poll() is not None
    assert hashes(output_paths) == original
    cmds.setAttr(f"{camera}.translateX", 0)
    cmds.setAttr("releaseLight.intensity", 2)
    window.hide()
    return {"cancelled": True, "files_preserved": len(original), "auto_ipr_edits_s": edit_times,
            "auto_ipr_stages_s": edit_stages, "warm_session_verified": True,
            "ipr_denoiser": denoiser}


def verify_queue(cam, output):
    monitor = render_view.show_queue_monitor()
    args = dict(output_dir=str(output), start_frame=2, end_frame=5, width=1280, height=720, spp=64,
                denoise=False, export_aovs=False, make_video=False, camera=cam, image_format="exr")
    job = silica.submit_background_sequence(name="queue_cancel", **args)
    path = Path(job["status_path"])
    status = lambda: json.loads(path.read_text())
    until(lambda: status()["state"] == "running")
    monitor.refresh_jobs()
    row = next(i for i, job in enumerate(monitor._jobs) if job["_name"] == "queue_cancel")
    monitor._table.selectRow(row)
    stop = next(button for button in monitor.findChildren(QtWidgets.QPushButton) if button.text() == "Stop Selected Job")
    click(stop)
    until(lambda: status()["state"] == "cancelled")
    cancelled = status()
    assert not list(output.glob(".silica-frame-*"))
    small = silica.submit_background_sequence(name="queue_finish",
          **{**args, "start_frame": 1, "end_frame": 1, "width": 160, "height": 90, "spp": 4})
    done_path = Path(small["status_path"])
    until(lambda: json.loads(done_path.read_text())["state"] == "completed")
    monitor.refresh_jobs()
    row = next(i for i, job in enumerate(monitor._jobs) if job["_name"] == "queue_finish")
    monitor._table.selectRow(row)
    assert monitor._pbar.value() == 100
    monitor.grab().save(str(OUTPUT / "queue-monitor.png"))
    monitor.hide()
    return {"cancelled": cancelled["state"], "completed_progress": monitor._pbar.value()}


def verify_mixed_preview(panel, camera):
    silica.ensure_plugins()
    proxy = cmds.createNode("mayaUsdProxyShape", name="previewUsd")
    stage_path = viewport_stage()
    cmds.setAttr(f"{proxy}.filePath", str(stage_path), type="string")
    proxy_transform = cmds.listRelatives(proxy, parent=True, fullPath=True)[0]
    window = render_view.show_frame_buffer()
    override = cmds.modelEditor(panel, q=True, rendererOverrideName=True)

    def pixels():
        return hashlib.sha256(window._orig_image.constBits()).digest()

    # The Frame Buffer part left its last Auto-IPR state (ipr_only, preview_backend) in window._info: wait for the
    # first new IPR image (the proxy is in it), not for that state, or the kept process is looked for before
    # the debounce timer has started it.
    shown = pixels()
    click(window._btn_auto_ipr)
    try:
        until(lambda: window._info.get("ipr_only") and window._btn_render.isEnabled() and pixels() != shown)
        session = window._cycles_session
        process = session._process
        if process is None or process.poll() is not None:
            # Say why the kept Cycles process is not there (the preview then rendered per process).
            raise AssertionError(json.dumps({
                "kept_process": None if process is None else {"exit": process.poll()},
                "unsupported_driver": bool(session._unsupported),
                "preview_backend": window._info.get("preview_backend"),
                "driver_stderr": list(session._stderr)[-12:],
            }, default=str))
        before = pixels()
        cmds.setAttr(f"{camera}.translateY", 0.4)
        until(lambda: window._btn_render.isEnabled() and pixels() != before)
        assert window._cycles_session._process is process and window._info["preview_scene_reused"]

        # Wait for the refine pass before comparing the next edit at the same quality.
        until(lambda: window._info.get("ipr_refined") and window._btn_render.isEnabled())
        before = pixels()
        cmds.move(5, 0, 0, proxy_transform, relative=True)  # the fixture's sphere: left -> right of the Maya sphere
        until(lambda: window._info.get("ipr_refined") and window._btn_render.isEnabled() and pixels() != before)
        assert window._cycles_session._process is process
        assert cmds.modelEditor(panel, q=True, rendererOverrideName=True) == override

        return {"camera_reused_cycles_scene": True, "usd_proxy_moved_in_preview": True, "viewport_preserved": True}
    finally:
        click(window._btn_auto_ipr)


def verify_idle_retimed_proxy():
    """A new scene with a USD proxy whose time is frame + 5 (an expression), then Auto-IPR on and no edits. In
    61496b3 every Auto-IPR export read that time rate by moving the scene's time and back: two timeChanged per
    export, which the Cycles viewport's listener (MEventMessage) answers by rescheduling its lights, cameras and
    animated materials. Now an Auto-IPR export (a sharp frame) does not move the time at all; an export with
    motion samples still does (MayaUSD's samples; the proxy's rate comes from DG-context reads), flagged by
    cycles_render.probing_time(), and the preview does not render again for it."""
    import maya.api.OpenMaya as om2
    import cycles_render

    cmds.file(new=True, force=True)
    cmds.polySphere(radius=1.5)
    proxy = cmds.createNode("mayaUsdProxyShape", name="idleUsd")
    cmds.setAttr(f"{proxy}.filePath", str(viewport_stage()), type="string")
    cmds.expression(string=f"{proxy}.time = frame + 5;", name="idleUsdTime")
    cam, shape = cmds.camera(name="idleCam")
    cmds.setAttr(f"{cam}.translateZ", 8)
    cmds.setAttr(f"{shape}.renderable", True)
    cmds.directionalLight(intensity=2)
    cmds.lookThru(silica.get_active_model_panel(), cam)
    window = render_view.show_frame_buffer()
    starts, events = [], []
    start = window.start_async_render
    window.start_async_render = lambda *args, **kwargs: (starts.append(time.monotonic()), start(*args, **kwargs))[1]
    probing = getattr(cycles_render, "probing_time", lambda: False)  # (absent before this check existed)

    def time_changed(*_args):
        # Only the events an export of Moldavite's sends count (Maya sends one of its own after a new scene).
        if any("cycles_render.py" in frame for frame in traceback.format_stack()):
            events.append(probing())

    callback = om2.MEventMessage.addEventCallback("timeChanged", time_changed)

    def idle(seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            QtWidgets.QApplication.processEvents()
            time.sleep(0.02)

    window._btn_auto_ipr.click()
    try:
        idle(6.0)  # the first image and its refine pass
        first, ipr_events = len(starts), list(events)
        offset, shutter = cycles_render.motion_window({**silica.read_render_settings(), "enable_motion_blur": True})
        with TemporaryDirectory(prefix="silica-gui-probe-") as folder:
            cycles_render.export_stage(cmds, Path(folder) / "blurred.usd", camera=cam, width=64, height=36, spp=1,
                                       shutter=shutter, shutter_offset=offset)
        export_events = events[len(ipr_events):]
        idle(10.0)
    finally:
        om2.MMessage.removeCallback(callback)
        window.start_async_render = start
        window._btn_auto_ipr.click()
    result = {"renders_first_6s": first, "renders_after": len(starts) - first,
              "time_events_ipr": len(ipr_events), "time_events_blurred_export": len(export_events)}
    assert first >= 1 and not ipr_events, result  # Auto-IPR exports leave the time alone
    assert export_events and all(export_events), result  # the blurred export's moves are flagged
    assert len(starts) - first <= 1, result
    return result


def viewport_sample(panel, path):
    view = OpenMayaUI.M3dView()
    OpenMayaUI.M3dView.getM3dViewFromModelPanel(panel, view)
    pixels = OpenMaya.MImage()
    view.readColorBuffer(pixels, True)
    pixels.writeToFile(str(path), "png")
    source = QtGui.QImage(str(path))
    assert not source.isNull(), "The Maya viewport did not produce a readable color buffer"
    image = source.scaled(176, 112)
    red = [x for y in range(image.height()) for x in range(image.width())
           if (c := image.pixelColor(x, y)).red() > 50 and c.red() > 1.5 * max(c.green(), c.blue())]
    return {"resolution": [source.width(), source.height()], "red_pixels": len(red),
            "centroid": statistics.mean(red) if red else None}


def display_asleep() -> bool:
    """Whether the main display sleeps (CoreGraphics). While it does, Viewport 2.0 sees 0 MB of GPU memory
    ("insufficient memory (0 MB)", "Forced GPU Memory Limit : 1024 MB"), the Hydra viewports draw nothing and
    Storm crashed (measured 25 Nov 2026, display off at 16:05), so the viewport checks cannot run."""
    import ctypes

    try:
        graphics = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    except OSError:
        return False
    graphics.CGMainDisplayID.restype = ctypes.c_uint32
    graphics.CGDisplayIsAsleep.argtypes = [ctypes.c_uint32]
    graphics.CGDisplayIsAsleep.restype = ctypes.c_uint32
    return bool(graphics.CGDisplayIsAsleep(graphics.CGMainDisplayID()))


def benchmark_viewport(sphere, panel, cam):
    if display_asleep():
        raise RuntimeError("The display is asleep: Viewport 2.0 gets no GPU memory and the Cycles viewport "
                           "draws nothing. Wake the display (or run under caffeinate -d) and run again.")
    cmds.hide(sphere)
    silica.ensure_plugins()
    proxy = cmds.createNode("mayaUsdProxyShape", name="releaseViewport")
    stage = viewport_stage()
    cmds.setAttr(f"{proxy}.filePath", str(stage), type="string")
    cmds.setAttr(f"{cam}.translateY", 0.9)
    cmds.modelEditor(panel, e=True, grid=False, displayAppearance="smoothShaded")
    sample_path = OUTPUT / "viewport.png"

    def measure(action, previous=None):
        start = time.perf_counter()
        action()

        def changed():
            cmds.refresh(force=True)
            sample = viewport_sample(panel, sample_path)
            pos = sample["centroid"]
            return sample if sample["red_pixels"] >= 20 and (previous is None or abs(pos - previous) > 2) else None

        result = until(changed, timeout=20)
        return result, round(1000 * (time.perf_counter() - start), 1)

    try:
        image, first = measure(lambda: silica.activate_viewport(silica.CYCLES_OVERRIDE, panel))
        shifts = []
        for offset in (0.6, -0.6, 0.6, -0.6):
            image, elapsed = measure(lambda: cmds.setAttr(f"{cam}.translateX", offset), image["centroid"])
            shifts.append(elapsed)
        return {"delegate": silica.CYCLES_OVERRIDE, "viewport_pixels": image["resolution"],
                "first_visible_ms": first, "camera_updates_ms": shifts, "camera_median_ms": statistics.median(shifts),
                "method": "M3dView color buffer sampled after force refresh, using red object centroid"}
    finally:
        silica.activate_viewport("", panel)


def run():
    results = {}
    try:
        if display_asleep():
            raise RuntimeError("The display is asleep: Viewport 2.0 gets no GPU memory and the Hydra viewports "
                               "draw nothing. Wake the display and run again.")
        # The display and the system stay awake while this Maya runs.
        import subprocess

        subprocess.Popen(["caffeinate", "-d", "-i", "-w", str(os.getpid())])
        until(lambda: cmds.menu(silica.MENU_NAME, exists=True))
        expected_module = Path(os.environ["SILICA_TEST_MODULE"]).resolve()
        assert Path(silica.PROJECT_DIR).resolve() == expected_module, silica.PROJECT_DIR
        framebuffer_only = os.environ.get("SILICA_TEST_FRAMEBUFFER_ONLY") == "1"
        results.update(module=str(expected_module), api_version=cmds.about(apiVersion=True))
        if not framebuffer_only:
            results["tabs"] = verify_settings()
        sphere, panel, cam = make_scene()
        output = OUTPUT / "images"
        g = silica.ensure_globals_node()
        cmds.setAttr(f"{g}.outputDir", str(output), type="string")
        cmds.setAttr(f"{g}.outputName", "gui", type="string")
        cmds.setAttr(f"{g}.pixelSamplesSqrt", 4)
        cmds.setAttr(f"{g}.enableDenoise", False)
        cmds.setAttr(f"{g}.exportAovs", True)
        cmds.setAttr(f"{g}.aovAlbedo", False)
        cmds.setAttr(f"{g}.aovDepth", False)
        cmds.setAttr("defaultResolution.width", 1280)
        cmds.setAttr("defaultResolution.height", 720)
        cmds.currentTime(1, edit=True)
        results["frame_buffer"] = verify_framebuffer(sphere, cam, output)
        if framebuffer_only:
            results["mixed_frame_buffer"] = verify_mixed_preview(panel, cam)
            results["idle_retimed_proxy"] = verify_idle_retimed_proxy()
        elif not framebuffer_only:
            results["queue"] = verify_queue(cam, output)
            results["viewport"] = benchmark_viewport(sphere, panel, cam)
        results["status"] = "ok"
    except Exception:
        results.update(status="error", traceback=traceback.format_exc())
    MARKER.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Moldavite GUI smoke: {results}", flush=True)
    cmds.quit(force=True, exitCode=0 if results["status"] == "ok" else 1)


utils.executeDeferred(lambda: QtCore.QTimer.singleShot(750, run))
