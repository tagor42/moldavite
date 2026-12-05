"""Moldavite Render View — PySide6 (Qt) Tam Islevsel Pro Frame Buffer (Paket 3).

Ozellikler:
- Non-blocking arka plan tek kare render (QThread) + anlik Durdur (Stop/Cancel) butonu
- Render Region (fareyle bolge secip sadece secili alani hizli render alma)
- Frame Buffer ici AOV kanal secici (Beauty / Albedo / Normal / Depth)
- Surgulu A/B Kiyaslama (Split-Wipe) + Oturum ici Render Gecmisi
- Kirpmasiz Fit + 1:1 + imlec odakli %10-%1600 zoom + Pan + RGB/R/G/B/Luma + canli EV + piksel X/Y/RGB
"""

from __future__ import annotations

import array
import json
import subprocess
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import numpy as _np
except Exception:
    _np = None

from PySide6 import QtCore, QtGui, QtWidgets
from maya import cmds
from cycles_preview import CyclesPreviewSession
from silica_oidn import KeptDenoiser, library_for
from silica_pipeline import denoised_exr_path, read_exr_pixels, straight_rgb_np, visible_alpha_np

try:
    from maya import OpenMayaUI as omui
    from shiboken6 import wrapInstance
except Exception:
    omui = None
    wrapInstance = None

_RENDER_VIEW_INSTANCE: "SilicaFrameBuffer | None" = None

# Frame Buffer tone-map menu: label -> silica_pipeline.tonemap_display_np key.
_TONEMAP_LABELS = {
    "ACES 1.0 SDR": "aces",
    "Reinhard": "reinhard",
    "Linear sRGB": "linear_srgb",
    "Filmic (Narkowicz)": "filmic",
    "Maya View Transform": "maya_view",
}
_DEFAULT_TONEMAP_LABEL = "ACES 1.0 SDR"
# Look files (.silicalook.json; .omrlook.json from before the rename) saved before the real ACES transform used this label.
_LEGACY_TONEMAP_LABELS = {"ACES Filmic": _DEFAULT_TONEMAP_LABEL}


def _pipeline_scalar(name: str):
    import silica_pipeline as pipeline

    return getattr(pipeline, name)


def _maya_main_window() -> QtWidgets.QWidget | None:
    if omui is None or wrapInstance is None:
        return None
    ptr = omui.MQtUtil.mainWindow()
    if ptr:
        return wrapInstance(int(ptr), QtWidgets.QWidget)
    return None


class _RenderWorker(QtCore.QThread):
    """Render Cycles previews and final frames off the Maya UI thread.

    IPR uses the kept Cycles driver when available, with a per-pass driver fallback.
    Final renders stage the beauty, AOVs and post-processed outputs before publishing them.
    """

    preview_ready = QtCore.Signal(dict)
    finished_ok = QtCore.Signal(dict)
    failed = QtCore.Signal(str)
    cancelled = QtCore.Signal()

    def __init__(self, env: dict, meta: dict, progressive: bool = True, parent=None,
                 *, preview_workspace: TemporaryDirectory | None = None, export_sec: float = 0.0,
                 metalfx_upscale: bool = True, preview_spp_sqrt: int = 1, preview_denoise: bool = False,
                 cycles_session: CyclesPreviewSession | None = None):
        super().__init__(parent)
        self._env = env
        self._meta = meta
        self._progressive = bool(progressive)
        self._metalfx_upscale = bool(metalfx_upscale)
        self._preview_spp_sqrt = max(1, int(preview_spp_sqrt))
        self._preview_denoise = bool(preview_denoise)
        self._preview_workspace = preview_workspace
        self._export_sec = export_sec
        self._cycles_session = cycles_session
        self._proc: subprocess.Popen | None = None
        self._cancel_requested = threading.Event()

    def cancel(self) -> None:
        self._cancel_requested.set()
        if self._cycles_session is not None:
            self._cycles_session.cancel()  # stops the request; the process and its scene stay
        if self._proc is not None:
            try:
                self._proc.terminate()
            except ProcessLookupError:
                pass

    @property
    def preview_only(self) -> bool:
        return self._preview_workspace is not None

    @property
    def is_ipr_refine(self) -> bool:
        return self._preview_workspace is not None and (self._preview_spp_sqrt > 1 or self._preview_denoise)

    @property
    def uses_preview_session(self) -> bool:
        return self._cycles_session is not None

    def _render_cycles(self, exr: Path, aovs: dict, groups: dict) -> str | None:
        import cycles_render

        command = cycles_render.command_for(self._meta, exr=exr, aov_paths=aovs, light_group_paths=groups)
        for path in (*aovs.values(), *groups.values()):
            path.parent.mkdir(parents=True, exist_ok=True)
        error = self._run_cycles(command)
        if error and not self._cancel_requested.is_set():
            retry = cycles_render.raw_retry_command(command, self._proc.returncode)
            if retry is not None:
                denoised_exr_path(exr).unlink(missing_ok=True)
                return self._run_cycles(retry)
        return error

    def _run_cycles(self, command: list[str]) -> str | None:
        lease = self._meta.get("texture_lease")
        self._proc = subprocess.Popen(command, env=self._env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                      pass_fds=lease.fds() if lease else ())
        if self._cancel_requested.is_set():
            self.cancel()
        stdout, stderr = self._proc.communicate()
        return (stderr or stdout or "Cycles returned an error.")[-600:] if self._proc.returncode else None

    def _render_preview(self, stage: Path, settings: dict, t0: float) -> dict | None:
        import cycles_render
        import silica_maya as silica

        target = (self._meta["width"], self._meta["height"])
        size = target if self._meta.get("region") else silica.pipeline.preview_resolution(*target)
        render_start = time.monotonic()
        preview_exr = stage / "preview.exr"
        preview_png = stage / "preview.png"
        command = cycles_render.command_for(self._meta, exr=preview_exr, size=size,
                                            spp=self._preview_spp_sqrt ** 2, adaptive=False, ipr=True)
        reply = None
        if self._cycles_session is not None:
            # The kept driver hands the beauty back as pixels (no EXR -> PNG conversion), unless
            # an OCIO display is set: that transform runs on the EXR, as per process.
            reply = self._cycles_session.render(
                command, self._env, self._cancel_requested, assets=self._meta["cycles"].get("assets", ()),
                texture_lease=self._meta.get("texture_lease"),
                pixels=_np is not None and not settings.get("ocio_config"),
            )
        # A stopped request returns cancelled, or None when its process had to be killed.
        if self._cancel_requested.is_set() or (reply is not None and reply.status == "cancelled"):
            return None
        error = self._run_cycles(command) if reply is None else None
        render_end = time.monotonic()
        if self._cancel_requested.is_set():
            return None
        denoiser = None
        kept = self._cycles_session.denoiser if self._cycles_session is not None else None
        library = library_for(cycles_render.CyclesInstall.at(self._meta["cycles"]["root"]))

        def denoise_rgb(linear):
            nonlocal denoiser
            helper = kept or KeptDenoiser()
            try:
                denoised = helper.denoise(linear, "balanced", library=library)
                if denoised is None and not self._cancel_requested.is_set():
                    helper.warn_unavailable()
                if denoised is not None:
                    denoiser = "kept" if kept is not None else "helper"
                return denoised
            finally:
                if kept is None:
                    helper.close()

        if reply is not None and reply.pixels is not None:
            linear = reply.pixels
            if self._preview_denoise:
                denoised = denoise_rgb(linear)
                if denoised is not None:
                    linear = denoised
                if self._cancel_requested.is_set():
                    return None
            elif self.preview_only:
                kept.prepare(size[0], size[1], "balanced", library=library)  # warm for the refine pass
            rgb = silica.pipeline.display_rgb8_np(
                linear, **{key: settings[key] for key in (
                    "tonemap", "exposure", "gamma", "postfx",
                    "rendering_space", "render_ocio_config", "maya_display", "maya_view",
                )},
            )
            image = QtGui.QImage(rgb.data, size[0], size[1], 3 * size[0], QtGui.QImage.Format_RGB888).copy()
        else:
            if error or not silica.pipeline.complete_file(preview_exr):
                raise RuntimeError(f"Cycles preview failed: {error or 'missing EXR'}")
            silica.denoise_exr_to_png(preview_exr, preview_png, use_oidn=self._preview_denoise,
                                     denoise_rgb=denoise_rgb, **settings)
            image = QtGui.QImage(str(preview_png))
        state = self._preview_state(image, size, target, t0, render_start, render_end)
        if state is not None:
            state.update(preview_backend="session" if reply is not None else "cli",
                         preview_scene_reused=bool(reply is not None and reply.updated),
                         cycles_seconds=reply.seconds if reply is not None else {},
                         cycles_pixels=bool(reply is not None and reply.pixels is not None),
                         preview_denoiser=denoiser, denoise=denoiser is not None)
        return state

    def _preview_state(self, image: QtGui.QImage, size: tuple[int, int], target: tuple[int, int], t0: float,
                       render_start: float, render_end: float) -> dict | None:
        import silica_maya as silica

        if self._cancel_requested.is_set():
            return None
        if image.isNull():
            raise RuntimeError("Cycles preview could not be decoded.")
        metalfx_used = False
        if self._metalfx_upscale and size != target and target[0] > size[0] and target[1] > size[1]:
            rgba = image.convertToFormat(QtGui.QImage.Format_RGBA8888)
            raw_rgba = bytes(rgba.constBits())[: size[0] * size[1] * 4]
            upscaled = silica.pipeline.metalfx_upscale_rgba8(raw_rgba, size, target)
            if upscaled is not None:
                up_img = QtGui.QImage(upscaled, target[0], target[1], target[0] * 4, QtGui.QImage.Format_RGBA8888)
                if not up_img.isNull():
                    image = up_img.convertToFormat(QtGui.QImage.Format_RGB888).copy()
                    metalfx_used = True
        completed = time.monotonic()
        return {
            "preview_image": image, "width": target[0], "height": target[1],
            "spp": self._preview_spp_sqrt ** 2, "target_spp": self._meta["spp"],
            "ipr_refined": self._preview_denoise,
            "elapsed_sec": round(self._export_sec + completed - t0, 3),
            "export_sec": self._export_sec, "render_sec": render_end - render_start,
            "image_sec": completed - render_end, "ipr_only": self.preview_only,
            "metalfx_upscaled": metalfx_used,
            "mode": self._meta["mode"], "engine": "cycles", "region": self._meta.get("region"),
        }

    def run(self) -> None:
        try:
            self._run_staged()
        except Exception as exc:
            if self._cancel_requested.is_set():
                self.cancelled.emit()
            else:
                self.failed.emit(str(exc))
        finally:
            lease = self._meta.pop("texture_lease", None)
            if lease is not None:
                lease.close()
            if not self._meta.get("keep_usd"):
                Path(self._meta["usd"]).unlink(missing_ok=True)
            if self._preview_workspace is not None:
                self._preview_workspace.cleanup()

    def _run_staged(self) -> None:
        import silica_maya as silica

        if self._cancel_requested.is_set():
            self.cancelled.emit()
            return
        t0 = time.monotonic()
        out_exr = Path(self._meta["exr"])
        out_image = Path(self._meta["png"])
        aovs = {name: Path(path) for name, path in self._meta.get("aov_paths", {}).items()}
        light_groups = {name: Path(path) for name, path in self._meta.get("light_group_paths", {}).items()}
        passes = silica.pipeline.multilayer_passes(aovs, light_groups)
        multilayer = silica.pipeline.multilayer_path(out_exr, self._meta.get("multilayer_exr", False), passes)
        settings = {
            "tonemap": self._meta["tonemap"], "exposure": self._meta["exposure"],
            "gamma": float(self._meta.get("gamma", 2.2)), "postfx": self._meta.get("postfx"),
            "ocio_config": self._meta.get("ocio_config", ""), "ocio_display": self._meta.get("ocio_display", ""),
            "ocio_view": self._meta.get("ocio_view", ""),
            "rendering_space": str(self._meta.get("rendering_space", "")),
            "render_ocio_config": str(self._meta.get("render_ocio_config", "")),
            "maya_display": str(self._meta.get("maya_display", "")),
            "maya_view": str(self._meta.get("maya_view", "")),
        }
        aov_pngs: dict[str, str] = {}

        with TemporaryDirectory(prefix=".silica-view-", dir=out_exr.parent) as directory:
            stage = Path(directory)
            if self.preview_only:
                state = self._render_preview(stage, settings, t0)
                if state is None:
                    self.cancelled.emit()
                else:
                    self.finished_ok.emit(state)
                return
            if self._progressive and int(self._meta.get("spp", 1)) >= 9:
                try:
                    state = self._render_preview(stage, settings, t0)
                    if state is not None:
                        self.preview_ready.emit(state)
                except Exception as exc:
                    print(f"[Moldavite] Progressive preview skipped: {exc}")
            if self._cancel_requested.is_set():
                self.cancelled.emit()
                return

            stage_exr = stage / out_exr.name
            stage_image = stage / out_image.name
            stage_aovs = {name: stage / "aovs" / path.name for name, path in aovs.items()}
            stage_groups = {name: stage / "aovs" / path.name for name, path in light_groups.items()}
            error = self._render_cycles(stage_exr, stage_aovs, stage_groups)
            if self._cancel_requested.is_set():
                self.cancelled.emit()
                return
            if error:
                raise RuntimeError(f"Cycles render failed: {error}")
            for path in (stage_exr, *stage_aovs.values(), *stage_groups.values()):
                if not silica.pipeline.complete_file(path):
                    raise RuntimeError(f"Cycles did not produce {path.name}")

            oiiotool = silica._find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
            stage_rest = rest_target = None
            if stage_groups:
                if not oiiotool:
                    raise RuntimeError("oiiotool is required to write the light-group rest layer.")
                rest_target = silica.pipeline.light_group_rest_path(next(iter(light_groups.values())).parent, out_exr.stem)
                stage_rest = silica.pipeline.write_light_group_rest(
                    stage_exr, stage_groups, stage / "aovs" / rest_target.name, oiiotool)
            denoised_target = silica.pipeline.denoised_exr_path(out_exr)
            stage_denoised = silica.pipeline.cycles_denoised_exr(stage_exr, self._meta, silica._find_tool)
            silica.pipeline.exr_to_image(
                stage_denoised or stage_exr, stage_image, silica._find_tool,
                image_format=self._meta.get("image_format", "png"),
                image_quality=int(self._meta.get("image_quality", 90)),
                transparent_bg=bool(self._meta.get("transparent_background", False)),
                **settings,
            )
            if not silica.pipeline.complete_file(stage_image):
                raise RuntimeError(f"Could not write image: {out_image.name}")
            outputs = [(stage_exr, out_exr), (stage_image, out_image)]
            if stage_denoised is not None:
                outputs.append((stage_denoised, denoised_target))
            if stage_rest is not None:
                outputs.append((stage_rest, rest_target))
            outputs.extend((stage_aovs[name], target) for name, target in aovs.items())
            outputs.extend((stage_groups[name], target) for name, target in light_groups.items())
            for name, stage_aov in stage_aovs.items():
                if self._cancel_requested.is_set():
                    self.cancelled.emit()
                    return
                preview = stage_aov.with_suffix(".png")
                if silica.aov_exr_to_png(stage_aov, preview, aov_name=name):
                    target = aovs[name].with_suffix(".png")
                    outputs.append((preview, target))
                    aov_pngs[name] = str(target)

            if multilayer:
                packed = stage / multilayer.name
                packed_passes = silica.pipeline.multilayer_passes(stage_aovs, stage_groups)
                if stage_rest is not None:
                    packed_passes[silica.pipeline.LIGHT_GROUP_REST] = stage_rest
                if stage_denoised is not None:
                    packed_passes = {"denoised": stage_denoised, **packed_passes}
                if not silica.pipeline.pack_multilayer_exr(stage_exr, packed_passes, packed, oiiotool):
                    raise RuntimeError(f"Could not write multilayer EXR: {multilayer.name}")
                outputs.append((packed, multilayer))
            if self._cancel_requested.is_set():
                self.cancelled.emit()
                return
            for source, target in outputs:
                target.parent.mkdir(parents=True, exist_ok=True)
                source.replace(target)
            if stage_denoised is None:
                denoised_target.unlink(missing_ok=True)

        job = self._meta["cycles"]
        self.finished_ok.emit({
            "exr": str(out_exr), "png": str(out_image),
            "width": self._meta["width"], "height": self._meta["height"], "spp": self._meta["spp"],
            "elapsed_sec": round(self._export_sec + time.monotonic() - t0, 2),
            "denoise": self._meta["denoise"], "tonemap": self._meta["tonemap"], "mode": self._meta["mode"],
            "engine": "cycles", "cycles": {
                "usd": job["usd"] if self._meta.get("keep_usd") else "", "camera": job["camera"],
                "device": job["device"], "export_sec": job["export_sec"], "warnings": job["warnings"],
            },
            "aovs": list(aov_pngs), "aov_pngs": aov_pngs,
            "aov_exr_paths": self._meta.get("aov_paths", {}),
            "light_group_paths": self._meta.get("light_group_paths", {}),
            "light_group_rest": str(rest_target) if stage_rest is not None else "",
            "denoised_exr": str(denoised_target) if stage_denoised is not None else "",
            "region": self._meta.get("region"),
            "transparent_background": bool(self._meta.get("transparent_background", False)),
            "camera": self._meta.get("camera", ""),
            "exposure": self._meta.get("exposure", 1.0),
            "rendering_space": str(self._meta.get("rendering_space", "")),
            "render_ocio_config": str(self._meta.get("render_ocio_config", "")),
            "maya_display": str(self._meta.get("maya_display", "")),
            "maya_view": str(self._meta.get("maya_view", "")),
        })


class _ZoomPanView(QtWidgets.QGraphicsView):
    """Imlec odakli fare tekerlegi zoom, Pan, piksel okuma ve Render Region secimi."""

    zoomChanged = QtCore.Signal(float)
    pixelHovered = QtCore.Signal(int, int, int, int, int)
    pixelClicked = QtCore.Signal(int, int)
    regionChanged = QtCore.Signal(object)  # (x0, y0, x1, y1) or None

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QtWidgets.QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = QtWidgets.QGraphicsPixmapItem()
        self._pixmap_item.setTransformationMode(QtCore.Qt.SmoothTransformation)
        self._scene.addItem(self._pixmap_item)

        self._region_rect_item = QtWidgets.QGraphicsRectItem()
        pen = QtGui.QPen(QtGui.QColor(0, 210, 255), 2, QtCore.Qt.DashLine)
        pen.setCosmetic(True)
        self._region_rect_item.setPen(pen)
        self._region_rect_item.setBrush(QtGui.QBrush(QtGui.QColor(0, 210, 255, 28)))
        self._region_rect_item.setZValue(10)
        self._region_rect_item.setVisible(False)
        self._scene.addItem(self._region_rect_item)

        self._qimage: QtGui.QImage | None = None
        self._zoom_factor = 1.0
        self._auto_fit = True
        self._region_mode = False
        self._pick_mode = False
        self._region_origin: QtCore.QPointF | None = None
        self._region_coords: tuple[int, int, int, int] | None = None

        self.setRenderHints(QtGui.QPainter.Antialiasing | QtGui.QPainter.SmoothPixmapTransform)
        self.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QtWidgets.QGraphicsView.AnchorViewCenter)
        self.setViewportUpdateMode(QtWidgets.QGraphicsView.SmartViewportUpdate)
        self.setBackgroundBrush(QtGui.QBrush(QtGui.QColor(26, 26, 28)))
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setMouseTracking(True)

    def set_region_mode(self, enabled: bool) -> None:
        self._region_mode = bool(enabled)
        if enabled:
            self._pick_mode = False
            self.setDragMode(QtWidgets.QGraphicsView.NoDrag)
            self.setCursor(QtCore.Qt.CrossCursor)
        else:
            self.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)
            self.unsetCursor()
            self.clear_region()

    def set_pick_mode(self, enabled: bool) -> None:
        self._pick_mode = bool(enabled)
        if enabled:
            self._region_mode = False
            self.setDragMode(QtWidgets.QGraphicsView.NoDrag)
            self.setCursor(QtCore.Qt.CrossCursor)
        else:
            self.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)
            self.unsetCursor()

    def clear_region(self) -> None:
        self._region_coords = None
        self._region_rect_item.setVisible(False)
        self.regionChanged.emit(None)

    def set_region_coords(self, coords: tuple[int, int, int, int] | None) -> None:
        self._region_coords = coords
        if coords:
            x0, y0, x1, y1 = coords
            self._region_rect_item.setRect(QtCore.QRectF(x0, y0, x1 - x0, y1 - y0))
            self._region_rect_item.setVisible(True)
        else:
            self._region_rect_item.setVisible(False)
        self.regionChanged.emit(self._region_coords)

    def set_image(self, qimg: QtGui.QImage, fit: bool = True) -> None:
        self._qimage = qimg
        pm = QtGui.QPixmap.fromImage(qimg)
        self._pixmap_item.setPixmap(pm)
        self._scene.setSceneRect(QtCore.QRectF(pm.rect()))
        if fit:
            self.fit_to_window()
        else:
            self.zoomChanged.emit(self.current_zoom())

    def current_zoom(self) -> float:
        return float(self.transform().m11())

    def fit_to_window(self) -> None:
        if self._pixmap_item.pixmap().isNull():
            return
        self._auto_fit = True
        self.resetTransform()
        self.fitInView(self._scene.sceneRect(), QtCore.Qt.KeepAspectRatio)
        self._zoom_factor = self.current_zoom()
        self.zoomChanged.emit(self._zoom_factor)

    def set_zoom_exact(self, factor: float) -> None:
        if self._pixmap_item.pixmap().isNull():
            return
        factor = max(0.1, min(16.0, float(factor)))
        self._auto_fit = False
        self.resetTransform()
        self.scale(factor, factor)
        self._zoom_factor = factor
        self.zoomChanged.emit(self._zoom_factor)

    def zoom_by(self, mult: float) -> None:
        if self._pixmap_item.pixmap().isNull():
            return
        cur = self.current_zoom()
        nxt = max(0.1, min(16.0, cur * mult))
        actual_mult = nxt / max(1e-6, cur)
        self._auto_fit = False
        self.scale(actual_mult, actual_mult)
        self._zoom_factor = self.current_zoom()
        self.zoomChanged.emit(self._zoom_factor)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if delta > 0:
            self.zoom_by(1.18)
        elif delta < 0:
            self.zoom_by(1.0 / 1.18)
        event.accept()

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        if not self._region_mode:
            self.fit_to_window()
            event.accept()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._pick_mode and event.button() == QtCore.Qt.LeftButton and self._qimage is not None:
            pt = self.mapToScene(event.position().toPoint())
            x, y = int(pt.x()), int(pt.y())
            if 0 <= x < self._qimage.width() and 0 <= y < self._qimage.height():
                self.pixelClicked.emit(x, y)
            event.accept()
            return
        if self._region_mode and event.button() == QtCore.Qt.LeftButton and self._qimage is not None:
            self._region_origin = self.mapToScene(event.position().toPoint())
            self._region_rect_item.setRect(QtCore.QRectF(self._region_origin, self._region_origin))
            self._region_rect_item.setVisible(True)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._region_mode and self._region_origin is not None and self._qimage is not None:
            cur = self.mapToScene(event.position().toPoint())
            rect = QtCore.QRectF(self._region_origin, cur).normalized()
            bounds = QtCore.QRectF(0, 0, self._qimage.width(), self._qimage.height())
            rect = rect.intersected(bounds)
            self._region_rect_item.setRect(rect)
            event.accept()
            return
        super().mouseMoveEvent(event)
        if self._qimage is not None and not self._qimage.isNull():
            pt = self.mapToScene(event.position().toPoint())
            x, y = int(pt.x()), int(pt.y())
            if 0 <= x < self._qimage.width() and 0 <= y < self._qimage.height():
                c = self._qimage.pixelColor(x, y)
                self.pixelHovered.emit(x, y, c.red(), c.green(), c.blue())

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._region_mode and self._region_origin is not None and self._qimage is not None:
            rect = self._region_rect_item.rect()
            self._region_origin = None
            if rect.width() >= 16 and rect.height() >= 16:
                self.set_region_coords((int(rect.left()), int(rect.top()), int(rect.right()), int(rect.bottom())))
            else:
                self.clear_region()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._auto_fit and not self._pixmap_item.pixmap().isNull():
            self.fit_to_window()


class _HistogramWidget(QtWidgets.QWidget):
    """Compact live RGB + Luma histogram display for Frame Buffer Pro."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(62)
        self._bins: tuple | None = None

    def set_image(self, img: QtGui.QImage | None) -> None:
        if img is None or img.isNull() or _np is None:
            self._bins = None
            self.update()
            return
        src = img.convertToFormat(QtGui.QImage.Format_RGB888)
        w, h = src.width(), src.height()
        bpl = src.bytesPerLine()
        arr = _np.frombuffer(bytes(src.constBits()), dtype=_np.uint8).reshape(h, bpl)[:, :w * 3].reshape(h, w, 3)
        step = max(1, (w * h) // 32000)
        sample = arr.reshape(-1, 3)[::step]
        hr = _np.histogram(sample[:, 0], bins=64, range=(0, 256))[0].astype(_np.float32)
        hg = _np.histogram(sample[:, 1], bins=64, range=(0, 256))[0].astype(_np.float32)
        hb = _np.histogram(sample[:, 2], bins=64, range=(0, 256))[0].astype(_np.float32)
        peak = max(1.0, float(max(hr.max(), hg.max(), hb.max())))
        self._bins = (hr / peak, hg / peak, hb / peak)
        self.update()

    def paintEvent(self, _event) -> None:
        p = QtGui.QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QtGui.QColor(18, 20, 24))
        p.setPen(QtGui.QColor(42, 46, 54))
        for q in (0.25, 0.5, 0.75):
            p.drawLine(int(w * q), 0, int(w * q), h)
        if self._bins is not None:
            colors = (QtGui.QColor(235, 75, 75, 130), QtGui.QColor(75, 220, 110, 130), QtGui.QColor(75, 145, 245, 130))
            bw = max(1.0, w / 64.0)
            for hist, col in zip(self._bins, colors):
                p.setBrush(col)
                p.setPen(QtCore.Qt.NoPen)
                for i, val in enumerate(hist):
                    bh = int(val * (h - 4))
                    if bh > 0:
                        p.drawRect(int(i * bw), h - bh, max(1, int(bw) + 1), bh)
        p.setPen(QtGui.QColor(55, 60, 70))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawRect(0, 0, w - 1, h - 1)
        p.end()


class _ToneCurveWidget(QtWidgets.QWidget):
    """Interactive 5-point draggable monotonic spline Tone Curve widget (double-click to reset)."""

    curveChanged = QtCore.Signal(object)
    DEFAULT_POINTS = [(0.0, 0.0), (0.25, 0.25), (0.5, 0.5), (0.75, 0.75), (1.0, 1.0)]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(112)
        self._pts: list[tuple[float, float]] = list(self.DEFAULT_POINTS)
        self._drag_idx: int | None = None
        self.setToolTip("Drag control points to shape Tone Curve. Double-click to reset.")

    def points(self) -> list[tuple[float, float]]:
        return list(self._pts)

    def is_identity(self) -> bool:
        return all(abs(x - y) < 1e-4 for x, y in self._pts)

    def set_points(self, pts: list[tuple[float, float]], emit: bool = False) -> None:
        if not pts or len(pts) < 2:
            self._pts = list(self.DEFAULT_POINTS)
        else:
            self._pts = sorted([(max(0.0, min(1.0, float(x))), max(0.0, min(1.0, float(y)))) for x, y in pts], key=lambda p: p[0])
        self.update()
        if emit:
            self.curveChanged.emit(self.points())

    def reset(self, emit: bool = False) -> None:
        self.set_points(list(self.DEFAULT_POINTS), emit=emit)

    def _to_px(self, x: float, y: float) -> tuple[float, float]:
        pad = 8.0
        w = max(1.0, self.width() - 2 * pad)
        h = max(1.0, self.height() - 2 * pad)
        return pad + x * w, pad + (1.0 - y) * h

    def _from_px(self, px: float, py: float) -> tuple[float, float]:
        pad = 8.0
        w = max(1.0, self.width() - 2 * pad)
        h = max(1.0, self.height() - 2 * pad)
        return max(0.0, min(1.0, (px - pad) / w)), max(0.0, min(1.0, 1.0 - (py - pad) / h))

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.LeftButton:
            return
        pos = event.position()
        best_i, best_d = None, 18.0
        for i, (x, y) in enumerate(self._pts):
            px, py = self._to_px(x, y)
            d = ((px - pos.x()) ** 2 + (py - pos.y()) ** 2) ** 0.5
            if d < best_d:
                best_d, best_i = d, i
        self._drag_idx = best_i
        event.accept()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drag_idx is None:
            return
        pos = event.position()
        nx, ny = self._from_px(pos.x(), pos.y())
        idx = self._drag_idx
        if idx == 0:
            nx = 0.0
        elif idx == len(self._pts) - 1:
            nx = 1.0
        else:
            nx = max(self._pts[idx - 1][0] + 0.05, min(self._pts[idx + 1][0] - 0.05, nx))
        self._pts[idx] = (round(nx, 4), round(ny, 4))
        self.update()
        self.curveChanged.emit(self.points())
        event.accept()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        self._drag_idx = None
        event.accept()

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        self.reset(emit=True)
        event.accept()

    def paintEvent(self, _event) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QtGui.QColor(18, 20, 24))
        p.setPen(QtGui.QColor(38, 42, 50))
        for q in (0.25, 0.5, 0.75):
            gx, _ = self._to_px(q, 0.0)
            _, gy = self._to_px(0.0, q)
            p.drawLine(int(gx), 8, int(gx), h - 8)
            p.drawLine(8, int(gy), w - 8, int(gy))
        p.setPen(QtGui.QPen(QtGui.QColor(65, 72, 84), 1, QtCore.Qt.DashLine))
        p0, p1 = self._to_px(0.0, 0.0), self._to_px(1.0, 1.0)
        p.drawLine(int(p0[0]), int(p0[1]), int(p1[0]), int(p1[1]))

        # Sample curve via apply_tone_curve_np or piecewise linear fallback
        path = QtGui.QPainterPath()
        xs = [i / 64.0 for i in range(65)]
        if _np is not None:
            import silica_pipeline as _pl
            ramp = _np.array(xs, dtype=_np.float32).reshape(1, 65, 1)
            ramp3 = _np.repeat(ramp, 3, axis=2)
            ys = _pl.apply_tone_curve_np(ramp3, self._pts)[0, :, 0].tolist()
        else:
            ys = list(xs)
        for i, (cx, cy) in enumerate(zip(xs, ys)):
            px, py = self._to_px(cx, cy)
            if i == 0:
                path.moveTo(px, py)
            else:
                path.lineTo(px, py)
        p.setPen(QtGui.QPen(QtGui.QColor(90, 205, 255), 2))
        p.drawPath(path)

        for i, (x, y) in enumerate(self._pts):
            px, py = self._to_px(x, y)
            p.setBrush(QtGui.QColor(255, 185, 60) if i == self._drag_idx else QtGui.QColor(235, 240, 248))
            p.setPen(QtGui.QColor(20, 22, 26))
            p.drawEllipse(QtCore.QPointF(px, py), 4.0, 4.0)
        p.setPen(QtGui.QColor(55, 60, 70))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawRect(0, 0, w - 1, h - 1)
        p.end()


class SilicaFrameBuffer(QtWidgets.QMainWindow):
    """Moldavite Pro Frame Buffer (VFB)."""

    _ipr_input_changed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent or _maya_main_window())
        self.setObjectName("SilicaRenderViewWindow")
        self.setWindowTitle("Moldavite Render View (Frame Buffer Pro)")
        self.resize(1180, 760)

        self._orig_image: QtGui.QImage | None = None
        self._hdr_data: tuple[int, int, array.array, array.array | None] | None = None  # 32-bit float HDR EXR buffer
        self._light_mix_active = False
        self._aov_images: dict[str, QtGui.QImage] = {}
        self._info: dict = {}
        self._history: list[tuple[str, QtGui.QImage, dict]] = []
        self._channel = "RGB"
        self._tonemap_view = _DEFAULT_TONEMAP_LABEL
        self._ev = 0.0
        self._bloom = 0.0
        self._bloom_threshold = 1.0
        self._bloom_radius = 4
        self._glare_type = "fog_glow"
        self._vignette = 0.0
        self._wb_kelvin = 6500
        self._contrast = 0.0
        self._saturation = 1.0
        self._highlight_burn = 0.0
        self._sharpen = 0.0
        self._fog_strength = 0.0
        self._fog_start = 50.0
        self._fog_end = 1500.0
        self._depth_data = None
        self._crypto_ids = None
        self._crypto_manifest: dict[str, str] = {}
        self._crypto_mask_u8 = None
        self._transparent_bg = False
        self._last_rgba_image: QtGui.QImage | None = None
        self._cube_lut: dict | None = None
        self._cube_lut_strength = 1.0
        self._shadows = 0.0
        self._midtones = 0.0
        self._highlights = 0.0
        self._chroma_aberration = 0.0
        self._film_grain = 0.0
        self._clipping_warning = False
        self._render_stamp_enabled = False
        self._render_stamp_prefix = "Moldavite"
        self._tone_curve_points: list[tuple[float, float]] = list(_ToneCurveWidget.DEFAULT_POINTS)
        self._quad_aov_mode = False
        self._last_displayed_image: QtGui.QImage | None = None
        self._active_aov = "Beauty"
        self._region: tuple[int, int, int, int] | None = None

        # A/B Wipe kiyaslama
        self._slot_a: QtGui.QImage | None = None
        self._slot_b: QtGui.QImage | None = None
        self._ab_enabled = False
        self._ab_split = 0.5

        # Arka plan render iscisi
        self._worker: _RenderWorker | None = None
        self._render_t0 = 0.0
        self._tick_timer = QtCore.QTimer(self)
        self._tick_timer.setInterval(200)
        self._tick_timer.timeout.connect(self._on_render_tick)

        # Paket 8+v1.1: Ultra-hizli 2-asamali Progressive Auto-IPR (45ms hizli + 260ms OIDN temizleme)
        self._auto_ipr = False
        self._cycles_session = CyclesPreviewSession()  # Cycles IPR: the driver's serve mode
        self._ipr_dirty = False
        self._ipr_job_ids: list[int] = []
        self._ipr_node_callbacks: list[int] = []
        self._ipr_nodes: set[str] = set()
        self._ipr_timer = QtCore.QTimer(self)
        self._ipr_timer.setSingleShot(True)
        self._ipr_timer.setInterval(45)
        self._ipr_timer.timeout.connect(self._on_ipr_debounce_fire)
        self._ipr_refine_timer = QtCore.QTimer(self)
        self._ipr_refine_timer.setSingleShot(True)
        self._ipr_refine_timer.setInterval(260)
        self._ipr_refine_timer.timeout.connect(self._on_ipr_refine_fire)
        self._ipr_input_changed.connect(self._schedule_ipr_update, QtCore.Qt.QueuedConnection)

        self._build_ui()

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget(self)
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(5)

        # 1. Clean single-row top toolbar
        bar1 = QtWidgets.QHBoxLayout()
        bar1.setSpacing(5)

        self._btn_render = QtWidgets.QPushButton("Render")
        self._btn_render.setStyleSheet("QPushButton { background-color: #2b7a9b; color: white; font-weight: bold; padding: 5px 12px; }")
        self._btn_render.clicked.connect(self.start_async_render)
        bar1.addWidget(self._btn_render)

        self._btn_stop = QtWidgets.QPushButton("Stop")
        self._btn_stop.setEnabled(False)
        self._btn_stop.setStyleSheet("QPushButton:enabled { background-color: #b53838; color: white; font-weight: bold; padding: 5px 10px; }")
        self._btn_stop.clicked.connect(self.cancel_render)
        bar1.addWidget(self._btn_stop)

        self._btn_region = QtWidgets.QPushButton("Region")
        self._btn_region.setCheckable(True)
        self._btn_region.setToolTip("Drag a region in the frame buffer to render only that area")
        self._btn_region.toggled.connect(self._on_region_toggled)
        bar1.addWidget(self._btn_region)

        self._btn_auto_ipr = QtWidgets.QPushButton("Auto-IPR")
        self._btn_auto_ipr.setCheckable(True)
        self._btn_auto_ipr.setToolTip("Update a fast preview on camera, light, material, and timeline changes")
        self._btn_auto_ipr.setStyleSheet("QPushButton:checked { background-color: #2f7d4a; color: white; font-weight: bold; }")
        self._btn_auto_ipr.toggled.connect(self._on_auto_ipr_toggled)
        bar1.addWidget(self._btn_auto_ipr)

        self._btn_progressive = QtWidgets.QPushButton("Progressive")
        self._btn_progressive.setCheckable(True)
        self._btn_progressive.setChecked(True)
        self._btn_progressive.setToolTip("Display a fast 1-spp preview before refining to final quality")
        self._btn_progressive.setStyleSheet("QPushButton:checked { background-color: #5b4c9e; color: white; font-weight: bold; }")
        bar1.addWidget(self._btn_progressive)

        self._btn_metalfx = QtWidgets.QPushButton("MetalFX")
        self._btn_metalfx.setCheckable(True)
        self._btn_metalfx.setChecked(True)
        self._btn_metalfx.setToolTip("Upscale the clean Auto-IPR pass and Progressive previews with MetalFX Spatial")
        self._btn_metalfx.setStyleSheet("QPushButton:checked { background-color: #2c6a7a; color: white; font-weight: bold; }")
        bar1.addWidget(self._btn_metalfx)

        self._btn_alpha_bg = QtWidgets.QPushButton("Alpha BG")
        self._btn_alpha_bg.setCheckable(True)
        self._btn_alpha_bg.setToolTip("Render transparent background (RGBA Alpha) and preview over checkerboard")
        self._btn_alpha_bg.setStyleSheet("QPushButton:checked { background-color: #3f6e4e; color: white; font-weight: bold; }")
        self._btn_alpha_bg.toggled.connect(self._on_alpha_bg_toggled)
        bar1.addWidget(self._btn_alpha_bg)

        self._shading_combo = QtWidgets.QComboBox()
        self._shading_combo.addItems(["Path Trace", "Direct", "Clay"])
        self._shading_combo.setToolTip("Quick raytracing / shading mode override")
        self._shading_combo.currentIndexChanged.connect(self._on_shading_mode_changed)
        bar1.addWidget(self._shading_combo)

        btn_settings = QtWidgets.QPushButton("Settings")
        btn_settings.clicked.connect(self._on_open_settings)
        bar1.addWidget(btn_settings)

        btn_lmix = QtWidgets.QPushButton("Light Mixer")
        btn_lmix.setToolTip("Mix 32-bit HDR Light Group LPE AOV passes interactively")
        btn_lmix.clicked.connect(show_light_mixer_dialog)
        bar1.addWidget(btn_lmix)

        self._btn_crypto = QtWidgets.QPushButton("Crypto")
        self._btn_crypto.setCheckable(True)
        self._btn_crypto.setToolTip("Click an object in the Frame Buffer to pick its Cryptomatte mask (requires Cryptomatte AOV)")
        self._btn_crypto.setStyleSheet("QPushButton:checked { background-color: #1f7a8c; color: white; font-weight: bold; }")
        self._btn_crypto.toggled.connect(self._on_crypto_toggled)
        bar1.addWidget(self._btn_crypto)

        self._btn_save_mask = QtWidgets.QPushButton("Save Mask")
        self._btn_save_mask.setEnabled(False)
        self._btn_save_mask.setToolTip("Export the currently picked Cryptomatte object mask as PNG")
        self._btn_save_mask.clicked.connect(self._on_save_crypto_mask)
        bar1.addWidget(self._btn_save_mask)

        bar1.addSpacing(6)
        btn_zout = QtWidgets.QPushButton("-")
        btn_zout.setFixedWidth(26)
        btn_zout.clicked.connect(lambda: self._view.zoom_by(1.0 / 1.25))
        bar1.addWidget(btn_zout)

        btn_fit = QtWidgets.QPushButton("Fit")
        btn_fit.setFixedWidth(34)
        btn_fit.clicked.connect(lambda: self._view.fit_to_window())
        bar1.addWidget(btn_fit)

        btn_1to1 = QtWidgets.QPushButton("1:1")
        btn_1to1.setFixedWidth(32)
        btn_1to1.clicked.connect(lambda: self._view.set_zoom_exact(1.0))
        bar1.addWidget(btn_1to1)

        btn_zin = QtWidgets.QPushButton("+")
        btn_zin.setFixedWidth(26)
        btn_zin.clicked.connect(lambda: self._view.zoom_by(1.25))
        bar1.addWidget(btn_zin)

        self._zoom_lbl = QtWidgets.QLabel("100%")
        self._zoom_lbl.setMinimumWidth(40)
        self._zoom_lbl.setAlignment(QtCore.Qt.AlignCenter)
        bar1.addWidget(self._zoom_lbl)

        bar1.addSpacing(6)
        bar1.addWidget(QtWidgets.QLabel("AOV:"))
        self._aov_combo = QtWidgets.QComboBox()
        self._aov_combo.addItem("Beauty")
        self._aov_combo.currentTextChanged.connect(self._on_aov_changed)
        bar1.addWidget(self._aov_combo)

        self._btn_quad_aov = QtWidgets.QPushButton("Quad AOV")
        self._btn_quad_aov.setCheckable(True)
        self._btn_quad_aov.setToolTip("Display 2x2 AOV Contact Sheet (Beauty, Albedo, Normal, Depth)")
        self._btn_quad_aov.setStyleSheet("QPushButton:checked { background-color: #4c6e9e; color: white; font-weight: bold; }")
        self._btn_quad_aov.toggled.connect(self._on_quad_aov_toggled)
        bar1.addWidget(self._btn_quad_aov)

        bar1.addWidget(QtWidgets.QLabel("Ch:"))
        self._chan_combo = QtWidgets.QComboBox()
        self._chan_combo.addItems(["RGB", "R", "G", "B", "A", "Luma"])
        self._chan_combo.currentTextChanged.connect(self._on_channel_changed)
        bar1.addWidget(self._chan_combo)

        bar1.addStretch(1)

        btn_copy = QtWidgets.QPushButton("Copy")
        btn_copy.setToolTip("Copy displayed image to clipboard")
        btn_copy.clicked.connect(self._on_copy_clipboard)
        bar1.addWidget(btn_copy)

        btn_save = QtWidgets.QPushButton("Save Image...")
        btn_save.setToolTip("Save rendered image as PNG, JPEG, TIFF, or 32-bit EXR")
        btn_save.clicked.connect(self._on_save_as)
        bar1.addWidget(btn_save)

        btn_finder = QtWidgets.QPushButton("Finder")
        btn_finder.clicked.connect(self._on_reveal_finder)
        bar1.addWidget(btn_finder)

        self._btn_panel = QtWidgets.QPushButton("Layers")
        self._btn_panel.setCheckable(True)
        self._btn_panel.setChecked(True)
        self._btn_panel.setToolTip("Show or collapse the right-side VFB Layers & History panel")
        self._btn_panel.toggled.connect(self._on_toggle_side_panel)
        bar1.addWidget(self._btn_panel)

        root.addLayout(bar1)

        # 2. Main viewport + Collapsible Right-Side VFB Layers & History Panel
        self._splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)

        self._view = _ZoomPanView(self)
        self._view.zoomChanged.connect(self._on_zoom_changed)
        self._view.pixelHovered.connect(self._on_pixel_hovered)
        self._view.pixelClicked.connect(self._on_pixel_clicked)
        self._view.regionChanged.connect(self._on_region_changed)
        self._splitter.addWidget(self._view)

        self._side_tabs = QtWidgets.QTabWidget()
        self._side_tabs.setMinimumWidth(250)
        self._side_tabs.setMaximumWidth(340)

        # Tab 1: VFB Layers & Grading
        layers_scroll = QtWidgets.QScrollArea()
        layers_scroll.setWidgetResizable(True)
        layers_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        layers_w = QtWidgets.QWidget()
        layers_v = QtWidgets.QVBoxLayout(layers_w)
        layers_v.setContentsMargins(6, 6, 6, 6)
        layers_v.setSpacing(8)

        def _slider_row(parent_layout, label_text: str, mn: int, mx: int, val: int, fmt_val: str, slot):
            row = QtWidgets.QHBoxLayout()
            row.setSpacing(5)
            lbl = QtWidgets.QLabel(label_text)
            lbl.setMinimumWidth(82)
            sld = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            sld.setRange(mn, mx)
            sld.setValue(val)
            sld.valueChanged.connect(slot)
            val_lbl = QtWidgets.QLabel(fmt_val)
            val_lbl.setMinimumWidth(42)
            val_lbl.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            row.addWidget(lbl)
            row.addWidget(sld, 1)
            row.addWidget(val_lbl)
            parent_layout.addLayout(row)
            return sld, val_lbl

        self._histogram = _HistogramWidget()
        layers_v.addWidget(self._histogram)
        auto_row = QtWidgets.QHBoxLayout()
        btn_auto_ev = QtWidgets.QPushButton("Auto EV / WB")
        btn_auto_ev.setToolTip("Analyze 32-bit HDR buffer to compute ideal Exposure EV and White Balance")
        btn_auto_ev.clicked.connect(self._on_auto_exposure_wb)
        self._btn_clip = QtWidgets.QPushButton("Clip Zebra")
        self._btn_clip.setCheckable(True)
        self._btn_clip.setToolTip("Highlight overexposed/clipped pixels in red")
        self._btn_clip.setStyleSheet("QPushButton:checked { background-color: #a62b3a; color: white; font-weight: bold; }")
        self._btn_clip.toggled.connect(self._on_clipping_toggled)
        auto_row.addWidget(btn_auto_ev, 1)
        auto_row.addWidget(self._btn_clip)
        layers_v.addLayout(auto_row)

        preset_row = QtWidgets.QHBoxLayout()
        preset_row.addWidget(QtWidgets.QLabel("Look:"))
        self._look_combo = QtWidgets.QComboBox()
        self._look_combo.addItem("Custom", "")
        import silica_pipeline as _pl
        for _k, _spec in _pl.VFB_LOOK_PRESETS.items():
            self._look_combo.addItem(_spec["label"], _k)
        self._look_combo.currentIndexChanged.connect(self._on_look_preset_changed)
        preset_row.addWidget(self._look_combo, 1)
        layers_v.addLayout(preset_row)

        look_io = QtWidgets.QHBoxLayout()
        btn_save_look = QtWidgets.QPushButton("Save Look...")
        btn_save_look.setToolTip("Save all VFB grading sliders and Tone Curve to a .silicalook.json file")
        btn_save_look.clicked.connect(self._on_save_look)
        btn_load_look = QtWidgets.QPushButton("Load Look...")
        btn_load_look.setToolTip("Load a saved .silicalook.json grading look")
        btn_load_look.clicked.connect(self._on_load_look)
        look_io.addWidget(btn_save_look)
        look_io.addWidget(btn_load_look)
        layers_v.addLayout(look_io)

        grp_curve = QtWidgets.QGroupBox("Tone Curve (Double-Click to Reset)")
        gcv = QtWidgets.QVBoxLayout(grp_curve)
        gcv.setContentsMargins(6, 6, 6, 6)
        self._tone_curve = _ToneCurveWidget()
        self._tone_curve.curveChanged.connect(self._on_tone_curve_changed)
        gcv.addWidget(self._tone_curve)
        layers_v.addWidget(grp_curve)

        # Qt takes a single "&" in a group box title as a mnemonic and does not draw it.
        grp_color = QtWidgets.QGroupBox("Exposure && Color Grading")
        gc_v = QtWidgets.QVBoxLayout(grp_color)
        gc_v.setSpacing(5)
        lut_row = QtWidgets.QHBoxLayout()
        lut_row.addWidget(QtWidgets.QLabel("LUT:"))
        self._tm_combo = QtWidgets.QComboBox()
        self._tm_combo.addItems(list(_TONEMAP_LABELS))
        self._tm_combo.currentTextChanged.connect(self._on_tonemap_changed)
        lut_row.addWidget(self._tm_combo, 1)
        gc_v.addLayout(lut_row)
        self._ev_slider, self._ev_lbl = _slider_row(gc_v, "Exposure EV", -40, 40, 0, "0.0", self._on_ev_changed)
        self._contrast_slider, self._contrast_lbl = _slider_row(gc_v, "Contrast", -100, 100, 0, "0%", self._on_postfx_changed)
        self._sat_slider, self._sat_lbl = _slider_row(gc_v, "Saturation", 0, 200, 100, "100%", self._on_postfx_changed)
        self._hb_slider, self._hb_lbl = _slider_row(gc_v, "Highlight Burn", 0, 100, 0, "0%", self._on_postfx_changed)
        self._wb_slider, self._wb_lbl = _slider_row(gc_v, "White Bal.", 3000, 10000, 6500, "6500K", self._on_postfx_changed)
        self._wb_slider.setSingleStep(100)
        self._sh_slider, self._sh_lbl = _slider_row(gc_v, "Shadows", -100, 100, 0, "0%", self._on_postfx_changed)
        self._md_slider, self._md_lbl = _slider_row(gc_v, "Midtones", -100, 100, 0, "0%", self._on_postfx_changed)
        self._hi_slider, self._hi_lbl = _slider_row(gc_v, "Highlights", -100, 100, 0, "0%", self._on_postfx_changed)
        cube_row = QtWidgets.QHBoxLayout()
        btn_load_lut = QtWidgets.QPushButton("Load .cube LUT...")
        btn_load_lut.clicked.connect(self._on_load_cube_lut)
        btn_clear_lut = QtWidgets.QPushButton("Clear")
        btn_clear_lut.setFixedWidth(48)
        btn_clear_lut.clicked.connect(self._on_clear_cube_lut)
        cube_row.addWidget(btn_load_lut, 1)
        cube_row.addWidget(btn_clear_lut)
        gc_v.addLayout(cube_row)
        self._lut_name_lbl = QtWidgets.QLabel("3D LUT: None")
        self._lut_name_lbl.setStyleSheet("color: #8ea0b2; font-size: 11px;")
        gc_v.addWidget(self._lut_name_lbl)
        self._lut_str_slider, self._lut_str_lbl = _slider_row(gc_v, "LUT Strength", 0, 100, 100, "100%", self._on_postfx_changed)
        layers_v.addWidget(grp_color)

        grp_detail = QtWidgets.QGroupBox("Detail && Crispness")
        gd_v = QtWidgets.QVBoxLayout(grp_detail)
        gd_v.setSpacing(5)
        self._sharpen_slider, self._sharpen_lbl = _slider_row(gd_v, "Sharpen", 0, 100, 0, "0%", self._on_postfx_changed)
        layers_v.addWidget(grp_detail)

        grp_fog = QtWidgets.QGroupBox("Aerial Perspective (Z-Depth Fog)")
        gf_v = QtWidgets.QVBoxLayout(grp_fog)
        gf_v.setSpacing(5)
        self._fog_slider, self._fog_lbl = _slider_row(gf_v, "Fog Strength", 0, 100, 0, "0%", self._on_postfx_changed)
        self._fog_start_slider, self._fog_start_lbl = _slider_row(gf_v, "Fog Start", 1, 2000, 50, "50", self._on_postfx_changed)
        self._fog_end_slider, self._fog_end_lbl = _slider_row(gf_v, "Fog End", 50, 5000, 1500, "1500", self._on_postfx_changed)
        layers_v.addWidget(grp_fog)

        grp_lens = QtWidgets.QGroupBox("Lens Effects (Glare && Vignette)")
        gl_v = QtWidgets.QVBoxLayout(grp_lens)
        gl_v.setSpacing(5)
        glare_row = QtWidgets.QHBoxLayout()
        glare_row.addWidget(QtWidgets.QLabel("Glare Mode:"))
        self._glare_combo = QtWidgets.QComboBox()
        self._glare_combo.addItems(["Fog Glow", "Anamorphic", "Star 4-Way", "Fog + Anamorphic", "Fog + Star"])
        self._glare_combo.currentIndexChanged.connect(self._on_postfx_changed)
        glare_row.addWidget(self._glare_combo, 1)
        gl_v.addLayout(glare_row)
        self._bloom_slider, self._bloom_lbl = _slider_row(gl_v, "Bloom", 0, 150, 0, "0%", self._on_postfx_changed)
        self._thresh_slider, self._thresh_lbl = _slider_row(gl_v, "Threshold", 2, 50, 10, "1.0", self._on_postfx_changed)
        self._rad_slider, self._rad_lbl = _slider_row(gl_v, "Spread Size", 1, 10, 4, "4", self._on_postfx_changed)
        self._vig_slider, self._vig_lbl = _slider_row(gl_v, "Vignette", 0, 100, 0, "0%", self._on_postfx_changed)
        self._ca_slider, self._ca_lbl = _slider_row(gl_v, "Chroma Aberr.", 0, 100, 0, "0%", self._on_postfx_changed)
        self._grain_slider, self._grain_lbl = _slider_row(gl_v, "Film Grain", 0, 100, 0, "0%", self._on_postfx_changed)
        layers_v.addWidget(grp_lens)

        grp_stamp = QtWidgets.QGroupBox("Render Stamp")
        gs_v = QtWidgets.QVBoxLayout(grp_stamp)
        gs_v.setSpacing(5)
        self._stamp_chk = QtWidgets.QCheckBox("Show Render Stamp Bar")
        self._stamp_chk.toggled.connect(self._on_stamp_changed)
        gs_v.addWidget(self._stamp_chk)
        self._stamp_edit = QtWidgets.QLineEdit("Moldavite")
        self._stamp_edit.setPlaceholderText("Stamp prefix text...")
        self._stamp_edit.textChanged.connect(self._on_stamp_changed)
        gs_v.addWidget(self._stamp_edit)
        layers_v.addWidget(grp_stamp)

        btn_pfx_rst = QtWidgets.QPushButton("Reset All VFB Layers")
        btn_pfx_rst.clicked.connect(self._on_postfx_reset)
        layers_v.addWidget(btn_pfx_rst)
        layers_v.addStretch(1)
        layers_scroll.setWidget(layers_w)
        self._side_tabs.addTab(layers_scroll, "Layers")

        # Tab 2: Thumbnail Render History & A/B Wipe
        hist_panel = QtWidgets.QWidget()
        hist_layout = QtWidgets.QVBoxLayout(hist_panel)
        hist_layout.setContentsMargins(6, 6, 6, 6)
        hist_layout.setSpacing(5)
        self._hist_list = QtWidgets.QListWidget()
        self._hist_list.setIconSize(QtCore.QSize(64, 36))
        self._hist_list.setSpacing(2)
        self._hist_list.currentRowChanged.connect(self._on_history_selected)
        hist_layout.addWidget(self._hist_list, 1)

        hist_act = QtWidgets.QHBoxLayout()
        btn_note = QtWidgets.QPushButton("Note")
        btn_note.clicked.connect(self._on_history_note)
        btn_del = QtWidgets.QPushButton("Delete")
        btn_del.clicked.connect(self._on_history_delete)
        hist_act.addWidget(btn_note)
        hist_act.addWidget(btn_del)
        hist_layout.addLayout(hist_act)

        ab_row = QtWidgets.QHBoxLayout()
        btn_set_a = QtWidgets.QPushButton("Set A")
        btn_set_a.clicked.connect(self._on_set_a)
        btn_set_b = QtWidgets.QPushButton("Set B")
        btn_set_b.clicked.connect(self._on_set_b)
        ab_row.addWidget(btn_set_a)
        ab_row.addWidget(btn_set_b)
        hist_layout.addLayout(ab_row)

        self._btn_ab = QtWidgets.QPushButton("A/B Wipe Compare")
        self._btn_ab.setCheckable(True)
        self._btn_ab.toggled.connect(self._on_ab_toggled)
        hist_layout.addWidget(self._btn_ab)

        self._ab_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self._ab_slider.setRange(5, 95)
        self._ab_slider.setValue(50)
        self._ab_slider.setEnabled(False)
        self._ab_slider.valueChanged.connect(self._on_ab_split_changed)
        hist_layout.addWidget(self._ab_slider)

        self._side_tabs.addTab(hist_panel, "History")

        self._splitter.addWidget(self._side_tabs)
        self._splitter.setStretchFactor(0, 1)
        self._splitter.setStretchFactor(1, 0)
        self._splitter.setSizes([910, 270])
        root.addWidget(self._splitter, 1)

        # 3. Status bar with live render progress bar
        status_bar = QtWidgets.QHBoxLayout()
        self._info_lbl = QtWidgets.QLabel("Ready — click 'Render' to start.")
        self._progress_bar = QtWidgets.QProgressBar()
        self._progress_bar.setFixedWidth(130)
        self._progress_bar.setFixedHeight(14)
        self._progress_bar.setTextVisible(False)
        self._progress_bar.setVisible(False)
        self._pixel_lbl = QtWidgets.QLabel("Pixel: -")
        self._pixel_lbl.setAlignment(QtCore.Qt.AlignRight)
        status_bar.addWidget(self._info_lbl, 1)
        status_bar.addWidget(self._progress_bar)
        status_bar.addWidget(self._pixel_lbl)
        root.addLayout(status_bar)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.key() == QtCore.Qt.Key_F:
            self._view.fit_to_window()
        elif event.key() == QtCore.Qt.Key_1:
            self._view.set_zoom_exact(1.0)
        elif event.key() in (QtCore.Qt.Key_Plus, QtCore.Qt.Key_Equal):
            self._view.zoom_by(1.25)
        elif event.key() == QtCore.Qt.Key_Minus:
            self._view.zoom_by(1.0 / 1.25)
        elif event.key() == QtCore.Qt.Key_Escape and self._worker is not None and self._worker.isRunning():
            self.cancel_render()
        else:
            super().keyPressEvent(event)

    # --- Non-blocking Arka Plan Render & Durdur ---

    def start_async_render(self, *, ipr: bool = False, refine: bool = False) -> None:
        if self._worker is not None and self._worker.isRunning():
            if ipr:
                # The previous worker emitted its result but is still cleaning up; render the
                # update when its thread ends (_on_worker_finished).
                self._ipr_dirty = True
            return
        if not ipr:
            self._ipr_refine_timer.stop()
        started = time.monotonic()
        workspace = None
        try:
            import cycles_render

            if ipr:
                self._watch_ipr_inputs()
                workspace = TemporaryDirectory(prefix="silica-ipr-")
                ipr_spp = 4 if refine else 1
                preview_exr = str(Path(workspace.name) / "preview.exr")
                # The stage goes to the kept driver's folder: it updates its scene in place.
                _, env, meta = cycles_render.prepare_cycles_job(
                    output_exr=preview_exr, region=self._region, spp=ipr_spp, adaptive=False,
                    denoise_png=False, export_aovs=False, export_light_groups=False, warn_once=True,
                    usd_path=self._cycles_session.stage_path(), enable_motion_blur=False,
                    preview_session=self._cycles_session,
                )
            else:
                _, env, meta = cycles_render.prepare_cycles_job(region=self._region)
        except Exception as exc:
            if workspace is not None:
                workspace.cleanup()
            self._info_lbl.setText(f"Error: {exc}")
            if not ipr:
                QtWidgets.QMessageBox.warning(self, "Moldavite Render Error", str(exc))
            return

        self._btn_render.setEnabled(False)
        self._btn_stop.setEnabled(True)
        self._progress_bar.setRange(0, 0)
        self._progress_bar.setVisible(True)
        self._render_t0 = time.time()
        reg_txt = f" [Region {self._region}]" if self._region else ""
        label = _pipeline_scalar("engine_label")(meta)
        if ipr and refine:
            self._info_lbl.setText(f"Auto-IPR refining ({label}, 4 spp + Metal OIDN)...")
        elif ipr:
            self._info_lbl.setText(f"Auto-IPR updating ({label}, 1 spp)...")
        else:
            self._info_lbl.setText(f"Rendering with {label} ({meta['width']}x{meta['height']}, {meta['spp']} spp){reg_txt}... 0.0 s")
        self._tick_timer.start()

        self._worker = _RenderWorker(
            env, meta, progressive=self._btn_progressive.isChecked(), parent=self,
            preview_workspace=workspace, export_sec=time.monotonic() - started,
            metalfx_upscale=self._btn_metalfx.isChecked() and (not ipr or refine),
            preview_spp_sqrt=2 if (ipr and refine) else 1,
            preview_denoise=bool(ipr and refine),
            cycles_session=self._cycles_session if ipr else None,
        )
        self._worker.preview_ready.connect(self._on_worker_preview)
        self._worker.finished_ok.connect(self._on_worker_ok)
        self._worker.failed.connect(self._on_worker_err)
        self._worker.cancelled.connect(self._on_worker_cancelled)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.start()

    def _on_worker_finished(self) -> None:
        worker = self.sender()
        if self._worker is worker:
            self._worker = None
        worker.deleteLater()
        self._resume_pending_ipr()

    def _on_worker_preview(self, state: dict) -> None:
        image = state.pop("preview_image")
        self.load_render(None, state, add_history=False, preview_image=image)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(40)
        mfx = " + MetalFX" if state.get("metalfx_upscaled") else ""
        self._info_lbl.setText(
            f"Progressive preview (1 spp{mfx}, {state.get('elapsed_sec', 0)} s) — "
            f"Refining to final ({state.get('target_spp', '?')} spp) with {_pipeline_scalar('engine_label')(state)}..."
        )

    def cancel_render(self) -> None:
        self._ipr_timer.stop()
        self._ipr_refine_timer.stop()
        self._ipr_dirty = False
        if self._worker is not None and self._worker.isRunning():
            self._info_lbl.setText("Stopping render...")
            self._worker.cancel()

    def _on_render_tick(self) -> None:
        dt = time.time() - self._render_t0
        if self._worker is None or self._worker.preview_only:
            return
        label = _pipeline_scalar("engine_label")(self._worker._meta)
        self._info_lbl.setText(f"Rendering with {label}... {dt:.1f} s  (Click 'Stop' or press ESC to cancel)")

    def _on_worker_ok(self, state: dict) -> None:
        self._tick_timer.stop()
        self._btn_render.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._progress_bar.setVisible(False)
        if state.get("ipr_only"):
            if self._auto_ipr and not self._ipr_dirty:
                image = state.pop("preview_image")
                self.load_render(None, state, add_history=False, preview_image=image)
                mfx = " + MetalFX" if state.get("metalfx_upscaled") else ""
                label = _pipeline_scalar("engine_label")(state)
                if state.get("ipr_refined"):
                    stage = "Clean" if state.get("denoise") else "Refine"
                    oidn = " + OIDN" if state.get("denoise") else ""
                    self._info_lbl.setText(
                        f"Auto-IPR {stage} ({label}, {state.get('spp', 4)} spp{oidn}{mfx}) • "
                        f"{image.width()}×{image.height()} • {state['elapsed_sec']:.2f} s"
                    )
                else:
                    self._info_lbl.setText(
                        f"Auto-IPR Fast ({label}, 1 spp{mfx}) • {image.width()}×{image.height()} • {state['elapsed_sec']:.2f} s"
                    )
                    self._ipr_refine_timer.start()
        else:
            import silica_maya as silica
            silica._LAST_RENDER_STATE.clear()
            silica._LAST_RENDER_STATE.update(state)
            self.load_render(state.get("png"), state)
        self._resume_pending_ipr()

    def _on_worker_err(self, err: str) -> None:
        self._tick_timer.stop()
        self._btn_render.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._progress_bar.setVisible(False)
        self._info_lbl.setText(f"Error: {err[:160]}")
        if self._worker is not None and not self._worker.preview_only:
            QtWidgets.QMessageBox.warning(self, "Moldavite Render Error", err[:600])
        self._resume_pending_ipr()

    def _on_worker_cancelled(self) -> None:
        self._tick_timer.stop()
        self._btn_render.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._progress_bar.setVisible(False)
        self._info_lbl.setText("Updating Auto-IPR…" if self._ipr_dirty else "Render cancelled.")
        self._resume_pending_ipr()

    def _resume_pending_ipr(self) -> None:
        if self._auto_ipr and self._ipr_dirty:
            self._ipr_dirty = False
            self._ipr_timer.start(15)

    def _clear_ipr_jobs(self) -> None:
        for jid in self._ipr_job_ids:
            try:
                if cmds.scriptJob(exists=jid):
                    cmds.scriptJob(kill=jid, force=True)
            except Exception:
                pass
        self._ipr_job_ids.clear()
        self._clear_ipr_node_callbacks()

    def _clear_ipr_node_callbacks(self) -> None:
        from maya.api import OpenMaya

        for callback in self._ipr_node_callbacks:
            try:
                OpenMaya.MMessage.removeCallback(callback)
            except RuntimeError:
                pass
        self._ipr_node_callbacks.clear()
        self._ipr_nodes.clear()

    def _watch_ipr_inputs(self) -> None:
        import silica_maya as silica
        from maya.api import OpenMaya

        lights = set(cmds.ls(lights=True, long=True) or ())
        camera = silica.resolve_render_camera(None, silica.get_active_model_panel())  # the camera the IPR renders
        cameras = set(cmds.ls(camera, long=True) or ()) if camera else set()
        proxies = set()
        if cmds.pluginInfo("mayaUsdPlugin", q=True, loaded=True):
            proxies.update(cmds.ls(type="mayaUsdProxyShape", long=True) or ())
        sources = lights | cameras | proxies
        nodes = sources | set(cmds.ls(materials=True, long=True) or ()) | set(cmds.ls(textures=True, long=True) or ())
        meshes = set(cmds.ls(type="mesh", long=True) or ())
        nodes.update(meshes)
        nodes.update(cmds.ls(type="polyCrease", long=True) or ())
        nodes.add(silica.ensure_globals_node())  # Render Settings
        for source in sources:
            nodes.update(cmds.listRelatives(source, parent=True, fullPath=True) or ())
            nodes.update(cmds.listRelatives(source, shapes=True, fullPath=True) or ())
        if nodes == self._ipr_nodes:
            return
        self._clear_ipr_node_callbacks()
        self._ipr_nodes = nodes
        changes = OpenMaya.MNodeMessage.kAttributeSet | OpenMaya.MNodeMessage.kConnectionMade | OpenMaya.MNodeMessage.kConnectionBroken

        import cycles_render

        def attribute_changed(message, _plug, _other, _client):
            # Not for what an export changes while it moves the scene's time and back (the signal is queued:
            # by the time it arrives the export has ended).
            if message & changes and not cycles_render.probing_time():
                self._ipr_input_changed.emit()

        def mesh_dirty(_node, plug, _client):
            # A historyless crease edit can dirty the shape's crease data directly.
            if (plug.partialName(useLongNames=True) in ("creaseData", "creaseVertexData")
                    and not cycles_render.probing_time()):
                self._ipr_input_changed.emit()

        for node in nodes:
            selection = OpenMaya.MSelectionList()
            try:
                selection.add(node)
                obj = selection.getDependNode(0)
                self._ipr_node_callbacks.append(OpenMaya.MNodeMessage.addAttributeChangedCallback(obj, attribute_changed))
                if node in meshes:
                    self._ipr_node_callbacks.append(OpenMaya.MNodeMessage.addNodeDirtyPlugCallback(obj, mesh_dirty))
            except (RuntimeError, TypeError):
                continue

    def _on_auto_ipr_toggled(self, checked: bool) -> None:
        self._auto_ipr = bool(checked)
        self._clear_ipr_jobs()
        self._ipr_refine_timer.stop()
        if self._auto_ipr:
            reset_events = {"NewSceneOpened", "SceneOpened"}
            self._ipr_time = cmds.currentTime(query=True)
            for ev in ("DragRelease", "timeChanged", "Undo", "Redo", "DagObjectCreated", *sorted(reset_events)):
                try:
                    callback = (self._on_ipr_scene_replaced if ev in reset_events else
                                self._on_ipr_time_changed if ev == "timeChanged" else self._schedule_ipr_update)
                    jid = cmds.scriptJob(event=[ev, callback], protected=True)
                    self._ipr_job_ids.append(jid)
                except Exception:
                    pass
            self._info_lbl.setText("Auto-IPR enabled — fast interactive + automatic OIDN refinement.")
            self._schedule_ipr_update()
        else:
            self._ipr_timer.stop()
            self._ipr_dirty = False
            if self._worker is not None and self._worker.isRunning() and self._worker.preview_only:
                self._worker.cancel()
            self._cycles_session.close()
            self._info_lbl.setText("Auto-IPR disabled.")

    def _on_ipr_time_changed(self) -> None:
        """A new frame updates the preview; a timeChanged that leaves the frame where it was does not."""
        current = cmds.currentTime(query=True)
        if current == getattr(self, "_ipr_time", None):
            return
        self._ipr_time = current
        self._schedule_ipr_update()

    def _on_ipr_scene_replaced(self) -> None:
        self._clear_ipr_node_callbacks()
        self._ipr_refine_timer.stop()
        if self._worker is not None and self._worker.isRunning() and self._worker.preview_only:
            self._worker.cancel()
        self._cycles_session.forget_scene()  # the kept Cycles process stays; its scene is rebuilt
        self._schedule_ipr_update()

    def _schedule_ipr_update(self) -> None:
        import cycles_render

        # An export moving the scene's time and back (MayaUSD's motion samples, a USD proxy's time rate:
        # cycles_render.probing_time) sends timeChanged and changes time-driven attributes; the frame the
        # preview shows has not changed.
        if not self._auto_ipr or cycles_render.probing_time():
            return
        self._ipr_refine_timer.stop()
        if self._worker is not None and self._worker.isRunning():
            self._ipr_dirty = True
            if self._worker.is_ipr_refine or (self._worker.preview_only and not self._worker.uses_preview_session):
                self._worker.cancel()
            return
        self._ipr_timer.start(45)

    def _on_ipr_debounce_fire(self) -> None:
        if self._auto_ipr:
            self.start_async_render(ipr=True, refine=False)

    def _on_ipr_refine_fire(self) -> None:
        if self._auto_ipr and not self._ipr_dirty and (self._worker is None or not self._worker.isRunning()):
            self.start_async_render(ipr=True, refine=True)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._btn_auto_ipr.setChecked(False)
        self._auto_ipr = False
        self.cancel_render()
        self._ipr_timer.stop()
        self._ipr_refine_timer.stop()
        self._clear_ipr_jobs()
        self._cycles_session.close()
        super().closeEvent(event)

    # --- Goruntu Yukleme, AOV, Kanal, EV, A/B Wipe ---

    @staticmethod
    def _display_exr_path(info: dict) -> str | None:
        """The HDR buffer to display: the denoised beauty when it exists, else the raw beauty."""
        denoised = info.get("denoised_exr")
        if denoised and Path(denoised).is_file():
            return denoised
        return info.get("exr")

    def _load_hdr_exr(self, exr_path: str | None) -> tuple[int, int, array.array, array.array | None] | None:
        """32-bit float EXR dosyasini (RGB + Alpha) kirpmasiz gercek HDR pozlama, Glow ve Alpha inceleme icin yukler."""
        if not exr_path or not Path(exr_path).exists():
            return None
        try:
            import silica_maya as silica
            oiiotool = silica._find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
            w, h, rgb = read_exr_pixels(exr_path, oiiotool, (0, 1, 2),
                                         ffmpeg=silica._find_tool("ffmpeg"), as_array=True)
            alpha = None
            if oiiotool:
                try:
                    aw, ah, pixels = read_exr_pixels(exr_path, oiiotool, ("A",), as_array=True)
                    if (aw, ah) == (w, h):
                        alpha = pixels
                except (ValueError, OSError, subprocess.CalledProcessError):
                    pass
            return w, h, rgb, alpha
        except Exception:
            pass
        return None

    def _load_depth_exr(self, exr_path: str | None):
        """Loads 32-bit float Z-Depth AOV EXR into a top-down 2D NumPy float32 array for live Aerial Perspective fog."""
        if _np is None or not exr_path or not Path(exr_path).is_file():
            return None
        try:
            import silica_maya as silica
            oiiotool = silica._find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
            if not oiiotool:
                return None
            return read_exr_pixels(exr_path, oiiotool, (0,))[:, :, 0]
        except Exception:
            return None

    def _refresh_hdr_color_space(self, exr_path: str | None) -> None:
        self._hdr_color_space = ""
        self._hdr_chromaticities = None
        if not exr_path or "rendering_space" in self._info:
            return
        try:
            import silica_maya as silica
            import silica_pipeline as pipeline
            oiiotool = silica._find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
            if oiiotool:
                self._hdr_color_space, self._hdr_chromaticities = pipeline.read_exr_color_space(Path(exr_path), oiiotool)
        except Exception:
            pass

    def _hdr_display_context(self) -> tuple[str, str, str, str, object]:
        info = getattr(self, "_info", None) or {}
        space = str(info.get("rendering_space", "")).strip() or str(getattr(self, "_hdr_color_space", "")).strip()
        chrom = None if "rendering_space" in info else getattr(self, "_hdr_chromaticities", None)
        ocio_cfg = str(info.get("render_ocio_config", "")).strip()
        display = str(info.get("maya_display", "")).strip()
        view = str(info.get("maya_view", "")).strip()
        if not (ocio_cfg and display and view) and cmds is not None:
            try:
                import cycles_render
                ctx = cycles_render.resolve_maya_display_context(cmds)
                ocio_cfg = ocio_cfg or ctx["render_ocio_config"]
                display = display or ctx["maya_display"]
                view = view or ctx["maya_view"]
            except Exception:
                pass
        return space, ocio_cfg, display, view, chrom

    def load_render(self, png_path: Path | str | None, info: dict | None = None, add_history: bool = True,
                    preview_image: QtGui.QImage | None = None) -> None:
        self._info = dict(info or {})
        self._aov_images.clear()
        exr_path = self._display_exr_path(self._info)
        self._hdr_data = self._load_hdr_exr(exr_path)
        if hasattr(self, "_refresh_hdr_color_space"):
            self._refresh_hdr_color_space(exr_path)
        self._light_mix_active = False
        aov_exrs = self._info.get("aov_exr_paths") or {}
        self._depth_data = self._load_depth_exr(aov_exrs.get("depth"))
        p = Path(str(png_path)) if png_path else None
        img = QtGui.QImage(str(p)) if p and p.exists() else preview_image
        if img is not None and not img.isNull():
            beauty = img if img.hasAlphaChannel() else img.convertToFormat(QtGui.QImage.Format_RGB888)
            self._orig_image = beauty
            self._aov_images["Beauty"] = beauty
            if self._region is not None:
                x_scale = beauty.width() / self._info.get("width", beauty.width())
                y_scale = beauty.height() / self._info.get("height", beauty.height())
                x0, y0, x1, y1 = self._region
                with QtCore.QSignalBlocker(self._view):
                    self._view.set_region_coords((round(x0 * x_scale), round(y0 * y_scale),
                                                  round(x1 * x_scale), round(y1 * y_scale)))

            # AOV onizlemelerini yukle
            for k, ap in (self._info.get("aov_pngs") or {}).items():
                if Path(ap).exists():
                    aimg = QtGui.QImage(ap)
                    if not aimg.isNull():
                        self._aov_images[k.capitalize()] = aimg.convertToFormat(QtGui.QImage.Format_RGB888)

            self._aov_combo.blockSignals(True)
            self._aov_combo.clear()
            self._aov_combo.addItems(list(self._aov_images.keys()))
            self._active_aov = "Beauty"
            self._aov_combo.blockSignals(False)

            self._apply_display_adjustments(fit=(len(self._history) == 0))
            if add_history:
                reg = " [R]" if self._info.get("region") else ""
                engine = _pipeline_scalar("engine_label")(self._info).partition(" ")[0]
                label = (
                    f"#{len(self._history) + 1}{reg} | {engine} | {beauty.width()}x{beauty.height()} "
                    f"| {self._info.get('spp', '?')}spp | {self._info.get('elapsed_sec', '?')}s"
                )
                self._history.append((label, beauty.copy(), dict(self._info)))
                thumb = QtGui.QPixmap.fromImage(
                    beauty.scaled(64, 36, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
                )
                item = QtWidgets.QListWidgetItem(QtGui.QIcon(thumb), label)
                self._hist_list.blockSignals(True)
                self._hist_list.addItem(item)
                self._hist_list.setCurrentRow(len(self._history) - 1)
                self._hist_list.blockSignals(False)
        self._update_info_label()

    def _update_info_label(self) -> None:
        st = self._info
        w = self._orig_image.width() if self._orig_image else st.get("width", "?")
        h = self._orig_image.height() if self._orig_image else st.get("height", "?")
        aovs_txt = ", ".join(st.get("aovs", [])) or "None"
        reg_txt = f"  |  Region: {self._region}" if self._region else ""
        self._info_lbl.setText(
            f"{w}x{h}  |  {st.get('spp', '?')} spp ({_pipeline_scalar('engine_label')(st)})  |  "
            f"Time: {st.get('elapsed_sec', '?')} s  |  OIDN: {'On' if st.get('denoise') else 'Off'}  |  "
            f"AOVs: {aovs_txt}{reg_txt}"
        )

    def _compose_ab(self, img_a: QtGui.QImage, img_b: QtGui.QImage) -> QtGui.QImage:
        w, h = img_a.width(), img_a.height()
        b_scaled = img_b if (img_b.width() == w and img_b.height() == h) else img_b.scaled(w, h)
        out = img_a.copy()
        split_x = max(1, min(w - 1, int(w * self._ab_split)))
        painter = QtGui.QPainter(out)
        painter.drawImage(
            QtCore.QRect(split_x, 0, w - split_x, h),
            b_scaled,
            QtCore.QRect(split_x, 0, w - split_x, h),
        )
        painter.setPen(QtGui.QPen(QtGui.QColor(0, 220, 255), 2))
        painter.drawLine(split_x, 0, split_x, h)
        painter.end()
        return out

    def _tonemap_hdr_to_qimage(self, hdr_tuple, *, rgb=None) -> QtGui.QImage:
        w, h, data = hdr_tuple[0], hdr_tuple[1], hdr_tuple[2]
        alpha_data = hdr_tuple[3] if len(hdr_tuple) > 3 else None
        base_exp = float(self._info.get("exposure", 1.0))
        gain = base_exp * (2.0 ** self._ev)
        tm = self._tonemap_view
        ch = self._channel

        if _np is not None:
            if ch == "A":
                if alpha_data is not None:
                    a_u8 = _np.clip(_np.frombuffer(alpha_data, dtype=_np.float32).reshape(h, w) * 255.0 + 0.5, 0, 255).astype(_np.uint8)
                else:
                    a_u8 = _np.full((h, w), 255, dtype=_np.uint8)
                u8 = _np.repeat(a_u8[:, :, None], 3, axis=2)
                return QtGui.QImage(_np.ascontiguousarray(u8).tobytes(), w, h, w * 3, QtGui.QImage.Format_RGB888).copy()
            import silica_pipeline as pipeline
            if rgb is None:
                rgb = _np.frombuffer(data, dtype=_np.float32).reshape(h, w, 3)
            x = _np.maximum(rgb * gain, 0.0)
            x = pipeline.apply_hdr_postfx_np(
                x,
                bloom_intensity=self._bloom,
                bloom_threshold=self._bloom_threshold,
                bloom_radius=self._bloom_radius,
                glare_type=self._glare_type,
                vignette=self._vignette,
                wb_kelvin=self._wb_kelvin,
                highlight_burn=self._highlight_burn,
                depth_arr=self._depth_data,
                depth_fog_strength=self._fog_strength,
                fog_start=self._fog_start,
                fog_end=self._fog_end,
            )
            space, ocio_cfg, maya_disp, maya_vw, chrom = (
                self._hdr_display_context() if hasattr(self, "_hdr_display_context") else ("", "", "", "", None)
            )
            srgb = pipeline.tonemap_display_np(
                x,
                _TONEMAP_LABELS.get(tm, "aces"),
                2.2,
                rendering_space=space,
                render_ocio_config=ocio_cfg,
                maya_display=maya_disp,
                maya_view=maya_vw,
                chromaticities=chrom,
            )
            srgb = pipeline.apply_display_grading_np(
                srgb,
                contrast=self._contrast,
                saturation=self._saturation,
                sharpen=self._sharpen,
            )
            srgb = pipeline.apply_cinematic_postfx_np(
                srgb,
                shadows=self._shadows,
                midtones=self._midtones,
                highlights=self._highlights,
                chroma_aberration=self._chroma_aberration,
                film_grain=self._film_grain,
            )
            srgb = pipeline.apply_tone_curve_np(srgb, self._tone_curve_points)
            if self._cube_lut is not None:
                srgb = pipeline.apply_cube_lut_np(srgb, self._cube_lut, self._cube_lut_strength)
            u8 = _np.clip(srgb * 255.0 + 0.5, 0.0, 255.0).astype(_np.uint8)
            if ch == "R":
                u8 = _np.repeat(u8[:, :, 0:1], 3, axis=2)
            elif ch == "G":
                u8 = _np.repeat(u8[:, :, 1:2], 3, axis=2)
            elif ch == "B":
                u8 = _np.repeat(u8[:, :, 2:3], 3, axis=2)
            elif ch == "Luma":
                lum = (0.2126 * u8[:, :, 0] + 0.7152 * u8[:, :, 1] + 0.0722 * u8[:, :, 2]).astype(_np.uint8)
                u8 = _np.repeat(lum[:, :, None], 3, axis=2)
            buf = _np.ascontiguousarray(u8).tobytes()
            return QtGui.QImage(buf, w, h, w * 3, QtGui.QImage.Format_RGB888).copy()

        out = bytearray(w * h * 3)
        row_floats = w * 3

        curve = {
            "aces": _pipeline_scalar("aces_fit_scalar"),
            "filmic": _pipeline_scalar("narkowicz_scalar"),
            "reinhard": lambda value: value / (1.0 + value),
        }.get(_TONEMAP_LABELS.get(tm, "aces"))

        def _map_val(v: float) -> int:
            x = v * gain
            if x <= 0.0:
                return 0
            if curve is not None:
                x = curve(x)
            if x >= 1.0:
                return 255
            if x <= 0.0031308:
                return int(x * 12.92 * 255.0 + 0.5)
            return int((1.055 * (x ** (1.0 / 2.4)) - 0.055) * 255.0 + 0.5)

        for y in range(h):
            src_row = y * row_floats
            dst_row = y * row_floats
            for x in range(w):
                si = src_row + x * 3
                di = dst_row + x * 3
                r = _map_val(data[si])
                g = _map_val(data[si + 1])
                b = _map_val(data[si + 2])
                if ch == "RGB":
                    out[di], out[di + 1], out[di + 2] = r, g, b
                elif ch == "R":
                    out[di] = out[di + 1] = out[di + 2] = r
                elif ch == "G":
                    out[di] = out[di + 1] = out[di + 2] = g
                elif ch == "B":
                    out[di] = out[di + 1] = out[di + 2] = b
                else:
                    lum = int(0.2126 * r + 0.7152 * g + 0.0722 * b)
                    out[di] = out[di + 1] = out[di + 2] = lum
        return QtGui.QImage(bytes(out), w, h, w * 3, QtGui.QImage.Format_RGB888).copy()

    def _paint_render_stamp(self, img: QtGui.QImage) -> QtGui.QImage:
        if not self._render_stamp_enabled or img.isNull():
            return img
        import silica_pipeline as pipeline
        text = pipeline.format_render_stamp(self._info, self._render_stamp_prefix)
        out = img.copy()
        w, h = out.width(), out.height()
        bar_h = max(20, min(32, int(h * 0.032)))
        painter = QtGui.QPainter(out)
        painter.fillRect(0, h - bar_h, w, bar_h, QtGui.QColor(12, 14, 18, 200))
        font = painter.font()
        font.setPixelSize(max(11, bar_h - 9))
        painter.setFont(font)
        painter.setPen(QtGui.QColor(232, 238, 245))
        painter.drawText(QtCore.QRect(8, h - bar_h, w - 16, bar_h), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, text)
        painter.end()
        return out

    def _finalize_display(self, disp: QtGui.QImage | None = None, fit: bool = False) -> None:
        self._last_rgba_image = None
        show_alpha = (
            self._active_aov == "Beauty"
            and self._channel == "RGB"
            and (self._transparent_bg or bool(self._info.get("transparent_background")))
            and self._hdr_data is not None
            and len(self._hdr_data) > 3
            and self._hdr_data[3] is not None
            and _np is not None
            and (disp is None or (disp.width(), disp.height()) == self._hdr_data[:2])
        )
        if show_alpha:
            w, h, rgb_data, alpha_data = self._hdr_data
            af = _np.frombuffer(alpha_data, dtype=_np.float32).reshape(h, w)
            if disp is None:
                # Display adjustments or a Light Mixer edit: the straight colour of the current HDR pixels
                # through the Frame Buffer's view transform.
                associated = _np.frombuffer(rgb_data, dtype=_np.float32).reshape(h, w, 3)
                straight, visible = straight_rgb_np(associated, af)
                src = self._tonemap_hdr_to_qimage(self._hdr_data, rgb=straight)
            else:
                # The written still (or an 8-bit adjustment of it) already holds the render's straight display
                # colour, with its own tonemap, exposure, gamma and Post-FX.
                visible = visible_alpha_np(af)
                src = disp.convertToFormat(QtGui.QImage.Format_RGB888)
            af = _np.clip(_np.where(visible, af, 0.0), 0.0, 1.0)
            rgb = _np.frombuffer(src.constBits(), dtype=_np.uint8).reshape(h, src.bytesPerLine())[:, :w * 3]
            rgba = _np.empty((h, w, 4), dtype=_np.uint8)
            rgba[:, :, :3] = _np.where(visible[:, :, None], rgb.reshape(h, w, 3), 0)
            rgba[:, :, 3] = (af * 255.0 + 0.5).astype(_np.uint8)
            rgba_img = QtGui.QImage(rgba.tobytes(), w, h, w * 4, QtGui.QImage.Format_RGBA8888).copy()
            self._last_rgba_image = self._paint_render_stamp(rgba_img)
            yy, xx = _np.ogrid[0:h, 0:w]
            chk = (((yy // 12) + (xx // 12)) & 1).astype(_np.float32)
            bg = (chk * 34.0 + 48.0)[:, :, None]
            coverage = af[:, :, None]
            comp = (rgba[:, :, :3] * coverage + bg * (1.0 - coverage) + 0.5).astype(_np.uint8)
            disp = QtGui.QImage(comp.tobytes(), w, h, w * 3, QtGui.QImage.Format_RGB888).copy()
        elif disp is None:
            disp = self._tonemap_hdr_to_qimage(self._hdr_data)
        elif self._hdr_data is None and self._active_aov == "Beauty" and self._channel == "RGB":
            if not disp.hasAlphaChannel() and self._orig_image.hasAlphaChannel():
                disp.setAlphaChannel(self._orig_image.convertToFormat(QtGui.QImage.Format_Alpha8))
        disp = self._paint_render_stamp(disp)
        self._last_displayed_image = disp
        if hasattr(self, "_histogram"):
            self._histogram.set_image(disp)
        view_img = disp
        if self._clipping_warning and _np is not None and not disp.isNull():
            src_c = disp.convertToFormat(QtGui.QImage.Format_RGB888)
            cw, ch_px = src_c.width(), src_c.height()
            cbpl = src_c.bytesPerLine()
            carr = _np.frombuffer(bytes(src_c.constBits()), dtype=_np.uint8).reshape(ch_px, cbpl)[:, :cw * 3].reshape(ch_px, cw, 3).copy()
            clipped = (carr[:, :, 0] >= 253) | (carr[:, :, 1] >= 253) | (carr[:, :, 2] >= 253)
            carr[clipped] = _np.array([255, 28, 60], dtype=_np.uint8)
            view_img = QtGui.QImage(_np.ascontiguousarray(carr).tobytes(), cw, ch_px, cw * 3, QtGui.QImage.Format_RGB888).copy()
        self._view.set_image(view_img, fit=fit)

    def _compose_quad_aov(self) -> QtGui.QImage | None:
        if not self._aov_images:
            return None
        order = [k for k in ("Beauty", "Albedo", "Normal", "Depth") if k in self._aov_images]
        for k in self._aov_images:
            if k not in order:
                order.append(k)
        tiles = order[:4]
        if not tiles:
            return None
        ref = self._aov_images[tiles[0]]
        w, h = ref.width(), ref.height()
        half_w, half_h = max(1, w // 2), max(1, h // 2)
        canvas = QtGui.QImage(half_w * 2, half_h * 2, QtGui.QImage.Format_RGB888)
        canvas.fill(QtGui.QColor(18, 20, 24))
        painter = QtGui.QPainter(canvas)
        font = painter.font()
        font.setBold(True)
        font.setPixelSize(max(11, min(16, half_h // 16)))
        painter.setFont(font)
        slots = [(0, 0), (half_w, 0), (0, half_h), (half_w, half_h)]
        for name, (ox, oy) in zip(tiles, slots):
            img = self._aov_images[name].scaled(half_w, half_h, QtCore.Qt.IgnoreAspectRatio, QtCore.Qt.SmoothTransformation)
            painter.drawImage(ox, oy, img)
            painter.fillRect(ox + 6, oy + 6, 86, 22, QtGui.QColor(12, 14, 18, 190))
            painter.setPen(QtGui.QColor(235, 242, 250))
            painter.drawText(QtCore.QRect(ox + 12, oy + 6, 78, 22), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, name)
        painter.setPen(QtGui.QPen(QtGui.QColor(70, 78, 92), 2))
        painter.drawLine(half_w, 0, half_w, half_h * 2)
        painter.drawLine(0, half_h, half_w * 2, half_h)
        painter.end()
        return canvas

    def _apply_display_adjustments(self, fit: bool = False) -> None:
        base = self._aov_images.get(self._active_aov, self._orig_image)
        if base is None or base.isNull():
            return
        if self._quad_aov_mode and len(self._aov_images) >= 2:
            quad = self._compose_quad_aov()
            if quad is not None:
                self._last_rgba_image = None
                self._last_displayed_image = quad
                self._view.set_image(quad, fit=fit)
                return
        if self._ab_enabled and self._slot_a is not None and self._slot_b is not None:
            base = self._compose_ab(self._slot_a, self._slot_b)
            self._last_rgba_image = None
            self._last_displayed_image = base
            self._view.set_image(base, fit=fit)
            return

        has_curve = any(abs(x - y) > 1e-4 for x, y in self._tone_curve_points)
        has_postfx = (
            (self._bloom > 0.001)
            or (self._vignette > 0.001)
            or (self._wb_kelvin != 6500)
            or (self._highlight_burn > 0.001)
            or (abs(self._contrast) > 0.001)
            or (abs(self._saturation - 1.0) > 0.001)
            or (self._sharpen > 0.001)
            or (self._fog_strength > 0.001)
            or (abs(self._shadows) > 0.001)
            or (abs(self._midtones) > 0.001)
            or (abs(self._highlights) > 0.001)
            or (self._chroma_aberration > 0.001)
            or (self._film_grain > 0.001)
            or has_curve
            or (self._cube_lut is not None)
        )
        if self._active_aov == "Beauty" and self._hdr_data is not None and (
            self._light_mix_active or abs(self._ev) >= 1e-4 or self._tonemap_view != _DEFAULT_TONEMAP_LABEL
            or self._channel != "RGB" or has_postfx
        ):
            self._finalize_display(fit=fit)
            return

        if self._channel == "RGB" and abs(self._ev) < 1e-4 and not has_postfx:
            self._finalize_display(base, fit=fit)
            return

        src = base.convertToFormat(QtGui.QImage.Format_RGB888)
        w, h = src.width(), src.height()
        gain = 2.0 ** self._ev
        bpl = src.bytesPerLine()
        raw = bytes(src.constBits())
        ch = self._channel

        if _np is not None:
            import silica_pipeline as pipeline
            arr = _np.frombuffer(raw, dtype=_np.uint8).reshape(h, bpl)[:, :w * 3].reshape(h, w, 3)
            srgb = _np.clip((arr.astype(_np.float32) / 255.0) * gain, 0.0, 1.0)
            srgb = pipeline.apply_display_grading_np(
                srgb,
                contrast=self._contrast,
                saturation=self._saturation,
                sharpen=self._sharpen,
            )
            srgb = pipeline.apply_cinematic_postfx_np(
                srgb,
                shadows=self._shadows,
                midtones=self._midtones,
                highlights=self._highlights,
                chroma_aberration=self._chroma_aberration,
                film_grain=self._film_grain,
            )
            srgb = pipeline.apply_tone_curve_np(srgb, self._tone_curve_points)
            if self._cube_lut is not None:
                srgb = pipeline.apply_cube_lut_np(srgb, self._cube_lut, self._cube_lut_strength)
            u8 = _np.clip(srgb * 255.0 + 0.5, 0.0, 255.0).astype(_np.uint8)
            if ch == "R":
                u8 = _np.repeat(u8[:, :, 0:1], 3, axis=2)
            elif ch == "G":
                u8 = _np.repeat(u8[:, :, 1:2], 3, axis=2)
            elif ch == "B":
                u8 = _np.repeat(u8[:, :, 2:3], 3, axis=2)
            elif ch == "Luma":
                lum = (0.2126 * u8[:, :, 0] + 0.7152 * u8[:, :, 1] + 0.0722 * u8[:, :, 2]).astype(_np.uint8)
                u8 = _np.repeat(lum[:, :, None], 3, axis=2)
            disp = QtGui.QImage(_np.ascontiguousarray(u8).tobytes(), w, h, w * 3, QtGui.QImage.Format_RGB888).copy()
            self._finalize_display(disp, fit=fit)
            return

        lut = [min(255, max(0, int(round(i * gain)))) for i in range(256)]
        out = bytearray(w * h * 3)
        for y in range(h):
            row_in = y * bpl
            row_out = y * w * 3
            for x in range(w):
                idx_in = row_in + x * 3
                idx_out = row_out + x * 3
                r = lut[raw[idx_in]]
                g = lut[raw[idx_in + 1]]
                b = lut[raw[idx_in + 2]]
                if ch == "RGB":
                    out[idx_out], out[idx_out + 1], out[idx_out + 2] = r, g, b
                elif ch == "R":
                    out[idx_out] = out[idx_out + 1] = out[idx_out + 2] = r
                elif ch == "G":
                    out[idx_out] = out[idx_out + 1] = out[idx_out + 2] = g
                elif ch == "B":
                    out[idx_out] = out[idx_out + 1] = out[idx_out + 2] = b
                else:
                    lum = int(0.2126 * r + 0.7152 * g + 0.0722 * b)
                    out[idx_out] = out[idx_out + 1] = out[idx_out + 2] = lum

        disp = QtGui.QImage(bytes(out), w, h, w * 3, QtGui.QImage.Format_RGB888).copy()
        self._finalize_display(disp, fit=fit)

    def _on_zoom_changed(self, factor: float) -> None:
        self._zoom_lbl.setText(f"{int(round(factor * 100))}%")

    def _on_pixel_hovered(self, x: int, y: int, r: int, g: int, b: int) -> None:
        if self._hdr_data is not None and self._active_aov == "Beauty":
            hw, hh, hdata = self._hdr_data[0], self._hdr_data[1], self._hdr_data[2]
            adata = self._hdr_data[3] if len(self._hdr_data) > 3 else None
            if 0 <= x < hw and 0 <= y < hh:
                si = (y * hw + x) * 3
                hr, hg, hb = hdata[si], hdata[si + 1], hdata[si + 2]
                a_txt = f" A:{adata[y * hw + x]:.2f}" if adata is not None else ""
                self._pixel_lbl.setText(f"X:{x} Y:{y}  |  HDR: ({hr:.3f}, {hg:.3f}, {hb:.3f}{a_txt})  |  sRGB: ({r}, {g}, {b})")
                return
        self._pixel_lbl.setText(f"X:{x} Y:{y}  |  RGB: ({r}, {g}, {b})")

    def _on_region_toggled(self, checked: bool) -> None:
        if checked and self._btn_crypto.isChecked():
            self._btn_crypto.setChecked(False)
        self._view.set_region_mode(checked)

    def _load_cryptomatte_ids(self) -> bool:
        if _np is None:
            return False
        aov_exrs = self._info.get("aov_exr_paths") or {}
        crypto_path = aov_exrs.get("cryptomatte")
        if not crypto_path or not Path(crypto_path).is_file():
            return False
        import silica_maya as silica
        oiiotool = silica._find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
        if not oiiotool:
            return False
        try:
            try:
                pixels = read_exr_pixels(crypto_path, oiiotool, ("Cryptomatte00.R",))
            except ValueError:
                pixels = read_exr_pixels(crypto_path, oiiotool, (0,))
        except (OSError, subprocess.CalledProcessError, ValueError):
            return False
        self._crypto_ids = pixels[:, :, 0]
        self._crypto_manifest = {}
        try:
            info = subprocess.run([oiiotool, "--info", "-v", str(crypto_path)], capture_output=True, text=True)
            for ln in (info.stdout or "").splitlines():
                if "manifest" in ln and "{" in ln:
                    raw_json = ln[ln.find("{"):ln.rfind("}") + 1].replace('\\"', '"')
                    parsed = json.loads(raw_json)
                    for obj_name, hex_id in parsed.items():
                        self._crypto_manifest[str(hex_id).lower()] = str(obj_name)
                    break
        except Exception:
            pass
        return True

    def _on_crypto_toggled(self, checked: bool) -> None:
        if checked:
            if self._btn_region.isChecked():
                self._btn_region.setChecked(False)
            self._crypto_ids = None
            self._crypto_mask_u8 = None
            self._btn_save_mask.setEnabled(False)
            if not self._load_cryptomatte_ids():
                self._btn_crypto.setChecked(False)
                self._info_lbl.setText("Enable Export AOVs + Cryptomatte AOV in Render Settings and render first.")
                return
            self._view.set_pick_mode(True)
            self._info_lbl.setText("Cryptomatte Picker active — click any object to highlight its matte.")
        else:
            self._view.set_pick_mode(False)
            self._crypto_mask_u8 = None
            self._btn_save_mask.setEnabled(False)
            self._apply_display_adjustments(fit=False)

    def _on_pixel_clicked(self, x: int, y: int) -> None:
        if not self._btn_crypto.isChecked() or self._crypto_ids is None or _np is None:
            return
        import struct as _struct
        h, w = self._crypto_ids.shape
        if not (0 <= x < w and 0 <= y < h):
            return
        picked_f = float(self._crypto_ids[y, x])
        hex_id = f"{_struct.unpack('<I', _struct.pack('<f', picked_f))[0]:08x}"
        mask = (self._crypto_ids == picked_f)
        px_count = int(_np.count_nonzero(mask))
        self._crypto_mask_u8 = (mask.astype(_np.uint8) * 255)
        self._btn_save_mask.setEnabled(px_count > 0)
        base = self._last_displayed_image or self._orig_image
        if base is not None and base.width() == w and base.height() == h:
            src = base.convertToFormat(QtGui.QImage.Format_RGB888)
            bpl = src.bytesPerLine()
            arr = _np.frombuffer(bytes(src.constBits()), dtype=_np.uint8).reshape(h, bpl)[:, :w * 3].reshape(h, w, 3).astype(_np.float32)
            tint = _np.array([25.0, 235.0, 255.0], dtype=_np.float32)
            arr[mask] = arr[mask] * 0.45 + tint * 0.55
            u8 = _np.clip(arr + 0.5, 0, 255).astype(_np.uint8)
            overlay = QtGui.QImage(_np.ascontiguousarray(u8).tobytes(), w, h, w * 3, QtGui.QImage.Format_RGB888).copy()
            self._view.set_image(overlay, fit=False)
        obj_name = self._crypto_manifest.get(hex_id, f"ID #{hex_id}")
        self._info_lbl.setText(f"Cryptomatte Selected: {obj_name} ({px_count} px) — click 'Save Mask' to export PNG.")

    def _on_save_crypto_mask(self) -> None:
        if self._crypto_mask_u8 is None or _np is None:
            return
        h, w = self._crypto_mask_u8.shape
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save Cryptomatte Mask PNG", "cryptomatte_mask.png", "PNG (*.png)")
        if path:
            rgb = _np.repeat(self._crypto_mask_u8[:, :, None], 3, axis=2)
            img = QtGui.QImage(_np.ascontiguousarray(rgb).tobytes(), w, h, w * 3, QtGui.QImage.Format_RGB888).copy()
            img.save(path, "PNG")
            self._info_lbl.setText(f"Saved Cryptomatte mask: {Path(path).name}")

    def _on_region_changed(self, coords) -> None:
        if coords and self._orig_image is not None:
            width, height = self._orig_image.width(), self._orig_image.height()
            x_scale = self._info.get("width", width) / width
            y_scale = self._info.get("height", height) / height
            x0, y0, x1, y1 = coords
            coords = (round(x0 * x_scale), round(y0 * y_scale), round(x1 * x_scale), round(y1 * y_scale))
        self._region = coords
        self._update_info_label()

    def _on_aov_changed(self, text: str) -> None:
        if text:
            self._active_aov = text
            self._apply_display_adjustments(fit=False)

    def _on_channel_changed(self, text: str) -> None:
        self._channel = text
        self._apply_display_adjustments(fit=False)

    def _on_tonemap_changed(self, text: str) -> None:
        if text:
            self._tonemap_view = text
            self._apply_display_adjustments(fit=False)

    def _on_ev_changed(self, val: int) -> None:
        self._ev = val / 10.0
        self._ev_lbl.setText(f"{self._ev:+.1f}")
        self._apply_display_adjustments(fit=False)

    def _on_ev_reset(self) -> None:
        self._chan_combo.setCurrentText("RGB")
        self._tm_combo.setCurrentText(_DEFAULT_TONEMAP_LABEL)
        self._ev_slider.setValue(0)
        self._ev = 0.0
        self._ev_lbl.setText("0.0")
        self._apply_display_adjustments(fit=False)

    def _on_postfx_changed(self, *_args) -> None:
        glare_map = {0: "fog_glow", 1: "anamorphic", 2: "star", 3: "fog_and_anamorphic", 4: "fog_and_star"}
        self._glare_type = glare_map.get(self._glare_combo.currentIndex(), "fog_glow")
        self._bloom = self._bloom_slider.value() / 100.0
        self._bloom_threshold = self._thresh_slider.value() / 10.0
        self._bloom_radius = int(self._rad_slider.value())
        self._vignette = self._vig_slider.value() / 100.0
        self._wb_kelvin = int(self._wb_slider.value())
        self._contrast = self._contrast_slider.value() / 100.0
        self._saturation = self._sat_slider.value() / 100.0
        self._highlight_burn = self._hb_slider.value() / 100.0
        self._sharpen = self._sharpen_slider.value() / 100.0
        self._fog_strength = self._fog_slider.value() / 100.0
        self._fog_start = float(self._fog_start_slider.value())
        self._fog_end = float(self._fog_end_slider.value())
        self._cube_lut_strength = self._lut_str_slider.value() / 100.0
        self._shadows = self._sh_slider.value() / 100.0
        self._midtones = self._md_slider.value() / 100.0
        self._highlights = self._hi_slider.value() / 100.0
        self._chroma_aberration = self._ca_slider.value() / 100.0
        self._film_grain = self._grain_slider.value() / 100.0
        self._bloom_lbl.setText(f"{self._bloom_slider.value()}%")
        self._thresh_lbl.setText(f"{self._bloom_threshold:.1f}")
        self._rad_lbl.setText(str(self._bloom_radius))
        self._vig_lbl.setText(f"{self._vig_slider.value()}%")
        self._wb_lbl.setText(f"{self._wb_kelvin}K")
        self._contrast_lbl.setText(f"{self._contrast_slider.value():+d}%")
        self._sat_lbl.setText(f"{self._sat_slider.value()}%")
        self._hb_lbl.setText(f"{self._hb_slider.value()}%")
        self._sharpen_lbl.setText(f"{self._sharpen_slider.value()}%")
        self._fog_lbl.setText(f"{self._fog_slider.value()}%")
        self._fog_start_lbl.setText(str(int(self._fog_start)))
        self._fog_end_lbl.setText(str(int(self._fog_end)))
        self._lut_str_lbl.setText(f"{self._lut_str_slider.value()}%")
        self._sh_lbl.setText(f"{self._sh_slider.value():+d}%")
        self._md_lbl.setText(f"{self._md_slider.value():+d}%")
        self._hi_lbl.setText(f"{self._hi_slider.value():+d}%")
        self._ca_lbl.setText(f"{self._ca_slider.value()}%")
        self._grain_lbl.setText(f"{self._grain_slider.value()}%")
        self._apply_display_adjustments(fit=False)

    def _on_auto_exposure_wb(self) -> None:
        if self._hdr_data is None or _np is None:
            self._info_lbl.setText("Render a 32-bit HDR frame first to run Smart Auto EV / WB.")
            return
        import silica_pipeline as pipeline
        w, h, data = self._hdr_data[0], self._hdr_data[1], self._hdr_data[2]
        arr = _np.frombuffer(data, dtype=_np.float32).reshape(h, w, 3)
        base_exp = float(self._info.get("exposure", 1.0))
        res = pipeline.compute_auto_exposure_wb_np(arr, base_exposure=base_exp)
        self._ev_slider.blockSignals(True)
        self._wb_slider.blockSignals(True)
        self._ev = float(res["ev_delta"])
        self._ev_slider.setValue(max(-40, min(40, int(round(self._ev * 10.0)))))
        self._ev_lbl.setText(f"{self._ev:+.1f}")
        self._wb_slider.setValue(int(res["wb_kelvin"]))
        self._ev_slider.blockSignals(False)
        self._wb_slider.blockSignals(False)
        self._on_postfx_changed()
        self._info_lbl.setText(f"Smart Auto-Grade applied: EV {self._ev:+.2f}, WB {res['wb_kelvin']}K")

    def _on_clipping_toggled(self, checked: bool) -> None:
        self._clipping_warning = bool(checked)
        self._apply_display_adjustments(fit=False)

    def _on_look_preset_changed(self, _idx: int) -> None:
        key = self._look_combo.currentData()
        if not key:
            return
        import silica_pipeline as pipeline
        spec = pipeline.VFB_LOOK_PRESETS.get(key)
        if not spec:
            return
        widgets = (
            self._ev_slider, self._contrast_slider, self._sat_slider, self._hb_slider,
            self._wb_slider, self._sharpen_slider, self._bloom_slider, self._vig_slider,
            self._sh_slider, self._md_slider, self._hi_slider, self._ca_slider, self._grain_slider,
        )
        for w in widgets:
            w.blockSignals(True)
        self._ev = float(spec["ev"])
        self._ev_slider.setValue(int(round(self._ev * 10.0)))
        self._ev_lbl.setText(f"{self._ev:+.1f}")
        self._contrast_slider.setValue(int(round(spec["contrast"] * 100)))
        self._sat_slider.setValue(int(round(spec["saturation"] * 100)))
        self._hb_slider.setValue(int(round(spec["highlight_burn"] * 100)))
        self._wb_slider.setValue(int(spec["wb_kelvin"]))
        self._sharpen_slider.setValue(int(round(spec["sharpen"] * 100)))
        self._bloom_slider.setValue(int(round(spec["bloom"] * 100)))
        self._vig_slider.setValue(int(round(spec["vignette"] * 100)))
        self._sh_slider.setValue(int(round(spec["shadows"] * 100)))
        self._md_slider.setValue(int(round(spec["midtones"] * 100)))
        self._hi_slider.setValue(int(round(spec["highlights"] * 100)))
        self._ca_slider.setValue(int(round(spec["chroma_aberration"] * 100)))
        self._grain_slider.setValue(int(round(spec["film_grain"] * 100)))
        for w in widgets:
            w.blockSignals(False)
        self._on_postfx_changed()
        self._info_lbl.setText(f"Applied Look Preset: {spec['label']}")

    def _on_alpha_bg_toggled(self, checked: bool) -> None:
        self._transparent_bg = bool(checked)
        try:
            import silica_maya as silica
            g = silica.ensure_globals_node()
            if cmds.attributeQuery("transparentBackground", node=g, exists=True):
                cmds.setAttr(f"{g}.transparentBackground", self._transparent_bg)
        except Exception:
            pass
        self._apply_display_adjustments(fit=False)
        if self._auto_ipr:
            self._schedule_ipr_update()

    def _on_shading_mode_changed(self, idx: int) -> None:
        try:
            import silica_maya as silica
            g = silica.ensure_globals_node()
            if cmds.attributeQuery("shadingMode", node=g, exists=True):
                cmds.setAttr(f"{g}.shadingMode", int(idx))
        except Exception:
            pass
        if self._auto_ipr:
            self._schedule_ipr_update()

    def _on_load_cube_lut(self) -> None:
        import silica_pipeline as pipeline
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load 3D .cube LUT", "", "3D LUT (*.cube);;All Files (*.*)")
        if not path:
            return
        lut = pipeline.load_cube_lut(path)
        if lut is None:
            QtWidgets.QMessageBox.warning(self, "3D LUT Error", f"Could not parse 3D .cube LUT: {Path(path).name}")
            return
        self._cube_lut = lut
        self._lut_name_lbl.setText(f"3D LUT: {lut['title']} ({lut['size']}^3)")
        self._apply_display_adjustments(fit=False)

    def _on_clear_cube_lut(self) -> None:
        self._cube_lut = None
        self._lut_name_lbl.setText("3D LUT: None")
        self._apply_display_adjustments(fit=False)

    def _on_stamp_changed(self, *_args) -> None:
        self._render_stamp_enabled = self._stamp_chk.isChecked()
        self._render_stamp_prefix = self._stamp_edit.text().strip() or "Moldavite"
        self._apply_display_adjustments(fit=False)

    def _on_tone_curve_changed(self, pts) -> None:
        self._tone_curve_points = list(pts)
        self._apply_display_adjustments(fit=False)

    def _on_quad_aov_toggled(self, checked: bool) -> None:
        self._quad_aov_mode = bool(checked)
        if self._quad_aov_mode and len(self._aov_images) < 2:
            self._info_lbl.setText("Quad AOV requires at least 2 AOVs (enable Export AOVs in Render Settings and render).")
        self._apply_display_adjustments(fit=False)

    def _export_look_dict(self) -> dict:
        return {
            "format": "silica_vfb_look",
            "version": 1,
            "tonemap": self._tonemap_view,
            "ev": self._ev,
            "contrast": self._contrast,
            "saturation": self._saturation,
            "highlight_burn": self._highlight_burn,
            "wb_kelvin": self._wb_kelvin,
            "shadows": self._shadows,
            "midtones": self._midtones,
            "highlights": self._highlights,
            "sharpen": self._sharpen,
            "fog_strength": self._fog_strength,
            "fog_start": self._fog_start,
            "fog_end": self._fog_end,
            "glare_index": self._glare_combo.currentIndex(),
            "bloom": self._bloom,
            "bloom_threshold": self._bloom_threshold,
            "bloom_radius": self._bloom_radius,
            "vignette": self._vignette,
            "chroma_aberration": self._chroma_aberration,
            "film_grain": self._film_grain,
            "tone_curve": [[x, y] for x, y in self._tone_curve_points],
        }

    def _apply_look_dict(self, data: dict) -> None:
        widgets = (
            self._tm_combo, self._ev_slider, self._glare_combo, self._bloom_slider,
            self._thresh_slider, self._rad_slider, self._vig_slider, self._wb_slider,
            self._contrast_slider, self._sat_slider, self._hb_slider, self._sharpen_slider,
            self._fog_slider, self._fog_start_slider, self._fog_end_slider,
            self._sh_slider, self._md_slider, self._hi_slider, self._ca_slider, self._grain_slider,
        )
        for w in widgets:
            w.blockSignals(True)
        if "tonemap" in data:
            self._tm_combo.setCurrentText(_LEGACY_TONEMAP_LABELS.get(str(data["tonemap"]), str(data["tonemap"])))
            self._tonemap_view = self._tm_combo.currentText()
        self._ev = float(data.get("ev", 0.0))
        self._ev_slider.setValue(int(round(self._ev * 10.0)))
        self._ev_lbl.setText(f"{self._ev:+.1f}")
        self._contrast_slider.setValue(int(round(float(data.get("contrast", 0.0)) * 100)))
        self._sat_slider.setValue(int(round(float(data.get("saturation", 1.0)) * 100)))
        self._hb_slider.setValue(int(round(float(data.get("highlight_burn", 0.0)) * 100)))
        self._wb_slider.setValue(int(data.get("wb_kelvin", 6500)))
        self._sh_slider.setValue(int(round(float(data.get("shadows", 0.0)) * 100)))
        self._md_slider.setValue(int(round(float(data.get("midtones", 0.0)) * 100)))
        self._hi_slider.setValue(int(round(float(data.get("highlights", 0.0)) * 100)))
        self._sharpen_slider.setValue(int(round(float(data.get("sharpen", 0.0)) * 100)))
        self._fog_slider.setValue(int(round(float(data.get("fog_strength", 0.0)) * 100)))
        self._fog_start_slider.setValue(int(round(float(data.get("fog_start", 50.0)))))
        self._fog_end_slider.setValue(int(round(float(data.get("fog_end", 1500.0)))))
        self._glare_combo.setCurrentIndex(int(data.get("glare_index", 0)))
        self._bloom_slider.setValue(int(round(float(data.get("bloom", 0.0)) * 100)))
        self._thresh_slider.setValue(int(round(float(data.get("bloom_threshold", 1.0)) * 10)))
        self._rad_slider.setValue(int(data.get("bloom_radius", 4)))
        self._vig_slider.setValue(int(round(float(data.get("vignette", 0.0)) * 100)))
        self._ca_slider.setValue(int(round(float(data.get("chroma_aberration", 0.0)) * 100)))
        self._grain_slider.setValue(int(round(float(data.get("film_grain", 0.0)) * 100)))
        curve_pts = data.get("tone_curve")
        if isinstance(curve_pts, list) and len(curve_pts) >= 2:
            self._tone_curve.set_points([(float(p[0]), float(p[1])) for p in curve_pts], emit=False)
            self._tone_curve_points = self._tone_curve.points()
        for w in widgets:
            w.blockSignals(False)
        self._on_postfx_changed()

    def _on_save_look(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save VFB Look", "studio_look.silicalook.json", "Moldavite Look (*.silicalook.json *.json)")
        if not path:
            return
        Path(path).write_text(json.dumps(self._export_look_dict(), indent=2), encoding="utf-8")
        self._info_lbl.setText(f"Saved VFB Look: {Path(path).name}")

    def _on_load_look(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load VFB Look", "", "Moldavite Look (*.silicalook.json *.omrlook.json *.json)")
        if not path or not Path(path).is_file():
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            self._apply_look_dict(data)
            self._info_lbl.setText(f"Loaded VFB Look: {Path(path).name}")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Load VFB Look", f"Could not load look file: {exc}")

    def _on_postfx_reset(self) -> None:
        widgets = (
            self._tm_combo, self._ev_slider, self._glare_combo, self._bloom_slider,
            self._thresh_slider, self._rad_slider, self._vig_slider, self._wb_slider,
            self._contrast_slider, self._sat_slider, self._hb_slider, self._sharpen_slider,
            self._fog_slider, self._fog_start_slider, self._fog_end_slider, self._lut_str_slider,
            self._sh_slider, self._md_slider, self._hi_slider, self._ca_slider, self._grain_slider,
            self._look_combo,
        )
        for w in widgets:
            w.blockSignals(True)
        self._look_combo.setCurrentIndex(0)
        self._tm_combo.setCurrentText(_DEFAULT_TONEMAP_LABEL)
        self._tonemap_view = _DEFAULT_TONEMAP_LABEL
        self._ev_slider.setValue(0)
        self._ev = 0.0
        self._ev_lbl.setText("0.0")
        self._glare_combo.setCurrentIndex(0)
        self._bloom_slider.setValue(0)
        self._thresh_slider.setValue(10)
        self._rad_slider.setValue(4)
        self._vig_slider.setValue(0)
        self._wb_slider.setValue(6500)
        self._contrast_slider.setValue(0)
        self._sat_slider.setValue(100)
        self._hb_slider.setValue(0)
        self._sharpen_slider.setValue(0)
        self._fog_slider.setValue(0)
        self._fog_start_slider.setValue(50)
        self._fog_end_slider.setValue(1500)
        self._lut_str_slider.setValue(100)
        self._sh_slider.setValue(0)
        self._md_slider.setValue(0)
        self._hi_slider.setValue(0)
        self._ca_slider.setValue(0)
        self._grain_slider.setValue(0)
        self._cube_lut = None
        self._lut_name_lbl.setText("3D LUT: None")
        self._tone_curve.reset(emit=False)
        self._tone_curve_points = self._tone_curve.points()
        for w in widgets:
            w.blockSignals(False)
        self._on_postfx_changed()

    def _on_toggle_side_panel(self, checked: bool) -> None:
        self._side_tabs.setVisible(bool(checked))

    def _on_history_selected(self, row: int) -> None:
        if 0 <= row < len(self._history):
            _, img, info = self._history[row]
            self._orig_image = img.copy()
            self._aov_images["Beauty"] = self._orig_image
            self._info = dict(info)
            exr_path = self._display_exr_path(self._info)
            self._hdr_data = self._load_hdr_exr(exr_path)
            if hasattr(self, "_refresh_hdr_color_space"):
                self._refresh_hdr_color_space(exr_path)
            self._light_mix_active = False
            self._apply_display_adjustments(fit=False)
            self._update_info_label()

    def _on_history_note(self) -> None:
        row = self._hist_list.currentRow()
        if not (0 <= row < len(self._history)):
            return
        label, img, info = self._history[row]
        note, ok = QtWidgets.QInputDialog.getText(self, "History Note", "Add note for this render:", text=info.get("note", ""))
        if ok:
            info["note"] = note.strip()
            base = label.split("  —  ", 1)[0]
            new_label = f"{base}  —  {info['note']}" if info["note"] else base
            self._history[row] = (new_label, img, info)
            item = self._hist_list.item(row)
            if item is not None:
                item.setText(new_label)

    def _on_history_delete(self) -> None:
        row = self._hist_list.currentRow()
        if not (0 <= row < len(self._history)):
            return
        self._history.pop(row)
        self._hist_list.takeItem(row)

    def _on_set_a(self) -> None:
        src = self._last_displayed_image or self._orig_image
        if src is not None:
            self._slot_a = src.copy()
            self._info_lbl.setText("Slot A saved.")

    def _on_set_b(self) -> None:
        src = self._last_displayed_image or self._orig_image
        if src is not None:
            self._slot_b = src.copy()
            self._info_lbl.setText("Slot B saved.")

    def _on_ab_toggled(self, checked: bool) -> None:
        self._ab_enabled = bool(checked)
        self._ab_slider.setEnabled(self._ab_enabled)
        self._apply_display_adjustments(fit=False)

    def _on_ab_split_changed(self, val: int) -> None:
        self._ab_split = val / 100.0
        if self._ab_enabled:
            self._apply_display_adjustments(fit=False)

    def _on_open_settings(self) -> None:
        import silica_maya as silica
        silica.open_render_settings()

    def _on_copy_clipboard(self) -> None:
        target_img = self._last_displayed_image or self._orig_image
        if target_img is None or target_img.isNull():
            return
        cb = QtWidgets.QApplication.clipboard()
        if cb is not None:
            cb.setImage(target_img)
            self._info_lbl.setText("Displayed image copied to clipboard.")

    def _on_save_as(self) -> None:
        import shutil
        target_img = self._last_displayed_image or self._orig_image
        if target_img is None:
            return
        path, selected_filter = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Rendered Image",
            "silica_render.png",
            "PNG Lossless (*.png);;JPEG 95% (*.jpg *.jpeg);;TIFF (*.tif *.tiff);;32-bit HDR EXR (*.exr)",
        )
        if not path:
            return
        ext = Path(path).suffix.lower()
        if ext == ".exr" or "EXR" in selected_filter:
            src_exr = self._display_exr_path(self._info)
            if src_exr and Path(src_exr).is_file():
                dst = Path(path) if ext == ".exr" else Path(path).with_suffix(".exr")
                shutil.copy2(src_exr, dst)
                kind = "denoised" if src_exr == self._info.get("denoised_exr") else "raw"
                self._info_lbl.setText(f"Saved {kind} HDR EXR: {dst.name}")
                return
            QtWidgets.QMessageBox.warning(self, "Save EXR", "No 32-bit HDR EXR buffer available for this image.")
            return
        rgba_img = self._last_rgba_image if (self._last_rgba_image is not None and not self._last_rgba_image.isNull()) else target_img
        if ext in (".jpg", ".jpeg") or "JPEG" in selected_filter:
            target_img.save(path, "JPEG", 95)
        elif ext in (".tif", ".tiff") or "TIFF" in selected_filter:
            rgba_img.save(path, "TIFF")
        else:
            rgba_img.save(path, "PNG")
        self._info_lbl.setText(f"Saved image: {Path(path).name}")

    def _on_reveal_finder(self) -> None:
        target = self._info.get("exr") or self._info.get("png")
        if target and Path(target).exists():
            subprocess.Popen(["open", "-R", str(target)])


def show_frame_buffer(png_path: Path | str | None = None, info: dict | None = None) -> SilicaFrameBuffer:
    global _RENDER_VIEW_INSTANCE
    try:
        if cmds.window("renderViewWindow", exists=True):
            cmds.window("renderViewWindow", e=True, visible=False)
    except Exception:
        pass

    if _RENDER_VIEW_INSTANCE is None:
        _RENDER_VIEW_INSTANCE = SilicaFrameBuffer()
    _RENDER_VIEW_INSTANCE.show()
    _RENDER_VIEW_INSTANCE.raise_()
    _RENDER_VIEW_INSTANCE.activateWindow()
    if png_path or info:
        _RENDER_VIEW_INSTANCE.load_render(png_path, info, add_history=bool(png_path))

    def _bring_front():
        try:
            if cmds.window("renderViewWindow", exists=True):
                cmds.window("renderViewWindow", e=True, visible=False)
        except Exception:
            pass
        if _RENDER_VIEW_INSTANCE is not None and _RENDER_VIEW_INSTANCE.isVisible():
            _RENDER_VIEW_INSTANCE.raise_()
            _RENDER_VIEW_INSTANCE.activateWindow()

    QtCore.QTimer.singleShot(80, _bring_front)
    return _RENDER_VIEW_INSTANCE


_QUEUE_MONITOR_INSTANCE: "SilicaQueueMonitor | None" = None


class SilicaQueueMonitor(QtWidgets.QDialog):
    """PySide6 Background Render Queue Monitor."""

    def __init__(self, parent=None):
        super().__init__(parent or _maya_main_window())
        self.setObjectName("SilicaQueueMonitorDialog")
        self.setWindowTitle("Moldavite — Background Render Queue Monitor")
        self.resize(680, 360)
        self._jobs: list[dict] = []

        layout = QtWidgets.QVBoxLayout(self)
        self._dir_lbl = QtWidgets.QLabel("Folder: -")
        layout.addWidget(self._dir_lbl)

        self._table = QtWidgets.QTableWidget(0, 6)
        self._table.setHorizontalHeaderLabels(["Job Name", "Status", "Progress", "ETA", "PID", "Status File"])
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self._table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self._table.currentCellChanged.connect(lambda *_: self._update_progress_bar())
        layout.addWidget(self._table, 1)

        self._pbar = QtWidgets.QProgressBar()
        self._pbar.setRange(0, 100)
        self._pbar.setValue(0)
        layout.addWidget(self._pbar)

        btn_row = QtWidgets.QHBoxLayout()
        btn_ref = QtWidgets.QPushButton("Refresh")
        btn_ref.clicked.connect(self.refresh_jobs)
        btn_stop = QtWidgets.QPushButton("Stop Selected Job")
        btn_stop.setStyleSheet("QPushButton { background-color: #a83838; color: white; }")
        btn_stop.clicked.connect(self._stop_selected)
        btn_open = QtWidgets.QPushButton("Open Output Folder")
        btn_open.clicked.connect(self._open_output_dir)
        btn_vfb = QtWidgets.QPushButton("Open in Frame Buffer")
        btn_vfb.clicked.connect(self._open_in_frame_buffer)
        btn_row.addWidget(btn_ref)
        btn_row.addWidget(btn_stop)
        btn_row.addWidget(btn_open)
        btn_row.addWidget(btn_vfb)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(1200)
        self._timer.timeout.connect(self.refresh_jobs)
        self._timer.start()
        self.refresh_jobs()

    def _output_dir(self) -> Path:
        import silica_maya as silica
        return Path(silica.read_render_settings()["output_dir"])

    def refresh_jobs(self) -> None:
        out_dir = self._output_dir()
        self._dir_lbl.setText(f"Folder: {out_dir}")
        current = self._table.currentRow()
        selected = self._jobs[current]["_path"] if 0 <= current < len(self._jobs) else None
        self._jobs.clear()
        if out_dir.exists():
            for sp in sorted(out_dir.glob("*.queue_status.json"), key=lambda p: p.stat().st_mtime, reverse=True):
                try:
                    data = json.loads(sp.read_text(encoding="utf-8"))
                except Exception:
                    data = {"state": "unreadable"}
                data["_path"] = str(sp)
                data["_name"] = sp.name.removesuffix(".queue_status.json")
                self._jobs.append(data)

        self._table.setRowCount(len(self._jobs))
        for r, job in enumerate(self._jobs):
            comp = int(job.get("completed", 0))
            tot = max(1, int(job.get("total", 1)))
            state = str(job.get("state", "?"))
            eta_txt = str(job.get("eta_text", "-"))
            pid = str(job.get("pid", "-"))
            vals = [job["_name"], state, f"{comp} / {tot}", eta_txt, pid, Path(job["_path"]).name]
            for c, txt in enumerate(vals):
                self._table.setItem(r, c, QtWidgets.QTableWidgetItem(txt))
        if self._jobs:
            row = next((index for index, job in enumerate(self._jobs) if job["_path"] == selected), 0)
            self._table.selectRow(row)
        self._update_progress_bar()

    def _update_progress_bar(self) -> None:
        r = self._table.currentRow()
        if 0 <= r < len(self._jobs):
            job = self._jobs[r]
            comp = int(job.get("completed", 0))
            tot = max(1, int(job.get("total", 1)))
            self._pbar.setValue(int(round(100.0 * comp / tot)))
        else:
            self._pbar.setValue(0)

    def _stop_selected(self) -> None:
        r = self._table.currentRow()
        if not (0 <= r < len(self._jobs)):
            return
        from silica_sequence import queue_cancel_path

        selected = self._jobs[r]
        status_path = Path(selected["_path"])
        try:
            current = json.loads(status_path.read_text(encoding="utf-8"))
            job_id = selected.get("job_id")
            if job_id and current.get("job_id") == job_id and current.get("state") in {"queued", "running", "encoding"}:
                queue_cancel_path(status_path.parent, selected["_name"], job_id).touch()
        except (OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Moldavite Queue", str(exc))
        self.refresh_jobs()

    def _open_output_dir(self) -> None:
        out_dir = self._output_dir()
        if out_dir.exists():
            subprocess.Popen(["open", str(out_dir)])

    def _open_in_frame_buffer(self) -> None:
        r = self._table.currentRow()
        if not (0 <= r < len(self._jobs)):
            return
        job = self._jobs[r]
        img = job.get("last_output_image") or ""
        exr = job.get("last_output_exr") or ""
        if img and Path(img).is_file():
            show_frame_buffer(img, {"png": img, "exr": exr})
        elif exr and Path(exr).is_file():
            show_frame_buffer(None, {"exr": exr})

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._timer.stop()
        super().closeEvent(event)


def show_queue_monitor() -> SilicaQueueMonitor:
    global _QUEUE_MONITOR_INSTANCE
    if _QUEUE_MONITOR_INSTANCE is None:
        _QUEUE_MONITOR_INSTANCE = SilicaQueueMonitor()
    _QUEUE_MONITOR_INSTANCE.refresh_jobs()
    _QUEUE_MONITOR_INSTANCE.show()
    _QUEUE_MONITOR_INSTANCE.raise_()
    _QUEUE_MONITOR_INSTANCE.activateWindow()
    return _QUEUE_MONITOR_INSTANCE


_DIAGNOSTICS_INSTANCE: "SilicaDiagnosticsDialog | None" = None
_LIGHT_MIXER_INSTANCE: "SilicaLightMixerDialog | None" = None


class SilicaDiagnosticsDialog(QtWidgets.QDialog):
    """Moldavite System Diagnostics and Texture Cache Cleanup Dialog."""

    def __init__(self, parent=None):
        super().__init__(parent or _maya_main_window())
        self.setObjectName("SilicaDiagnosticsDialog")
        self.setWindowTitle("Moldavite — System Diagnostics")
        self.resize(680, 380)
        layout = QtWidgets.QVBoxLayout(self)
        self._table = QtWidgets.QTableWidget(0, 3)
        self._table.setHorizontalHeaderLabels(["Component", "Status", "Details / Path"])
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        layout.addWidget(self._table, 1)
        row = QtWidgets.QHBoxLayout()
        btn_ref = QtWidgets.QPushButton("Rescan")
        btn_ref.clicked.connect(self.refresh)
        btn_clr = QtWidgets.QPushButton("Clear Texture Cache")
        btn_clr.clicked.connect(self._clear_cache)
        row.addWidget(btn_ref)
        row.addWidget(btn_clr)
        row.addStretch(1)
        layout.addLayout(row)
        self.refresh()

    def refresh(self) -> None:
        import silica_maya as silica
        checks = silica.run_system_diagnostics()
        self._table.setRowCount(len(checks))
        for r, item in enumerate(checks):
            self._table.setItem(r, 0, QtWidgets.QTableWidgetItem(item["name"]))
            st_item = QtWidgets.QTableWidgetItem("OK" if item["ok"] else "MISSING")
            st_item.setForeground(QtGui.QColor("#4cd964" if item["ok"] else "#ff5252"))
            self._table.setItem(r, 1, st_item)
            self._table.setItem(r, 2, QtWidgets.QTableWidgetItem(item["detail"]))
        self._table.resizeColumnsToContents()

    def _clear_cache(self) -> None:
        import silica_maya as silica
        res = silica.clear_baked_cache()
        QtWidgets.QMessageBox.information(self, "Cache Cleared", f"Removed {res['files_removed']} files ({res['freed_mb']} MB freed).")
        self.refresh()


class SilicaLightMixerDialog(QtWidgets.QDialog):
    """Interactive 32-bit HDR Light Group LPE AOV Light Mixer."""

    def __init__(self, parent=None):
        super().__init__(parent or _maya_main_window())
        self.setObjectName("SilicaLightMixerDialog")
        self.setWindowTitle("Moldavite — Live Light Mixer (LPE)")
        self.resize(460, 360)
        self._layers: dict[str, object] = {}
        self._controls: dict[str, tuple] = {}
        self._dims: tuple[int, int] | None = None
        self._base = None
        self._base_alpha = None

        root = QtWidgets.QVBoxLayout(self)
        self._status = QtWidgets.QLabel("Loading Light Group AOV (LPE) passes...")
        root.addWidget(self._status)
        self._scroll = QtWidgets.QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._inner = QtWidgets.QWidget()
        self._form = QtWidgets.QVBoxLayout(self._inner)
        self._scroll.setWidget(self._inner)
        root.addWidget(self._scroll, 1)
        row = QtWidgets.QHBoxLayout()
        btn_load = QtWidgets.QPushButton("Load Last Render")
        btn_load.clicked.connect(self.load_from_last_render)
        btn_rst = QtWidgets.QPushButton("Reset")
        btn_rst.clicked.connect(self._reset_all)
        row.addWidget(btn_load)
        row.addWidget(btn_rst)
        row.addStretch(1)
        root.addLayout(row)
        self.load_from_last_render()

    def load_from_last_render(self) -> None:
        import silica_maya as silica
        self._layers.clear()
        self._controls.clear()
        while self._form.count():
            item = self._form.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        lg_map = (silica._LAST_RENDER_STATE.get("light_group_paths") or {})
        if not lg_map or _np is None:
            self._status.setText("No active Light Group AOVs found (enable Light Group AOVs in AOVs & Video and assign groups to lights).")
            return
        fb = _RENDER_VIEW_INSTANCE
        if fb is None:
            return
        base = fb._load_hdr_exr(fb._display_exr_path(silica._LAST_RENDER_STATE))
        if base is None:
            self._status.setText("The beauty EXR of the last render is missing; Light Mixer needs it as the base image.")
            return
        bw, bh = base[0], base[1]
        self._base = _np.frombuffer(base[2], dtype=_np.float32).reshape(bh, bw, 3).copy()
        self._base_alpha = base[3]
        for grp, p_str in lg_map.items():
            hdr = fb._load_hdr_exr(p_str)
            if hdr is None:
                continue
            w, h, data = hdr[0], hdr[1], hdr[2]
            if (w, h) != (bw, bh):
                continue
            self._dims = (w, h)
            self._layers[grp] = _np.frombuffer(data, dtype=_np.float32).reshape(h, w, 3).copy()
            box = QtWidgets.QHBoxLayout()
            chk = QtWidgets.QCheckBox(grp)
            chk.setChecked(True)
            chk.toggled.connect(self._remix)
            sld = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            sld.setRange(-40, 40)
            sld.setValue(0)
            sld.valueChanged.connect(self._remix)
            lbl = QtWidgets.QLabel("0.0 EV")
            lbl.setMinimumWidth(48)
            w_row = QtWidgets.QWidget()
            box.addWidget(chk)
            box.addWidget(sld, 1)
            box.addWidget(lbl)
            w_row.setLayout(box)
            self._form.addWidget(w_row)
            self._controls[grp] = (chk, sld, lbl)
        self._form.addStretch(1)
        self._status.setText(f"Loaded {len(self._layers)} light groups — live EV mixing ready.")

    def _reset_all(self) -> None:
        for chk, sld, _ in self._controls.values():
            chk.setChecked(True)
            sld.setValue(0)
        self._remix()

    def _remix(self, *_args) -> None:
        if not self._layers or self._dims is None or _np is None or _RENDER_VIEW_INSTANCE is None:
            return
        from silica_pipeline import mix_light_groups_np

        fb = _RENDER_VIEW_INSTANCE
        w, h = self._dims
        gains = {}
        for grp in self._layers:
            chk, sld, lbl = self._controls[grp]
            ev = sld.value() / 10.0
            lbl.setText(f"{ev:+.1f} EV")
            gains[grp] = (2.0 ** ev) if chk.isChecked() else 0.0
        total = mix_light_groups_np(self._base, self._layers, gains)
        buf = array.array("f")
        buf.frombytes(_np.ascontiguousarray(total, dtype=_np.float32).tobytes())
        fb._hdr_data = (w, h, buf, self._base_alpha)
        fb._light_mix_active = True
        fb._finalize_display()


def show_diagnostics_dialog() -> SilicaDiagnosticsDialog:
    global _DIAGNOSTICS_INSTANCE
    if _DIAGNOSTICS_INSTANCE is None:
        _DIAGNOSTICS_INSTANCE = SilicaDiagnosticsDialog()
    _DIAGNOSTICS_INSTANCE.refresh()
    _DIAGNOSTICS_INSTANCE.show()
    _DIAGNOSTICS_INSTANCE.raise_()
    return _DIAGNOSTICS_INSTANCE


def show_light_mixer_dialog() -> SilicaLightMixerDialog:
    global _LIGHT_MIXER_INSTANCE
    if _LIGHT_MIXER_INSTANCE is None:
        _LIGHT_MIXER_INSTANCE = SilicaLightMixerDialog()
    _LIGHT_MIXER_INSTANCE.load_from_last_render()
    _LIGHT_MIXER_INSTANCE.show()
    _LIGHT_MIXER_INSTANCE.raise_()
    return _LIGHT_MIXER_INSTANCE
