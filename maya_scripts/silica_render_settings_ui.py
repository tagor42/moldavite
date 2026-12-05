"""Moldavite — Readable Single-Panel Render Settings UI (P4.1).

Presents the everyday controls in one compact window:
- Quality Preset
- Resolution
- Frame Range
- Camera
- Output (directory, file prefix, image/video format)
- "Render" and "Render in background" buttons

Advanced sampling, ray-depth, denoiser, motion blur, and AOV controls are
folded in a collapsible section (collapsed by default). Every control carries
a tooltip stating what the value costs in render time.

No sys.path mutations are performed at import or run time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from maya import cmds as _maya_cmds
except Exception:
    _maya_cmds = None

try:
    from PySide6 import QtCore, QtGui, QtWidgets
except Exception:
    QtCore = None  # type: ignore[assignment]
    QtGui = None  # type: ignore[assignment]
    QtWidgets = None  # type: ignore[assignment]

try:
    from maya import OpenMayaUI as _omui
    from shiboken6 import wrapInstance as _wrap_instance
except Exception:
    _omui = None
    _wrap_instance = None

GLOBALS_NODE = "silicaGlobals"
ADVANCED_COLLAPSED_DEFAULT = True


@dataclass(frozen=True)
class QualityPreset:
    index: int
    label: str
    spp: int
    sqrt_spp: int
    max_depth: int
    adaptive_error: float
    use_case: str
    relative_cost: str


# Maps 1:1 to silica_maya.QUALITY_PROFILES indices (0..4) so saved scenes and
# Maya's Render Settings stay completely in sync.
QUALITY_PRESETS: tuple[QualityPreset, ...] = (
    QualityPreset(
        index=0,
        label="Express (4 spp)",
        spp=4,
        sqrt_spp=2,
        max_depth=3,
        adaptive_error=0.06,
        use_case="Blocking and timing checks",
        relative_cost="~0.5x time (fastest)",
    ),
    QualityPreset(
        index=1,
        label="Balanced (9 spp)",
        spp=9,
        sqrt_spp=3,
        max_depth=4,
        adaptive_error=0.03,
        use_case="Daily preview and lookdev checks (default)",
        relative_cost="1.0x baseline time",
    ),
    QualityPreset(
        index=2,
        label="High Quality (16 spp)",
        spp=16,
        sqrt_spp=4,
        max_depth=6,
        adaptive_error=0.02,
        use_case="Client review and clean animation",
        relative_cost="~1.8x baseline time",
    ),
    QualityPreset(
        index=3,
        label="Cinema Final (36 spp)",
        spp=36,
        sqrt_spp=6,
        max_depth=6,
        adaptive_error=0.015,
        use_case="Production delivery",
        relative_cost="~3.5x baseline time",
    ),
    QualityPreset(
        index=4,
        label="Ultra (64 spp)",
        spp=64,
        sqrt_spp=8,
        max_depth=8,
        adaptive_error=0.01,
        use_case="Hero stills and heavy glossy/SSS shots",
        relative_cost="~6.0x baseline time",
    ),
)

RESOLUTION_PRESETS: tuple[tuple[str, int | None, int | None], ...] = (
    ("1280 x 720 (HD 720p)", 1280, 720),
    ("1920 x 1080 (Full HD 1080p)", 1920, 1080),
    ("2560 x 1440 (2K QHD)", 2560, 1440),
    ("3840 x 2160 (4K UHD)", 3840, 2160),
    ("1080 x 1080 (Square)", 1080, 1080),
    ("Custom", None, None),
)

IMAGE_FORMAT_OPTIONS: tuple[tuple[int, str], ...] = (
    (0, "PNG (Lossless)"),
    (1, "JPEG (Compressed)"),
    (2, "TIFF (LZW)"),
    (3, "EXR Only (32-bit HDR)"),
)

VIDEO_FORMAT_OPTIONS: tuple[tuple[int, str], ...] = (
    (0, "MP4 (H.264)"),
    (1, "MOV (ProRes 422 HQ)"),
    (2, "Image Sequence Only"),
    (3, "MP4 (H.265 / HEVC)"),
)

DEVICE_OPTIONS: tuple[tuple[int, str], ...] = (
    (0, "Metal GPU"),
    (1, "CPU"),
)

FINAL_DENOISER_OPTIONS: tuple[tuple[int, str], ...] = (
    (0, "OIDN (Default - High Quality)"),
    (1, "MetalFX (Experimental)"),
)

OIDN_QUALITY_OPTIONS: tuple[tuple[int, str], ...] = (
    (0, "High Quality (high)"),
    (1, "Balanced / Fast (balanced)"),
)

PRIMARY_CONTROLS: tuple[str, ...] = (
    "quality_preset",
    "resolution_preset",
    "width",
    "height",
    "start_frame",
    "end_frame",
    "by_frame",
    "camera",
    "output_dir",
    "output_name",
    "image_format",
    "video_format",
    "render_btn",
    "background_render_btn",
)

ADVANCED_CONTROLS: tuple[str, ...] = (
    "execution_mode",
    "pixel_samples_sqrt",
    "adaptive_sampling",
    "adaptive_error",
    "max_depth",
    "max_diffuse_depth",
    "max_glossy_depth",
    "max_mirror_depth",
    "enable_denoise",
    "final_denoiser",
    "oidn_quality",
    "enable_motion_blur",
    "motion_blur_shutter",
    "export_aovs",
    "multilayer_exr",
    "render_time_limit",
)

# Every tooltip explicitly states what the setting costs in render time.
SETTING_TOOLTIPS: dict[str, str] = {
    "quality_preset": (
        "Sets samples, adaptive noise threshold, and ray depth together. "
        "Time cost: Express ~0.5x, Balanced 1.0x, High Quality ~1.8x, Cinema Final ~3.5x, Ultra ~6x."
    ),
    "resolution_preset": (
        "Quick output resolution. Time cost scales linearly with pixel count: "
        "1080p is ~2.25x slower than 720p; 4K is ~4x slower than 1080p."
    ),
    "width": (
        "Output width in pixels. Time cost scales linearly with total pixels (width x height); "
        "doubling both width and height takes ~4x longer."
    ),
    "height": (
        "Output height in pixels. Time cost scales linearly with total pixels (width x height); "
        "doubling both width and height takes ~4x longer."
    ),
    "start_frame": (
        "First frame of the sequence. Total queue time scales linearly with the number of frames rendered."
    ),
    "end_frame": (
        "Last frame of the sequence. Total queue time scales linearly with the number of frames rendered."
    ),
    "by_frame": (
        "Frame step (1 = every frame, 2 = every second frame). "
        "Setting 2 cuts total sequence render time in half for quick timing previews."
    ),
    "camera": (
        "Render camera for stills and sequences. Switching cameras has negligible time cost "
        "unless the new framing covers more transparent/SSS/volume pixels."
    ),
    "output_dir": (
        "Folder where EXRs, preview images, and videos are saved. "
        "Local SSD storage avoids network write delays (~0.05-0.2 s per EXR)."
    ),
    "output_name": (
        "Base file name prefix for frames and videos. No render time cost."
    ),
    "image_format": (
        "Display image format saved alongside EXR. Time cost is small (~0.05-0.3 s/frame); "
        "EXR Only skips LDR encoding."
    ),
    "video_format": (
        "Video container encoded at the end of a sequence. "
        "Time cost: a few seconds at the end of the queue (ProRes writes larger files than H.264)."
    ),
    "render_btn": (
        "Renders the current frame in Moldavite Frame Buffer Pro without blocking Maya's UI."
    ),
    "background_render_btn": (
        "Exports the frame range and submits it to the background render queue so you can keep working in Maya. "
        "Validates every frame and supports resume on interruption."
    ),
    "execution_mode": (
        "Metal GPU uses Apple Silicon GPU acceleration (typically 5-15x faster than CPU). "
        "CPU mode is much slower and intended only as a fallback."
    ),
    "pixel_samples_sqrt": (
        "Square root of samples per pixel (spp = value^2). Time cost is quadratic: "
        "raising 3 (9 spp) to 6 (36 spp) multiplies path-tracing time by ~4x."
    ),
    "adaptive_sampling": (
        "Stops sampling pixels early once noise drops below Adaptive Error. "
        "Typically saves 20-50% render time on scenes with clean backgrounds or flat surfaces."
    ),
    "adaptive_error": (
        "Target noise threshold for Adaptive Sampling. Lower values produce cleaner images "
        "but increase time (halving the threshold can add ~1.5-2.5x render time)."
    ),
    "max_depth": (
        "Maximum total light bounces per ray. Time cost increases with bounce count; "
        "values above 6 noticeably slow Metal GPU path tracing with diminishing visual return."
    ),
    "max_diffuse_depth": (
        "Maximum indirect diffuse (GI) bounces. Raising from 2 to 4 brightens interiors "
        "at ~15-35% extra path-tracing time."
    ),
    "max_glossy_depth": (
        "Maximum glossy reflection bounces. Higher values add ~10-25% time in metal/product shots."
    ),
    "max_mirror_depth": (
        "Maximum glass/transmission bounces. Needed for refractive eyes/glass; "
        "higher values add ~10-30% time where glass overlaps."
    ),
    "enable_denoise": (
        "Runs HDR denoising after path tracing. Adds ~0.2-0.6 s per frame on Metal/CPU "
        "but lets you cut sample count by 2-4x for a net speed win."
    ),
    "final_denoiser": (
        "OIDN is the recommended default. MetalFX for final frames is experimental "
        "and currently slower/lower quality on stills."
    ),
    "oidn_quality": (
        "OIDN filter quality. 'Balanced' is ~30-40% faster to denoise than 'High Quality' "
        "with slightly softer fine detail."
    ),
    "enable_motion_blur": (
        "2-step deformation/transform motion blur. Time cost: ~1.5-2x USD export time "
        "plus ~10-25% extra BVH/path-tracing time per frame."
    ),
    "motion_blur_shutter": (
        "Shutter length in frames (0.5 = 180 deg). Longer shutters soften fast motion "
        "and slightly increase BVH traversal time (~5-10%)."
    ),
    "export_aovs": (
        "Writes extra compositing passes (Albedo, Normal, Depth, Cryptomatte). "
        "Adds ~5-15% memory and ~0.1-0.4 s disk write time per frame."
    ),
    "multilayer_exr": (
        "Packs beauty and all AOVs into one multilayer EXR via oiiotool. "
        "Adds ~0.2-0.8 s post-render packing time per frame."
    ),
    "render_time_limit": (
        "Hard per-frame time cap in seconds (0 = unlimited). "
        "Use this to guarantee a sequence finishes within a fixed overnight budget."
    ),
}


def preset_summary_text(preset_index: int) -> str:
    idx = max(0, min(len(QUALITY_PRESETS) - 1, int(preset_index)))
    p = QUALITY_PRESETS[idx]
    return (
        f"{p.use_case} — {p.spp} spp (max depth {p.max_depth}, "
        f"adaptive error {p.adaptive_error:g}) • {p.relative_cost}"
    )


def match_resolution_preset(width: int, height: int) -> int:
    for idx, (_label, pw, ph) in enumerate(RESOLUTION_PRESETS):
        if pw == width and ph == height:
            return idx
    return len(RESOLUTION_PRESETS) - 1


def discover_cameras(cmds_mod: Any) -> list[str]:
    """Return non-orthographic scene camera transforms (fallback ['persp'])."""
    cams: list[str] = []
    for shape in cmds_mod.ls(type="camera", long=True) or []:
        try:
            if cmds_mod.getAttr(f"{shape}.orthographic"):
                continue
        except Exception:
            pass
        parents = cmds_mod.listRelatives(shape, parent=True, fullPath=True) or [shape]
        tr = parents[0]
        short = tr.split("|")[-1]
        if short not in cams:
            cams.append(short)
    return cams or ["persp"]


def active_render_camera(cmds_mod: Any) -> str:
    """Return the first renderable non-orthographic camera, else 'persp'."""
    for shape in cmds_mod.ls(type="camera", long=True) or []:
        try:
            if cmds_mod.getAttr(f"{shape}.orthographic"):
                continue
            if cmds_mod.getAttr(f"{shape}.renderable"):
                parents = cmds_mod.listRelatives(shape, parent=True, fullPath=True) or [shape]
                return parents[0].split("|")[-1]
        except Exception:
            continue
    cams = discover_cameras(cmds_mod)
    return cams[0] if cams else "persp"


def set_render_camera(cmds_mod: Any, camera_name: str) -> None:
    """Mark *camera_name* as the sole renderable non-orthographic camera."""
    target = (camera_name or "").strip()
    if not target:
        return
    for shape in cmds_mod.ls(type="camera", long=True) or []:
        parents = cmds_mod.listRelatives(shape, parent=True, fullPath=True) or [shape]
        tr_short = parents[0].split("|")[-1]
        sh_short = shape.split("|")[-1]
        is_target = (target in (parents[0], tr_short, shape, sh_short))
        try:
            cmds_mod.setAttr(f"{shape}.renderable", bool(is_target))
        except Exception:
            pass


def _get_attr(cmds_mod: Any, node: str, attr: str, default: Any) -> Any:
    try:
        if cmds_mod.attributeQuery(attr, node=node, exists=True):
            val = cmds_mod.getAttr(f"{node}.{attr}")
            return default if val is None else val
    except Exception:
        pass
    return default


def collect_panel_state(cmds_mod: Any, globals_node: str = GLOBALS_NODE) -> dict[str, Any]:
    """Read all panel values from Maya scene nodes into a plain dict."""
    w = int(_get_attr(cmds_mod, "defaultResolution", "width", 1280) or 1280)
    h = int(_get_attr(cmds_mod, "defaultResolution", "height", 720) or 720)
    sf = int(_get_attr(cmds_mod, "defaultRenderGlobals", "startFrame", 1))
    ef = int(_get_attr(cmds_mod, "defaultRenderGlobals", "endFrame", 24))
    by = max(1, int(_get_attr(cmds_mod, "defaultRenderGlobals", "byFrameStep", 1) or 1))
    proj = ""
    try:
        proj = cmds_mod.workspace(q=True, rootDirectory=True) or ""
    except Exception:
        proj = ""
    default_out = str(Path(proj) / "images" / "silica") if proj else "/tmp/silica"
    out_dir = str(_get_attr(cmds_mod, globals_node, "outputDir", "") or "").strip() or default_out
    out_name = str(_get_attr(cmds_mod, globals_node, "outputName", "silica_render") or "").strip() or "silica_render"
    return {
        "quality_preset": int(_get_attr(cmds_mod, globals_node, "qualityPreset", 1)),
        "width": w,
        "height": h,
        "start_frame": sf,
        "end_frame": ef,
        "by_frame": by,
        "camera": active_render_camera(cmds_mod),
        "cameras": discover_cameras(cmds_mod),
        "output_dir": out_dir,
        "output_name": out_name,
        "image_format": int(_get_attr(cmds_mod, globals_node, "imageFormat", 0)),
        "video_format": int(_get_attr(cmds_mod, globals_node, "videoFormat", 0)),
        "execution_mode": int(_get_attr(cmds_mod, globals_node, "executionMode", 0)),
        "pixel_samples_sqrt": int(_get_attr(cmds_mod, globals_node, "pixelSamplesSqrt", 3)),
        "adaptive_sampling": bool(_get_attr(cmds_mod, globals_node, "adaptiveSampling", True)),
        "adaptive_error": float(_get_attr(cmds_mod, globals_node, "adaptiveError", 0.03)),
        "max_depth": int(_get_attr(cmds_mod, globals_node, "maxDepth", 6)),
        "max_diffuse_depth": int(_get_attr(cmds_mod, globals_node, "maxDiffuseDepth", 3)),
        "max_glossy_depth": int(_get_attr(cmds_mod, globals_node, "maxGlossyDepth", 4)),
        "max_mirror_depth": int(_get_attr(cmds_mod, globals_node, "maxMirrorDepth", 6)),
        "enable_denoise": bool(_get_attr(cmds_mod, globals_node, "enableDenoise", True)),
        "final_denoiser": int(_get_attr(cmds_mod, globals_node, "finalDenoiser", 0)),
        "oidn_quality": int(_get_attr(cmds_mod, globals_node, "oidnQuality", 0)),
        "enable_motion_blur": bool(_get_attr(cmds_mod, globals_node, "enableMotionBlur", False)),
        "motion_blur_shutter": float(_get_attr(cmds_mod, globals_node, "motionBlurShutter", 0.5)),
        "export_aovs": bool(_get_attr(cmds_mod, globals_node, "exportAovs", False)),
        "multilayer_exr": bool(_get_attr(cmds_mod, globals_node, "multilayerExr", False)),
        "render_time_limit": float(_get_attr(cmds_mod, globals_node, "renderTimeLimitSeconds", 0.0)),
    }


def apply_panel_state(cmds_mod: Any, state: dict[str, Any], globals_node: str = GLOBALS_NODE) -> None:
    """Write panel values back to Maya scene nodes."""
    if "width" in state:
        cmds_mod.setAttr("defaultResolution.width", max(16, int(state["width"])))
    if "height" in state:
        cmds_mod.setAttr("defaultResolution.height", max(16, int(state["height"])))
    if "start_frame" in state:
        cmds_mod.setAttr("defaultRenderGlobals.startFrame", int(state["start_frame"]))
    if "end_frame" in state:
        cmds_mod.setAttr("defaultRenderGlobals.endFrame", int(state["end_frame"]))
    if "by_frame" in state:
        cmds_mod.setAttr("defaultRenderGlobals.byFrameStep", max(1, int(state["by_frame"])))
    if "camera" in state and state["camera"]:
        set_render_camera(cmds_mod, str(state["camera"]))

    attr_map = {
        "quality_preset": ("qualityPreset", int),
        "output_dir": ("outputDir", str),
        "output_name": ("outputName", str),
        "image_format": ("imageFormat", int),
        "video_format": ("videoFormat", int),
        "execution_mode": ("executionMode", int),
        "pixel_samples_sqrt": ("pixelSamplesSqrt", int),
        "adaptive_sampling": ("adaptiveSampling", bool),
        "adaptive_error": ("adaptiveError", float),
        "max_depth": ("maxDepth", int),
        "max_diffuse_depth": ("maxDiffuseDepth", int),
        "max_glossy_depth": ("maxGlossyDepth", int),
        "max_mirror_depth": ("maxMirrorDepth", int),
        "enable_denoise": ("enableDenoise", bool),
        "final_denoiser": ("finalDenoiser", int),
        "oidn_quality": ("oidnQuality", int),
        "enable_motion_blur": ("enableMotionBlur", bool),
        "motion_blur_shutter": ("motionBlurShutter", float),
        "export_aovs": ("exportAovs", bool),
        "multilayer_exr": ("multilayerExr", bool),
        "render_time_limit": ("renderTimeLimitSeconds", float),
    }
    for key, (attr, cast) in attr_map.items():
        if key not in state:
            continue
        if not cmds_mod.attributeQuery(attr, node=globals_node, exists=True):
            continue
        val = cast(state[key])
        if cast is str:
            cmds_mod.setAttr(f"{globals_node}.{attr}", val, type="string")
        else:
            cmds_mod.setAttr(f"{globals_node}.{attr}", val)


def apply_preset_to_state(state: dict[str, Any], preset_index: int) -> dict[str, Any]:
    """Return an updated state dict reflecting the chosen QualityPreset."""
    idx = max(0, min(len(QUALITY_PRESETS) - 1, int(preset_index)))
    preset = QUALITY_PRESETS[idx]
    updated = dict(state)
    updated["quality_preset"] = preset.index
    updated["pixel_samples_sqrt"] = preset.sqrt_spp
    updated["max_depth"] = preset.max_depth
    updated["adaptive_error"] = preset.adaptive_error
    return updated


# ---------------------------------------------------------------------------
# PySide6 UI (loaded only when PySide6 is available inside Maya GUI)
# ---------------------------------------------------------------------------

_SETTINGS_PANEL_INSTANCE: Any = None


def _maya_main_window():
    if _omui is None or _wrap_instance is None or QtWidgets is None:
        return None
    ptr = _omui.MQtUtil.mainWindow()
    return _wrap_instance(int(ptr), QtWidgets.QWidget) if ptr else None


if QtWidgets is not None:

    class SilicaRenderSettingsDialog(QtWidgets.QDialog):
        """Readable single-panel Render Settings dialog with folded Advanced controls."""

        def __init__(self, parent=None):
            super().__init__(parent or _maya_main_window())
            self.setObjectName("SilicaRenderSettingsDialog")
            self.setWindowTitle("Moldavite — Render Settings")
            self.setMinimumWidth(460)
            self._syncing = False
            self._build_ui()
            self.refresh_from_scene()

        def _tip(self, widget: QtWidgets.QWidget, key: str) -> None:
            tip = SETTING_TOOLTIPS.get(key)
            if tip:
                widget.setToolTip(tip)

        def _build_ui(self) -> None:
            root = QtWidgets.QVBoxLayout(self)
            root.setSpacing(10)

            # --- Primary controls (always visible) ---
            primary_form = QtWidgets.QFormLayout()
            primary_form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)

            # Quality Preset
            self._preset_cb = QtWidgets.QComboBox()
            for p in QUALITY_PRESETS:
                self._preset_cb.addItem(p.label, p.index)
            self._tip(self._preset_cb, "quality_preset")
            self._preset_cb.currentIndexChanged.connect(self._on_preset_changed)
            primary_form.addRow("Quality Preset", self._preset_cb)

            self._preset_summary = QtWidgets.QLabel("")
            self._preset_summary.setWordWrap(True)
            self._preset_summary.setStyleSheet("color: #9aa4b2; font-size: 11px;")
            primary_form.addRow("", self._preset_summary)

            # Resolution
            res_row = QtWidgets.QHBoxLayout()
            self._res_preset_cb = QtWidgets.QComboBox()
            for label, _w, _h in RESOLUTION_PRESETS:
                self._res_preset_cb.addItem(label)
            self._tip(self._res_preset_cb, "resolution_preset")
            self._res_preset_cb.currentIndexChanged.connect(self._on_res_preset_changed)

            self._width_sb = QtWidgets.QSpinBox()
            self._width_sb.setRange(16, 16384)
            self._tip(self._width_sb, "width")
            self._width_sb.valueChanged.connect(self._on_primary_edited)

            self._height_sb = QtWidgets.QSpinBox()
            self._height_sb.setRange(16, 16384)
            self._tip(self._height_sb, "height")
            self._height_sb.valueChanged.connect(self._on_primary_edited)

            res_row.addWidget(self._res_preset_cb, 2)
            res_row.addWidget(self._width_sb, 1)
            res_row.addWidget(QtWidgets.QLabel("x"))
            res_row.addWidget(self._height_sb, 1)
            primary_form.addRow("Resolution", res_row)

            # Frame Range
            fr_row = QtWidgets.QHBoxLayout()
            self._start_sb = QtWidgets.QSpinBox()
            self._start_sb.setRange(-100000, 100000)
            self._tip(self._start_sb, "start_frame")
            self._start_sb.valueChanged.connect(self._on_primary_edited)

            self._end_sb = QtWidgets.QSpinBox()
            self._end_sb.setRange(-100000, 100000)
            self._tip(self._end_sb, "end_frame")
            self._end_sb.valueChanged.connect(self._on_primary_edited)

            self._by_sb = QtWidgets.QSpinBox()
            self._by_sb.setRange(1, 1000)
            self._tip(self._by_sb, "by_frame")
            self._by_sb.valueChanged.connect(self._on_primary_edited)

            fr_row.addWidget(QtWidgets.QLabel("Start"))
            fr_row.addWidget(self._start_sb)
            fr_row.addWidget(QtWidgets.QLabel("End"))
            fr_row.addWidget(self._end_sb)
            fr_row.addWidget(QtWidgets.QLabel("Step"))
            fr_row.addWidget(self._by_sb)
            primary_form.addRow("Frame Range", fr_row)

            # Camera
            cam_row = QtWidgets.QHBoxLayout()
            self._camera_cb = QtWidgets.QComboBox()
            self._tip(self._camera_cb, "camera")
            self._camera_cb.currentTextChanged.connect(self._on_primary_edited)
            btn_cam_ref = QtWidgets.QPushButton("Refresh")
            btn_cam_ref.clicked.connect(self.refresh_from_scene)
            cam_row.addWidget(self._camera_cb, 1)
            cam_row.addWidget(btn_cam_ref)
            primary_form.addRow("Camera", cam_row)

            # Output Directory + Prefix
            out_row = QtWidgets.QHBoxLayout()
            self._out_dir_le = QtWidgets.QLineEdit()
            self._tip(self._out_dir_le, "output_dir")
            self._out_dir_le.editingFinished.connect(self._on_primary_edited)
            btn_browse = QtWidgets.QPushButton("Browse...")
            btn_browse.clicked.connect(self._browse_output_dir)
            out_row.addWidget(self._out_dir_le, 1)
            out_row.addWidget(btn_browse)
            primary_form.addRow("Output Folder", out_row)

            self._out_name_le = QtWidgets.QLineEdit()
            self._tip(self._out_name_le, "output_name")
            self._out_name_le.editingFinished.connect(self._on_primary_edited)
            primary_form.addRow("File Prefix", self._out_name_le)

            fmt_row = QtWidgets.QHBoxLayout()
            self._img_fmt_cb = QtWidgets.QComboBox()
            for idx, lbl in IMAGE_FORMAT_OPTIONS:
                self._img_fmt_cb.addItem(lbl, idx)
            self._tip(self._img_fmt_cb, "image_format")
            self._img_fmt_cb.currentIndexChanged.connect(self._on_primary_edited)

            self._vid_fmt_cb = QtWidgets.QComboBox()
            for idx, lbl in VIDEO_FORMAT_OPTIONS:
                self._vid_fmt_cb.addItem(lbl, idx)
            self._tip(self._vid_fmt_cb, "video_format")
            self._vid_fmt_cb.currentIndexChanged.connect(self._on_primary_edited)

            fmt_row.addWidget(self._img_fmt_cb, 1)
            fmt_row.addWidget(self._vid_fmt_cb, 1)
            primary_form.addRow("Output Format", fmt_row)

            root.addLayout(primary_form)

            # --- Collapsible Advanced section (folded by default) ---
            self._adv_toggle = QtWidgets.QToolButton()
            self._adv_toggle.setText("Advanced Settings")
            self._adv_toggle.setCheckable(True)
            self._adv_toggle.setChecked(not ADVANCED_COLLAPSED_DEFAULT)
            self._adv_toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
            self._adv_toggle.setArrowType(
                QtCore.Qt.DownArrow if not ADVANCED_COLLAPSED_DEFAULT else QtCore.Qt.RightArrow
            )
            self._adv_toggle.toggled.connect(self._on_advanced_toggled)
            root.addWidget(self._adv_toggle)

            self._adv_box = QtWidgets.QWidget()
            self._adv_box.setVisible(not ADVANCED_COLLAPSED_DEFAULT)
            adv_form = QtWidgets.QFormLayout(self._adv_box)

            self._device_cb = QtWidgets.QComboBox()
            for idx, lbl in DEVICE_OPTIONS:
                self._device_cb.addItem(lbl, idx)
            self._tip(self._device_cb, "execution_mode")
            self._device_cb.currentIndexChanged.connect(self._on_primary_edited)
            adv_form.addRow("Render Device", self._device_cb)

            self._sqrt_sb = QtWidgets.QSpinBox()
            self._sqrt_sb.setRange(1, 12)
            self._tip(self._sqrt_sb, "pixel_samples_sqrt")
            self._sqrt_sb.valueChanged.connect(self._on_primary_edited)
            adv_form.addRow("Samples (sqrt)", self._sqrt_sb)

            adapt_row = QtWidgets.QHBoxLayout()
            self._adapt_chk = QtWidgets.QCheckBox("Adaptive")
            self._tip(self._adapt_chk, "adaptive_sampling")
            self._adapt_chk.toggled.connect(self._on_primary_edited)
            self._adapt_err_sb = QtWidgets.QDoubleSpinBox()
            self._adapt_err_sb.setRange(0.001, 0.5)
            self._adapt_err_sb.setDecimals(3)
            self._adapt_err_sb.setSingleStep(0.005)
            self._tip(self._adapt_err_sb, "adaptive_error")
            self._adapt_err_sb.valueChanged.connect(self._on_primary_edited)
            adapt_row.addWidget(self._adapt_chk)
            adapt_row.addWidget(QtWidgets.QLabel("Error:"))
            adapt_row.addWidget(self._adapt_err_sb)
            adv_form.addRow("Adaptive Sampling", adapt_row)

            depth_row = QtWidgets.QHBoxLayout()
            self._depth_sb = QtWidgets.QSpinBox()
            self._depth_sb.setRange(1, 16)
            self._tip(self._depth_sb, "max_depth")
            self._depth_sb.valueChanged.connect(self._on_primary_edited)
            self._diff_sb = QtWidgets.QSpinBox()
            self._diff_sb.setRange(0, 12)
            self._tip(self._diff_sb, "max_diffuse_depth")
            self._diff_sb.valueChanged.connect(self._on_primary_edited)
            self._gloss_sb = QtWidgets.QSpinBox()
            self._gloss_sb.setRange(0, 12)
            self._tip(self._gloss_sb, "max_glossy_depth")
            self._gloss_sb.valueChanged.connect(self._on_primary_edited)
            self._mirror_sb = QtWidgets.QSpinBox()
            self._mirror_sb.setRange(0, 16)
            self._tip(self._mirror_sb, "max_mirror_depth")
            self._mirror_sb.valueChanged.connect(self._on_primary_edited)
            for lbl, sb in (("Total", self._depth_sb), ("Diff", self._diff_sb),
                            ("Gloss", self._gloss_sb), ("Glass", self._mirror_sb)):
                depth_row.addWidget(QtWidgets.QLabel(lbl))
                depth_row.addWidget(sb)
            adv_form.addRow("Ray Depth", depth_row)

            den_row = QtWidgets.QHBoxLayout()
            self._denoise_chk = QtWidgets.QCheckBox("Enable")
            self._tip(self._denoise_chk, "enable_denoise")
            self._denoise_chk.toggled.connect(self._on_primary_edited)
            self._denoiser_cb = QtWidgets.QComboBox()
            for idx, lbl in FINAL_DENOISER_OPTIONS:
                self._denoiser_cb.addItem(lbl, idx)
            self._tip(self._denoiser_cb, "final_denoiser")
            self._denoiser_cb.currentIndexChanged.connect(self._on_primary_edited)
            self._oidn_q_cb = QtWidgets.QComboBox()
            for idx, lbl in OIDN_QUALITY_OPTIONS:
                self._oidn_q_cb.addItem(lbl, idx)
            self._tip(self._oidn_q_cb, "oidn_quality")
            self._oidn_q_cb.currentIndexChanged.connect(self._on_primary_edited)
            den_row.addWidget(self._denoise_chk)
            den_row.addWidget(self._denoiser_cb, 1)
            den_row.addWidget(self._oidn_q_cb, 1)
            adv_form.addRow("Denoiser", den_row)

            mb_row = QtWidgets.QHBoxLayout()
            self._mb_chk = QtWidgets.QCheckBox("Motion Blur")
            self._tip(self._mb_chk, "enable_motion_blur")
            self._mb_chk.toggled.connect(self._on_primary_edited)
            self._shutter_sb = QtWidgets.QDoubleSpinBox()
            self._shutter_sb.setRange(0.05, 1.0)
            self._shutter_sb.setSingleStep(0.05)
            self._tip(self._shutter_sb, "motion_blur_shutter")
            self._shutter_sb.valueChanged.connect(self._on_primary_edited)
            mb_row.addWidget(self._mb_chk)
            mb_row.addWidget(QtWidgets.QLabel("Shutter:"))
            mb_row.addWidget(self._shutter_sb)
            adv_form.addRow("Motion Blur", mb_row)

            aov_row = QtWidgets.QHBoxLayout()
            self._aovs_chk = QtWidgets.QCheckBox("Export AOVs")
            self._tip(self._aovs_chk, "export_aovs")
            self._aovs_chk.toggled.connect(self._on_primary_edited)
            self._ml_chk = QtWidgets.QCheckBox("Multilayer EXR")
            self._tip(self._ml_chk, "multilayer_exr")
            self._ml_chk.toggled.connect(self._on_primary_edited)
            aov_row.addWidget(self._aovs_chk)
            aov_row.addWidget(self._ml_chk)
            adv_form.addRow("AOVs", aov_row)

            self._time_limit_sb = QtWidgets.QDoubleSpinBox()
            self._time_limit_sb.setRange(0.0, 86400.0)
            self._time_limit_sb.setSuffix(" s")
            self._tip(self._time_limit_sb, "render_time_limit")
            self._time_limit_sb.valueChanged.connect(self._on_primary_edited)
            adv_form.addRow("Time Limit", self._time_limit_sb)

            btn_full = QtWidgets.QPushButton("Open Full Maya Render Settings...")
            btn_full.clicked.connect(self._open_full_maya_settings)
            adv_form.addRow("", btn_full)

            root.addWidget(self._adv_box)

            # --- Action buttons ---
            actions = QtWidgets.QHBoxLayout()
            self._render_btn = QtWidgets.QPushButton("Render")
            self._render_btn.setStyleSheet(
                "QPushButton { background-color: #1f6f9f; color: white; font-weight: bold; padding: 8px 16px; }"
            )
            self._tip(self._render_btn, "render_btn")
            self._render_btn.clicked.connect(self._on_render_clicked)

            self._bg_btn = QtWidgets.QPushButton("Render in background")
            self._bg_btn.setStyleSheet(
                "QPushButton { background-color: #2f7d4a; color: white; font-weight: bold; padding: 8px 16px; }"
            )
            self._tip(self._bg_btn, "background_render_btn")
            self._bg_btn.clicked.connect(self._on_background_render_clicked)

            actions.addWidget(self._render_btn, 1)
            actions.addWidget(self._bg_btn, 1)
            root.addLayout(actions)

        def _on_advanced_toggled(self, checked: bool) -> None:
            self._adv_toggle.setArrowType(QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow)
            self._adv_box.setVisible(checked)
            self.adjustSize()

        def refresh_from_scene(self) -> None:
            if _maya_cmds is None:
                return
            import silica_maya

            silica_maya.ensure_globals_node()
            st = collect_panel_state(_maya_cmds)
            self._syncing = True
            try:
                self._preset_cb.setCurrentIndex(max(0, min(len(QUALITY_PRESETS) - 1, st["quality_preset"])))
                self._preset_summary.setText(preset_summary_text(st["quality_preset"]))
                self._width_sb.setValue(st["width"])
                self._height_sb.setValue(st["height"])
                self._res_preset_cb.setCurrentIndex(match_resolution_preset(st["width"], st["height"]))
                self._start_sb.setValue(st["start_frame"])
                self._end_sb.setValue(st["end_frame"])
                self._by_sb.setValue(st["by_frame"])

                self._camera_cb.clear()
                self._camera_cb.addItems(st["cameras"])
                idx = self._camera_cb.findText(st["camera"])
                if idx >= 0:
                    self._camera_cb.setCurrentIndex(idx)

                self._out_dir_le.setText(st["output_dir"])
                self._out_name_le.setText(st["output_name"])
                self._img_fmt_cb.setCurrentIndex(max(0, min(len(IMAGE_FORMAT_OPTIONS) - 1, st["image_format"])))
                self._vid_fmt_cb.setCurrentIndex(max(0, min(len(VIDEO_FORMAT_OPTIONS) - 1, st["video_format"])))

                self._device_cb.setCurrentIndex(max(0, min(len(DEVICE_OPTIONS) - 1, st["execution_mode"])))
                self._sqrt_sb.setValue(st["pixel_samples_sqrt"])
                self._adapt_chk.setChecked(st["adaptive_sampling"])
                self._adapt_err_sb.setValue(st["adaptive_error"])
                self._depth_sb.setValue(st["max_depth"])
                self._diff_sb.setValue(st["max_diffuse_depth"])
                self._gloss_sb.setValue(st["max_glossy_depth"])
                self._mirror_sb.setValue(st["max_mirror_depth"])
                self._denoise_chk.setChecked(st["enable_denoise"])
                self._denoiser_cb.setCurrentIndex(max(0, min(len(FINAL_DENOISER_OPTIONS) - 1, st["final_denoiser"])))
                self._oidn_q_cb.setCurrentIndex(max(0, min(len(OIDN_QUALITY_OPTIONS) - 1, st["oidn_quality"])))
                self._mb_chk.setChecked(st["enable_motion_blur"])
                self._shutter_sb.setValue(st["motion_blur_shutter"])
                self._aovs_chk.setChecked(st["export_aovs"])
                self._ml_chk.setChecked(st["multilayer_exr"])
                self._time_limit_sb.setValue(st["render_time_limit"])
            finally:
                self._syncing = False

        def _current_state(self) -> dict[str, Any]:
            return {
                "quality_preset": self._preset_cb.currentIndex(),
                "width": self._width_sb.value(),
                "height": self._height_sb.value(),
                "start_frame": self._start_sb.value(),
                "end_frame": self._end_sb.value(),
                "by_frame": self._by_sb.value(),
                "camera": self._camera_cb.currentText(),
                "output_dir": self._out_dir_le.text().strip(),
                "output_name": self._out_name_le.text().strip() or "silica_render",
                "image_format": self._img_fmt_cb.currentIndex(),
                "video_format": self._vid_fmt_cb.currentIndex(),
                "execution_mode": self._device_cb.currentIndex(),
                "pixel_samples_sqrt": self._sqrt_sb.value(),
                "adaptive_sampling": self._adapt_chk.isChecked(),
                "adaptive_error": self._adapt_err_sb.value(),
                "max_depth": self._depth_sb.value(),
                "max_diffuse_depth": self._diff_sb.value(),
                "max_glossy_depth": self._gloss_sb.value(),
                "max_mirror_depth": self._mirror_sb.value(),
                "enable_denoise": self._denoise_chk.isChecked(),
                "final_denoiser": self._denoiser_cb.currentIndex(),
                "oidn_quality": self._oidn_q_cb.currentIndex(),
                "enable_motion_blur": self._mb_chk.isChecked(),
                "motion_blur_shutter": self._shutter_sb.value(),
                "export_aovs": self._aovs_chk.isChecked(),
                "multilayer_exr": self._ml_chk.isChecked(),
                "render_time_limit": self._time_limit_sb.value(),
            }

        def _on_preset_changed(self, idx: int) -> None:
            if self._syncing:
                return
            self._preset_summary.setText(preset_summary_text(idx))
            st = apply_preset_to_state(self._current_state(), idx)
            self._syncing = True
            try:
                self._sqrt_sb.setValue(st["pixel_samples_sqrt"])
                self._depth_sb.setValue(st["max_depth"])
                self._adapt_err_sb.setValue(st["adaptive_error"])
            finally:
                self._syncing = False
            self._push_to_scene()

        def _on_res_preset_changed(self, idx: int) -> None:
            if self._syncing or idx < 0 or idx >= len(RESOLUTION_PRESETS):
                return
            _lbl, w, h = RESOLUTION_PRESETS[idx]
            if w is not None and h is not None:
                self._syncing = True
                try:
                    self._width_sb.setValue(w)
                    self._height_sb.setValue(h)
                finally:
                    self._syncing = False
                self._push_to_scene()

        def _on_primary_edited(self, *_args) -> None:
            if self._syncing:
                return
            self._syncing = True
            try:
                self._res_preset_cb.setCurrentIndex(
                    match_resolution_preset(self._width_sb.value(), self._height_sb.value())
                )
            finally:
                self._syncing = False
            self._push_to_scene()

        def _push_to_scene(self) -> None:
            if _maya_cmds is None:
                return
            import silica_maya

            silica_maya.ensure_globals_node()
            apply_panel_state(_maya_cmds, self._current_state())

        def _browse_output_dir(self) -> None:
            if _maya_cmds is None:
                return
            picked = _maya_cmds.fileDialog2(caption="Select Output Folder", fileMode=3)
            if picked:
                self._out_dir_le.setText(str(picked[0]))
                self._push_to_scene()

        def _open_full_maya_settings(self) -> None:
            import silica_maya

            silica_maya.open_render_settings()

        def _on_render_clicked(self) -> None:
            import silica_maya

            self._push_to_scene()
            silica_maya.render_current_frame_ui()

        def _on_background_render_clicked(self) -> None:
            import silica_maya

            self._push_to_scene()
            silica_maya.render_sequence_from_settings(background=True)


def show_render_settings_panel():
    """Open (or raise) the readable single-panel Moldavite Render Settings dialog."""
    global _SETTINGS_PANEL_INSTANCE
    if QtWidgets is None:
        raise RuntimeError("PySide6 is required to open the Moldavite Render Settings panel.")
    if _SETTINGS_PANEL_INSTANCE is None:
        _SETTINGS_PANEL_INSTANCE = SilicaRenderSettingsDialog()
    _SETTINGS_PANEL_INSTANCE.refresh_from_scene()
    _SETTINGS_PANEL_INSTANCE.show()
    _SETTINGS_PANEL_INSTANCE.raise_()
    return _SETTINGS_PANEL_INSTANCE
