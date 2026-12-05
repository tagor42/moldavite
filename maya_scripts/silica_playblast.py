"""Render-quality Maya playblast using Cycles --serve with overlapped export, render, and tonemap.

Exports the frame range in time-sampled USD chunks on Maya's main thread inside
``cycles_render.without_cached_playback`` while a render worker steps frames in order with
``--time <frame>`` in one persistent ``cycles_preview.CyclesPreviewSession`` (at most one frame in
flight in the driver) and a post worker denoises with ``silica_oidn.KeptDenoiser`` when enabled,
converts linear beauty pixels with ``silica_pipeline.display_rgb8_np``, and pipes raw RGB24 in
order to one persistent ffmpeg process writing an H.264 ``.mp4`` (atomically renamed on completion,
so cancel or error leaves no partial movie).

Works both interactively in Maya (with a ``progressWindow`` and option box stored in ``optionVar``s)
and headless from ``mayapy``.
"""

from __future__ import annotations

import collections
import dataclasses
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import cycles_preview
    from . import cycles_render
    from . import silica_oidn
    from . import silica_pipeline as pipeline
else:
    import cycles_preview
    import cycles_render
    import silica_oidn
    import silica_pipeline as pipeline


PRESETS: dict[str, dict] = {
    "realtime": {
        "label": "Realtime (MetalFX)",
        "spp": 1,
        "max_depth": None,
        "default_percent": 75,
        "denoiser": "metalfx",
        "upscale": 1.5,
        "motion_pass": True,
    },
    "fast": {"label": "Fast (4 spp)", "spp": 4, "max_depth": 4, "default_percent": 50},
    "balanced": {"label": "Balanced (8 spp)", "spp": 8, "max_depth": None, "default_percent": 75},
    "final": {"label": "Final (24 spp)", "spp": 24, "max_depth": None, "default_percent": 100},
}
PRESET_ORDER = ("realtime", "fast", "balanced", "final")
_PRESET_ALIASES = {
    "metalfx": "realtime",
    "realtime (metalfx)": "realtime",
}
SCALE_PERCENTS = (50, 75, 100)


def _normalize_preset(preset: object, *, fallback: str | None = None) -> str:
    raw = str(preset or "balanced").strip().lower()
    key = _PRESET_ALIASES.get(raw, raw)
    if key in PRESETS:
        return key
    if fallback is not None:
        return fallback
    raise ValueError(f"Unknown playblast preset {preset!r}; expected one of {PRESET_ORDER}")

OPTION_VARS = {
    "range_mode": ("silicaPlayblastRangeMode", "sv", "time_slider"),
    "start_frame": ("silicaPlayblastStartFrame", "iv", 1),
    "end_frame": ("silicaPlayblastEndFrame", "iv", 24),
    "scale_percent": ("silicaPlayblastScalePercent", "iv", 75),
    "preset": ("silicaPlayblastPreset", "sv", "balanced"),
    "motion_blur": ("silicaPlayblastMotionBlur", "sv", "render_settings"),
    "lock_sampling_pattern": ("silicaPlayblastLockSampling", "iv", 1),
    "denoise": ("silicaPlayblastDenoise", "iv", 1),
    "output_path": ("silicaPlayblastOutputPath", "sv", ""),
    "save_frames": ("silicaPlayblastSaveFrames", "iv", 0),
    "show_hud": ("silicaPlayblastShowHud", "iv", 1),
    "include_sound": ("silicaPlayblastSound", "iv", 1),
}

_TIME_UNIT_FPS = {
    "game": 15.0,
    "film": 24.0,
    "pal": 25.0,
    "ntsc": 30.0,
    "show": 48.0,
    "palf": 50.0,
    "ntscf": 60.0,
    "23.976fps": 23.976,
    "24fps": 24.0,
    "25fps": 25.0,
    "29.97fps": 29.97,
    "29.97df": 29.97,
    "30fps": 30.0,
    "47.952fps": 47.952,
    "48fps": 48.0,
    "50fps": 50.0,
    "59.94fps": 59.94,
    "60fps": 60.0,
    "120fps": 120.0,
}

_MACOS_HUD_FONTS = (
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/SFNSMono.ttf",
)


@dataclass(frozen=True)
class SoundTrack:
    path: Path
    offset_frame: float = 0.0


@dataclass(frozen=True)
class PlayblastOptions:
    start_frame: int
    end_frame: int
    by_frame: int
    camera: str
    width: int
    height: int
    preset: str
    spp: int
    max_depth: int | None
    enable_motion_blur: bool
    lock_sampling_pattern: bool
    denoise: bool
    output_path: Path
    save_frames: bool
    show_hud: bool
    sound: SoundTrack | None
    fps: float
    denoiser: str | None = None
    upscale: float = 1.0
    motion_pass: bool = False
    motion_blur_ignored: bool = False


DEFAULT_CHUNK_SIZE = 8
_CHUNK_QUEUE_MAXSIZE = 4
_POST_QUEUE_MAXSIZE = 8


@dataclass(frozen=True)
class PlayblastChunk:
    """One time-sampled USD export chunk covering a contiguous slice of playblast frames."""

    index: int
    frames: tuple[int, ...]
    by_frame: int
    sample_times: tuple[float, ...]
    usd_export_options: dict


def plan_chunks(
    start_frame: int,
    end_frame: int,
    by_frame: int = 1,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    shutter: float = 0.0,
    shutter_offset: float = 0.0,
    motion_pass: bool = False,
) -> list[PlayblastChunk]:
    """Partition ``[start_frame .. end_frame : by_frame]`` into time-sampled export chunks."""
    if end_frame < start_frame:
        raise ValueError(f"End frame ({end_frame}) must be >= start frame ({start_frame}).")
    step = max(1, int(by_frame))
    size = int(chunk_size)
    if size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size!r}")
    all_frames = tuple(range(int(start_frame), int(end_frame) + 1, step))
    effective_shutter = 0.0 if motion_pass else float(shutter)
    chunks: list[PlayblastChunk] = []
    for idx, offset in enumerate(range(0, len(all_frames), size)):
        sub = all_frames[offset:offset + size]
        usd_opts, sample_times = cycles_render.range_motion_options(
            sub,
            by_frame=step,
            shutter=effective_shutter,
            shutter_offset=float(shutter_offset),
            motion_pass=bool(motion_pass) and effective_shutter == 0.0,
        )
        chunks.append(
            PlayblastChunk(
                index=idx,
                frames=sub,
                by_frame=step,
                sample_times=sample_times,
                usd_export_options=usd_opts,
            )
        )
    return chunks


def _ai_volume_frame_has_non_curve_driver(cmds, shape: str) -> bool:
    """Whether ``shape.frame`` is driven by a non-animCurve node (such as a Maya expression)."""
    try:
        conns = cmds.listConnections(f"{shape}.frame", source=True, destination=False) or []
    except Exception:
        return False
    for node in conns:
        try:
            kind = str(cmds.nodeType(node) or "")
        except Exception:
            return True
        if not kind.startswith("animCurve"):
            return True
    return False


def chunk_has_varying_volumes(cmds, frames) -> bool:
    """Whether any visible aiVolume resolves to different VDB files across ``frames``."""
    frame_list = tuple(frames)
    if len(frame_list) <= 1 or cmds is None:
        return False
    shapes = cycles_render._visible_ai_volumes(cmds)
    if not shapes:
        return False
    for shape in shapes:
        resolved_paths: set[str] = set()
        for frame in frame_list:
            expanded, resolved = cycles_render.resolve_ai_volume_path(cmds, shape, frame=frame)
            key = resolved or expanded
            if key:
                resolved_paths.add(key)
            if len(resolved_paths) > 1:
                return True
        # MtoA's default `useFrameExtension` connects `shape.frame` via a Maya expression
        # (`node.frame = frame`), which may not re-evaluate under `getAttr(..., time=f)`.
        if cycles_render._scene_attr(cmds, shape, "useFrameExtension", False):
            raw = str(cycles_render._scene_attr(cmds, shape, "filename", "") or "").strip()
            if raw and _ai_volume_frame_has_non_curve_driver(cmds, shape):
                expanded_set = {
                    cycles_render.expand_volume_frame_tokens(raw, int(round(float(f))), use_frame_extension=True)
                    for f in frame_list
                }
                if len(expanded_set) > 1:
                    return True
    return False


def split_varying_volume_chunks(
    cmds,
    chunks: list[PlayblastChunk],
    *,
    shutter: float = 0.0,
    shutter_offset: float = 0.0,
    motion_pass: bool = False,
) -> list[PlayblastChunk]:
    """Split any multi-frame chunk where a visible aiVolume changes VDB file to 1 frame per stage."""
    if not chunks or cmds is None or all(len(c.frames) <= 1 for c in chunks):
        return chunks
    if not cycles_render._visible_ai_volumes(cmds):
        return chunks
    effective_shutter = 0.0 if motion_pass else float(shutter)
    out: list[PlayblastChunk] = []
    for chunk in chunks:
        if len(chunk.frames) > 1 and chunk_has_varying_volumes(cmds, chunk.frames):
            for frame in chunk.frames:
                sub = (frame,)
                usd_opts, sample_times = cycles_render.range_motion_options(
                    sub,
                    by_frame=chunk.by_frame,
                    shutter=effective_shutter,
                    shutter_offset=float(shutter_offset),
                    motion_pass=bool(motion_pass) and effective_shutter == 0.0,
                )
                out.append(
                    PlayblastChunk(
                        index=len(out),
                        frames=sub,
                        by_frame=chunk.by_frame,
                        sample_times=sample_times,
                        usd_export_options=usd_opts,
                    )
                )
        else:
            out.append(
                PlayblastChunk(
                    index=len(out),
                    frames=chunk.frames,
                    by_frame=chunk.by_frame,
                    sample_times=chunk.sample_times,
                    usd_export_options=chunk.usd_export_options,
                )
            )
    return out


def build_frame_command(
    meta: dict,
    opts: PlayblastOptions,
    frame: int,
    stage_exr: Path,
    *,
    build_command=None,
) -> tuple[list[str], dict]:
    """Build ``(driver_command, frame_meta)`` for one frame inside a time-sampled chunk stage."""
    if build_command is None:
        build_command = cycles_render.command_for
    cycles_src = meta["cycles"]
    settings = {**cycles_src["settings"], "lock_sampling_pattern": opts.lock_sampling_pattern}
    if opts.max_depth is not None:
        cap = int(opts.max_depth)
        for key in ("max_depth", "max_diffuse_depth", "max_glossy_depth", "max_mirror_depth"):
            if key in settings:
                settings[key] = min(int(settings[key]), cap)
    cycles_info = {**cycles_src, "settings": settings}
    if opts.lock_sampling_pattern:
        cycles_info.pop("sequence_frame", None)
    else:
        cycles_info["sequence_frame"] = int(frame)
    frame_meta = {**meta, "_stage_exr": str(stage_exr), "cycles": cycles_info}
    command_kwargs: dict = {"time": float(frame)}
    if opts.motion_pass:
        command_kwargs["motion_pass"] = True
    if opts.denoiser is not None:
        command_kwargs["denoiser"] = opts.denoiser
        command_kwargs["upscale"] = opts.upscale
    command = build_command(
        frame_meta,
        exr=stage_exr,
        size=(opts.width, opts.height),
        spp=opts.spp,
        adaptive=False,
        ipr=True,
        **command_kwargs,
    )
    return command, frame_meta


def clamp_even(value: float) -> int:
    """Round to the nearest even integer >= 2 (required by H.264 yuv420p)."""
    rounded = int(round(float(value)))
    even = rounded - (rounded % 2)
    return max(2, even)


def maya_fps(cmds, fallback: float = 24.0) -> float:
    """Return Maya's current timeline FPS from currentUnit, else fallback."""
    try:
        unit = str(cmds.currentUnit(q=True, time=True) or "").strip().lower()
    except Exception:
        unit = ""
    if unit in _TIME_UNIT_FPS:
        return _TIME_UNIT_FPS[unit]
    if unit.endswith("fps"):
        try:
            val = float(unit[:-3])
            if val > 0:
                return val
        except ValueError:
            pass
    return float(fallback) if fallback and fallback > 0 else 24.0


def active_panel_camera(cmds, *, panel: str | None = None) -> str | None:
    """Return the active model panel's camera, matching Maya's Playblast."""
    try:
        is_batch = bool(cmds.about(batch=True))
    except Exception:
        is_batch = True
    if is_batch and not panel:
        return None
    target_panel = panel
    if not target_panel:
        try:
            focused = cmds.getPanel(withFocus=True)
            if focused and cmds.getPanel(typeOf=focused) == "modelPanel":
                target_panel = focused
        except Exception:
            target_panel = None
    if not target_panel:
        try:
            for p in cmds.getPanel(visiblePanels=True) or []:
                if cmds.getPanel(typeOf=p) == "modelPanel":
                    target_panel = p
                    break
        except Exception:
            target_panel = None
    if not target_panel:
        try:
            all_mp = cmds.getPanel(type="modelPanel") or []
            target_panel = all_mp[0] if all_mp else None
        except Exception:
            target_panel = None
    if not target_panel:
        return None
    try:
        cam = cmds.modelEditor(target_panel, q=True, camera=True)
        if cam and cmds.objExists(cam):
            return str(cam)
    except Exception:
        pass
    return None


def resolve_camera(cmds, camera: str | None = None, *, panel: str | None = None) -> str:
    """Resolve playblast camera: explicit -> active model panel -> first renderable -> persp."""
    if camera:
        return str(camera)
    panel_cam = active_panel_camera(cmds, panel=panel)
    if panel_cam:
        return panel_cam
    try:
        for shape in cmds.ls(type="camera", long=True) or []:
            if cmds.getAttr(f"{shape}.renderable"):
                parents = cmds.listRelatives(shape, parent=True, fullPath=True) or [shape]
                return str(parents[0])
    except Exception:
        pass
    return "persp"


def timeline_sound(cmds, mel=None) -> SoundTrack | None:
    """Query Maya's active timeline sound (timeControl -q -sound) and its offset."""
    try:
        if cmds.about(batch=True):
            return None
    except Exception:
        return None
    slider = None
    if mel is not None:
        try:
            slider = mel.eval("$tmpVar=$gPlayBackSlider")
        except Exception:
            slider = None
    if not slider:
        return None
    try:
        sound_node = cmds.timeControl(slider, q=True, sound=True)
    except Exception:
        return None
    if not sound_node or not cmds.objExists(sound_node):
        return None
    try:
        raw_file = (cmds.getAttr(f"{sound_node}.filename") or "").strip()
    except Exception:
        raw_file = ""
    if not raw_file:
        return None
    sound_path = Path(os.path.expandvars(raw_file)).expanduser()
    if not sound_path.is_file():
        return None
    try:
        offset = float(cmds.getAttr(f"{sound_node}.offset") or 0.0)
    except Exception:
        offset = 0.0
    return SoundTrack(path=sound_path, offset_frame=offset)


def resolve_options(
    cmds,
    cfg: dict,
    *,
    start_frame: int | None = None,
    end_frame: int | None = None,
    by_frame: int = 1,
    camera: str | None = None,
    panel: str | None = None,
    scale_percent: int | float | None = None,
    width: int | None = None,
    height: int | None = None,
    preset: str = "balanced",
    spp: int | None = None,
    motion_blur: bool | None = None,
    lock_sampling_pattern: bool = True,
    denoise: bool = True,
    output_path: str | Path | None = None,
    save_frames: bool = False,
    show_hud: bool = True,
    include_sound: bool | str | Path | SoundTrack = True,
    fps: float | None = None,
    mel=None,
) -> PlayblastOptions:
    """Resolve user arguments + Maya timeline + Render Settings into concrete PlayblastOptions."""
    preset_key = _normalize_preset(preset)
    spec = PRESETS[preset_key]

    if start_frame is None:
        start_val = int(round(float(cmds.playbackOptions(q=True, minTime=True))))
    else:
        start_val = int(start_frame)
    if end_frame is None:
        end_val = int(round(float(cmds.playbackOptions(q=True, maxTime=True))))
    else:
        end_val = int(end_frame)
    if end_val < start_val:
        raise ValueError(f"End frame ({end_val}) must be >= start frame ({start_val}).")
    step = max(1, int(by_frame))

    base_w = int(cfg.get("width", 1280))
    base_h = int(cfg.get("height", 720))
    if width is not None or height is not None:
        raw_w = base_w if width is None else int(width)
        raw_h = base_h if height is None else int(height)
        out_w, out_h = clamp_even(raw_w), clamp_even(raw_h)
    else:
        pct = float(spec["default_percent"] if scale_percent is None else scale_percent)
        if pct <= 0:
            raise ValueError(f"Scale percent must be positive, got {pct}")
        out_w = clamp_even(base_w * (pct / 100.0))
        out_h = clamp_even(base_h * (pct / 100.0))

    resolved_spp = max(1, int(spec["spp"] if spp is None else spp))
    resolved_cam = resolve_camera(cmds, camera=camera, panel=panel)
    preset_denoiser = spec.get("denoiser")
    if preset_denoiser == "metalfx":
        resolved_mb = False
        mb_ignored = bool(cfg.get("enable_motion_blur", False)) or bool(motion_blur)
        resolved_denoise = False
        resolved_upscale = float(spec.get("upscale", 1.5))
        resolved_motion_pass = bool(spec.get("motion_pass", True))
    else:
        resolved_mb = bool(cfg.get("enable_motion_blur", False)) if motion_blur is None else bool(motion_blur)
        mb_ignored = False
        resolved_denoise = bool(denoise)
        resolved_upscale = 1.0
        resolved_motion_pass = False

    if output_path:
        movie_path = Path(os.path.expandvars(str(output_path))).expanduser().resolve()
        if movie_path.suffix.lower() != ".mp4":
            movie_path = movie_path.with_suffix(".mp4")
    else:
        out_dir = Path(cfg.get("output_dir") or "/tmp").expanduser().resolve()
        out_name = str(cfg.get("output_name") or "silica_render").strip() or "silica_render"
        movie_path = out_dir / f"{out_name}_playblast.mp4"

    resolved_fps = float(fps) if (fps is not None and float(fps) > 0) else maya_fps(cmds, fallback=float(cfg.get("fps", 24)))

    sound_track: SoundTrack | None = None
    if isinstance(include_sound, SoundTrack):
        sound_track = include_sound if include_sound.path.is_file() else None
    elif isinstance(include_sound, (str, Path)):
        p = Path(os.path.expandvars(str(include_sound))).expanduser()
        if p.is_file():
            sound_track = SoundTrack(path=p, offset_frame=float(start_val))
    elif include_sound is True:
        sound_track = timeline_sound(cmds, mel=mel)

    return PlayblastOptions(
        start_frame=start_val,
        end_frame=end_val,
        by_frame=step,
        camera=resolved_cam,
        width=out_w,
        height=out_h,
        preset=preset_key,
        spp=resolved_spp,
        max_depth=spec["max_depth"],
        enable_motion_blur=resolved_mb,
        lock_sampling_pattern=bool(lock_sampling_pattern),
        denoise=resolved_denoise,
        output_path=movie_path,
        save_frames=bool(save_frames),
        show_hud=bool(show_hud),
        sound=sound_track,
        fps=resolved_fps,
        denoiser=preset_denoiser,
        upscale=resolved_upscale,
        motion_pass=resolved_motion_pass,
        motion_blur_ignored=mb_ignored,
    )


def _escape_drawtext(text: str) -> str:
    """Escape a literal string for ffmpeg drawtext's text='...' value."""
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("%", "\\%")
    )


def _hud_fontfile() -> str | None:
    for candidate in _MACOS_HUD_FONTS:
        if Path(candidate).is_file():
            return candidate
    return None


def hud_drawtext_filter(
    camera: str,
    start_frame: int,
    by_frame: int = 1,
    *,
    fontfile: str | None = None,
) -> str:
    """Build an ffmpeg drawtext filter burning frame number and short camera name."""
    short_cam = _escape_drawtext(str(camera).rsplit("|", 1)[-1] or "persp")
    if by_frame == 1:
        if start_frame >= 0:
            frame_expr = f"%{{eif\\:n+{start_frame}\\:d}}"
        else:
            frame_expr = f"%{{eif\\:n{start_frame}\\:d}}"
    else:
        sign = "+" if start_frame >= 0 else ""
        frame_expr = f"%{{eif\\:n*{by_frame}{sign}{start_frame}\\:d}}"
    parts = []
    if fontfile:
        parts.append(f"fontfile='{_escape_drawtext(fontfile)}'")
    parts.extend([
        f"text='Frame {frame_expr}  |  {short_cam}'",
        "x=12",
        "y=h-th-12",
        "fontsize=16",
        "fontcolor=white",
        "box=1",
        "boxcolor=black@0.55",
        "boxborderw=6",
    ])
    return "drawtext=" + ":".join(parts)


_DRAWTEXT: dict[str, bool] = {}


def ffmpeg_has_drawtext(ffmpeg: str) -> bool:
    """Whether this ffmpeg build has the drawtext filter (cached per binary)."""
    if ffmpeg not in _DRAWTEXT:
        try:
            out = subprocess.run([str(ffmpeg), "-hide_banner", "-filters"], capture_output=True, text=True,
                                 timeout=20).stdout
            _DRAWTEXT[ffmpeg] = any(line.split()[1:2] == ["drawtext"] for line in out.splitlines() if line.strip())
        except (OSError, subprocess.SubprocessError):
            _DRAWTEXT[ffmpeg] = False
    return _DRAWTEXT[ffmpeg]


def build_ffmpeg_command(
    ffmpeg: str,
    output_file: Path,
    *,
    width: int,
    height: int,
    fps: float,
    start_frame: int = 0,
    by_frame: int = 1,
    camera: str = "persp",
    show_hud: bool = False,
    sound: SoundTrack | None = None,
    crf: int = 18,
    preset: str = "fast",
    fontfile: str | None = None,
) -> list[str]:
    """Build the persistent ffmpeg command consuming raw RGB24 on stdin and writing H.264 MP4."""
    cmd = [
        str(ffmpeg),
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{int(width)}x{int(height)}",
        "-framerate", f"{float(fps):g}",
        "-i", "pipe:0",
    ]
    if sound is not None:
        delta_sec = (float(sound.offset_frame) - float(start_frame)) / max(1e-6, float(fps))
        if delta_sec > 1e-6:
            cmd += ["-itsoffset", f"{delta_sec:.6f}"]
        elif delta_sec < -1e-6:
            cmd += ["-ss", f"{-delta_sec:.6f}"]
        cmd += ["-i", str(sound.path)]

    if show_hud:
        vf = hud_drawtext_filter(camera, start_frame, by_frame, fontfile=fontfile)
        cmd += ["-vf", vf]

    if sound is not None:
        cmd += ["-map", "0:v:0", "-map", "1:a:0"]

    cmd += [
        "-c:v", "libx264",
        "-preset", str(preset),
        "-crf", str(int(crf)),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
    ]
    if sound is not None:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]

    cmd.append(str(output_file))
    return cmd


def _queue_put(
    work_queue: queue.Queue,
    item,
    cancelled: threading.Event,
    *,
    poll_interval: float = 0.02,
    on_poll=None,
) -> bool:
    """Put an item onto a bounded queue while polling for cancellation/progress."""
    while not cancelled.is_set():
        try:
            work_queue.put(item, timeout=poll_interval)
            return True
        except queue.Full:
            if on_poll is not None:
                on_poll()
    return False


def _close_ffmpeg(proc: subprocess.Popen | None, *, abort: bool = False) -> tuple[int, str]:
    """Close ffmpeg stdin and reap the process cleanly. Returns (returncode, stderr_text)."""
    if proc is None:
        return 0, ""
    if proc.stdin is not None:
        try:
            proc.stdin.close()
        except OSError:
            pass
    if abort:
        try:
            proc.terminate()
        except OSError:
            pass
    stderr_text = ""
    try:
        if proc.stderr is not None:
            stderr_bytes = proc.stderr.read()
            stderr_text = stderr_bytes.decode("utf-8", "replace").strip() if stderr_bytes else ""
    except OSError:
        pass
    try:
        rc = proc.wait(timeout=10.0 if not abort else 3.0)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        rc = proc.wait(timeout=5.0)
    return rc, stderr_text


def _render_frame_linear(
    session,
    command: list[str],
    env: dict,
    meta: dict,
    cancelled: threading.Event,
    *,
    find_tool,
):
    """Render one frame through CyclesPreviewSession (with CLI fallback) and return (linear, render_s)."""
    t_render_start = time.perf_counter()
    lease = meta.get("texture_lease")
    assets = meta["cycles"].get("assets", ())
    reply = session.render(
        command,
        env,
        cancelled,
        assets=assets,
        pixels=True,
        texture_lease=lease,
    )
    if cancelled.is_set() or (reply is not None and reply.status == "cancelled"):
        return None, 0.0

    linear = None
    if reply is not None and reply.pixels is not None:
        linear = reply.pixels
    else:
        # Fallback: run the command as a one-shot process and read the EXR.
        exr_path = Path(meta["_stage_exr"])
        if reply is None:
            proc = subprocess.Popen(
                command,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                pass_fds=lease.fds() if lease else (),
            )
            while proc.poll() is None:
                if cancelled.is_set():
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                    proc.wait(timeout=5)
                    return None, 0.0
                time.sleep(0.01)
            stdout, stderr = proc.communicate()
            if proc.returncode != 0 or not pipeline.complete_file(exr_path):
                detail = (stderr or stdout or "Cycles render failed.")[-600:]
                raise RuntimeError(f"Cycles playblast render failed: {detail}")
        if not pipeline.complete_file(exr_path):
            raise RuntimeError(f"Cycles playblast did not produce {exr_path.name}")
        oiiotool = find_tool("oiiotool")
        ffmpeg_tool = find_tool("ffmpeg")
        linear = pipeline.read_exr_pixels(exr_path, oiiotool, (0, 1, 2), ffmpeg=ffmpeg_tool)
        exr_path.unlink(missing_ok=True)
    render_s = time.perf_counter() - t_render_start
    return linear, render_s


def _postprocess_frame_pixels(
    session,
    linear,
    meta: dict,
    cancelled: threading.Event,
    *,
    denoise: bool,
    oidn_library: Path | None,
    display_rgb8=None,
):
    """Denoise (when enabled) and tonemap linear beauty pixels to uint8 RGB."""
    denoise_s = 0.0
    if denoise and not cancelled.is_set():
        t_den = time.perf_counter()
        denoised = session.denoiser.denoise(linear, "balanced", library=oidn_library)
        denoise_s = time.perf_counter() - t_den
        if denoised is not None:
            linear = denoised
        elif not cancelled.is_set():
            session.denoiser.warn_unavailable()

    if cancelled.is_set():
        return None, denoise_s, 0.0

    t_tm = time.perf_counter()
    convert = pipeline.display_rgb8_np if display_rgb8 is None else display_rgb8
    rgb8 = convert(
        linear,
        tonemap=meta.get("tonemap", "aces"),
        exposure=float(meta.get("exposure", pipeline.DEFAULT_EXPOSURE)),
        gamma=float(meta.get("gamma", 2.2)),
        postfx=meta.get("postfx"),
        rendering_space=str(meta.get("rendering_space", "")),
        render_ocio_config=str(meta.get("render_ocio_config", "")),
        maya_display=str(meta.get("maya_display", "")),
        maya_view=str(meta.get("maya_view", "")),
    )
    tonemap_s = time.perf_counter() - t_tm
    return rgb8, denoise_s, tonemap_s


def playblast(
    *,
    start_frame: int | None = None,
    end_frame: int | None = None,
    by_frame: int = 1,
    camera: str | None = None,
    panel: str | None = None,
    scale_percent: int | float | None = None,
    width: int | None = None,
    height: int | None = None,
    preset: str = "balanced",
    spp: int | None = None,
    motion_blur: bool | None = None,
    lock_sampling_pattern: bool = True,
    denoise: bool = True,
    output_path: str | Path | None = None,
    save_frames: bool = False,
    show_hud: bool = True,
    include_sound: bool | str | Path | SoundTrack = True,
    fps: float | None = None,
    show_progress: bool = True,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    # Dependency injection hooks for pure-Python unit tests:
    cmds=None,
    mel=None,
    read_settings=None,
    prepare_job=None,
    build_command=None,
    session_factory=None,
    popen=None,
    find_tool=None,
    oidn_library: Path | None = None,
    display_rgb8=None,
) -> dict:
    """Render a Cycles playblast movie over a frame range with overlapped export and render."""
    if cmds is None:
        from maya import cmds as _cmds
        cmds = _cmds
    if mel is None:
        try:
            from maya import mel as _mel
            mel = _mel
        except Exception:
            mel = None
    if read_settings is None:
        import silica_maya as silica
        read_settings = silica.read_render_settings
    if prepare_job is None:
        prepare_job = cycles_render.prepare_cycles_job
    if build_command is None:
        build_command = cycles_render.command_for
    if session_factory is None:
        session_factory = cycles_preview.CyclesPreviewSession
    if popen is None:
        popen = subprocess.Popen
    if find_tool is None:
        find_tool = pipeline.find_tool

    cfg = read_settings()
    opts = resolve_options(
        cmds,
        cfg,
        start_frame=start_frame,
        end_frame=end_frame,
        by_frame=by_frame,
        camera=camera,
        panel=panel,
        scale_percent=scale_percent,
        width=width,
        height=height,
        preset=preset,
        spp=spp,
        motion_blur=motion_blur,
        lock_sampling_pattern=lock_sampling_pattern,
        denoise=denoise,
        output_path=output_path,
        save_frames=save_frames,
        show_hud=show_hud,
        include_sound=include_sound,
        fps=fps,
        mel=mel,
    )

    if opts.motion_blur_ignored:
        print("[Moldavite] Playblast: Realtime (MetalFX) ignores motion blur; rendering sharp frames with --motion-pass.")

    import silica_scene_support

    if silica_scene_support.should_run_gate(cmds):
        silica_scene_support.gate_before_render(
            cmds, camera=opts.camera, output_path=opts.output_path, mode="playblast",
        )

    ffmpeg = find_tool("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found; ffmpeg is required for Moldavite Playblast.")

    shutter_offset, shutter = cycles_render.motion_window(
        {**cfg, "enable_motion_blur": opts.enable_motion_blur}
    )
    chunks = plan_chunks(
        opts.start_frame,
        opts.end_frame,
        opts.by_frame,
        chunk_size=chunk_size,
        shutter=shutter,
        shutter_offset=shutter_offset,
        motion_pass=opts.motion_pass,
    )
    chunks = split_varying_volume_chunks(
        cmds,
        chunks,
        shutter=shutter,
        shutter_offset=shutter_offset,
        motion_pass=opts.motion_pass,
    )
    total = sum(len(chunk.frames) for chunk in chunks)
    opts.output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_movie = opts.output_path.with_name(
        f".{opts.output_path.stem}.tmp.{os.getpid()}{opts.output_path.suffix}"
    )

    if opts.show_hud and not ffmpeg_has_drawtext(ffmpeg):
        # Homebrew's ffmpeg has no drawtext (no libfreetype): with the filter ffmpeg exits at once.
        print("[Moldavite] Playblast: this ffmpeg has no drawtext filter; the HUD is left out.")
        opts = dataclasses.replace(opts, show_hud=False)

    ffmpeg_cmd = build_ffmpeg_command(
        ffmpeg,
        tmp_movie,
        width=opts.width,
        height=opts.height,
        fps=opts.fps,
        start_frame=opts.start_frame,
        by_frame=opts.by_frame,
        camera=opts.camera,
        show_hud=opts.show_hud,
        sound=opts.sound,
        fontfile=_hud_fontfile() if opts.show_hud else None,
    )

    try:
        is_batch = bool(cmds.about(batch=True))
    except Exception:
        is_batch = True
    use_progress = bool(show_progress and not is_batch)
    original_time = cmds.currentTime(q=True)

    cancelled = threading.Event()
    session = session_factory()
    ffmpeg_proc: subprocess.Popen | None = None
    saved_frames: list[Path] = []
    timings = {"export_sec": 0.0, "render_sec": 0.0, "denoise_sec": 0.0, "tonemap_sec": 0.0, "encode_sec": 0.0}
    completed = 0
    completed_queue: collections.deque[dict] = collections.deque()
    t_start = time.monotonic()

    def _check_cancel() -> bool:
        if cancelled.is_set():
            return True
        if use_progress:
            try:
                if cmds.progressWindow(q=True, isCancelled=True):
                    cancelled.set()
                    session.cancel()
                    return True
            except Exception:
                pass
        return False

    def _update_progress(done_count: int) -> None:
        if not use_progress or done_count <= 0:
            return
        elapsed = max(1e-6, time.monotonic() - t_start)
        spf = elapsed / done_count
        eta = spf * max(0, total - done_count)
        try:
            cmds.progressWindow(
                e=True,
                progress=done_count,
                status=f"Frame {done_count}/{total} ({spf:.2f} s/f, ETA {eta:.1f}s)",
            )
        except Exception:
            pass

    def _drain_completed() -> None:
        nonlocal completed
        while completed_queue:
            res = completed_queue.popleft()
            completed += 1
            timings["render_sec"] += res["render_sec"]
            timings["denoise_sec"] += res["denoise_sec"]
            timings["tonemap_sec"] += res["tonemap_sec"]
            timings["encode_sec"] += res["encode_sec"]
            _update_progress(completed)

    def _poll_main_thread() -> None:
        _drain_completed()
        _check_cancel()

    def _cleanup_chunk_resources(meta: dict) -> None:
        lease = meta.pop("texture_lease", None)
        if lease is not None:
            try:
                lease.close()
            except Exception:
                pass
        usd_file = meta.get("usd")
        if usd_file:
            try:
                Path(usd_file).unlink(missing_ok=True)
            except OSError:
                pass

    resolved_oidn_lib = oidn_library
    denoiser_prepared = False
    chunk_queue: queue.Queue = queue.Queue(maxsize=_CHUNK_QUEUE_MAXSIZE)
    post_queue: queue.Queue = queue.Queue(maxsize=_POST_QUEUE_MAXSIZE)
    export_done = threading.Event()
    render_done = threading.Event()
    post_done = threading.Event()
    error_lock = threading.Lock()
    first_error: BaseException | None = None

    def _record_error(exc: BaseException) -> None:
        nonlocal first_error
        with error_lock:
            if first_error is None:
                first_error = exc

    def _drain_chunk_queue() -> None:
        while True:
            try:
                queued = chunk_queue.get_nowait()
            except queue.Empty:
                break
            if queued is not None:
                _cleanup_chunk_resources(queued[2])

    def _drain_post_queue() -> None:
        while True:
            try:
                post_queue.get_nowait()
            except queue.Empty:
                break

    def _render_worker() -> None:
        try:
            while not cancelled.is_set():
                try:
                    chunk_item = chunk_queue.get(timeout=0.02)
                except queue.Empty:
                    if export_done.is_set():
                        break
                    continue
                if chunk_item is None:
                    break
                frame_items, env, meta = chunk_item
                try:
                    for frame, command, frame_meta in frame_items:
                        if cancelled.is_set():
                            break
                        linear, render_s = _render_frame_linear(
                            session,
                            command,
                            env,
                            frame_meta,
                            cancelled,
                            find_tool=find_tool,
                        )
                        if linear is None or cancelled.is_set():
                            break
                        if not _queue_put(post_queue, (frame, linear, frame_meta, render_s), cancelled):
                            break
                finally:
                    _cleanup_chunk_resources(meta)
        except BaseException as exc:
            _record_error(exc)
            cancelled.set()
        finally:
            _drain_chunk_queue()
            render_done.set()
            if not _queue_put(post_queue, None, cancelled):
                try:
                    post_queue.put_nowait(None)
                except queue.Full:
                    pass

    def _post_worker() -> None:
        nonlocal resolved_oidn_lib
        try:
            while not cancelled.is_set():
                try:
                    post_item = post_queue.get(timeout=0.02)
                except queue.Empty:
                    if render_done.is_set():
                        break
                    continue
                if post_item is None:
                    break
                frame, linear, frame_meta, render_s = post_item
                post_item = None
                if cancelled.is_set():
                    break
                oidn_lib = resolved_oidn_lib
                if opts.denoise and oidn_lib is None:
                    root = (frame_meta.get("cycles") or {}).get("root")
                    if root:
                        oidn_lib = silica_oidn.library_for(cycles_render.CyclesInstall.at(root))
                        resolved_oidn_lib = oidn_lib
                rgb8, denoise_s, tonemap_s = _postprocess_frame_pixels(
                    session,
                    linear,
                    frame_meta,
                    cancelled,
                    denoise=opts.denoise,
                    oidn_library=oidn_lib,
                    display_rgb8=display_rgb8,
                )
                linear = None
                if rgb8 is None or cancelled.is_set():
                    break
                if hasattr(rgb8, "shape") and tuple(rgb8.shape[:2]) != (opts.height, opts.width):
                    raise RuntimeError(
                        f"Playblast frame {frame} pixel size {rgb8.shape[1]}x{rgb8.shape[0]} "
                        f"does not match output size {opts.width}x{opts.height}."
                    )
                t_enc = time.perf_counter()
                raw_bytes = rgb8.tobytes()
                if ffmpeg_proc is None or ffmpeg_proc.stdin is None:
                    raise RuntimeError("ffmpeg process stdin is not open.")
                ffmpeg_proc.stdin.write(raw_bytes)
                if opts.save_frames:
                    png_path = opts.output_path.parent / f"{opts.output_path.stem}.{frame:04d}.png"
                    pipeline.write_png8(png_path, raw_bytes, opts.width, opts.height)
                    saved_frames.append(png_path)
                encode_s = time.perf_counter() - t_enc
                completed_queue.append({
                    "frame": frame,
                    "render_sec": render_s,
                    "denoise_sec": denoise_s,
                    "tonemap_sec": tonemap_s,
                    "encode_sec": encode_s,
                })
        except BaseException as exc:
            _record_error(exc)
            cancelled.set()
            session.cancel()
        finally:
            _drain_post_queue()
            post_done.set()

    render_thread = threading.Thread(target=_render_worker, name="silica-playblast-render", daemon=True)
    post_thread = threading.Thread(target=_post_worker, name="silica-playblast-post", daemon=True)
    workers_started = False

    def _join_workers() -> None:
        export_done.set()
        try:
            chunk_queue.put_nowait(None)
        except queue.Full:
            pass
        if workers_started:
            render_thread.join()
            post_thread.join()

    if use_progress:
        cmds.progressWindow(
            title="Moldavite Playblast",
            progress=0,
            maxValue=total,
            status=f"Frame 0/{total} — starting...",
            isInterruptable=True,
        )

    try:
        ffmpeg_proc = popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if opts.denoise:
            if resolved_oidn_lib is None and prepare_job is cycles_render.prepare_cycles_job:
                try:
                    resolved_oidn_lib = silica_oidn.library_for()
                except Exception:
                    resolved_oidn_lib = None
            if resolved_oidn_lib is not None:
                denoiser_prepared = True
                try:
                    session.denoiser.prepare(opts.width, opts.height, "balanced", library=resolved_oidn_lib)
                except Exception:
                    pass

        with TemporaryDirectory(prefix="silica-playblast-") as work_dir_str:
            work_dir = Path(work_dir_str)
            render_thread.start()
            post_thread.start()
            workers_started = True
            try:
                with cycles_render.without_cached_playback(cmds), cycles_render._MovingTime():
                    for chunk in chunks:
                        _poll_main_thread()
                        if first_error is not None or cancelled.is_set():
                            break

                        # Export chunk K on Maya's main thread while earlier chunks render & tonemap.
                        t_exp = time.perf_counter()
                        first_frame = chunk.frames[0]
                        cmds.currentTime(first_frame, edit=True)
                        chunk_exr = work_dir / f"frame_{first_frame:04d}.exr"
                        prepare_kwargs: dict = {
                            "frames": chunk.frames,
                            "by_frame": chunk.by_frame,
                        }
                        if opts.motion_pass:
                            prepare_kwargs["motion_pass"] = True
                        if opts.denoiser == "metalfx":
                            prepare_kwargs["exec_mode"] = "metal"
                        _, env, meta = prepare_job(
                            output_exr=str(chunk_exr),
                            width=opts.width,
                            height=opts.height,
                            spp=opts.spp,
                            camera=opts.camera,
                            denoise_png=False,
                            export_aovs=False,
                            export_light_groups=False,
                            warn_once=True,
                            usd_path=session.stage_path(),
                            enable_motion_blur=opts.enable_motion_blur,
                            preview_session=session,
                            **prepare_kwargs,
                        )
                        frame_items = [
                            (
                                frame,
                                *build_frame_command(
                                    meta,
                                    opts,
                                    frame,
                                    work_dir / f"frame_{frame:04d}.exr",
                                    build_command=build_command,
                                ),
                            )
                            for frame in chunk.frames
                        ]
                        timings["export_sec"] += time.perf_counter() - t_exp

                        # Fallback warm-up if a custom prepare_job supplied the Cycles root.
                        if chunk.index == 0 and opts.denoise and not denoiser_prepared:
                            cycles_info = meta.get("cycles") or {}
                            if resolved_oidn_lib is None and cycles_info.get("root"):
                                resolved_oidn_lib = silica_oidn.library_for(
                                    cycles_render.CyclesInstall.at(cycles_info["root"])
                                )
                            if resolved_oidn_lib is not None:
                                denoiser_prepared = True
                                try:
                                    session.denoiser.prepare(
                                        opts.width, opts.height, "balanced", library=resolved_oidn_lib
                                    )
                                except Exception:
                                    pass

                        if first_error is not None or _check_cancel():
                            _cleanup_chunk_resources(meta)
                            break

                        if not _queue_put(
                            chunk_queue,
                            (frame_items, env, meta),
                            cancelled,
                            on_poll=_poll_main_thread,
                        ):
                            _cleanup_chunk_resources(meta)
                            break

                    export_done.set()
                    if not _queue_put(chunk_queue, None, cancelled, on_poll=_poll_main_thread):
                        try:
                            chunk_queue.put_nowait(None)
                        except queue.Full:
                            pass

                    while not post_done.wait(timeout=0.02):
                        _poll_main_thread()
            except BaseException:
                cancelled.set()
                session.cancel()
                _drain_chunk_queue()
                _drain_post_queue()
                raise
            finally:
                _join_workers()
            _drain_completed()
            if first_error is not None:
                raise first_error

        if cancelled.is_set():
            _close_ffmpeg(ffmpeg_proc, abort=True)
            ffmpeg_proc = None
            tmp_movie.unlink(missing_ok=True)
            for p in saved_frames:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            saved_frames.clear()
        else:
            rc, stderr_text = _close_ffmpeg(ffmpeg_proc, abort=False)
            ffmpeg_proc = None
            if rc != 0 or not pipeline.complete_file(tmp_movie):
                tmp_movie.unlink(missing_ok=True)
                raise RuntimeError(f"ffmpeg playblast encoding failed (exit {rc}): {stderr_text}")
            tmp_movie.replace(opts.output_path)
    except BaseException:
        cancelled.set()
        session.cancel()
        _drain_chunk_queue()
        _drain_post_queue()
        _join_workers()
        _close_ffmpeg(ffmpeg_proc, abort=True)
        ffmpeg_proc = None
        tmp_movie.unlink(missing_ok=True)
        for p in saved_frames:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        saved_frames.clear()
        raise
    finally:
        try:
            session.close()
        finally:
            try:
                cmds.currentTime(original_time, edit=True)
            finally:
                if use_progress:
                    try:
                        cmds.progressWindow(endProgress=True)
                    except Exception:
                        pass

    elapsed = time.monotonic() - t_start
    return {
        "movie_path": None if cancelled.is_set() else str(opts.output_path),
        "frames_paths": [str(p) for p in saved_frames],
        "cancelled": cancelled.is_set(),
        "frames_rendered": completed,
        "frames_total": total,
        "chunks": len(chunks),
        "chunk_size": int(chunk_size),
        "width": opts.width,
        "height": opts.height,
        "spp": opts.spp,
        "preset": opts.preset,
        "denoiser": opts.denoiser or ("oidn" if opts.denoise else "none"),
        "upscale": opts.upscale,
        "camera": opts.camera,
        "fps": opts.fps,
        "elapsed_sec": round(elapsed, 3),
        "sec_per_frame": round(elapsed / completed, 4) if completed else 0.0,
        "timings": {k: round(v, 4) for k, v in timings.items()},
    }


# ---------------------------------------------------------------------------
# Maya optionVars & Option Box UI
# ---------------------------------------------------------------------------

def load_option_vars(cmds=None) -> dict:
    """Read playblast UI options from Maya optionVars with defaults."""
    if cmds is None:
        from maya import cmds as _cmds
        cmds = _cmds
    values = {}
    for key, (var_name, kind, default) in OPTION_VARS.items():
        if cmds.optionVar(exists=var_name):
            raw = cmds.optionVar(q=var_name)
            values[key] = int(raw) if kind == "iv" else str(raw)
        else:
            values[key] = default
    values["preset"] = _normalize_preset(values["preset"], fallback=OPTION_VARS["preset"][2])
    return values


def save_option_vars(values: dict, cmds=None) -> None:
    """Persist playblast UI options into Maya optionVars."""
    if cmds is None:
        from maya import cmds as _cmds
        cmds = _cmds
    for key, (var_name, kind, default) in OPTION_VARS.items():
        if key not in values:
            continue
        val = values[key]
        if key == "preset":
            val = _normalize_preset(val)
        if kind == "iv":
            cmds.optionVar(iv=(var_name, int(val)))
        else:
            cmds.optionVar(sv=(var_name, str(val)))


def playblast_from_options(cmds=None) -> dict:
    """Run playblast using the saved optionVar values."""
    if cmds is None:
        from maya import cmds as _cmds
        cmds = _cmds
    opts = load_option_vars(cmds)
    use_custom_range = opts["range_mode"] == "start_end"
    mb_mode = opts["motion_blur"]
    motion_blur = None if mb_mode == "render_settings" else (mb_mode == "on")
    result = playblast(
        start_frame=opts["start_frame"] if use_custom_range else None,
        end_frame=opts["end_frame"] if use_custom_range else None,
        scale_percent=opts["scale_percent"],
        preset=opts["preset"],
        motion_blur=motion_blur,
        lock_sampling_pattern=bool(opts["lock_sampling_pattern"]),
        denoise=bool(opts["denoise"]),
        output_path=opts["output_path"].strip() or None,
        save_frames=bool(opts["save_frames"]),
        show_hud=bool(opts["show_hud"]),
        include_sound=bool(opts["include_sound"]),
        cmds=cmds,
    )
    if not cmds.about(batch=True):
        if result["cancelled"]:
            cmds.inViewMessage(amg="Moldavite Playblast cancelled.", pos="midCenterTop", fade=True)
        else:
            movie = Path(result["movie_path"]).name
            cmds.inViewMessage(
                amg=(
                    f"Moldavite Playblast ready (<hl>{result['frames_rendered']} frames</hl>, "
                    f"{result['elapsed_sec']:.1f}s): {movie}"
                ),
                pos="midCenterTop",
                fade=True,
            )
    return result


def show_options(*_args, cmds=None):
    """Open the Maya option box dialog for Moldavite Playblast."""
    if cmds is None:
        from maya import cmds as _cmds
        cmds = _cmds

    win_name = "silicaPlayblastOptionsWindow"
    if cmds.window(win_name, exists=True):
        cmds.deleteUI(win_name, window=True)

    saved = load_option_vars(cmds)
    is_metalfx = PRESETS[saved["preset"]].get("denoiser") == "metalfx"
    window = cmds.window(win_name, title="Moldavite Playblast Options", sizeable=True, widthHeight=(440, 420))
    cmds.columnLayout(adjustableColumn=True, rowSpacing=8, columnAttach=("both", 12))
    cmds.separator(height=4, style="none")

    def _on_range_change(*_):
        custom = cmds.radioButtonGrp(range_grp, q=True, select=True) == 2
        cmds.intFieldGrp(start_field, e=True, enable=custom)
        cmds.intFieldGrp(end_field, e=True, enable=custom)

    range_grp = cmds.radioButtonGrp(
        label="Time Range",
        numberOfRadioButtons=2,
        labelArray2=("Time Slider", "Start / End"),
        select=2 if saved["range_mode"] == "start_end" else 1,
        changeCommand=_on_range_change,
    )
    start_field = cmds.intFieldGrp(
        label="Start Frame",
        numberOfFields=1,
        value1=int(saved["start_frame"]),
        enable=saved["range_mode"] == "start_end",
    )
    end_field = cmds.intFieldGrp(
        label="End Frame",
        numberOfFields=1,
        value1=int(saved["end_frame"]),
        enable=saved["range_mode"] == "start_end",
    )

    scale_menu = cmds.optionMenuGrp(label="Scale (% of Render Settings)")
    for pct in SCALE_PERCENTS:
        cmds.menuItem(label=f"{pct}%")
    scale_idx = SCALE_PERCENTS.index(saved["scale_percent"]) + 1 if saved["scale_percent"] in SCALE_PERCENTS else 2
    cmds.optionMenuGrp(scale_menu, e=True, select=scale_idx)

    preset_menu = cmds.optionMenuGrp(label="Quality Preset")
    for key in PRESET_ORDER:
        cmds.menuItem(label=PRESETS[key]["label"])
    default_preset_idx = PRESET_ORDER.index("balanced") + 1
    preset_idx = PRESET_ORDER.index(saved["preset"]) + 1 if saved["preset"] in PRESET_ORDER else default_preset_idx
    cmds.optionMenuGrp(preset_menu, e=True, select=preset_idx)

    mb_modes = ("render_settings", "off", "on")
    mb_menu = cmds.optionMenuGrp(label="Motion Blur", enable=not is_metalfx)
    for lbl in ("Follow Render Settings", "Off", "On"):
        cmds.menuItem(label=lbl)
    mb_idx = mb_modes.index(saved["motion_blur"]) + 1 if saved["motion_blur"] in mb_modes else 1
    cmds.optionMenuGrp(mb_menu, e=True, select=mb_idx)

    lock_chk = cmds.checkBox(label="Lock sampling pattern (reduces background flicker)", value=bool(saved["lock_sampling_pattern"]))
    denoise_chk = cmds.checkBox(
        label="Denoise (KeptDenoiser OIDN)",
        value=bool(saved["denoise"]),
        enable=not is_metalfx,
    )

    def _on_preset_change(*_):
        sel_idx = cmds.optionMenuGrp(preset_menu, q=True, select=True) - 1
        sel_key = PRESET_ORDER[sel_idx] if 0 <= sel_idx < len(PRESET_ORDER) else "balanced"
        mfx = PRESETS[sel_key].get("denoiser") == "metalfx"
        cmds.optionMenuGrp(mb_menu, e=True, enable=not mfx)
        cmds.checkBox(denoise_chk, e=True, enable=not mfx)

    cmds.optionMenuGrp(preset_menu, e=True, changeCommand=_on_preset_change)
    hud_chk = cmds.checkBox(label="Show HUD (frame number && camera name)", value=bool(saved["show_hud"]))
    sound_chk = cmds.checkBox(label="Include timeline sound", value=bool(saved["include_sound"]))
    frames_chk = cmds.checkBox(label="Also save PNG frames", value=bool(saved["save_frames"]))

    def _browse(*_):
        picked = cmds.fileDialog2(
            caption="Save Playblast Movie (.mp4)",
            fileFilter="MP4 Video (*.mp4)",
            fileMode=0,
        )
        if picked:
            cmds.textFieldButtonGrp(out_field, e=True, text=str(picked[0]))

    out_field = cmds.textFieldButtonGrp(
        label="Output Movie (.mp4)",
        text=str(saved["output_path"]),
        placeholderText="Blank = Render Settings output folder",
        buttonLabel="Browse...",
        buttonCommand=_browse,
    )

    def _collect() -> dict:
        return {
            "range_mode": "start_end" if cmds.radioButtonGrp(range_grp, q=True, select=True) == 2 else "time_slider",
            "start_frame": int(cmds.intFieldGrp(start_field, q=True, value1=True)),
            "end_frame": int(cmds.intFieldGrp(end_field, q=True, value1=True)),
            "scale_percent": SCALE_PERCENTS[cmds.optionMenuGrp(scale_menu, q=True, select=True) - 1],
            "preset": PRESET_ORDER[cmds.optionMenuGrp(preset_menu, q=True, select=True) - 1],
            "motion_blur": mb_modes[cmds.optionMenuGrp(mb_menu, q=True, select=True) - 1],
            "lock_sampling_pattern": int(bool(cmds.checkBox(lock_chk, q=True, value=True))),
            "denoise": int(bool(cmds.checkBox(denoise_chk, q=True, value=True))),
            "show_hud": int(bool(cmds.checkBox(hud_chk, q=True, value=True))),
            "include_sound": int(bool(cmds.checkBox(sound_chk, q=True, value=True))),
            "save_frames": int(bool(cmds.checkBox(frames_chk, q=True, value=True))),
            "output_path": cmds.textFieldButtonGrp(out_field, q=True, text=True).strip(),
        }

    def _run_and_close(*_):
        save_option_vars(_collect(), cmds)
        cmds.deleteUI(window, window=True)
        playblast_from_options(cmds)

    def _apply(*_):
        save_option_vars(_collect(), cmds)
        playblast_from_options(cmds)

    def _close(*_):
        save_option_vars(_collect(), cmds)
        cmds.deleteUI(window, window=True)

    cmds.separator(height=6, style="in")
    cmds.rowLayout(numberOfColumns=3, columnWidth3=(140, 140, 130), columnAttach=[(1, "both", 2), (2, "both", 2), (3, "both", 2)])
    cmds.button(label="Playblast", height=28, backgroundColor=(0.20, 0.50, 0.65), command=_run_and_close)
    cmds.button(label="Apply", height=28, command=_apply)
    cmds.button(label="Close", height=28, command=_close)
    cmds.setParent("..")
    cmds.showWindow(window)
    return window
