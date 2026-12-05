"""Pure-Python unit tests for silica_playblast (fake cmds, fake session, fake ffmpeg)."""

from __future__ import annotations

import contextlib
import io
import struct
import sys
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT / "maya_scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT / "maya_scripts"))

import cycles_preview  # noqa: E402
import cycles_render  # noqa: E402
import silica_pipeline  # noqa: E402
import silica_playblast  # noqa: E402


class FakeCmds:
    """Minimal Maya cmds stub for playblast unit tests."""

    def __init__(
        self,
        *,
        batch: bool = False,
        current_time: float = 5.0,
        min_time: float = 1.0,
        max_time: float = 10.0,
        time_unit: str = "film",
        panel_camera: str | None = "|shotCam",
        renderable_cameras: tuple[str, ...] = ("|renderCamShape",),
        sound_node: str | None = None,
        sound_file: str = "",
        sound_offset: float = 0.0,
        cache_enabled: bool = True,
        cancel_after_polls: int | None = None,
    ):
        self._batch = batch
        self.time = float(current_time)
        self.time_history: list[float] = []
        self._min_time = float(min_time)
        self._max_time = float(max_time)
        self._time_unit = time_unit
        self._panel_camera = panel_camera
        self._renderable_cameras = list(renderable_cameras)
        self._sound_node = sound_node
        self._sound_file = sound_file
        self._sound_offset = float(sound_offset)
        self.cache_enabled = cache_enabled
        self.cache_events: list[bool] = []
        self.option_vars: dict[str, object] = {}
        self.progress_open = False
        self.progress_ended = False
        self.progress_updates: list[tuple[int, str]] = []
        self._cancel_after_polls = cancel_after_polls
        self._cancel_polls = 0
        self.cancelled = False
        self.in_view_messages: list[str] = []

    def about(self, batch: bool = False):
        return self._batch if batch else False

    def currentTime(self, *args, q: bool = False, query: bool = False, edit: bool = False):
        if q or query:
            return self.time
        if args:
            self.time = float(args[0])
            self.time_history.append(self.time)
        return self.time

    def playbackOptions(self, q: bool = False, minTime: bool = False, maxTime: bool = False):
        if minTime:
            return self._min_time
        if maxTime:
            return self._max_time
        return None

    def currentUnit(self, q: bool = False, time: bool = False):
        return self._time_unit

    def getPanel(self, withFocus: bool = False, typeOf: str | None = None, visiblePanels: bool = False, type: str | None = None):
        if typeOf is not None:
            return "modelPanel" if typeOf == "modelPanel4" else "scriptEditorPanel"
        if withFocus:
            return "modelPanel4" if self._panel_camera else None
        if visiblePanels:
            return ["modelPanel4"] if self._panel_camera else []
        if type == "modelPanel":
            return ["modelPanel4"] if self._panel_camera else []
        return None

    def modelEditor(self, panel: str, q: bool = False, camera: bool = False):
        return self._panel_camera

    def objExists(self, name: str) -> bool:
        if name == self._panel_camera:
            return True
        if self._sound_node and name == self._sound_node:
            return True
        return name in self._renderable_cameras

    def ls(self, type: str | None = None, long: bool = False):
        if type == "camera":
            return list(self._renderable_cameras)
        return []

    def listRelatives(self, node: str, parent: bool = False, fullPath: bool = False):
        if node.endswith("Shape"):
            return [node[:-5]]
        return [node]

    def getAttr(self, plug: str):
        if plug.endswith(".renderable"):
            return True
        if self._sound_node and plug == f"{self._sound_node}.filename":
            return self._sound_file
        if self._sound_node and plug == f"{self._sound_node}.offset":
            return self._sound_offset
        return None

    def timeControl(self, slider: str, q: bool = False, sound: bool = False):
        return self._sound_node or ""

    def evaluator(self, name: str = "", query: bool = False, enable=None):
        if query:
            return self.cache_enabled
        if enable is not None:
            self.cache_enabled = bool(enable)
            self.cache_events.append(self.cache_enabled)
        return self.cache_enabled

    def progressWindow(
        self,
        title: str = "",
        progress: int = 0,
        maxValue: int = 100,
        status: str = "",
        isInterruptable: bool = True,
        q: bool = False,
        e: bool = False,
        isCancelled: bool = False,
        endProgress: bool = False,
    ):
        if endProgress:
            self.progress_open = False
            self.progress_ended = True
            return True
        if q and isCancelled:
            self._cancel_polls += 1
            if self._cancel_after_polls is not None and self._cancel_polls >= self._cancel_after_polls:
                self.cancelled = True
            return self.cancelled
        if e:
            self.progress_updates.append((int(progress), str(status)))
            return True
        self.progress_open = True
        return True

    def optionVar(self, exists: str | None = None, q: str | None = None, iv=None, sv=None):
        if exists is not None:
            return exists in self.option_vars
        if q is not None:
            return self.option_vars[q]
        if iv is not None:
            self.option_vars[iv[0]] = int(iv[1])
        if sv is not None:
            self.option_vars[sv[0]] = str(sv[1])
        return None

    def inViewMessage(self, amg: str = "", **_kwargs):
        self.in_view_messages.append(amg)


class FakeMel:
    def __init__(self, slider: str = "timeControl1"):
        self._slider = slider

    def eval(self, script: str):
        if "gPlayBackSlider" in script:
            return self._slider
        return ""


class _CountingPipe:
    def __init__(self):
        self.bytes_written = 0
        self.closed = False

    def write(self, data: bytes) -> int:
        if self.closed:
            raise OSError("Broken pipe")
        self.bytes_written += len(data)
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class FakeFfmpegProcess:
    """Fake persistent ffmpeg subprocess capturing raw RGB24 bytes written to stdin."""

    def __init__(self, cmd: list[str], *, returncode: int = 0, stderr_bytes: bytes = b""):
        self.cmd = list(cmd)
        self.output_path = Path(cmd[-1])
        self.stdin = _CountingPipe()
        self.stderr = io.BytesIO(stderr_bytes)
        self.returncode = returncode
        self.terminated = False
        self.killed = False
        self.waited = False

    @property
    def bytes_written(self) -> int:
        return self.stdin.bytes_written

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        self.waited = True
        if not self.terminated and not self.killed and self.returncode == 0:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self.output_path.write_bytes(b"FAKE_MP4:" + str(self.bytes_written).encode("ascii"))
        return self.returncode


class FakeDenoiser:
    def __init__(self):
        self.calls: list[tuple[tuple, str, Path | None]] = []
        self.prepared: list[tuple[int, int, str, Path | None]] = []
        self.closed = False

    def prepare(self, width: int, height: int, quality: str = "balanced", *, library: Path | None):
        self.prepared.append((width, height, quality, library))

    def denoise(self, rgb, quality: str = "balanced", *, library: Path | None):
        self.calls.append((rgb.shape, quality, library))
        return rgb

    def warn_unavailable(self):
        pass

    def close(self):
        self.closed = True


class FakePreviewSession:
    """Fake CyclesPreviewSession tracking concurrency, overlap, cancel, and commands."""

    def __init__(self, stage_dir: Path, *, render_delay: float = 0.0, on_render=None, fail_on_frame: int | None = None):
        self._stage_dir = stage_dir
        self._count = 0
        self._lock = threading.Lock()
        self._render_delay = render_delay
        self._on_render = on_render
        self._fail_on_frame = fail_on_frame
        self.denoiser = FakeDenoiser()
        self.in_flight = 0
        self.max_in_flight = 0
        self.commands: list[list[str]] = []
        self.cancelled_called = False
        self.closed = False
        self._seed: int | None = None

    def stage_path(self) -> Path:
        self._count += 1
        return self._stage_dir / f"ipr.{self._count:05d}.cycles.usd"

    def sampling_seed(self, base_seed: int) -> int:
        if self._seed is None:
            self._seed = int(base_seed)
        return self._seed

    def cancel(self) -> None:
        self.cancelled_called = True

    def close(self) -> None:
        self.closed = True
        self.denoiser.close()

    def render(self, command: list[str], env: dict, cancelled: threading.Event, *,
               assets=(), pixels: bool = False, texture_lease=None):
        with self._lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            self.commands.append(list(command))
            call_idx = len(self.commands)
        try:
            if self._on_render is not None:
                self._on_render(call_idx, command, cancelled)
            if self._fail_on_frame is not None and call_idx == self._fail_on_frame:
                raise RuntimeError("Simulated Cycles render error")
            deadline = time.monotonic() + self._render_delay
            while time.monotonic() < deadline:
                if cancelled.is_set():
                    return cycles_preview.CyclesReply("cancelled", False, {})
                time.sleep(0.005)
            if cancelled.is_set():
                return cycles_preview.CyclesReply("cancelled", False, {})
            w = int(command[command.index("--width") + 1])
            h = int(command[command.index("--height") + 1])
            arr = _FakePixels(h, w)
            return cycles_preview.CyclesReply("ok", call_idx > 1, {"render": 0.01}, arr if pixels else None)
        finally:
            with self._lock:
                self.in_flight -= 1


class _FakePixels:
    """Pure-Python stand-in for a (H, W, 3) pixel buffer (no numpy required)."""

    def __init__(self, height: int, width: int, fill: int = 128):
        self.shape = (height, width, 3)
        self._raw = bytes([fill]) * (height * width * 3)

    def tobytes(self) -> bytes:
        return self._raw


def _default_cfg(tmp: Path) -> dict:
    return {
        "width": 1280,
        "height": 720,
        "output_dir": str(tmp),
        "output_name": "shot01",
        "fps": 24,
        "enable_motion_blur": False,
        "shutter": 0.5,
        "shutter_position": "center",
        "max_depth": 6,
        "max_diffuse_depth": 3,
        "max_glossy_depth": 4,
        "max_mirror_depth": 6,
        "adaptive": True,
        "adaptive_error": 0.03,
        "sample_clamping": False,
        "sample_clamping_value": 10.0,
        "transparent_background": False,
        "shading_mode": "full_pathtracing",
        "enable_gi": True,
        "enable_reflections": True,
        "enable_refractions": True,
        "pixel_filter_type": "blackman_harris",
        "pixel_filter_width": 1.5,
        "sampling_seed": 7,
        "lock_sampling_pattern": False,
        "render_time_limit_seconds": 0.0,
        "tonemap": "aces",
        "exposure": 1.0,
        "gamma": 2.2,
        "postfx": {"enabled": False},
        "denoise": True,
        "oidn_quality": "high",
        "oidn_device": "auto",
        "oidn_use_aovs": False,
        "oidn_clean_aux": False,
        "denoise_mix": 100,
    }


def _fake_prepare_factory(
    cfg: dict,
    root: Path,
    export_log: list | None = None,
    on_export=None,
    kwargs_log: list[dict] | None = None,
    cmds: FakeCmds | None = None,
):
    def _prepare(
        output_exr=None,
        width=None,
        height=None,
        spp=None,
        camera=None,
        denoise_png=None,
        export_aovs=None,
        export_light_groups=None,
        warn_once=False,
        usd_path=None,
        enable_motion_blur=None,
        preview_session=None,
        **_kw,
    ):
        usd = Path(usd_path)
        usd.parent.mkdir(parents=True, exist_ok=True)
        usd.write_text("# fake usd\n", encoding="utf-8")
        if export_log is not None:
            export_log.append((usd.name, width, height, spp, enable_motion_blur))
        if kwargs_log is not None:
            kwargs_log.append({"enable_motion_blur": enable_motion_blur, **_kw})
        if on_export is not None:
            on_export(len(export_log) if export_log is not None else 0, usd)
        resolved_mb = cfg["enable_motion_blur"] if enable_motion_blur is None else bool(enable_motion_blur)
        motion_sampled = bool(_kw.get("motion_pass")) or resolved_mb
        frame_time = float(cmds.currentTime(q=True)) if (motion_sampled and cmds is not None) else None
        settings = {
            **cfg,
            "denoise": False,
            "enable_motion_blur": resolved_mb,
            "sampling_seed": preview_session.sampling_seed(cfg["sampling_seed"]) if preview_session else cfg["sampling_seed"],
        }
        meta = {
            "exr": str(output_exr),
            "width": width,
            "height": height,
            "spp": spp,
            "camera": camera,
            "tonemap": cfg["tonemap"],
            "exposure": cfg["exposure"],
            "gamma": cfg["gamma"],
            "postfx": cfg["postfx"],
            "usd": str(usd),
            "keep_usd": False,
            "time": frame_time,
            "cycles": {
                "root": str(root),
                "usd": str(usd),
                "camera": f"/{str(camera).lstrip('|')}",
                "device": "METAL",
                "settings": settings,
                "ipr": True,
                "assets": (),
            },
        }
        return [], {}, meta

    return _prepare


class OptionResolutionTests(unittest.TestCase):
    def test_defaults_follow_time_slider_active_panel_and_render_settings(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _default_cfg(root)
            cfg["enable_motion_blur"] = True
            cmds = FakeCmds(min_time=10, max_time=25, panel_camera="|animCam", time_unit="ntsc")
            opts = silica_playblast.resolve_options(cmds, cfg, include_sound=False)
            self.assertEqual((opts.start_frame, opts.end_frame), (10, 25))
            self.assertEqual(opts.camera, "|animCam")
            # Balanced default is 75% of 1280x720 -> 960x540, 8 spp
            self.assertEqual((opts.width, opts.height), (960, 540))
            self.assertEqual(opts.spp, 8)
            self.assertIsNone(opts.max_depth)
            self.assertTrue(opts.enable_motion_blur)
            self.assertTrue(opts.lock_sampling_pattern)
            self.assertTrue(opts.denoise)
            self.assertTrue(opts.show_hud)
            self.assertEqual(opts.fps, 30.0)
            self.assertEqual(opts.output_path, (root / "shot01_playblast.mp4").resolve())

    def test_scale_percent_and_odd_dimensions_clamp_to_even(self):
        with TemporaryDirectory() as tmp:
            cfg = _default_cfg(Path(tmp))
            cfg["width"], cfg["height"] = 1281, 721
            cmds = FakeCmds(batch=True)
            for pct, expected in ((50, (640, 360)), (75, (960, 540)), (100, (1280, 720))):
                opts = silica_playblast.resolve_options(cmds, cfg, scale_percent=pct, include_sound=False)
                self.assertEqual((opts.width, opts.height), expected)
                self.assertEqual(opts.width % 2, 0)
                self.assertEqual(opts.height % 2, 0)
            # Explicit odd width/height also clamp to even >= 2
            opts = silica_playblast.resolve_options(cmds, cfg, width=1, height=333, include_sound=False)
            self.assertEqual((opts.width, opts.height), (2, 332))

    def test_presets_and_camera_fallback_in_batch(self):
        with TemporaryDirectory() as tmp:
            cfg = _default_cfg(Path(tmp))
            cmds = FakeCmds(batch=True, panel_camera=None, renderable_cameras=("|heroCamShape",))
            fast = silica_playblast.resolve_options(cmds, cfg, preset="fast", include_sound=False)
            self.assertEqual((fast.spp, fast.max_depth, fast.width, fast.height), (4, 4, 640, 360))
            self.assertEqual(fast.camera, "|heroCam")

            final = silica_playblast.resolve_options(cmds, cfg, preset="final", include_sound=False)
            self.assertEqual((final.spp, final.max_depth, final.width, final.height), (24, None, 1280, 720))

            with self.assertRaises(ValueError):
                silica_playblast.resolve_options(cmds, cfg, preset="ultra", include_sound=False)

    def test_realtime_metalfx_preset_and_motion_blur_override(self):
        with TemporaryDirectory() as tmp:
            cfg = _default_cfg(Path(tmp))
            cmds = FakeCmds(batch=True)
            for alias in ("realtime", "metalfx", "Realtime (MetalFX)"):
                opts = silica_playblast.resolve_options(cmds, cfg, preset=alias, include_sound=False)
                self.assertEqual(opts.preset, "realtime")
                self.assertEqual(opts.spp, 1)
                self.assertIsNone(opts.max_depth)
                self.assertEqual((opts.width, opts.height), (960, 540))
                self.assertEqual(opts.denoiser, "metalfx")
                self.assertEqual(opts.upscale, 1.5)
                self.assertTrue(opts.motion_pass)
                self.assertFalse(opts.enable_motion_blur)
                self.assertFalse(opts.denoise)
                self.assertFalse(opts.motion_blur_ignored)

            # Motion blur on in Render Settings is ignored and flagged for logging.
            cfg_mb = {**cfg, "enable_motion_blur": True}
            opts_mb = silica_playblast.resolve_options(cmds, cfg_mb, preset="realtime", include_sound=False)
            self.assertFalse(opts_mb.enable_motion_blur)
            self.assertTrue(opts_mb.motion_blur_ignored)

            # Explicit motion_blur=True is also ignored and flagged.
            opts_explicit_mb = silica_playblast.resolve_options(
                cmds, cfg, preset="realtime", motion_blur=True, include_sound=False
            )
            self.assertFalse(opts_explicit_mb.enable_motion_blur)
            self.assertTrue(opts_explicit_mb.motion_blur_ignored)

            # OptionVars round-trip and alias/fallback handling.
            silica_playblast.save_option_vars({"preset": "metalfx"}, cmds)
            self.assertEqual(silica_playblast.load_option_vars(cmds)["preset"], "realtime")
            cmds.option_vars["silicaPlayblastPreset"] = "stale_unknown"
            self.assertEqual(silica_playblast.load_option_vars(cmds)["preset"], "balanced")

    def test_timeline_sound_and_option_vars_roundtrip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "dialogue.wav"
            wav.write_bytes(b"RIFF0000WAVE")
            cmds = FakeCmds(
                batch=False,
                min_time=0,
                max_time=61,
                sound_node="audio1",
                sound_file=str(wav),
                sound_offset=12.0,
            )
            opts = silica_playblast.resolve_options(cmds, _default_cfg(root), mel=FakeMel())
            self.assertIsNotNone(opts.sound)
            self.assertEqual(opts.sound.path, wav)
            self.assertEqual(opts.sound.offset_frame, 12.0)

            silica_playblast.save_option_vars(
                {"preset": "final", "scale_percent": 100, "denoise": 0, "show_hud": 0, "start_frame": 10, "end_frame": 50},
                cmds,
            )
            loaded = silica_playblast.load_option_vars(cmds)
            self.assertEqual(loaded["preset"], "final")
            self.assertEqual(loaded["scale_percent"], 100)
            self.assertEqual(loaded["denoise"], 0)
            self.assertEqual(loaded["show_hud"], 0)
            self.assertEqual((loaded["start_frame"], loaded["end_frame"]), (10, 50))


class FfmpegCommandTests(unittest.TestCase):
    def test_basic_command_without_sound_or_hud(self):
        cmd = silica_playblast.build_ffmpeg_command(
            "/opt/homebrew/bin/ffmpeg",
            Path("/tmp/out.mp4"),
            width=960,
            height=540,
            fps=24,
            start_frame=0,
            camera="|SilicaCharacterCamera1",
            show_hud=False,
            sound=None,
        )
        self.assertEqual(cmd[0], "/opt/homebrew/bin/ffmpeg")
        self.assertIn("rawvideo", cmd)
        self.assertIn("rgb24", cmd)
        self.assertIn("960x540", cmd)
        self.assertIn("pipe:0", cmd)
        self.assertIn("libx264", cmd)
        self.assertIn("yuv420p", cmd)
        self.assertNotIn("-vf", cmd)
        self.assertNotIn("-c:a", cmd)
        self.assertNotIn("-map", cmd)
        self.assertEqual(cmd[-1], "/tmp/out.mp4")

    def test_command_with_hud(self):
        cmd = silica_playblast.build_ffmpeg_command(
            "ffmpeg",
            Path("/tmp/hud.mp4"),
            width=960,
            height=540,
            fps=24,
            start_frame=10,
            camera="|group|ns:shotCam",
            show_hud=True,
            sound=None,
            fontfile="/System/Library/Fonts/Menlo.ttc",
        )
        self.assertIn("-vf", cmd)
        vf = cmd[cmd.index("-vf") + 1]
        self.assertTrue(vf.startswith("drawtext="))
        self.assertIn("n+10", vf)
        self.assertIn("ns\\:shotCam", vf)
        self.assertIn("fontfile='/System/Library/Fonts/Menlo.ttc'", vf)

    def test_command_with_sound_positive_and_negative_offset_and_hud(self):
        # Sound starts at frame 24, playblast starts at frame 0 -> +1.0s delay (-itsoffset)
        delayed = silica_playblast.build_ffmpeg_command(
            "ffmpeg",
            Path("/tmp/snd_pos.mp4"),
            width=960,
            height=540,
            fps=24,
            start_frame=0,
            camera="persp",
            show_hud=True,
            sound=silica_playblast.SoundTrack(Path("/tmp/audio.wav"), offset_frame=24.0),
        )
        self.assertIn("-itsoffset", delayed)
        self.assertAlmostEqual(float(delayed[delayed.index("-itsoffset") + 1]), 1.0, places=5)
        self.assertNotIn("-ss", delayed)
        self.assertIn("/tmp/audio.wav", delayed)
        self.assertIn("-vf", delayed)
        self.assertIn("-c:a", delayed)
        self.assertIn("aac", delayed)
        self.assertIn("-shortest", delayed)
        self.assertIn("0:v:0", delayed)
        self.assertIn("1:a:0", delayed)

        # Sound starts at frame 0, playblast starts at frame 12 -> seek 0.5s into audio (-ss)
        seeked = silica_playblast.build_ffmpeg_command(
            "ffmpeg",
            Path("/tmp/snd_neg.mp4"),
            width=960,
            height=540,
            fps=24,
            start_frame=12,
            camera="persp",
            show_hud=False,
            sound=silica_playblast.SoundTrack(Path("/tmp/audio.wav"), offset_frame=0.0),
        )
        self.assertIn("-ss", seeked)
        self.assertAlmostEqual(float(seeked[seeked.index("-ss") + 1]), 0.5, places=5)
        self.assertNotIn("-itsoffset", seeked)
        self.assertNotIn("-vf", seeked)


class OverlapAndLifecycleTests(unittest.TestCase):
    def test_overlap_scheduling_and_at_most_one_frame_in_flight(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _default_cfg(root)
            cmds = FakeCmds(batch=True, current_time=99.0, min_time=0, max_time=4, cache_enabled=True)
            movie_path = root / "walk.mp4"

            render1_started = threading.Event()
            export2_saw_render1_active = threading.Event()
            allow_render1_finish = threading.Event()
            export_log: list = []
            ffmpeg_procs: list[FakeFfmpegProcess] = []

            def on_render(call_idx, _cmd, _cancelled):
                if call_idx == 1:
                    render1_started.set()
                    # Wait until export 2 runs while render 1 is still active (proves overlap).
                    allow_render1_finish.wait(timeout=2.0)

            def on_export(export_idx, _usd):
                if export_idx == 2:
                    if render1_started.wait(timeout=2.0) and session.in_flight == 1:
                        export2_saw_render1_active.set()
                    allow_render1_finish.set()

            session = FakePreviewSession(root / "stages", render_delay=0.02, on_render=on_render)
            (root / "stages").mkdir()

            def fake_popen(cmd, **_kw):
                proc = FakeFfmpegProcess(cmd)
                ffmpeg_procs.append(proc)
                return proc

            oidn_lib = root / "libOpenImageDenoise.2.dylib"
            oidn_lib.write_bytes(b"fake")

            tonemap_calls: list[dict] = []

            def fake_display(arr, **kw):
                tonemap_calls.append(kw)
                return arr

            result = silica_playblast.playblast(
                start_frame=0,
                end_frame=4,
                width=64,
                height=36,
                preset="balanced",
                chunk_size=2,
                lock_sampling_pattern=True,
                denoise=True,
                output_path=movie_path,
                save_frames=True,
                show_hud=False,
                include_sound=False,
                cmds=cmds,
                read_settings=lambda: cfg,
                prepare_job=_fake_prepare_factory(cfg, root, export_log=export_log, on_export=on_export),
                build_command=cycles_render.command_for,
                session_factory=lambda: session,
                popen=fake_popen,
                find_tool=lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
                oidn_library=oidn_lib,
                display_rgb8=fake_display,
            )
            self.assertEqual(len(tonemap_calls), 5)
            self.assertEqual(tonemap_calls[0]["tonemap"], "aces")
            self.assertEqual(tonemap_calls[0]["exposure"], 1.0)
            self.assertEqual(tonemap_calls[0]["gamma"], 2.2)

            self.assertTrue(export2_saw_render1_active.is_set(), "Frame 2 export did not overlap with frame 1 render")
            self.assertEqual(session.max_in_flight, 1, "More than one frame was in flight concurrently")
            self.assertFalse(result["cancelled"])
            self.assertEqual(result["frames_rendered"], 5)
            self.assertEqual(result["frames_total"], 5)
            self.assertEqual(Path(result["movie_path"]), movie_path.resolve())
            self.assertTrue(movie_path.is_file())
            self.assertEqual(len(result["frames_paths"]), 5)
            for p in result["frames_paths"]:
                self.assertTrue(Path(p).is_file())
            # No temp movie left behind
            self.assertEqual(list(root.glob("*.tmp.*")), [])
            # Expected raw RGB24 byte count piped to ffmpeg
            self.assertEqual(len(ffmpeg_procs), 1)
            self.assertEqual(ffmpeg_procs[0].bytes_written, 5 * 64 * 36 * 3)
            # Denoiser called once per frame
            self.assertEqual(len(session.denoiser.calls), 5)
            # Cached playback disabled during export and restored after
            self.assertEqual(cmds.cache_events, [False, True])
            self.assertTrue(cmds.cache_enabled)
            # Time restored to original 99.0
            self.assertEqual(cmds.time, 99.0)
            self.assertTrue(session.closed)
            # Sampling seed locked across all 5 frames
            seeds = [cmd[cmd.index("--seed") + 1] for cmd in session.commands if "--seed" in cmd]
            self.assertEqual(seeds, ["7"] * 5)

    def test_per_frame_sampling_pattern_varies_seed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _default_cfg(root)
            cmds = FakeCmds(batch=True)
            session = FakePreviewSession(root / "stages")
            (root / "stages").mkdir()

            silica_playblast.playblast(
                start_frame=10,
                end_frame=13,
                width=32,
                height=18,
                preset="fast",
                lock_sampling_pattern=False,
                denoise=False,
                output_path=root / "vary.mp4",
                show_hud=False,
                include_sound=False,
                cmds=cmds,
                read_settings=lambda: cfg,
                prepare_job=_fake_prepare_factory(cfg, root),
                build_command=cycles_render.command_for,
                session_factory=lambda: session,
                popen=lambda cmd, **_kw: FakeFfmpegProcess(cmd),
                find_tool=lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
                display_rgb8=lambda arr, **_kw: arr,
            )
            seeds = [cmd[cmd.index("--seed") + 1] for cmd in session.commands]
            self.assertEqual(len(set(seeds)), 4, f"Expected distinct per-frame seeds, got {seeds}")
            # Fast preset caps max bounces to 4
            for cmd in session.commands:
                self.assertEqual(cmd[cmd.index("--max-bounces") + 1], "4")
                self.assertEqual(cmd[cmd.index("--samples") + 1], "4")

    def test_cancel_stops_session_cleans_partial_movie_and_restores_time(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _default_cfg(root)
            cmds = FakeCmds(batch=False, current_time=42.0, cancel_after_polls=2)
            movie_path = root / "cancelled.mp4"
            ffmpeg_procs: list[FakeFfmpegProcess] = []
            session = FakePreviewSession(root / "stages", render_delay=0.15)
            (root / "stages").mkdir()

            def fake_popen(cmd, **_kw):
                proc = FakeFfmpegProcess(cmd)
                ffmpeg_procs.append(proc)
                return proc

            result = silica_playblast.playblast(
                start_frame=0,
                end_frame=10,
                width=32,
                height=18,
                preset="balanced",
                denoise=False,
                output_path=movie_path,
                save_frames=True,
                show_hud=False,
                include_sound=False,
                cmds=cmds,
                read_settings=lambda: cfg,
                prepare_job=_fake_prepare_factory(cfg, root),
                build_command=cycles_render.command_for,
                session_factory=lambda: session,
                popen=fake_popen,
                find_tool=lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
                display_rgb8=lambda arr, **_kw: arr,
            )

            self.assertTrue(result["cancelled"])
            self.assertIsNone(result["movie_path"])
            self.assertEqual(result["frames_paths"], [])
            self.assertTrue(session.cancelled_called)
            self.assertTrue(session.closed)
            self.assertTrue(ffmpeg_procs[0].terminated)
            self.assertTrue(ffmpeg_procs[0].waited)
            self.assertFalse(movie_path.exists())
            self.assertEqual(list(root.glob("*.tmp.*")), [])
            self.assertEqual(list(root.glob("cancelled.*.png")), [])
            self.assertEqual(cmds.time, 42.0)
            self.assertTrue(cmds.progress_ended)
            self.assertFalse(cmds.progress_open)

    def test_error_restores_time_closes_session_and_leaves_no_partial_movie(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _default_cfg(root)
            cmds = FakeCmds(batch=False, current_time=17.0, cache_enabled=True)
            movie_path = root / "broken.mp4"
            ffmpeg_procs: list[FakeFfmpegProcess] = []
            session = FakePreviewSession(root / "stages", fail_on_frame=2)
            (root / "stages").mkdir()

            def fake_popen(cmd, **_kw):
                proc = FakeFfmpegProcess(cmd)
                ffmpeg_procs.append(proc)
                return proc

            with self.assertRaisesRegex(RuntimeError, "Simulated Cycles render error"):
                silica_playblast.playblast(
                    start_frame=0,
                    end_frame=5,
                    width=32,
                    height=18,
                    preset="balanced",
                    denoise=False,
                    output_path=movie_path,
                    show_hud=False,
                    include_sound=False,
                    cmds=cmds,
                    read_settings=lambda: cfg,
                    prepare_job=_fake_prepare_factory(cfg, root),
                    build_command=cycles_render.command_for,
                    session_factory=lambda: session,
                    popen=fake_popen,
                    find_tool=lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
                    display_rgb8=lambda arr, **_kw: arr,
                )

            self.assertEqual(cmds.time, 17.0)
            self.assertTrue(cmds.cache_enabled)
            self.assertTrue(cmds.progress_ended)
            self.assertTrue(session.closed)
            self.assertTrue(ffmpeg_procs[0].terminated)
            self.assertFalse(movie_path.exists())
            self.assertEqual(list(root.glob("*.tmp.*")), [])

            # A failure on the post worker (tonemap/encode) also cancels the session, cleans up
            # saved frames and temporary files, and restores Maya state without deadlocking.
            cmds_post = FakeCmds(batch=False, current_time=23.0, cache_enabled=True)
            post_movie = root / "broken_post.mp4"
            post_session = FakePreviewSession(root / "stages_post", render_delay=0.05)
            (root / "stages_post").mkdir()
            post_calls = 0

            def failing_tonemap(arr, **_kw):
                nonlocal post_calls
                post_calls += 1
                if post_calls == 2:
                    raise RuntimeError("Simulated tonemap failure")
                return arr

            with self.assertRaisesRegex(RuntimeError, "Simulated tonemap failure"):
                silica_playblast.playblast(
                    start_frame=0,
                    end_frame=6,
                    width=32,
                    height=18,
                    preset="balanced",
                    chunk_size=2,
                    denoise=False,
                    output_path=post_movie,
                    save_frames=True,
                    show_hud=False,
                    include_sound=False,
                    cmds=cmds_post,
                    read_settings=lambda: cfg,
                    prepare_job=_fake_prepare_factory(cfg, root),
                    build_command=cycles_render.command_for,
                    session_factory=lambda: post_session,
                    popen=fake_popen,
                    find_tool=lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
                    display_rgb8=failing_tonemap,
                )

            self.assertEqual(cmds_post.time, 23.0)
            self.assertTrue(cmds_post.cache_enabled)
            self.assertTrue(cmds_post.progress_ended)
            self.assertTrue(post_session.cancelled_called)
            self.assertTrue(post_session.closed)
            self.assertFalse(post_movie.exists())
            self.assertEqual(list(root.glob("broken_post.*.png")), [])
            self.assertEqual(list(root.glob("*.tmp.*")), [])

    def test_threading_request_order_single_in_flight_and_tonemap_off_main_thread(self):
        class _ThreadTrackingCmds(FakeCmds):
            def __init__(self, **kw):
                self.thread_ids: set[int] = set()
                super().__init__(**kw)

            def _record_thread(self):
                self.thread_ids.add(threading.get_ident())

            def about(self, batch: bool = False):
                self._record_thread()
                return super().about(batch=batch)

            def currentTime(self, *args, **kw):
                self._record_thread()
                return super().currentTime(*args, **kw)

            def evaluator(self, *args, **kw):
                self._record_thread()
                return super().evaluator(*args, **kw)

            def progressWindow(self, *args, **kw):
                self._record_thread()
                return super().progressWindow(*args, **kw)

        class _RecordingFfmpegProcess(FakeFfmpegProcess):
            def __init__(self, cmd: list[str]):
                super().__init__(cmd)
                self.write_threads: set[int] = set()
                self.chunks: list[bytes] = []
                orig_write = self.stdin.write

                def tracked_write(data: bytes) -> int:
                    self.write_threads.add(threading.get_ident())
                    self.chunks.append(bytes(data))
                    return orig_write(data)

                self.stdin.write = tracked_write

        class _FrameTaggedSession(FakePreviewSession):
            def __init__(self, stage_dir: Path, *, on_render=None):
                super().__init__(stage_dir, on_render=on_render)
                self.render_threads: set[int] = set()
                self.denoise_threads: set[int] = set()
                self.denoised_fills: list[int] = []
                orig_denoise = self.denoiser.denoise

                def tracked_denoise(rgb, quality: str = "balanced", *, library: Path | None):
                    self.denoise_threads.add(threading.get_ident())
                    self.denoised_fills.append(rgb._raw[0])
                    return orig_denoise(rgb, quality, library=library)

                self.denoiser.denoise = tracked_denoise

            def render(self, command: list[str], env: dict, cancelled: threading.Event, *,
                       assets=(), pixels: bool = False, texture_lease=None):
                self.render_threads.add(threading.get_ident())
                with self._lock:
                    self.in_flight += 1
                    self.max_in_flight = max(self.max_in_flight, self.in_flight)
                    self.commands.append(list(command))
                    call_idx = len(self.commands)
                try:
                    if self._on_render is not None:
                        self._on_render(call_idx, command, cancelled)
                    if cancelled.is_set():
                        return cycles_preview.CyclesReply("cancelled", False, {})
                    w = int(command[command.index("--width") + 1])
                    h = int(command[command.index("--height") + 1])
                    frame_val = int(round(float(command[command.index("--time") + 1])))
                    arr = _FakePixels(h, w, fill=frame_val)
                    return cycles_preview.CyclesReply("ok", call_idx > 1, {"render": 0.01}, arr if pixels else None)
                finally:
                    with self._lock:
                        self.in_flight -= 1

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _default_cfg(root)
            main_ident = threading.get_ident()
            cmds = _ThreadTrackingCmds(batch=False, current_time=77.0, cache_enabled=True)
            cmds.thread_ids.clear()
            movie_path = root / "threaded.mp4"
            oidn_lib = root / "libOpenImageDenoise.2.dylib"
            oidn_lib.write_bytes(b"fake")

            export_threads: set[int] = set()
            tonemap_threads: set[int] = set()
            tonemapped_fills: list[int] = []
            ffmpeg_procs: list[_RecordingFfmpegProcess] = []

            tonemap1_entered = threading.Event()
            tonemap1_active = threading.Event()
            render2_overlapped_tonemap1 = threading.Event()
            allow_tonemap1_finish = threading.Event()
            chunk2_rendered_during_export3 = threading.Event()
            allow_export3_finish = threading.Event()

            def on_export(export_idx, _usd):
                export_threads.add(threading.get_ident())
                if export_idx == 3:
                    # Hold main-thread export of chunk 2 (frames 16..18) until the driver has
                    # already stepped into chunk 1 (frame 14) without waiting on the main thread.
                    allow_export3_finish.wait(timeout=2.0)

            def on_render(call_idx, _cmd, _cancelled):
                if call_idx == 2:
                    # Frame 11 render must start while frame 10 tonemap is still active on the post worker.
                    if tonemap1_entered.wait(timeout=2.0) and tonemap1_active.is_set():
                        render2_overlapped_tonemap1.set()
                    allow_tonemap1_finish.set()
                elif call_idx == 5:
                    # Frame 14 (second frame of chunk 1) runs while main thread is inside chunk 2 export.
                    chunk2_rendered_during_export3.set()
                    allow_export3_finish.set()

            def fake_display(arr, **_kw):
                tonemap_threads.add(threading.get_ident())
                tonemapped_fills.append(arr._raw[0])
                if len(tonemapped_fills) == 1:
                    tonemap1_active.set()
                    tonemap1_entered.set()
                    allow_tonemap1_finish.wait(timeout=2.0)
                    tonemap1_active.clear()
                return arr

            stage_dir = root / "stages"
            stage_dir.mkdir()
            session = _FrameTaggedSession(stage_dir, on_render=on_render)

            def fake_popen(cmd, **_kw):
                proc = _RecordingFfmpegProcess(cmd)
                ffmpeg_procs.append(proc)
                return proc

            export_log: list = []
            result = silica_playblast.playblast(
                start_frame=10,
                end_frame=18,
                width=16,
                height=12,
                preset="balanced",
                chunk_size=3,
                denoise=True,
                output_path=movie_path,
                show_hud=False,
                include_sound=False,
                cmds=cmds,
                read_settings=lambda: cfg,
                prepare_job=_fake_prepare_factory(cfg, root, export_log=export_log, on_export=on_export),
                build_command=cycles_render.command_for,
                session_factory=lambda: session,
                popen=fake_popen,
                find_tool=lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
                oidn_library=oidn_lib,
                display_rgb8=fake_display,
            )

            expected_frames = list(range(10, 19))
            self.assertFalse(result["cancelled"])
            self.assertEqual(result["frames_rendered"], 9)
            self.assertEqual(silica_playblast.DEFAULT_CHUNK_SIZE, 8)

            # 1. Requests arrive in strict frame order with at most one frame in flight.
            self.assertEqual(session.max_in_flight, 1)
            rendered_times = [float(cmd[cmd.index("--time") + 1]) for cmd in session.commands]
            self.assertEqual(rendered_times, [float(f) for f in expected_frames])

            # 2. Denoise, tonemap, and encode preserve strict frame order and exact pixel bytes.
            self.assertEqual(session.denoised_fills, expected_frames)
            self.assertEqual(tonemapped_fills, expected_frames)
            self.assertEqual(len(ffmpeg_procs), 1)
            self.assertEqual(len(ffmpeg_procs[0].chunks), 9)
            for f, raw in zip(expected_frames, ffmpeg_procs[0].chunks):
                self.assertEqual(raw, _FakePixels(12, 16, fill=f).tobytes())

            # 3. Maya API & export stay strictly on main thread; render and tonemap/encode run off main thread
            #    and on distinct worker threads so tonemap never stalls the driver.
            self.assertEqual(export_threads, {main_ident})
            self.assertEqual(cmds.thread_ids, {main_ident})
            self.assertNotIn(main_ident, session.render_threads)
            self.assertNotIn(main_ident, session.denoise_threads)
            self.assertNotIn(main_ident, tonemap_threads)
            self.assertNotIn(main_ident, ffmpeg_procs[0].write_threads)
            self.assertTrue(tonemap_threads.isdisjoint(session.render_threads))
            self.assertTrue(ffmpeg_procs[0].write_threads.isdisjoint(session.render_threads))
            self.assertTrue(render2_overlapped_tonemap1.is_set(), "Render waited on tonemap instead of overlapping")
            self.assertTrue(
                chunk2_rendered_during_export3.is_set(),
                "Driver stalled waiting for main-thread export despite queued chunk",
            )
            self.assertEqual(cmds.time, 77.0)
            self.assertTrue(cmds.progress_ended)


class _FakeUiCmds(FakeCmds):
    """Minimal Maya UI widget stub for testing silica_playblast.show_options."""

    def __init__(self):
        super().__init__(batch=False)
        self._next_id = 0
        self.windows: set[str] = set()
        self.shown_windows: list[str] = []
        self.widgets: dict[str, dict] = {}
        self._active_menu: str | None = None
        self.buttons: dict[str, object] = {}

    def _new_widget(self, kind: str, **props) -> str:
        self._next_id += 1
        wid = f"{kind}_{self._next_id}"
        self.widgets[wid] = {"kind": kind, **props}
        return wid

    def window(self, name: str, exists: bool = False, **kw):
        if exists:
            return name in self.windows
        self.windows.add(name)
        return name

    def deleteUI(self, name: str, window: bool = False):
        self.windows.discard(name)

    def showWindow(self, name: str):
        self.shown_windows.append(name)

    def columnLayout(self, **_kw):
        return self._new_widget("columnLayout")

    def rowLayout(self, **_kw):
        return self._new_widget("rowLayout")

    def setParent(self, *_args):
        self._active_menu = None

    def separator(self, **_kw):
        return self._new_widget("separator")

    def radioButtonGrp(self, name: str | None = None, *, q: bool = False, e: bool = False, **kw):
        if q:
            return self.widgets[name]["select"]
        if e:
            self.widgets[name].update(kw)
            return name
        return self._new_widget("radioButtonGrp", **kw)

    def intFieldGrp(self, name: str | None = None, *, q: bool = False, e: bool = False, **kw):
        if q:
            return self.widgets[name]["value1"]
        if e:
            self.widgets[name].update(kw)
            return name
        return self._new_widget("intFieldGrp", **kw)

    def optionMenuGrp(self, name: str | None = None, *, q: bool = False, e: bool = False, **kw):
        if q:
            return self.widgets[name]["select"]
        if e:
            self.widgets[name].update(kw)
            return name
        wid = self._new_widget("optionMenuGrp", items=[], select=1, enable=kw.pop("enable", True), **kw)
        self._active_menu = wid
        return wid

    def menuItem(self, *, label: str = ""):
        if self._active_menu is not None:
            self.widgets[self._active_menu]["items"].append(label)
        return label

    def checkBox(self, name: str | None = None, *, q: bool = False, e: bool = False, **kw):
        if q:
            return self.widgets[name]["value"]
        if e:
            self.widgets[name].update(kw)
            return name
        return self._new_widget("checkBox", enable=kw.pop("enable", True), **kw)

    def textFieldButtonGrp(self, name: str | None = None, *, q: bool = False, e: bool = False, **kw):
        if q:
            return self.widgets[name]["text"]
        if e:
            self.widgets[name].update(kw)
            return name
        return self._new_widget("textFieldButtonGrp", **kw)

    def button(self, *, label: str = "", command=None, **_kw):
        self.buttons[label] = command
        return label


class RealtimeMetalFXTests(unittest.TestCase):
    def test_realtime_metalfx_renders_ordered_frames_in_one_session_with_denoised_output_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _default_cfg(root)
            cfg["enable_motion_blur"] = True
            cfg["shutter"] = 0.5
            cmds = FakeCmds(batch=True, current_time=3.0)
            movie_path = root / "metalfx_walk.mp4"
            export_log: list = []
            kwargs_log: list[dict] = []
            sessions: list[FakePreviewSession] = []
            ffmpeg_procs: list[FakeFfmpegProcess] = []

            def make_session():
                stage_dir = root / f"stages_{len(sessions)}"
                stage_dir.mkdir(parents=True, exist_ok=True)
                sess = FakePreviewSession(stage_dir, render_delay=0.005)
                sessions.append(sess)
                return sess

            def fake_popen(cmd, **_kw):
                proc = FakeFfmpegProcess(cmd)
                ffmpeg_procs.append(proc)
                return proc

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                result = silica_playblast.playblast(
                    start_frame=10,
                    end_frame=14,
                    width=960,
                    height=540,
                    preset="realtime",
                    denoise=True,
                    output_path=movie_path,
                    show_hud=False,
                    include_sound=False,
                    cmds=cmds,
                    read_settings=lambda: cfg,
                    prepare_job=_fake_prepare_factory(
                        cfg, root, export_log=export_log, kwargs_log=kwargs_log, cmds=cmds
                    ),
                    build_command=cycles_render.command_for,
                    session_factory=make_session,
                    popen=fake_popen,
                    find_tool=lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
                    display_rgb8=lambda arr, **_kw: arr,
                )

            log_text = buf.getvalue()
            self.assertIn("[Moldavite] Playblast:", log_text)
            self.assertIn("Realtime (MetalFX)", log_text)
            self.assertIn("motion blur", log_text.lower())

            # Every frame went to the single --serve session in strict frame order.
            self.assertEqual(len(sessions), 1)
            session = sessions[0]
            self.assertEqual(session.max_in_flight, 1)
            self.assertEqual(len(session.commands), 5)
            self.assertEqual(result["preset"], "realtime")
            self.assertEqual(result["spp"], 1)
            self.assertEqual(result["denoiser"], "metalfx")
            self.assertEqual(result["upscale"], 1.5)
            self.assertEqual((result["width"], result["height"]), (960, 540))

            # KeptDenoiser OIDN was never touched.
            self.assertEqual(session.denoiser.prepared, [])
            self.assertEqual(session.denoiser.calls, [])

            # Stage export used full output size, 1 spp, sharp frames, motion_pass=True, and Metal.
            for (_usd_name, w, h, spp, mb), kw in zip(export_log, kwargs_log):
                self.assertEqual((w, h, spp, mb), (960, 540, 1, False))
                self.assertTrue(kw.get("motion_pass"))
                self.assertEqual(kw.get("exec_mode"), "metal")

            # Driver commands carry 1 spp, 1.5x MetalFX upscale, --motion-pass, ordered --time,
            # no --shutter, and ONLY the denoised= output at full output size.
            times = []
            for cmd in session.commands:
                self.assertEqual(cmd[cmd.index("--width") + 1], "960")
                self.assertEqual(cmd[cmd.index("--height") + 1], "540")
                self.assertEqual(cmd[cmd.index("--samples") + 1], "1")
                self.assertEqual(cmd[cmd.index("--denoiser") + 1], "metalfx")
                self.assertEqual(cmd[cmd.index("--upscale") + 1], "1.5")
                self.assertIn("--motion-pass", cmd)
                self.assertNotIn("--shutter", cmd)
                times.append(float(cmd[cmd.index("--time") + 1]))
                outputs = [cmd[i + 1] for i, a in enumerate(cmd[:-1]) if a == "--output"]
                self.assertEqual(len(outputs), 1)
                self.assertTrue(outputs[0].startswith("denoised="), outputs)
            self.assertEqual(times, [10.0, 11.0, 12.0, 13.0, 14.0])

            # Full-size RGB24 bytes piped to ffmpeg and Maya time restored.
            self.assertEqual(ffmpeg_procs[0].bytes_written, 5 * 960 * 540 * 3)
            self.assertEqual(cmds.time, 3.0)

            # When motion blur is off in Render Settings, no motion-blur warning is logged.
            cfg_no_mb = {**cfg, "enable_motion_blur": False}
            quiet_buf = io.StringIO()
            with contextlib.redirect_stdout(quiet_buf):
                silica_playblast.playblast(
                    start_frame=1,
                    end_frame=2,
                    width=64,
                    height=36,
                    preset="realtime",
                    output_path=root / "quiet.mp4",
                    show_hud=False,
                    include_sound=False,
                    cmds=cmds,
                    read_settings=lambda: cfg_no_mb,
                    prepare_job=_fake_prepare_factory(cfg_no_mb, root, cmds=cmds),
                    build_command=cycles_render.command_for,
                    session_factory=make_session,
                    popen=fake_popen,
                    find_tool=lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
                    display_rgb8=lambda arr, **_kw: arr,
                )
            self.assertNotIn("motion blur", quiet_buf.getvalue().lower())

    def test_options_window_includes_realtime_metalfx_and_toggles_controls(self):
        ui = _FakeUiCmds()
        win = silica_playblast.show_options(cmds=ui)
        self.assertEqual(win, "silicaPlayblastOptionsWindow")
        self.assertIn(win, ui.shown_windows)

        menus = {w["label"]: (wid, w) for wid, w in ui.widgets.items() if w["kind"] == "optionMenuGrp"}
        preset_wid, preset_w = menus["Quality Preset"]
        _, mb_w = menus["Motion Blur"]
        denoise_w = next(
            w for w in ui.widgets.values()
            if w["kind"] == "checkBox" and "KeptDenoiser" in w.get("label", "")
        )

        self.assertEqual(
            preset_w["items"],
            ["Realtime (MetalFX)", "Fast (4 spp)", "Balanced (8 spp)", "Final (24 spp)"],
        )
        # Default is Balanced (index 3, 1-based), with Motion Blur and KeptDenoiser enabled.
        self.assertEqual(preset_w["select"], 3)
        self.assertTrue(mb_w["enable"])
        self.assertTrue(denoise_w["enable"])

        # Selecting Realtime (MetalFX) (index 1) disables Motion Blur and KeptDenoiser controls.
        preset_w["select"] = 1
        preset_w["changeCommand"]()
        self.assertFalse(mb_w["enable"])
        self.assertFalse(denoise_w["enable"])

        # Closing persists silicaPlayblastPreset = "realtime", and reopening keeps those controls disabled.
        ui.buttons["Close"]()
        self.assertEqual(ui.option_vars["silicaPlayblastPreset"], "realtime")

        ui2 = _FakeUiCmds()
        ui2.option_vars.update(ui.option_vars)
        silica_playblast.show_options(cmds=ui2)
        menus2 = {w["label"]: w for w in ui2.widgets.values() if w["kind"] == "optionMenuGrp"}
        self.assertEqual(menus2["Quality Preset"]["select"], 1)
        self.assertFalse(menus2["Motion Blur"]["enable"])
        denoise_w2 = next(
            w for w in ui2.widgets.values()
            if w["kind"] == "checkBox" and "KeptDenoiser" in w.get("label", "")
        )
        self.assertFalse(denoise_w2["enable"])


class ChunkPlanningAndRequestArgsTests(unittest.TestCase):
    def test_chunk_planning_full_and_partial_last_chunk_all_modes(self):
        # character walk cycle 0..61 (62 frames) in chunks of 16 -> 3 full chunks of 16 + partial chunk of 14.
        sharp = silica_playblast.plan_chunks(0, 61, chunk_size=16)
        self.assertEqual([len(c.frames) for c in sharp], [16, 16, 16, 14])
        self.assertEqual(sharp[0].frames, tuple(range(0, 16)))
        self.assertEqual(sharp[1].frames, tuple(range(16, 32)))
        self.assertEqual(sharp[2].frames, tuple(range(32, 48)))
        self.assertEqual(sharp[3].frames, tuple(range(48, 62)))
        for c in sharp:
            self.assertEqual(c.usd_export_options, {"frameRange": (float(c.frames[0]), float(c.frames[-1]))})
            self.assertEqual(c.sample_times, tuple(float(f) for f in c.frames))

        # Realtime (--motion-pass): every chunk (including the partial last chunk) contains first-1 .. last+1.
        mfx = silica_playblast.plan_chunks(0, 61, chunk_size=16, motion_pass=True)
        self.assertEqual([len(c.frames) for c in mfx], [16, 16, 16, 14])
        expected_bounds = [(-1.0, 16.0), (15.0, 32.0), (31.0, 48.0), (47.0, 62.0)]
        for c, (lo, hi) in zip(mfx, expected_bounds):
            self.assertEqual(c.usd_export_options, {"frameRange": (lo, hi)})
            self.assertEqual((c.sample_times[0], c.sample_times[-1]), (lo, hi))
            self.assertEqual(len(c.sample_times), len(c.frames) + 2)
            for f in c.frames:
                self.assertIn(float(f - 1), c.sample_times)
                self.assertIn(float(f), c.sample_times)
                self.assertIn(float(f + 1), c.sample_times)

        # OIDN with 0.5-frame shutter (center: [-0.25, 0.0, 0.25], start: [0.0, 0.25, 0.5], end: [-0.5, -0.25, 0.0]).
        for offset in (-0.25, 0.0, -0.5):
            mb = silica_playblast.plan_chunks(0, 19, chunk_size=8, shutter=0.5, shutter_offset=offset)
            self.assertEqual([len(c.frames) for c in mb], [8, 8, 4])
            for c in mb:
                self.assertEqual(
                    c.usd_export_options,
                    {
                        "frameRange": (float(c.frames[0]), float(c.frames[-1])),
                        "frameSample": [offset, offset + 0.25, offset + 0.5],
                    },
                )
                for f in c.frames:
                    for sub in (offset, offset + 0.25, offset + 0.5):
                        self.assertIn(float(f) + sub, c.sample_times)

        # OIDN with 1.0-frame shutter uses collision-free 0.5-frame stride across multi-frame chunks.
        mb_center = silica_playblast.plan_chunks(10, 14, chunk_size=4, shutter=1.0, shutter_offset=-0.5)
        self.assertEqual([c.frames for c in mb_center], [(10, 11, 12, 13), (14,)])
        self.assertEqual(mb_center[0].usd_export_options, {"frameRange": (9.5, 13.5), "frameStride": 0.5})
        self.assertEqual((mb_center[0].sample_times[0], mb_center[0].sample_times[-1]), (9.5, 13.5))
        self.assertEqual(
            mb_center[1].usd_export_options,
            {"frameRange": (14.0, 14.0), "frameSample": [-0.5, 0.0, 0.5]},
        )
        self.assertEqual(mb_center[1].sample_times, (13.5, 14.0, 14.5))

        # 1.0-frame start shutter on a 1-frame partial chunk reaches offset +1.0 and sets frameStride=2.0.
        mb_start = silica_playblast.plan_chunks(10, 14, chunk_size=4, shutter=1.0, shutter_offset=0.0)
        self.assertEqual(mb_start[0].usd_export_options, {"frameRange": (10.0, 14.0), "frameStride": 0.5})
        self.assertEqual(
            mb_start[1].usd_export_options,
            {"frameRange": (14.0, 14.0), "frameSample": [0.0, 0.5, 1.0], "frameStride": 2.0},
        )
        self.assertEqual(mb_start[1].sample_times, (14.0, 14.5, 15.0))

    def test_chunk_planning_single_frame_stepped_ranges_and_validation(self):
        single_mfx = silica_playblast.plan_chunks(7, 7, chunk_size=16, motion_pass=True)
        self.assertEqual(len(single_mfx), 1)
        self.assertEqual(single_mfx[0].frames, (7,))
        self.assertEqual(single_mfx[0].sample_times, (6.0, 7.0, 8.0))
        self.assertEqual(single_mfx[0].usd_export_options, {"frameRange": (6.0, 8.0)})

        # Stepped by_frame=2 sharp vs motion_pass vs by_frame=5 motion_pass.
        step2_sharp = silica_playblast.plan_chunks(0, 10, by_frame=2, chunk_size=4)
        self.assertEqual([c.frames for c in step2_sharp], [(0, 2, 4, 6), (8, 10)])
        self.assertEqual(step2_sharp[0].usd_export_options, {"frameRange": (0.0, 6.0), "frameStride": 2.0})

        step2_mfx = silica_playblast.plan_chunks(0, 6, by_frame=2, chunk_size=4, motion_pass=True)
        self.assertEqual(step2_mfx[0].usd_export_options, {"frameRange": (-1.0, 7.0)})
        for f in (0, 2, 4, 6):
            self.assertTrue({float(f - 1), float(f), float(f + 1)} <= set(step2_mfx[0].sample_times))

        step5_mfx = silica_playblast.plan_chunks(0, 15, by_frame=5, chunk_size=3, motion_pass=True)
        self.assertEqual(step5_mfx[0].frames, (0, 5, 10))
        self.assertEqual(
            step5_mfx[0].usd_export_options,
            {"frameRange": (0.0, 10.0), "frameStride": 5.0, "frameSample": [-1.0, 0.0, 1.0]},
        )
        self.assertEqual(step5_mfx[0].sample_times, (-1.0, 0.0, 1.0, 4.0, 5.0, 6.0, 9.0, 10.0, 11.0))

        with self.assertRaises(ValueError):
            silica_playblast.plan_chunks(10, 5)
        with self.assertRaises(ValueError):
            silica_playblast.plan_chunks(0, 10, chunk_size=0)

    def test_chunked_request_arguments_time_stepping_and_immutable_stage_lifetime(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for case, preset, mb in (
                ("oidn_sharp", "balanced", False),
                ("oidn_mb", "balanced", True),
                ("realtime_mfx", "realtime", False),
            ):
                case_dir = root / case
                case_dir.mkdir()
                cfg = _default_cfg(case_dir)
                cfg["enable_motion_blur"] = mb
                cfg["shutter"] = 0.5
                cfg["shutter_position"] = "center"
                cmds = FakeCmds(batch=True, current_time=1.0)
                export_log: list = []
                kwargs_log: list[dict] = []
                seen_stamps: dict[str, list[tuple[int, int]]] = {}

                def on_render(_call_idx, cmd, _cancelled, stamps=seen_stamps):
                    usd_file = Path(cmd[cmd.index("--input") + 1])
                    self.assertTrue(usd_file.is_file(), f"Chunk USD missing while rendering: {usd_file}")
                    st = usd_file.stat()
                    stamps.setdefault(str(usd_file), []).append((st.st_mtime_ns, st.st_size))

                stage_dir = case_dir / "stages"
                stage_dir.mkdir()
                session = FakePreviewSession(stage_dir, on_render=on_render)

                res = silica_playblast.playblast(
                    start_frame=10,
                    end_frame=14,
                    width=64,
                    height=36,
                    preset=preset,
                    chunk_size=2,
                    denoise=False,
                    output_path=case_dir / "out.mp4",
                    show_hud=False,
                    include_sound=False,
                    cmds=cmds,
                    read_settings=lambda c=cfg: c,
                    prepare_job=_fake_prepare_factory(
                        cfg, case_dir, export_log=export_log, kwargs_log=kwargs_log, cmds=cmds
                    ),
                    build_command=cycles_render.command_for,
                    session_factory=lambda s=session: s,
                    popen=lambda cmd, **_kw: FakeFfmpegProcess(cmd),
                    find_tool=lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
                    display_rgb8=lambda arr, **_kw: arr,
                )

                # 5 frames with chunk_size=2 -> 3 chunk exports: (10, 11), (12, 13), (14,).
                self.assertEqual(res["chunks"], 3)
                self.assertEqual(res["chunk_size"], 2)
                self.assertEqual(len(export_log), 3)
                self.assertEqual([kw["frames"] for kw in kwargs_log], [(10, 11), (12, 13), (14,)])
                self.assertEqual([kw["by_frame"] for kw in kwargs_log], [1, 1, 1])
                self.assertEqual(len(session.commands), 5)

                inputs = [cmd[cmd.index("--input") + 1] for cmd in session.commands]
                times = [float(cmd[cmd.index("--time") + 1]) for cmd in session.commands]
                self.assertEqual(times, [10.0, 11.0, 12.0, 13.0, 14.0])
                # Commands within each chunk share one USD path; adjacent chunks use new stage paths.
                self.assertEqual(inputs[0], inputs[1])
                self.assertEqual(inputs[2], inputs[3])
                self.assertEqual(len({inputs[0], inputs[2], inputs[4]}), 3)

                # Each chunk USD had an identical file stamp on every render call in that chunk,
                # and all chunk USD files were unlinked after completion.
                for usd_str, stamp_list in seen_stamps.items():
                    self.assertEqual(len(set(stamp_list)), 1, f"Stage stamp mutated while open: {stamp_list}")
                    self.assertFalse(Path(usd_str).exists(), f"Chunk USD leaked after playblast: {usd_str}")

                for cmd in session.commands:
                    if case == "oidn_sharp":
                        self.assertNotIn("--shutter", cmd)
                        self.assertNotIn("--motion-pass", cmd)
                    elif case == "oidn_mb":
                        self.assertEqual(cmd[cmd.index("--shutter") + 1], "0.5")
                        self.assertEqual(cmd[cmd.index("--shutter-offset") + 1], "-0.25")
                        self.assertNotIn("--motion-pass", cmd)
                    elif case == "realtime_mfx":
                        self.assertIn("--motion-pass", cmd)
                        self.assertEqual(cmd[cmd.index("--denoiser") + 1], "metalfx")
                        self.assertEqual(cmd[cmd.index("--upscale") + 1], "1.5")
                        self.assertNotIn("--shutter", cmd)

    def test_pfm_read_and_inplace_tonemap_parity(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy is not installed in this Python")

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # PFM stores rows bottom-to-top; verify read_pfm flips to top-down and matches _read_pfm_file.
            w, h = 4, 3
            bottom_up = [float(i) / 36.0 for i in range(w * h * 3)]
            for name, scale, fmt in (("le.pfm", -1.0, "<"), ("be.pfm", 1.0, ">")):
                pfm = root / name
                header = f"PF\n{w} {h}\n{scale}\n".encode("ascii")
                payload = struct.pack(f"{fmt}{len(bottom_up)}f", *bottom_up)
                pfm.write_bytes(header + payload)
                arr = silica_pipeline.read_pfm(pfm)
                self.assertIsNotNone(arr)
                self.assertEqual(arr.shape, (h, w, 3))
                self.assertEqual(arr.dtype, np.float32)
                self.assertTrue(arr.flags.c_contiguous)
                _w, _h, ref_data, _ch = silica_pipeline._read_pfm_file(pfm)
                ref = np.frombuffer(ref_data, dtype=np.float32).reshape(h, w, 3)
                np.testing.assert_array_equal(arr, ref)

            # Verify display_rgb8_np and tonemap_display_np never mutate input and stay deterministic.
            rng = np.random.default_rng(42)
            src = rng.uniform(-0.1, 4.0, size=(12, 16, 3)).astype(np.float32)
            snapshot = src.copy()
            for tm in ("aces", "filmic", "reinhard", "linear_srgb", "maya_view"):
                for space in ("", "ACEScg"):
                    out_disp = silica_pipeline.display_rgb8_np(
                        src,
                        tonemap=tm,
                        exposure=1.25,
                        gamma=2.2,
                        postfx={"enabled": False},
                        rendering_space=space,
                    )
                    np.testing.assert_array_equal(src, snapshot)
                    self.assertEqual(out_disp.shape, (12, 16, 3))
                    self.assertEqual(out_disp.dtype, np.uint8)
                    self.assertTrue(out_disp.flags.c_contiguous)
                    # Independent tonemap_display_np -> uint8 formula matches display_rgb8_np within 0 levels.
                    exp = 1.25 if tm != "linear_srgb" else 1.0
                    srgb = silica_pipeline.tonemap_display_np(
                        np.maximum(src * np.float32(exp), np.float32(0.0)),
                        tm,
                        2.2,
                        rendering_space=space,
                    )
                    np.testing.assert_array_equal(src, snapshot)
                    expected_u8 = np.clip(srgb * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)
                    np.testing.assert_array_equal(out_disp, expected_u8)

    def test_export_stage_forwards_chunk_motion_kwargs_to_maya_usd_export(self):
        import types
        from unittest import mock

        class StopExport(Exception):
            pass

        def capture_export(**options):
            seen = {}

            def fake_usd_export(**kwargs):
                seen.update(kwargs)
                raise StopExport

            fake_cmds = types.SimpleNamespace(
                loadPlugin=lambda *a, **k: None,
                objectType=lambda node, **kwargs: True,
                ls=lambda node, long=False: [f"|{node}|{node}Shape"],
                listRelatives=lambda *a, **k: ["|Cam"],
                mayaUSDExport=fake_usd_export,
                currentTime=lambda *a, **k: 0.0,
            )
            fake_modules = {
                "pxr": types.SimpleNamespace(Usd=None, UsdGeom=None),
                "cycles_materials": types.ModuleType("cycles_materials"),
                "maya_usd_lights": types.ModuleType("maya_usd_lights"),
            }
            with TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, fake_modules), self.assertRaises(StopExport):
                cycles_render.export_stage(
                    fake_cmds,
                    Path(tmp) / "chunk.usd",
                    camera="Cam",
                    width=960,
                    height=540,
                    spp=1,
                    **options,
                )
            return seen

        # Sharp chunk (Balanced): frameRange=(0.0, 15.0), no frameSample.
        sharp_kw = capture_export(frames=tuple(range(0, 16)))
        self.assertEqual(sharp_kw["frameRange"], (0.0, 15.0))
        self.assertNotIn("frameSample", sharp_kw)

        # Motion-pass chunk (Realtime MetalFX): frameRange=(-1.0, 16.0), each sample written once.
        mfx_kw = capture_export(frames=tuple(range(0, 16)), motion_pass=True)
        self.assertEqual(mfx_kw["frameRange"], (-1.0, 16.0))
        self.assertNotIn("frameSample", mfx_kw)

        # Partial last chunk with motion_pass (48..61): frameRange=(47.0, 62.0).
        mfx_tail_kw = capture_export(frames=tuple(range(48, 62)), motion_pass=True)
        self.assertEqual(mfx_tail_kw["frameRange"], (47.0, 62.0))

        # Motion-blur chunk (OIDN 0.5 shutter centered): frameRange=(0.0, 15.0), frameSample=[-0.25, 0.0, 0.25].
        mb_kw = capture_export(frames=tuple(range(0, 16)), shutter=0.5, shutter_offset=-0.25)
        self.assertEqual(mb_kw["frameRange"], (0.0, 15.0))
        self.assertEqual(mb_kw["frameSample"], [-0.25, 0.0, 0.25])


if __name__ == "__main__":
    unittest.main()
