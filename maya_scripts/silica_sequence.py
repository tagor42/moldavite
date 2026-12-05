"""Versioned sequence outputs shared by Maya and the queue worker.

Maya exports a Cycles USD stage for each frame. Both callers share output reuse,
denoise, light-group rest layers and multilayer packing.
"""

from __future__ import annotations

import glob
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable, NamedTuple

if __package__:
    from . import cycles_render
    from . import cycles_texture_cache
    from . import silica_pipeline as pipeline
else:
    import cycles_render
    import cycles_texture_cache
    import silica_pipeline as pipeline


_EXR_MAGIC = b"\x76\x2f\x31\x01"
DEFAULT_MAX_RETRIES = 0
DEFAULT_MIN_FREE_BYTES = 50 * 1024 * 1024


class FrameValidationError(RuntimeError):
    """Raised when a rendered frame fails opt-in pixel, dimension, AOV, or asset validation."""

    def __init__(self, reasons: Iterable[str]):
        self.reasons = [str(r) for r in reasons if r]
        super().__init__("; ".join(self.reasons) or "Frame validation failed")


class FrameTimeoutError(RuntimeError):
    """Raised when the Cycles driver exceeds a frame's timeout."""


class DriverKilledError(RuntimeError):
    """Raised when the Cycles driver is terminated by a signal (e.g. SIGKILL/SIGSEGV)."""


class DiskSpaceError(RuntimeError):
    """Raised when free disk space is below the required threshold for the sequence."""


_IMAGE_CONVERTER_REVISION = 2
_IMAGE_SETTINGS = (
    "denoise", "final_denoiser", "oidn_device", "oidn_quality", "oidn_use_aovs", "oidn_clean_aux",
    "denoise_mix", "tonemap", "exposure", "gamma", "postfx", "image_format",
    "image_quality", "ocio_config", "ocio_display", "ocio_view", "transparent_background",
)


def select_sequence_camera(cameras: Iterable[tuple[str, bool, bool]],
                           panel_camera: str | None, batch: bool = True) -> tuple[str, str | None]:
    """Choose from (transform, renderable, startup) in Maya's order. The caller handles explicit cameras."""
    renderable = [(camera, startup) for camera, enabled, startup in cameras if enabled]
    scene_cameras = [camera for camera, startup in renderable if not startup]
    if scene_cameras:
        camera = scene_cameras[0]
        if len(scene_cameras) > 1:
            return camera, f"Multiple renderable cameras in Render Settings ({', '.join(scene_cameras)}). Rendering {camera}."
        return camera, None
    if panel_camera:
        return panel_camera, f"No renderable camera in Render Settings. Rendering the viewport's camera {panel_camera}."
    camera = renderable[0][0] if renderable else "persp"
    where = " in batch" if batch else " (no viewport camera)"
    return camera, f"No renderable camera in Render Settings. Rendering {camera}{where}."


def _queue_path(directory: Path, name: str, suffix: str) -> Path:
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("The sequence name must be a single file name.")
    return directory / f".{name}.{suffix}"


@contextmanager
def queue_lock(directory: Path, name: str, inherited_fd: int | None = None):
    path = _queue_path(directory, name, "queue.lock")
    stream = path.open("a+b") if inherited_fd is None else os.fdopen(inherited_fd, "a+b")
    with stream:
        if inherited_fd is None:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"A sequence named '{name}' is already running in this directory.") from exc
        elif not os.path.samestat(os.fstat(stream.fileno()), path.stat()):
            raise RuntimeError("The inherited queue lock does not match the output directory.")
        # The worker retains the lock after Maya closes its copy of the descriptor.
        yield stream


def queue_cancel_path(directory: Path, name: str, job_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise ValueError("Invalid render job ID.")
    return _queue_path(directory, name, f"{job_id}.cancel")


def signature(*values) -> str:
    data = json.dumps(values, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def file_stamp(path: Path) -> list[str | int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return [str(path.absolute()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def asset_stamp(paths):
    stamps = {}
    for path in paths:
        if cycles_texture_cache.is_filtered_copy(path):
            # An LRU touch moves the cache copy's ctime, and an evicted copy returns under the same name.
            stamps[path] = "filtered copy"
            continue
        matches = glob.glob(glob.escape(path).replace("<UDIM>", "[0-9][0-9][0-9][0-9]")) if "<UDIM>" in path else [path]
        stamps[path] = [file_stamp(Path(match)) for match in sorted(matches)]
    return signature(stamps)


def cycles_settings_version(job: dict, camera_prim: str, names, time: float | None = None, *,
                            sequence_frame: int | None = None) -> str:
    """What a Cycles frame's render depends on besides its stage: the driver command (settings,
    outputs, camera, the frame number for seeding and the time on a sampled stage) and the driver
    and hdCycles builds."""
    install = cycles_render.CyclesInstall.at(job["cycles_root"])
    frame = {"exr": "beauty", "aov_paths": {n: n for n in names},
             "light_group_paths": {g: g for g in job.get("light_groups", ())},
             "width": job["width"], "height": job["height"], "spp": job["spp"], "time": time}
    command = cycles_render.driver_command(install, Path("scene"), frame, job, camera_prim,
                                           device=job.get("cycles_device", "METAL"), sequence_frame=sequence_frame)
    inputs = ("cycles-v2", command[1:], file_stamp(install.driver),
              file_stamp(install.hydra_plugins / "hdCycles.dylib"),
              {key: job.get(key) for key in pipeline.DENOISE_SETTINGS})
    sampling = (job.get("sampling_seed", 0), job.get("lock_sampling_pattern", False))
    # A lock toggle can leave the effective seed unchanged on a particular frame.
    return signature(*inputs, *(sampling if any(sampling) else ()))


def frame_scene(item: dict) -> Path:
    """Locate the USD stage exported in Maya."""
    scene = Path(item["usd"]) if item.get("usd") else None
    if scene is None or not scene.is_file():
        raise RuntimeError(f"Frame {item['frame']} needs a scene export. Resubmit the sequence in Maya.")
    return scene


def remove_scenes(items, job: dict) -> int:
    """Delete the USD stages of frames that will not be rendered."""
    if job.get("keep_usd", False):
        return 0
    removed = 0
    for item in items:
        if item.get("usd"):
            try:
                Path(item["usd"]).unlink()
            except FileNotFoundError:
                continue
            removed += 1
    return removed


def frame_version(scene: Path, item: dict, job: dict, names) -> str:
    digest = hashlib.sha256(scene.read_bytes()).hexdigest()
    settings = cycles_settings_version(job, item["camera_prim"], names, item.get("time"),
                                       sequence_frame=item["frame"])
    return signature(settings, digest, asset_stamp(item.get("assets", ())))


def chunk_frame_ranges(frames: list[int], chunk_size: int = 8) -> list[list[int]]:
    """Split a frame list into contiguous time-sampled export chunks (P2.2)."""
    size = max(1, int(chunk_size))
    return [frames[i:i + size] for i in range(0, len(frames), size)]


class _FdLease:
    """The queue's inherited texture-lease descriptors, shaped like cycles_texture_cache.TextureLease for
    CyclesPreviewSession.render(): the kept serve process inherits them (pass_fds) as the one-shot driver does."""

    def __init__(self, fds, oversize=None):
        self._fds = tuple(fds)
        self._oversize = dict(oversize or {})

    def fds(self):
        return self._fds

    def assets(self):
        return frozenset(f"fd:{fd}" for fd in self._fds)  # only keys the kept process: a new set of descriptors restarts it

    def oversize(self):
        return self._oversize  # non-empty: the session renders per process, which releases transient copies


def render_cycles_frame(usd: Path, item: dict, job: dict, exr: Path, aovs: dict, groups: dict) -> None:
    """Render a sequence frame's stage with silica-cycles-render into exr / aovs / groups.

    When job['_serve_session'] is attached (P2.2 persistent --serve session), sends the exact
    same driver arguments to the kept process to avoid per-frame startup, Metal init, and
    kernel/texture reload; falls back to one-shot subprocess if --serve is unavailable or fails.
    """
    install = cycles_render.require_install(root=job.get("cycles_root"))
    for path in (*aovs.values(), *groups.values()):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame = {"exr": str(exr), "aov_paths": {k: str(v) for k, v in aovs.items()},
             "light_group_paths": {k: str(v) for k, v in groups.items()},
             "width": job["width"], "height": job["height"], "spp": job["spp"], "time": item.get("time")}
    cmd = cycles_render.driver_command(install, usd, frame, job, item["camera_prim"],
                                       device=job.get("cycles_device", "METAL"), sequence_frame=item["frame"])
    timeout = job.get("frame_timeout_sec")
    texture_fds = job.get("_texture_fds", ()) or cycles_texture_cache.current_fds()
    serve_session = job.get("_serve_session")
    if serve_session is not None:
        # One event per frame: a timeout must not leave later frames or retries cancelled.
        # job["_serve_cancel"] stays the job-level event for a real queue cancel only.
        queue_cancel = job.get("_serve_cancel")
        frame_cancel = threading.Event()
        if queue_cancel is not None and queue_cancel.is_set():
            frame_cancel.set()
        timed_out = threading.Event()
        timer = None
        if timeout is not None and float(timeout) > 0:
            def _on_timeout():
                timed_out.set()
                frame_cancel.set()
                # A hung process may ignore a cancel line: end it. The next render starts a new one.
                interrupt = getattr(serve_session, "interrupt", None)
                if callable(interrupt):
                    try:
                        interrupt()
                    except Exception:
                        pass
            timer = threading.Timer(float(timeout), _on_timeout)
            timer.daemon = True
            timer.start()
        lease = _FdLease(texture_fds, job.get("oversize_textures")) if texture_fds else None
        try:
            reply = serve_session.render(
                cmd, install.env(), frame_cancel, assets=item.get("assets", ()), pixels=False,
                texture_lease=lease,
            )
        finally:
            if timer is not None:
                timer.cancel()
        if timed_out.is_set() and not (reply is not None and reply.status == "ok"):
            raise FrameTimeoutError(f"Frame {item['frame']} timed out after {timeout}s")
        if reply is not None:
            if reply.status == "cancelled":
                raise RuntimeError("Cycles serve render cancelled")
            if reply.status == "ok":
                job.setdefault("_serve_timings", []).append({
                    "frame": item.get("frame"),
                    "updated": bool(reply.updated),
                    "seconds": dict(reply.seconds or {}),
                })
                return
    try:
        result = subprocess.run(cmd, env=install.env(), capture_output=True, text=True,
                                pass_fds=texture_fds, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise FrameTimeoutError(f"Frame {item['frame']} timed out after {timeout}s") from exc
    if result.returncode:
        msg = (result.stderr.strip() or result.stdout.strip() or f"Cycles render failed (exit {result.returncode})")[-1500:]
        if result.returncode < 0 or result.returncode > 128:
            raise DriverKilledError(msg)
        raise RuntimeError(msg)


def is_openexr_file(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            return stream.read(4) == _EXR_MAGIC
    except OSError:
        return False


def check_frame_assets(item: dict) -> list[str]:
    """Return any texture/asset paths recorded for this frame that are missing on disk."""
    missing: list[str] = []
    for raw in item.get("assets", ()) or ():
        if not raw or cycles_texture_cache.is_filtered_copy(raw):
            continue
        if "<UDIM>" in raw:
            matches = glob.glob(glob.escape(raw).replace("<UDIM>", "[0-9][0-9][0-9][0-9]"))
            if not matches:
                missing.append(str(raw))
        else:
            if not Path(raw).is_file():
                missing.append(str(raw))
    return missing


def _validate_exr_pixels(exr: Path, expected_width: int, expected_height: int,
                         find_tool) -> list[str]:
    """Validate EXR dimensions and finite pixel values (never fails black, flat, or magenta frames)."""
    reasons: list[str] = []
    oiiotool = find_tool("oiiotool")
    ffmpeg = find_tool("ffmpeg")
    if not oiiotool and not ffmpeg:
        return reasons
    try:
        w, h, data = pipeline.read_exr_pixels(exr, oiiotool, ("R", "G", "B"),
                                              ffmpeg=ffmpeg, as_array=True)
    except Exception as exc:
        return [f"unreadable EXR ({exr.name}): {exc}"]

    if (expected_width and w != int(expected_width)) or (expected_height and h != int(expected_height)):
        reasons.append(f"wrong size: got {w}x{h}, expected {expected_width}x{expected_height}")

    total_px = w * h
    if total_px <= 0:
        reasons.append(f"empty pixel buffer ({w}x{h})")
        return reasons

    nonfinite = 0
    try:
        import numpy as np

        arr = np.frombuffer(data, dtype=np.float32).reshape(h, w, 3)
        nonfinite = int(arr.size - np.count_nonzero(np.isfinite(arr)))
    except ImportError:
        for idx in range(0, total_px * 3):
            if not math.isfinite(data[idx]):
                nonfinite += 1
    if nonfinite:
        reasons.append(f"contains {nonfinite} NaN/Inf channel value(s)")
    return reasons


def validate_rendered_frame(
    exr: Path,
    aovs: dict[str, Path],
    light_groups: dict[str, Path],
    expected_width: int,
    expected_height: int,
    find_tool,
    *,
    item: dict | None = None,
    multilayer: Path | None = None,
    strict: bool = False,
) -> list[str]:
    """Validate a rendered frame's assets, outputs, AOVs, size, and pixel health."""
    reasons: list[str] = []
    if item is not None:
        for missing in check_frame_assets(item):
            reasons.append(f"missing texture/asset: {missing}")

    if not pipeline.complete_file(exr):
        reasons.append(f"missing or empty beauty EXR: {exr.name}")
        return reasons

    for name, path in aovs.items():
        if not pipeline.complete_file(path):
            reasons.append(f"missing AOV layer: {name} ({path.name})")
    for name, path in light_groups.items():
        if not pipeline.complete_file(path):
            reasons.append(f"missing light-group AOV: {name} ({path.name})")

    if is_openexr_file(exr) or strict:
        reasons.extend(_validate_exr_pixels(exr, expected_width, expected_height, find_tool))

    if multilayer is not None:
        if not pipeline.complete_file(multilayer):
            reasons.append(f"missing multilayer EXR: {multilayer.name}")
        elif is_openexr_file(multilayer):
            oiiotool = find_tool("oiiotool")
            if oiiotool:
                res = subprocess.run([oiiotool, "--info", "-a", str(multilayer)],
                                     capture_output=True, text=True)
                if res.returncode != 0:
                    reasons.append(f"unreadable multilayer EXR: {multilayer.name}")
                else:
                    info_out = res.stdout or ""
                    for name in aovs:
                        if name not in info_out:
                            reasons.append(f"missing AOV layer '{name}' in multilayer EXR")
    return reasons


def estimate_sequence_bytes(
    width: int,
    height: int,
    num_frames: int,
    *,
    aov_count: int = 0,
    keep_exr: bool = True,
    write_preview: bool = True,
    first_frame_bytes: int | None = None,
) -> int:
    """Estimate compressed disk bytes required for num_frames (using frame 1's actual size when available)."""
    count = max(0, int(num_frames))
    if count == 0:
        return 0
    if first_frame_bytes is not None and first_frame_bytes > 0:
        return int(math.ceil(first_frame_bytes * count * 1.25))
    pixels = max(1, int(width) * int(height))
    per_frame = 0
    if keep_exr:
        per_frame += pixels * 2
    if write_preview:
        per_frame += int(math.ceil(pixels * 0.4))
    if aov_count > 0:
        per_frame += int(math.ceil(pixels * 1.5)) * int(aov_count)
    return max(per_frame, 4096) * count


def check_disk_space(
    output_dir: Path,
    required_bytes: int,
    *,
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
) -> tuple[bool, int, int]:
    """Return (ok, free_bytes, needed_bytes) for output_dir."""
    probe = output_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    free_bytes = int(shutil.disk_usage(probe).free)
    needed_bytes = int(max(0, required_bytes)) + int(max(0, min_free_bytes))
    return free_bytes >= needed_bytes, free_bytes, needed_bytes


def _frame_exr_path(output_dir: Path, name: str, entry) -> Path:
    if isinstance(entry, dict) and entry.get("exr"):
        return Path(entry["exr"])
    frame_num = int(entry["frame"]) if isinstance(entry, dict) else int(entry)
    return output_dir / f"{name}.{frame_num:04d}.exr"


def preflight_sequence_checks(
    output_dir: Path,
    name: str,
    frames: list,
    width: int,
    height: int,
    *,
    aov_count: int = 0,
    keep_exr: bool = True,
    write_preview: bool = True,
    skip_existing: bool = True,
    camera: str | None = None,
    camera_exists: bool | None = None,
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
) -> dict:
    """Run pre-flight checks: frame range, camera, output writability, disk space warning, and path collisions."""
    errors: list[str] = []
    warnings: list[str] = []
    collisions: list[str] = []

    if not frames:
        errors.append("Frame range is empty (no frames to render).")
    if camera_exists is False:
        errors.append(f"Render camera does not exist: {camera or '<unset>'}")

    writable = False
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        probe = output_dir / f".{name}.preflight_write_test"
        probe.write_bytes(b"")
        probe.unlink(missing_ok=True)
        writable = True
    except OSError as exc:
        errors.append(f"Output directory is not writable ({output_dir}): {exc}")

    frames_to_write = len(frames)
    if writable and skip_existing and frames:
        reusable = 0
        for entry in frames:
            exr_path = _frame_exr_path(output_dir, name, entry)
            if exr_path.is_file() and record_path(exr_path).is_file():
                reusable += 1
        frames_to_write = max(0, len(frames) - reusable)

    est_bytes = estimate_sequence_bytes(
        width, height, frames_to_write,
        aov_count=aov_count, keep_exr=keep_exr, write_preview=write_preview,
    )
    free_bytes = 0
    needed_bytes = est_bytes + int(max(0, min_free_bytes)) if frames_to_write > 0 else 0
    if writable:
        if frames_to_write > 0:
            ok_disk, free_bytes, needed_bytes = check_disk_space(
                output_dir, est_bytes, min_free_bytes=min_free_bytes,
            )
            if not ok_disk:
                warnings.append(
                    f"Low disk space warning in {output_dir}: "
                    f"{free_bytes / (1024 * 1024):.1f} MB free, estimated ~{needed_bytes / (1024 * 1024):.1f} MB "
                    f"for {frames_to_write} frame(s) to write."
                )
        else:
            _, free_bytes, _ = check_disk_space(output_dir, 0, min_free_bytes=0)

        existing = sorted(output_dir.glob(f"{name}.[0-9][0-9][0-9][0-9].exr"))
        for path in existing:
            if not skip_existing or not record_path(path).is_file():
                collisions.append(path.name)
        if collisions:
            warnings.append(
                f"Output path collision: {len(collisions)} existing frame(s) in {output_dir} "
                f"({', '.join(collisions[:5])}{', ...' if len(collisions) > 5 else ''}) "
                f"will be overwritten."
            )

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "free_bytes": free_bytes,
        "estimated_bytes": est_bytes,
        "needed_bytes": needed_bytes,
        "frames_to_write": frames_to_write,
        "collisions": collisions,
    }


def write_batch_report(out_dir: Path, name: str, report: dict) -> tuple[Path, Path]:
    """Write <name>.batch_report.json and <name>.batch_report.md next to rendered frames."""
    json_path = out_dir / f"{name}.batch_report.json"
    md_path = out_dir / f"{name}.batch_report.md"
    pipeline.write_json(json_path, report)

    lines = [
        f"# Moldavite Batch Render Report — {name}",
        "",
        f"- **State**: `{report.get('state', 'unknown')}`",
        f"- **Frames**: {report.get('frames_completed', 0)}/{report.get('frames_requested', 0)} valid "
        f"({report.get('frames_reused', 0)} reused, {report.get('frames_flagged', 0)} flagged)",
        f"- **Elapsed**: {report.get('elapsed_sec', 0.0):.2f}s",
    ]
    if report.get("video_path"):
        lines.append(f"- **Video**: `{report['video_path']}`")
    lines.append("")

    flagged = report.get("flagged_frames") or []
    if flagged:
        lines.append("## Flagged Frames")
        lines.append("")
        lines.append("| Frame | Attempts | Reasons |")
        lines.append("| ---: | ---: | --- |")
        for entry in flagged:
            reasons_txt = "; ".join(entry.get("reasons") or ["unknown error"]).replace("|", "\\|")
            lines.append(f"| {entry['frame']} | {entry.get('attempts', 1)} | {reasons_txt} |")
        lines.append("")

    per_frame = report.get("per_frame") or []
    if per_frame:
        lines.append("## Per-Frame Summary")
        lines.append("")
        lines.append("| Frame | Status | Attempts | Time (s) | Notes |")
        lines.append("| ---: | --- | ---: | ---: | --- |")
        for entry in per_frame:
            notes = "; ".join(entry.get("reasons") or []).replace("|", "\\|")
            lines.append(
                f"| {entry['frame']} | {entry.get('status', '')} | "
                f"{entry.get('attempts', 1)} | {entry.get('elapsed_sec', 0.0):.2f} | {notes} |"
            )
        lines.append("")

    warnings = report.get("warnings") or []
    if warnings:
        lines.append("## Warnings")
        lines.append("")
        for w in warnings:
            lines.append(f"- {w}")
        lines.append("")

    with TemporaryDirectory(prefix=".silica-report-", dir=out_dir) as tmpdir:
        staged = Path(tmpdir) / md_path.name
        staged.write_text("\n".join(lines), encoding="utf-8")
        staged.replace(md_path)
    return json_path, md_path


def notify_batch_complete(title: str, message: str, *, disabled: bool = False) -> bool:
    """Send a macOS notification via osascript unless disabled."""
    if disabled or sys.platform != "darwin" or os.environ.get("SILICA_DISABLE_NOTIFICATIONS") == "1":
        return False
    osascript = shutil.which("osascript")
    if not osascript:
        return False
    safe_title = str(title).replace("\\", "\\\\").replace('"', '\\"')
    safe_msg = str(message).replace("\\", "\\\\").replace('"', '\\"')
    try:
        res = subprocess.run(
            [osascript, "-e", f'display notification "{safe_msg}" with title "{safe_title}"'],
            capture_output=True, text=True, timeout=3,
        )
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def denoise_version(render_version: str, job: dict) -> str:
    return signature(render_version, {key: job.get(key) for key in pipeline.DENOISE_SETTINGS})


def image_version(render_version: str, job: dict) -> str:
    space = job.get("rendering_space")
    maya_view = (job.get("tonemap") or "aces").lower() == "maya_view"
    color_context = ()
    if maya_view or not pipeline.is_rec709_space(space):
        config = job.get("render_ocio_config")
        color_context = (space, config, file_stamp(Path(config)) if config else None)
        if maya_view:
            color_context += (job.get("maya_display"), job.get("maya_view"))
    return signature(render_version, _IMAGE_CONVERTER_REVISION, {key: job.get(key) for key in _IMAGE_SETTINGS},
                     file_stamp(Path(job["ocio_config"])) if job.get("ocio_config") else None, *color_context)


def record_path(exr: Path) -> Path:
    return exr.with_name(f".{exr.stem}.render.json")


def read_record(exr: Path) -> dict:
    try:
        data = json.loads(record_path(exr).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _matches_output(path: Path, stamps) -> bool:
    stamp = file_stamp(path)
    return stamp is not None and stamp[1] > 0 and isinstance(stamps, dict) and stamp == stamps.get(str(path))


class FrameReuse(NamedTuple):
    complete: bool = False
    beauty: bool = False
    image: bool = False
    multilayer: bool = False
    denoised: bool = False


def frame_reuse(exr: Path, image: Path, outputs, multilayer: Path | None, job: dict,
                version: str, record: dict, denoised: Path | None = None) -> FrameReuse:
    if not version or version != record.get("render_version") or not job.get("skip_existing", True):
        return FrameReuse()
    stamps = record.get("outputs", {})

    def matches(path: Path) -> bool:
        return _matches_output(path, stamps)

    if not all(map(matches, outputs)):
        return FrameReuse()
    needs_image = job["write_preview"]
    needs_exr = job.get("keep_exr", True) or not needs_image
    has_exr = matches(exr)
    has_image = record.get("image_version") == image_version(version, job) and matches(image)
    has_multilayer = multilayer is not None and matches(multilayer)
    has_denoised = (denoised is not None and record.get("denoised_version") == denoise_version(version, job)
                    and matches(denoised))
    # Denoise was switched off since the last run: the old denoised EXR and the multilayer's
    # "denoised" layer are stale, so the frame is not complete until they are cleaned up.
    stale_denoised = denoised is None and bool(record.get("denoised_version"))
    complete = ((has_exr or not needs_exr) and (has_image or not needs_image)
                and (has_multilayer or multilayer is None) and (has_denoised or denoised is None)
                and not stale_denoised)
    return FrameReuse(complete, has_exr, has_image, has_multilayer, has_denoised)


def display_settings(job: dict) -> dict:
    return dict(tonemap=job.get("tonemap", "aces"), exposure=job.get("exposure", pipeline.DEFAULT_EXPOSURE),
                image_format=job.get("image_format", "png"), image_quality=int(job.get("image_quality", 90)),
                gamma=float(job.get("gamma", 2.2)), postfx=job.get("postfx"),
                ocio_config=str(job.get("ocio_config", "")), ocio_display=str(job.get("ocio_display", "")),
                ocio_view=str(job.get("ocio_view", "")), transparent_bg=bool(job.get("transparent_background", False)),
                rendering_space=str(job.get("rendering_space", "")),
                render_ocio_config=str(job.get("render_ocio_config", "")),
                maya_display=str(job.get("maya_display", "")),
                maya_view=str(job.get("maya_view", "")))


@contextmanager
def retain_video_exrs(job: dict):
    """Keep transient still sources alive from render through video encoding."""
    if (job.get("make_video", True) and job["write_preview"] and not job.get("keep_exr", True)
            and pipeline.supports_alpha(job.get("image_format", "png"), job.get("transparent_background", False))):
        with TemporaryDirectory(prefix=".silica-video-exr-", dir=job["output_dir"]) as directory:
            job["_video_exr_dir"] = Path(directory)
            try:
                yield
            finally:
                job.pop("_video_exr_dir")
    else:
        yield


def encode_video(items, job, output, ffmpeg, find_tool, *, check_records=False):
    """Resolve still sources, checking the display version when encoding an existing sequence."""
    frames = [Path(item.get("image") or item["png"]) for item in items]
    options = dict(crf=int(job.get("video_crf", 18)), preset=str(job.get("video_preset", "medium")))
    transparent = pipeline.supports_alpha(frames[0].suffix.lower()[1:], job.get("transparent_background", False)) \
        if frames else False
    if check_records and frames and not transparent:
        # Existing stills: route by what they hold, not by today's Transparent Background setting.
        transparent = pipeline.supports_alpha(frames[0].suffix.lower()[1:], True) and any(
            map(pipeline.still_has_alpha, frames))
    if transparent:
        sources = []
        retained_dir = job.get("_video_exr_dir")
        wants_denoise = pipeline.wants_denoise(job)
        display = display_settings(job)
        for item, image in zip(items, frames):
            exr = Path(item["exr"])
            source = pipeline.denoised_exr_path(exr) if wants_denoise else exr
            if check_records:
                record = read_record(exr)
                version = record.get("render_version")
                stamps = record.get("outputs")
                if (image.suffix.lower() != pipeline.image_ext(display["image_format"])
                        or not version or record.get("image_version") != image_version(version, job)
                        or not _matches_output(image, stamps) or not _matches_output(source, stamps)):
                    sources.append(None)
                    continue
            if retained_dir is not None:
                retained = retained_dir / source.name
                if pipeline.complete_file(retained):
                    source = retained
                else:
                    # A resumed keep_exr=False frame can still have a previously saved, reusable EXR.
                    if not _matches_output(source, read_record(exr).get("outputs")):
                        source = None
            sources.append(source)
        options.update(exr_sources=sources, display=display, find_tool=find_tool)
    return pipeline.encode_frames(frames, output, ffmpeg, int(job.get("fps", 24)),
                                  job.get("video_codec", "h264"), **options)


def _add_frame_warnings(job: dict, frame, texts) -> None:
    store = job.setdefault("_frame_warnings", {}).setdefault(frame, [])
    for text in texts:
        if text not in store:
            store.append(text)


def run_frame(item, job, names, find_tool, publish_guard=nullcontext):
    exr = Path(item["exr"])
    out_dir = Path(job["output_dir"])
    needs_preview = job["write_preview"]
    keep_exr = bool(job.get("keep_exr", True))
    png = Path(item.get("image") or item["png"])
    outputs = pipeline.aov_paths(out_dir / "aovs", exr.stem, names)
    light_groups = pipeline.light_group_aov_paths(out_dir / "aovs", exr.stem, job.get("light_groups", ()))
    passes = pipeline.multilayer_passes(outputs, light_groups)
    rest = pipeline.light_group_rest_path(out_dir / "aovs", exr.stem) if light_groups else None
    if rest is not None:
        passes[pipeline.LIGHT_GROUP_REST] = rest
    wants_denoise = pipeline.wants_denoise(job)
    denoised = pipeline.denoised_exr_path(exr) if wants_denoise and (keep_exr or not needs_preview) else None
    multilayer = pipeline.multilayer_path(exr, job.get("multilayer_exr", False), passes)
    scene = frame_scene(item)
    version = frame_version(scene, item, job, names)
    record = read_record(exr)
    reuse = frame_reuse(exr, png, passes.values(), multilayer, job, version, record, denoised)
    if reuse.complete:
        if not job.get("keep_usd", False):
            scene.unlink(missing_ok=True)
        return False, False
    # An OIDN result comes from the Cycles driver and cannot be regenerated from a saved beauty.
    reuse_source = reuse.beauty and (not wants_denoise or reuse.denoised)
    if not reuse_source:
        # Non-blocking: a driver that fails because an asset vanished must still leave this warning.
        pre_warnings = [f"missing texture/asset: {m}" for m in check_frame_assets(item)]
        if pre_warnings:
            _add_frame_warnings(job, item["frame"], pre_warnings)
            print(f"[Moldavite] Frame {item['frame']} pre-render warning: {'; '.join(pre_warnings)}", file=sys.stderr)
    with TemporaryDirectory(prefix=".silica-frame-", dir=out_dir) as directory:
        stage = Path(directory)
        used_aux = False
        if reuse_source:
            render_exr = stage / exr.name
            render_exr.symlink_to(exr.resolve())
            render_aovs = outputs
            render_groups = light_groups
            render_rest = rest
        else:
            render_exr = stage / exr.name
            render_aovs = pipeline.aov_paths(stage / "aovs", exr.stem, names)
            render_groups = pipeline.light_group_aov_paths(stage / "aovs", exr.stem, light_groups)
            render_cycles_frame(scene, item, job, render_exr, render_aovs, render_groups)
            cycles_denoised = pipeline.cycles_denoised_exr(render_exr, job, find_tool, required=True)
            used_aux = cycles_denoised is not None and cycles_render.denoise_guided(job, names)
            for path in (render_exr, *render_aovs.values(), *render_groups.values()):
                if not pipeline.complete_file(path):
                    raise RuntimeError(f"Cycles did not produce {path.name}")
            render_rest = None
            if rest is not None:
                oiiotool = find_tool("oiiotool")
                if not oiiotool:
                    raise RuntimeError("oiiotool is required to write the light-group rest layer.")
                render_rest = pipeline.write_light_group_rest(
                    render_exr, render_groups, pipeline.light_group_rest_path(stage / "aovs", exr.stem), oiiotool)

        write_image = needs_preview and (not reuse_source or not reuse.image)
        write_denoised = denoised is not None and (not reuse_source or not reuse.denoised)
        render_denoised = stage / denoised.name if write_denoised else None
        render_png = stage / png.name
        if reuse_source:
            cycles_denoised = denoised if reuse.denoised else None
        image_source = cycles_denoised or render_exr
        if write_image:
            pipeline.exr_to_image(image_source, render_png, find_tool, **display_settings(job))
        if write_image and not pipeline.complete_file(render_png):
            raise RuntimeError(f"Görüntü çıktısı üretilemedi: {png.name}")
        if write_denoised and not pipeline.complete_file(render_denoised):
            raise RuntimeError(f"Denoised EXR was not written: {denoised.name}")

        targets_to_move = []
        stale_denoised = denoised is None and bool(record.get("denoised_version"))
        write_multilayer = multilayer is not None and (
            not reuse_source or not reuse.multilayer or write_denoised or stale_denoised)
        staged_multilayer = None
        if write_multilayer:
            staged_multilayer = stage / multilayer.name
            packed_passes = pipeline.multilayer_passes(render_aovs, render_groups)
            if render_rest is not None:
                packed_passes[pipeline.LIGHT_GROUP_REST] = render_rest
            denoised_layer = render_denoised if write_denoised else (
                denoised if denoised is not None and pipeline.complete_file(denoised) else None)
            if denoised_layer is not None:
                packed_passes = {"denoised": denoised_layer, **packed_passes}
            if not pipeline.pack_multilayer_exr(render_exr, packed_passes, staged_multilayer, find_tool("oiiotool")):
                raise RuntimeError(f"Could not write multilayer EXR: {multilayer.name}")
            targets_to_move.append((staged_multilayer, multilayer))

        if not reuse_source:
            reasons = validate_rendered_frame(
                render_exr,
                render_aovs,
                render_groups,
                int(job.get("width", 0)),
                int(job.get("height", 0)),
                find_tool,
                item=item,
                multilayer=staged_multilayer,
                strict=bool(job.get("strict_validation", False)),
            )
            if reasons:
                if job.get("validate_frames", False):
                    raise FrameValidationError(reasons)
                _add_frame_warnings(job, item["frame"], reasons)
                print(f"[Moldavite] Frame {item['frame']} validation warning: {'; '.join(reasons)}", file=sys.stderr)
        if not reuse_source:
            targets_to_move.extend((render_aovs[name], target) for name, target in outputs.items())
            targets_to_move.extend((render_groups[name], target) for name, target in light_groups.items())
            if rest is not None:
                targets_to_move.append((render_rest, rest))
            if keep_exr or not needs_preview:
                targets_to_move.insert(0, (render_exr, exr))
        if write_image:
            targets_to_move.append((render_png, png))
        if write_denoised:
            targets_to_move.append((render_denoised, denoised))
        with publish_guard():
            record_path(exr).unlink(missing_ok=True)
            if write_image and not reuse_source and (video_exr_dir := job.get("_video_exr_dir")) is not None:
                # This file is only for this encode, so leave it out of the reusable output stamps.
                image_source.replace(video_exr_dir / image_source.name)
            for source, target in targets_to_move:
                target.parent.mkdir(parents=True, exist_ok=True)
                source.replace(target)
            if not (reuse_source or keep_exr or not needs_preview):
                exr.unlink(missing_ok=True)
            stamps = dict(record.get("outputs", {})) if reuse_source else {}
            if stale_denoised:
                old_denoised = pipeline.denoised_exr_path(exr)
                if str(old_denoised) in record.get("outputs", {}):
                    old_denoised.unlink(missing_ok=True)
                stamps.pop(str(old_denoised), None)
            stamps.update((str(target), file_stamp(target)) for _, target in targets_to_move)
            display_version = image_version(version, job) if write_image else None
            if reuse_source and not write_image:
                display_version = record.get("image_version")
            denoised_version = denoise_version(version, job) if write_denoised else None
            if denoised is not None and reuse_source and not write_denoised:
                denoised_version = record.get("denoised_version")
            pipeline.write_json(record_path(exr), {
                "render_version": version, "outputs": stamps, "image_version": display_version,
                "denoised_version": denoised_version,
            })
    if not job.get("keep_usd", False):
        scene.unlink(missing_ok=True)
    return True, bool(used_aux)

