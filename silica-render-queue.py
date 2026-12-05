#!/usr/bin/env python3
"""Moldavite Studio — Maya'yi kilitlemeden arka planda calisan animasyon, AOV, Metal OIDN ve video render kuyrugu.

Kullanim:
  python3 silica-render-queue.py job.json
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
import threading
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from uuid import uuid4

from maya_scripts import cycles_preview
from maya_scripts import cycles_render
from maya_scripts import cycles_texture_cache
from maya_scripts import silica_pipeline as pipeline
from maya_scripts import silica_progress as progress
from maya_scripts import silica_sequence as sequence

def write_status(path: Path, **fields) -> None:
    pipeline.write_json(path, fields)



class QueueCancelled(BaseException):
    pass


class QueueCancellation:
    def __init__(self, marker: Path, on_cancel=None):
        self.marker = marker
        self.stopped = threading.Event()
        self.requested = False
        self.publishing = False
        self._on_cancel = on_cancel

    def watch(self) -> None:
        while not self.stopped.wait(0.1):
            if self.marker.exists():
                os.kill(os.getpid(), signal.SIGTERM)
                return

    def interrupt(self, _signum, _frame) -> None:
        if not self.requested:
            self.requested = True
            if callable(self._on_cancel):
                try:
                    self._on_cancel()
                except Exception:
                    pass
            if not self.publishing:
                raise QueueCancelled()

    @contextmanager
    def publish(self):
        self.publishing = True
        try:
            yield
        finally:
            self.publishing = False

    def check(self) -> None:
        if self.requested or self.marker.exists():
            raise QueueCancelled()


def run_job(job_path: Path) -> int:
    job = {
        "denoise": True,
        "shutter_position": "start",  # Older queue jobs already exported Start samples in Maya.
        **json.loads(job_path.read_text(encoding="utf-8")),
    }
    out_dir = Path(job["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    job.setdefault("job_id", uuid4().hex)
    descriptor = os.environ.pop("SILICA_QUEUE_LOCK_FD", None)
    texture_fds = ()
    try:
        texture_fds = tuple(int(fd) for fd in os.environ.pop("SILICA_TEXTURE_LEASE_FDS", "").split(",") if fd)
        job["_texture_fds"] = texture_fds
        with sequence.queue_lock(out_dir, job["name"], int(descriptor) if descriptor is not None else None):
            return _run_locked_job(job, out_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"[Moldavite] queue: {exc}", file=sys.stderr)
        return 1
    finally:
        for fd in texture_fds:
            os.close(fd)
        if texture_fds:
            cycles_texture_cache.discard_oversize(job.get("oversize_textures", {}))


def _frame_disk_bytes(item: dict, out_dir: Path, names, job: dict) -> int:
    """Measure the actual bytes written for one completed frame."""
    exr = Path(item["exr"])
    png = Path(item.get("image") or item["png"])
    candidates = [
        exr,
        png,
        pipeline.denoised_exr_path(exr),
        *pipeline.aov_paths(out_dir / "aovs", exr.stem, names).values(),
        *pipeline.light_group_aov_paths(out_dir / "aovs", exr.stem, job.get("light_groups", ())).values(),
    ]
    total = 0
    for path in candidates:
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            continue
    return total


def _run_locked_job(job: dict, out_dir: Path) -> int:
    status_path = out_dir / f"{job['name']}.queue_status.json"
    status = partial(write_status, status_path, job_id=job["job_id"])
    frames = job["frames"]
    names = job.get("aov_names", pipeline.DEFAULT_AOVS) if job.get("export_aovs", True) else ()
    make_video = job.get("make_video", True)
    job.setdefault("write_preview", job["denoise"] or make_video)
    max_retries = max(0, int(job.get("max_retries", sequence.DEFAULT_MAX_RETRIES)))
    min_free_bytes = int(job.get("min_free_bytes", sequence.DEFAULT_MIN_FREE_BYTES))
    start = time.monotonic()
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    completed = reused = flagged = aux_used_count = 0
    current_idx = 0
    frame_num = None
    phase = "render"
    video_path = None
    per_frame: list[dict] = []
    flagged_frames: list[dict] = []
    valid_items: list[dict] = []
    warnings: list[str] = []
    seen_scene_warnings: set[tuple[str, str]] = set()
    first_frame_bytes: int | None = None
    last_img = ""
    last_exr = ""
    pid = os.getpid()
    # Opt-in (job key use_serve_session): off, the queue is the one-shot driver path as before.
    use_serve = bool(job.get("use_serve_session", False)) and os.environ.get("SILICA_DISABLE_SERVE_QUEUE", "") != "1"
    serve_session = cycles_preview.CyclesPreviewSession() if use_serve else None
    serve_cancel = threading.Event()
    if serve_session is not None:
        job["_serve_session"] = serve_session
        job["_serve_cancel"] = serve_cancel

    def _cancel_serve() -> None:
        # Real queue cancellation only (marker / SIGTERM); a frame timeout has its own event.
        serve_cancel.set()
        if serve_session is not None:
            # From the SIGTERM handler: the main thread may hold the session lock, so cancel elsewhere.
            threading.Thread(target=serve_session.cancel, daemon=True).start()

    marker = sequence.queue_cancel_path(out_dir, job["name"], job["job_id"])
    cancel = QueueCancellation(marker, on_cancel=_cancel_serve)
    watcher = threading.Thread(target=cancel.watch, daemon=True)
    previous_handler = signal.signal(signal.SIGTERM, cancel.interrupt)
    try:
        watcher.start()
        cancel.check()
        status(state="running", pid=pid, completed=0, total=len(frames), flagged=0)
        if not frames:
            raise ValueError("Kuyrukta render edilecek kare bulunamadı.")
        # A job queued for the removed MoonRay engine (no Cycles stage per frame) says so before anything else.
        if not job.get("cycles_root") or not all(item.get("usd") for item in frames):
            raise RuntimeError("This queue job needs a Cycles scene export. Resubmit the sequence in Maya.")
        install = cycles_render.require_install(root=job.get("cycles_root"))
        job["cycles_root"] = str(install.root)

        preflight = sequence.preflight_sequence_checks(
            out_dir,
            job["name"],
            frames,
            int(job.get("width", 0)),
            int(job.get("height", 0)),
            aov_count=len(names) + len(job.get("light_groups", ())),
            keep_exr=bool(job.get("keep_exr", True)),
            write_preview=bool(job.get("write_preview", True)),
            skip_existing=bool(job.get("skip_existing", True)),
            min_free_bytes=min_free_bytes,
        )
        warnings.extend(preflight["warnings"])
        if not preflight["ok"]:
            raise RuntimeError("; ".join(preflight["errors"]))

        for item in frames:
            for where, texts in (item.get("warnings") or {}).items():
                for text in texts:
                    if (where, text) not in seen_scene_warnings:
                        seen_scene_warnings.add((where, text))
                        warnings.append(f"[{where}] {text}")

        tracker = progress.ProgressTracker(len(frames), start_time=start)
        with sequence.retain_video_exrs(job):
            for idx, item in enumerate(frames):
                current_idx = idx
                cancel.check()
                frame_num = item["frame"]
                f_start = time.monotonic()
                attempts = 0
                frame_reasons: list[str] = []
                succeeded = False
                was_reused = False
                if isinstance(job.get("_frame_warnings"), dict):
                    job["_frame_warnings"].pop(frame_num, None)

                while attempts <= max_retries:
                    cancel.check()
                    attempts += 1
                    try:
                        changed, used_aux = sequence.run_frame(
                            item, job, names, pipeline.find_tool, cancel.publish,
                        )
                        aux_used_count += int(bool(used_aux))
                        was_reused = not changed
                        succeeded = True
                        break
                    except QueueCancelled:
                        raise
                    except sequence.FrameValidationError as exc:
                        frame_reasons = list(exc.reasons) or [str(exc)]
                        break
                    except (sequence.FrameTimeoutError, sequence.DriverKilledError) as exc:
                        frame_reasons = [str(exc)]
                        if attempts <= max_retries:
                            warnings.append(
                                f"Frame {frame_num} attempt {attempts} failed ({exc}); retrying "
                                f"({attempts}/{max_retries})."
                            )
                            continue
                        break
                    except (RuntimeError, OSError) as exc:
                        frame_reasons = [str(exc)]
                        break

                f_elapsed = round(time.monotonic() - f_start, 3)
                tracker.record_frame(f_elapsed, skipped=(was_reused or not succeeded))
                if succeeded:
                    completed += 1
                    if was_reused:
                        reused += 1
                    valid_items.append(item)
                    last_img = str(item.get("image") or item.get("png") or "")
                    last_exr = str(item.get("exr") or "")
                    frame_warns = list((job.get("_frame_warnings") or {}).get(frame_num, ()))
                    for w in frame_warns:
                        warnings.append(f"Frame {frame_num}: {w}")
                    per_frame.append({
                        "frame": frame_num,
                        "status": "reused" if was_reused else "completed",
                        "attempts": attempts,
                        "elapsed_sec": f_elapsed,
                        "reasons": [],
                        "warnings": frame_warns,
                        "output": str(item.get("exr") or item.get("image") or ""),
                    })
                    if not was_reused and first_frame_bytes is None:
                        measured = _frame_disk_bytes(item, out_dir, names, job)
                        if measured > 0:
                            first_frame_bytes = measured
                            remaining = len(frames) - (idx + 1)
                            if remaining > 0:
                                est_rem = sequence.estimate_sequence_bytes(
                                    int(job.get("width", 0)), int(job.get("height", 0)), remaining,
                                    first_frame_bytes=first_frame_bytes,
                                )
                                ok_disk, free_b, need_b = sequence.check_disk_space(
                                    out_dir, est_rem, min_free_bytes=min_free_bytes,
                                )
                                if not ok_disk:
                                    warnings.append(
                                        f"Low disk space warning after frame {frame_num}: "
                                        f"{free_b / (1024 * 1024):.1f} MB free, estimated ~{need_b / (1024 * 1024):.1f} MB "
                                        f"for remaining {remaining} frame(s)."
                                    )
                else:
                    flagged += 1
                    for w in (job.get("_frame_warnings") or {}).get(frame_num, ()):
                        warnings.append(f"Frame {frame_num}: {w}")
                    entry = {
                        "frame": frame_num,
                        "status": "flagged",
                        "attempts": attempts,
                        "elapsed_sec": f_elapsed,
                        "reasons": frame_reasons or ["unknown render failure"],
                        "output": "",
                    }
                    per_frame.append(entry)
                    flagged_frames.append({
                        "frame": frame_num,
                        "attempts": attempts,
                        "reasons": entry["reasons"],
                    })

                progress_fields = tracker.status_fields(last_image=last_img, last_exr=last_exr)
                progress_fields["completed"] = completed
                status(state="running", pid=pid, frame=frame_num, flagged=flagged, **progress_fields)

            current_idx = len(frames)
            cancel.check()
            if make_video:
                if not valid_items:
                    warnings.append("Skipped video encoding because no valid frames completed.")
                else:
                    if flagged:
                        warnings.append(
                            f"Video encoded from {len(valid_items)}/{len(frames)} valid frames "
                            f"({flagged} flagged frame(s) omitted)."
                        )
                    phase = "video"
                    frame_num = None
                    progress_fields = tracker.status_fields(last_image=last_img, last_exr=last_exr)
                    progress_fields["completed"] = completed
                    status(state="encoding", pid=pid, flagged=flagged, **progress_fields)
                    ffmpeg = pipeline.find_tool("ffmpeg")
                    if not ffmpeg:
                        raise RuntimeError("ffmpeg bulunamadı.")
                    codec = job.get("video_codec", "h264")
                    ext = "mov" if codec == "prores" else "mp4"
                    video = out_dir / f"{job['name']}.{ext}"
                    sequence.encode_video(valid_items, job, video, ffmpeg, pipeline.find_tool)
                    video_path = str(video)
        cancel.check()
    except QueueCancelled:
        cancel.requested = True
        _cancel_serve()
        sequence.remove_scenes(frames[current_idx:], job)  # only unstarted/in-progress frames; preserve flagged stages for resume
        status(state="cancelled", phase=phase, frame=frame_num, completed=completed, flagged=flagged,
               total=len(frames), elapsed_sec=round(time.monotonic() - start, 2))
        return 130
    except Exception as exc:
        # Preserve unrendered USD stages on unexpected errors/disk errors so resume can recover.
        err_report = {
            "job_name": job["name"],
            "job_id": job["job_id"],
            "state": "error",
            "phase": phase,
            "error": str(exc),
            "started_at": started_at,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "elapsed_sec": round(time.monotonic() - start, 2),
            "frames_requested": len(frames),
            "frames_completed": completed,
            "frames_reused": reused,
            "frames_flagged": flagged,
            "per_frame": per_frame,
            "flagged_frames": flagged_frames,
            "warnings": warnings,
            "video_path": video_path,
        }
        try:
            sequence.write_batch_report(out_dir, job["name"], err_report)
        except OSError:
            pass
        # Notify first: a terminal status tells clients the job is over, so nothing slow may run
        # after it while this process still holds the queue lock.
        sequence.notify_batch_complete(
            f"Moldavite Render Failed: {job['name']}",
            f"Error in {phase}: {str(exc)[:140]}",
            disabled=bool(job.get("disable_notifications", False)),
        )
        status(state="error", phase=phase, frame=frame_num, completed=completed, flagged=flagged,
               total=len(frames), stderr=str(exc))
        print(f"[Moldavite] {phase}: {exc}", file=sys.stderr)
        return 1
    finally:
        cancel.requested = True
        serve_cancel.set()
        if serve_session is not None:
            serve_session.close()
            job.pop("_serve_session", None)
            job.pop("_serve_cancel", None)
        cancel.stopped.set()
        if watcher.ident is not None:
            watcher.join()
        signal.signal(signal.SIGTERM, previous_handler)
        marker.unlink(missing_ok=True)

    if flagged and completed == 0:
        final_state = "error"
    elif flagged:
        final_state = "completed_with_errors"
    else:
        final_state = "completed"
    elapsed_total = round(time.monotonic() - start, 2)
    avg_sec = round(tracker.avg_frame_sec, 3) if tracker.avg_frame_sec is not None else None
    serve_timings = job.get("_serve_timings") or []
    serve_rendered = len(serve_timings)
    serve_reused = sum(1 for t in serve_timings if t.get("updated"))
    report = {
        "job_name": job["name"],
        "job_id": job["job_id"],
        "state": final_state,
        "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_sec": elapsed_total,
        "frames_requested": len(frames),
        "frames_completed": completed,
        "frames_reused": reused,
        "frames_flagged": flagged,
        "avg_frame_sec": avg_sec,
        "aov_guided_oidn_frames": aux_used_count,
        "serve_frames_rendered": serve_rendered,
        "serve_scene_reused": serve_reused,
        "per_frame": per_frame,
        "flagged_frames": flagged_frames,
        "warnings": warnings,
        "video_path": video_path,
    }
    report_json, report_md = sequence.write_batch_report(out_dir, job["name"], report)

    final_status = {
        "state": final_state,
        "completed": completed,
        "flagged": flagged,
        "reused": reused,
        "total": len(frames),
        "frames_completed": completed,
        "frames_flagged": flagged,
        "flagged_frames": flagged_frames,
        "elapsed_sec": elapsed_total,
        "avg_frame_sec": avg_sec,
        "eta_sec": 0.0,
        "eta_text": "0s",
        "last_output_image": last_img,
        "last_output_exr": last_exr,
        "aov_guided_oidn_frames": aux_used_count,
        "serve_frames_rendered": serve_rendered,
        "serve_scene_reused": serve_reused,
        "video_path": video_path,
        "report_json": str(report_json),
        "report_md": str(report_md),
    }
    if flagged:
        final_status["stderr"] = "; ".join(
            f"frame {e['frame']}: {', '.join(e['reasons'])}" for e in flagged_frames
        )[:1500]
    if flagged:
        sequence.notify_batch_complete(
            f"Moldavite Render Finished with Issues: {job['name']}",
            f"{completed}/{len(frames)} valid, {flagged} flagged ({elapsed_total}s)",
            disabled=bool(job.get("disable_notifications", False)),
        )
    else:
        sequence.notify_batch_complete(
            f"Moldavite Render Complete: {job['name']}",
            f"{completed}/{len(frames)} frames in {progress.format_duration(elapsed_total)}",
            disabled=bool(job.get("disable_notifications", False)),
        )
    # The terminal status is written last (after the notification), see the error path above.
    status(**final_status)
    print(json.dumps(final_status, indent=2))
    if flagged and completed == 0:
        return 1
    return 2 if flagged else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Kullanim: python3 silica-render-queue.py job.json", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(run_job(Path(sys.argv[1])))
