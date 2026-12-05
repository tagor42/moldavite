"""Moldavite — Progress, Measured ETA, and Finish/Failure Notifications (P4.2).

Computes remaining time (ETA) from measured per-frame durations, formats concise
status strings for Maya's status line and the Background Queue Monitor, and sends
macOS notifications on render completion or failure.

No sys.path mutations are performed at import or run time.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from typing import Any


def format_duration(seconds: float | None) -> str:
    """Format seconds as a compact human-readable duration (e.g. '12s', '2m 15s', '1h 04m')."""
    if seconds is None or seconds < 0:
        return "--"
    total = int(round(seconds))
    if total < 60:
        return f"{total}s"
    mins, secs = divmod(total, 60)
    if mins < 60:
        return f"{mins}m {secs:02d}s"
    hours, mins = divmod(mins, 60)
    return f"{hours}h {mins:02d}m"


class ProgressTracker:
    """Tracks measured per-frame render durations and computes live ETA."""

    def __init__(self, total_frames: int, *, start_time: float | None = None):
        self.total_frames = max(1, int(total_frames))
        self.start_time = time.monotonic() if start_time is None else float(start_time)
        self.completed_frames = 0
        self.frame_durations: list[float] = []

    def record_frame(self, duration_sec: float | None = None, *, skipped: bool = False) -> None:
        self.completed_frames += 1
        if not skipped and duration_sec is not None and duration_sec >= 0.0:
            self.frame_durations.append(float(duration_sec))

    @property
    def avg_frame_sec(self) -> float | None:
        if not self.frame_durations:
            return None
        return sum(self.frame_durations) / len(self.frame_durations)

    @property
    def remaining_frames(self) -> int:
        return max(0, self.total_frames - self.completed_frames)

    @property
    def eta_sec(self) -> float | None:
        if self.remaining_frames == 0:
            return 0.0
        avg = self.avg_frame_sec
        if avg is None:
            return None
        return avg * self.remaining_frames

    def elapsed_sec(self, now: float | None = None) -> float:
        cur = time.monotonic() if now is None else float(now)
        return max(0.0, cur - self.start_time)

    def status_line_text(self, current_frame: int | None = None) -> str:
        pct = int(round(100.0 * min(self.completed_frames, self.total_frames) / self.total_frames))
        parts = [f"{self.completed_frames}/{self.total_frames} ({pct}%)"]
        if current_frame is not None:
            parts.insert(0, f"Frame {current_frame}")
        avg = self.avg_frame_sec
        if avg is not None:
            parts.append(f"{avg:.1f}s/f")
        eta = self.eta_sec
        if eta is not None:
            parts.append(f"ETA {format_duration(eta)}")
        else:
            parts.append("ETA calculating...")
        return " • ".join(parts)

    def status_fields(self, *, last_image: str = "", last_exr: str = "") -> dict[str, Any]:
        avg = self.avg_frame_sec
        eta = self.eta_sec
        fields: dict[str, Any] = {
            "completed": self.completed_frames,
            "total": self.total_frames,
            "elapsed_sec": round(self.elapsed_sec(), 2),
            "avg_frame_sec": round(avg, 3) if avg is not None else None,
            "eta_sec": round(eta, 2) if eta is not None else None,
            "eta_text": format_duration(eta),
        }
        if last_image:
            fields["last_output_image"] = str(last_image)
        if last_exr:
            fields["last_output_exr"] = str(last_exr)
        return fields


def send_macos_notification(title: str, message: str, *, env: dict[str, str] | None = None) -> bool:
    """Send a macOS Notification Center banner unless SILICA_DISABLE_NOTIFICATIONS=1."""
    src_env = os.environ if env is None else env
    if src_env.get("SILICA_DISABLE_NOTIFICATIONS", "").strip() in ("1", "true", "yes"):
        return False
    osascript = shutil.which("osascript") or "/usr/bin/osascript"
    if not os.path.isfile(osascript):
        return False
    safe_title = str(title).replace("\\", "\\\\").replace('"', '\\"')
    safe_msg = str(message).replace("\\", "\\\\").replace('"', '\\"')
    script = f'display notification "{safe_msg}" with title "{safe_title}"'
    try:
        res = subprocess.run([osascript, "-e", script], capture_output=True, text=True, timeout=5)
        return res.returncode == 0
    except Exception:
        return False
