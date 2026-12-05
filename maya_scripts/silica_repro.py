"""Moldavite — Reproducible Frame Metadata & Animation Seed Policy (P1.5).

Stamps every rendered EXR with deterministic provenance metadata:
- `silica:version`
- `silica:commit`
- `silica:cycles_patch_hash`
- `silica:settings_hash`
- `silica:seed`
- `silica:seed_policy` ("per_frame" or "fixed")
- `silica:device` ("METAL" or "CPU")
- `silica:frame` (when part of a sequence)

No sys.path mutations are performed at import or run time.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent.parent
SILICA_VERSION = "1.0"

_EXR_MAGIC = b"\x76\x2f\x31\x01"

_HASHED_SETTINGS_KEYS: tuple[str, ...] = (
    "width", "height", "spp", "pixel_samples_sqrt",
    "max_depth", "max_diffuse_depth", "max_glossy_depth", "max_mirror_depth", "max_volume_depth",
    "adaptive", "adaptive_error", "min_adaptive_samples",
    "pixel_filter_type", "pixel_filter_width",
    "sampling_seed", "lock_sampling_pattern", "render_time_limit_seconds",
    "sample_clamping", "sample_clamping_value", "roughness_clamping",
    "shading_mode", "enable_gi", "enable_reflections", "enable_refractions", "enable_shadows",
    "transparent_background", "lights_visible_in_camera",
    "denoise", "final_denoiser", "oidn_device", "oidn_quality", "oidn_use_aovs", "oidn_clean_aux",
    "denoise_mix", "tonemap", "exposure", "gamma",
    "enable_motion_blur", "shutter", "shutter_position", "enable_dof",
    "exec_mode", "cycles_device",
)


@lru_cache(maxsize=1)
def silica_version_info() -> dict[str, str]:
    """Return cached Moldavite version, git short commit, and Cycles patch hash."""
    commit = "unknown"
    try:
        res = subprocess.run(
            ["git", "-C", str(PROJECT_DIR.parent), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=3,
        )
        if res.returncode == 0 and res.stdout.strip():
            commit = res.stdout.strip()
    except Exception:
        pass

    h = hashlib.sha256()
    patch_count = 0
    for rel in (
        "spike/cycles/hdcycles-viewport.patch",
        "spike/cycles/cycles-final-driver.patch",
    ):
        p = PROJECT_DIR / rel
        if p.is_file():
            h.update(rel.encode("utf-8"))
            h.update(p.read_bytes())
            patch_count += 1
    patch_hash = h.hexdigest()[:12] if patch_count else "none"
    return {
        "version": SILICA_VERSION,
        "commit": commit,
        "cycles_patch_hash": patch_hash,
    }


def compute_settings_hash(cfg: dict[str, Any]) -> str:
    """Deterministic 16-hex-char SHA-256 hash of render-affecting settings."""
    canonical = {k: cfg[k] for k in _HASHED_SETTINGS_KEYS if k in cfg}
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def effective_frame_seed(base_seed: int, frame: int | None, lock_sampling_pattern: bool) -> int:
    """Compute the deterministic seed matching cycles_render.driver_command."""
    seed = int(base_seed)
    if frame is not None and not lock_sampling_pattern:
        return (seed + int(frame) * 0x9E3779B1) & 0x7FFFFFFF
    return seed


def build_exr_metadata(
    cfg: dict[str, Any],
    *,
    frame: int | None = None,
    seed: int | None = None,
    device: str | None = None,
) -> dict[str, str]:
    """Build the dictionary of `silica:*` string attributes to stamp into an EXR header."""
    vinfo = silica_version_info()
    locked = bool(cfg.get("lock_sampling_pattern", False))
    base_seed = int(cfg.get("sampling_seed", 0))
    eff_seed = int(seed) if seed is not None else effective_frame_seed(base_seed, frame, locked)
    dev = (
        str(device or cfg.get("cycles_device") or cfg.get("mode") or cfg.get("exec_mode") or "METAL")
        .strip()
        .upper()
    )
    meta = {
        "silica:version": vinfo["version"],
        "silica:commit": vinfo["commit"],
        "silica:cycles_patch_hash": vinfo["cycles_patch_hash"],
        "silica:settings_hash": compute_settings_hash(cfg),
        "silica:seed": str(eff_seed),
        "silica:seed_policy": "fixed" if locked else "per_frame",
        "silica:device": dev,
    }
    if frame is not None:
        meta["silica:frame"] = str(int(frame))
    return meta


def is_valid_exr_file(path: Path) -> bool:
    """Fast magic-byte check so stub/non-EXR files in unit tests are left untouched."""
    try:
        with path.open("rb") as fh:
            return fh.read(4) == _EXR_MAGIC
    except OSError:
        return False


def _exr_structure(exr_path: Path, oiiotool: str) -> list[dict[str, str]]:
    """Inspect all subimages/parts, channel lists, and compression via `oiiotool --info -v -a`."""
    res = subprocess.run([str(oiiotool), "--info", "-v", "-a", str(exr_path)],
                         capture_output=True, text=True, timeout=30)
    if res.returncode != 0:
        return []
    parts: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for line in res.stdout.splitlines():
        if "channel list:" in line:
            current = {"channels": line.split("channel list:", 1)[1].strip(), "compression": ""}
            parts.append(current)
        elif current is not None and "compression:" in line:
            current["compression"] = line.split("compression:", 1)[1].strip().strip('"')
    return parts


def _pixels_identical(a: Path, b: Path, oiiotool: str) -> bool:
    """Exact pixel comparison of every subimage and channel (`oiiotool -a --diff`, zero tolerance)."""
    try:
        res = subprocess.run(
            [str(oiiotool), "-a", str(a), str(b), "--diff",
             "--fail", "0", "--hardfail", "0", "--failpercent", "0"],
            capture_output=True, text=True, timeout=120)
    except Exception:
        return False
    return res.returncode == 0 and "FAILURE" not in res.stdout


def stamp_exr_metadata(exr_path: Path, metadata: dict[str, str], oiiotool: str | None) -> bool:
    """Stamp `silica:*` string attributes via oiiotool preserving all subimages (`-a`) and compression.

    Note: Not called automatically on beauty EXRs in `run_frame` or `finish_single_frame` because
    `oiiotool` re-encodes pixel data rather than performing a header-only write. Use only when
    explicitly requested; verifies identical subimage count, channel lists (including alpha),
    compression, and exact pixel values of every subimage before replacing the file."""
    if not oiiotool or not metadata or not exr_path.is_file() or not is_valid_exr_file(exr_path):
        return False
    before = _exr_structure(exr_path, str(oiiotool))
    if not before:
        return False
    tmp_path = exr_path.with_name(f".{exr_path.stem}.meta.exr")
    cmd = [str(oiiotool), "-a", str(exr_path)]
    for key, val in sorted(metadata.items()):
        cmd.extend(["--sattrib", str(key), str(val)])
    comp = before[0].get("compression", "")
    if comp:
        cmd.extend(["--compression", comp])
    cmd.extend(["-o", str(tmp_path)])
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if res.returncode == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 0:
            after = _exr_structure(tmp_path, str(oiiotool))
            if after == before and _pixels_identical(exr_path, tmp_path, str(oiiotool)):
                tmp_path.replace(exr_path)
                return True
    except Exception:
        pass
    tmp_path.unlink(missing_ok=True)
    return False


_ATTR_RE = re.compile(r'^\s*(silica:[A-Za-z0-9_]+)\s*:\s*(?:"(.*)"|(.*?))\s*$')


def read_exr_metadata(exr_path: Path, oiiotool: str | None) -> dict[str, str]:
    """Read `silica:*` string attributes from an OpenEXR file via `oiiotool --info -v`."""
    if not oiiotool or not exr_path.is_file():
        return {}
    res = subprocess.run([str(oiiotool), "--info", "-v", str(exr_path)], capture_output=True, text=True, timeout=30)
    if res.returncode != 0:
        return {}
    out: dict[str, str] = {}
    for line in res.stdout.splitlines():
        m = _ATTR_RE.match(line)
        if m:
            out[m.group(1)] = m.group(2) if m.group(2) is not None else m.group(3)
    return out
