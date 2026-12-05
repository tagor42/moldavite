"""Equal-noise speed benchmark: Arnold (CPU, kick) vs Moldavite (Cycles, Metal).

Opens a Maya character scene (for example a character walk cycle or another character scene), exports one frame
through Moldavite's own USD export path and MtoA's ASS export path at matched settings, renders
high-sample references on both engines, sweeps camera AA / pixel samples (with and without OIDN),
and interpolates the wall time each renderer needs to reach equal noise (relative RMSE targets).

Usage (mayapy; not part of the automated test suite):

  /Applications/Autodesk/maya2027/Maya.app/Contents/bin/mayapy \\
      silica/tests/bench_arnold_vs_silica.py /path/to/scene.ma \\
      --output /tmp/bench_result.json --keep-dir /tmp/bench_work
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time
from typing import Callable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAYA_SCRIPTS = PROJECT_ROOT / "maya_scripts"
PLUGIN_PATH = PROJECT_ROOT / "plug-ins" / "silicaRenderer.py"
TESTS_DIR = Path(__file__).resolve().parent
DEFAULT_KICK = Path("/Applications/Autodesk/Arnold/mtoa/2027/bin/kick")

DEFAULT_ARNOLD_AA = (2, 3, 4, 6, 8)
DEFAULT_SILICA_SAMPLES = (16, 32, 64, 128, 256)
DEFAULT_SILICA_REF_SPP = 2048
DEFAULT_ARNOLD_REF_AA = 12
DEFAULT_WARMUP_SPP = 16
DEFAULT_RMSE_TARGETS = (0.02, 0.01, 0.005)

RENDERER_ORDER = (
    "arnold_raw",
    "arnold_oidn",
    "silica_raw_cold",
    "silica_raw_warm",
    "silica_oidn_cold",
    "silica_oidn_warm",
)

RENDERER_LABELS = {
    "arnold_raw": "Arnold CPU (raw)",
    "arnold_oidn": "Arnold CPU + OIDN",
    "silica_raw_cold": "Moldavite Metal (raw, cold)",
    "silica_raw_warm": "Moldavite Metal (raw, warm)",
    "silica_oidn_cold": "Moldavite Metal + OIDN (cold)",
    "silica_oidn_warm": "Moldavite Metal + OIDN (warm)",
}


# ---------------------------------------------------------------------------
# Argument parsing & list helpers (pure Python)
# ---------------------------------------------------------------------------

def parse_int_list(raw: str, *, name: str) -> list[int]:
    tokens = [tok.strip() for tok in re.split(r"[,\s]+", raw.strip()) if tok.strip()]
    if not tokens:
        raise ValueError(f"{name} requires at least one positive integer")
    values: list[int] = []
    for tok in tokens:
        value = int(tok)
        if value <= 0:
            raise ValueError(f"{name} values must be positive integers, got {value}")
        if value not in values:
            values.append(value)
    return sorted(values)


def parse_target_list(raw: str) -> list[float]:
    """Parse relative RMSE targets as decimals ('0.02,0.01') or percentages ('2%,1%,0.5%')."""
    tokens = [tok.strip() for tok in re.split(r"[,\s]+", raw.strip()) if tok.strip()]
    if not tokens:
        raise ValueError("targets requires at least one positive error threshold")
    values: list[float] = []
    for tok in tokens:
        if tok.endswith("%"):
            value = float(tok[:-1].strip()) / 100.0
        else:
            value = float(tok)
        if not (0.0 < value < 10.0) or not math.isfinite(value):
            raise ValueError(f"target relative RMSE must be finite and positive, got {tok!r}")
        if all(not math.isclose(value, existing, rel_tol=1e-9, abs_tol=1e-12) for existing in values):
            values.append(value)
    return sorted(values, reverse=True)


def resolve_dimensions(
    scene_width: int,
    scene_height: int,
    width: int | None,
    height: int | None,
) -> tuple[int, int]:
    """Resolve render dimensions, scaling proportionally when only one axis is overridden."""
    if scene_width <= 0 or scene_height <= 0:
        raise ValueError(f"invalid scene resolution {scene_width}x{scene_height}")
    if width is not None and width <= 0:
        raise ValueError(f"--width must be positive, got {width}")
    if height is not None and height <= 0:
        raise ValueError(f"--height must be positive, got {height}")
    if width is None and height is None:
        return int(scene_width), int(scene_height)
    if width is not None and height is not None:
        return int(width), int(height)
    if width is not None:
        return int(width), max(1, round(scene_height * width / scene_width))
    assert height is not None
    return max(1, round(scene_width * height / scene_height)), int(height)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Equal-noise speed benchmark: Arnold (CPU, kick) vs Moldavite (Cycles, Metal)."
    )
    parser.add_argument("scene", type=Path, help="Maya scene (.ma or .mb) to benchmark.")
    parser.add_argument(
        "--output", "-o", type=Path, default=None,
        help="Path to write JSON benchmark report (default: <keep-dir>/bench_arnold_vs_silica.json "
             "or ./bench_arnold_vs_silica.json).",
    )
    parser.add_argument(
        "--keep-dir", type=Path, default=None,
        help="Keep exported USD/ASS stages, logs, and EXRs in this directory.",
    )
    parser.add_argument("--frame", type=float, default=None, help="Frame to render (default: scene current time).")
    parser.add_argument("--camera", type=str, default=None, help="Camera transform or shape (default: renderable camera).")
    parser.add_argument("--width", type=int, default=None, help="Override render width in pixels.")
    parser.add_argument("--height", type=int, default=None, help="Override render height in pixels.")
    parser.add_argument(
        "--silica-ref-spp", type=int, default=DEFAULT_SILICA_REF_SPP,
        help=f"Moldavite reference sample count, OIDN off (default: {DEFAULT_SILICA_REF_SPP}).",
    )
    parser.add_argument(
        "--arnold-ref-aa", type=int, default=DEFAULT_ARNOLD_REF_AA,
        help=f"Arnold reference camera AA samples, denoiser off (default: {DEFAULT_ARNOLD_REF_AA}).",
    )
    parser.add_argument(
        "--arnold-aa", type=str, default=",".join(str(v) for v in DEFAULT_ARNOLD_AA),
        help="Comma-separated Arnold camera AA levels (default: 2,3,4,6,8).",
    )
    parser.add_argument(
        "--silica-samples", type=str, default=",".join(str(v) for v in DEFAULT_SILICA_SAMPLES),
        help="Comma-separated Moldavite sample counts (default: 16,32,64,128,256).",
    )
    parser.add_argument(
        "--warmup-spp", type=int, default=DEFAULT_WARMUP_SPP,
        help=f"Sample count for excluded --serve warm-up renders (default: {DEFAULT_WARMUP_SPP}).",
    )
    parser.add_argument(
        "--targets", type=str, default="2%,1%,0.5%",
        help="Target relative RMSE levels, e.g. '2%%,1%%,0.5%%' or '0.02,0.01,0.005'.",
    )
    parser.add_argument(
        "--arnold-denoise", choices=("auto", "oidn", "off"), default="auto",
        help="Benchmark MtoA's imager_denoiser_oidn alongside raw Arnold (default: auto).",
    )
    parser.add_argument(
        "--oidn-guides", choices=("scene", "none", "albedo-normal"), default="scene",
        help="Moldavite OIDN guide mode (default: scene, matching Moldavite's final-frame setting).",
    )
    parser.add_argument(
        "--motion-blur", choices=("scene", "on", "off"), default="scene",
        help="Motion blur policy, applied equally to Moldavite and Arnold (default: scene).",
    )
    parser.add_argument(
        "--kick", type=Path, default=DEFAULT_KICK,
        help=f"Path to Arnold kick binary (default: {DEFAULT_KICK}).",
    )
    parser.add_argument(
        "--skip-arnold", action="store_true",
        help="Run only Moldavite's export, reference, and sweeps, omitting Arnold entries from the JSON report.",
    )
    args = parser.parse_args(argv)
    args.arnold_aa_list = parse_int_list(args.arnold_aa, name="--arnold-aa")
    args.silica_samples_list = parse_int_list(args.silica_samples, name="--silica-samples")
    args.target_errors = parse_target_list(args.targets)
    if args.silica_ref_spp <= max(args.silica_samples_list):
        raise ValueError(
            f"--silica-ref-spp ({args.silica_ref_spp}) must exceed max --silica-samples ({max(args.silica_samples_list)})"
        )
    if not args.skip_arnold and args.arnold_ref_aa <= max(args.arnold_aa_list):
        raise ValueError(
            f"--arnold-ref-aa ({args.arnold_ref_aa}) must exceed max --arnold-aa ({max(args.arnold_aa_list)})"
        )
    if args.warmup_spp <= 0:
        raise ValueError(f"--warmup-spp must be positive, got {args.warmup_spp}")
    return args


# ---------------------------------------------------------------------------
# Image error & perceptual metrics (pure NumPy)
# ---------------------------------------------------------------------------

def _sanitize_rgb(arr: np.ndarray) -> tuple[np.ndarray, int]:
    arr64 = np.asarray(arr, dtype=np.float64)
    if arr64.ndim != 3 or arr64.shape[2] < 3:
        raise ValueError(f"expected (H, W, >=3) RGB array, got shape {arr64.shape}")
    rgb = arr64[:, :, :3]
    finite_mask = np.isfinite(rgb)
    non_finite = int(rgb.size - int(np.count_nonzero(finite_mask)))
    if non_finite:
        rgb = np.nan_to_num(rgb, nan=0.0, posinf=0.0, neginf=0.0)
    return rgb, non_finite


def relative_rmse(
    image: np.ndarray,
    reference: np.ndarray,
    *,
    clip_percentile: float | None = 99.9,
) -> float | None:
    """Relative linear RGB RMSE, optionally clipped at the reference's 99.9th percentile."""
    cand, _ = _sanitize_rgb(image)
    ref, _ = _sanitize_rgb(reference)
    if cand.shape != ref.shape:
        raise ValueError(f"image shape {cand.shape} != reference shape {ref.shape}")
    if clip_percentile is not None:
        clip = float(np.percentile(ref, clip_percentile))
        cand = np.minimum(cand, clip)
        ref = np.minimum(ref, clip)
    denom = float(np.linalg.norm(ref))
    if denom <= 0.0:
        return None
    return float(np.linalg.norm(cand - ref) / denom)


def srgb_display_fallback(linear_rgb: np.ndarray, *, exposure: float = 0.0) -> np.ndarray:
    """Pure-NumPy linear-to-sRGB [0, 1] display transform when Maya/OCIO is not active."""
    rgb, _ = _sanitize_rgb(linear_rgb)
    scaled = np.clip(rgb * (2.0 ** float(exposure)), 0.0, 1.0)
    return np.where(
        scaled <= 0.0031308,
        scaled * 12.92,
        1.055 * np.power(np.maximum(scaled, 0.0031308), 1.0 / 2.4) - 0.055,
    )


def _gaussian_kernel_1d(win_size: int, sigma: float) -> np.ndarray:
    half = win_size // 2
    coords = np.arange(-half, half + 1, dtype=np.float64)
    weights = np.exp(-(coords * coords) / (2.0 * sigma * sigma))
    weights /= np.sum(weights)
    return weights


def _convolve_separable_2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply a 1D symmetric filter along height then width on (H, W, C) with edge padding."""
    pad = len(kernel) // 2
    if pad == 0:
        return img.copy()
    padded_y = np.pad(img, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    out_y = np.zeros_like(img, dtype=np.float64)
    h, w, _ = img.shape
    for i, weight in enumerate(kernel):
        out_y += weight * padded_y[i : i + h, :, :]
    padded_x = np.pad(out_y, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    out_xy = np.zeros_like(img, dtype=np.float64)
    for j, weight in enumerate(kernel):
        out_xy += weight * padded_x[:, j : j + w, :]
    return out_xy


def compute_ssim(
    display_a: np.ndarray,
    display_b: np.ndarray,
    *,
    data_range: float = 1.0,
    win_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Mean RGB SSIM (Wang et al., 2004) on [0, 1] display-referred images."""
    a = np.asarray(display_a, dtype=np.float64)
    b = np.asarray(display_b, dtype=np.float64)
    if a.ndim == 2:
        a = a[:, :, None]
    if b.ndim == 2:
        b = b[:, :, None]
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError(f"SSIM requires matching (H, W, C) arrays, got {a.shape} vs {b.shape}")
    a = np.clip(np.nan_to_num(a[:, :, :3], nan=0.0, posinf=data_range, neginf=0.0), 0.0, data_range)
    b = np.clip(np.nan_to_num(b[:, :, :3], nan=0.0, posinf=data_range, neginf=0.0), 0.0, data_range)

    h, w, _ = a.shape
    eff_win = min(win_size, h, w)
    if eff_win % 2 == 0:
        eff_win = max(1, eff_win - 1)

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    if eff_win < 3:
        mu_a = np.mean(a, axis=(0, 1), keepdims=True)
        mu_b = np.mean(b, axis=(0, 1), keepdims=True)
        var_a = np.maximum(np.mean((a - mu_a) ** 2, axis=(0, 1), keepdims=True), 0.0)
        var_b = np.maximum(np.mean((b - mu_b) ** 2, axis=(0, 1), keepdims=True), 0.0)
        cov_ab = np.mean((a - mu_a) * (b - mu_b), axis=(0, 1), keepdims=True)
    else:
        kernel = _gaussian_kernel_1d(eff_win, sigma)
        mu_a = _convolve_separable_2d(a, kernel)
        mu_b = _convolve_separable_2d(b, kernel)
        mu_a2 = mu_a * mu_a
        mu_b2 = mu_b * mu_b
        mu_ab = mu_a * mu_b
        var_a = np.maximum(_convolve_separable_2d(a * a, kernel) - mu_a2, 0.0)
        var_b = np.maximum(_convolve_separable_2d(b * b, kernel) - mu_b2, 0.0)
        cov_ab = _convolve_separable_2d(a * b, kernel) - mu_ab

    numerator = (2.0 * mu_a * mu_b + c1) * (2.0 * cov_ab + c2)
    denominator = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
    ssim_map = numerator / denominator
    return float(np.mean(ssim_map))


def evaluate_against_reference(
    image: np.ndarray,
    reference: np.ndarray,
    *,
    display_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ref_display: np.ndarray | None = None,
) -> dict:
    """Measure relative linear RMSE and display-referred SSIM/MAE against a renderer's reference."""
    cand_rgb, non_finite = _sanitize_rgb(image)
    ref_rgb, _ = _sanitize_rgb(reference)
    to_display = display_fn or srgb_display_fallback
    cand_disp = to_display(cand_rgb)
    target_disp = ref_display if ref_display is not None else to_display(ref_rgb)
    rel_clipped = relative_rmse(cand_rgb, ref_rgb, clip_percentile=99.9)
    rel_unclipped = relative_rmse(cand_rgb, ref_rgb, clip_percentile=None)
    ssim_val = compute_ssim(cand_disp, target_disp)
    disp_mae = float(np.mean(np.abs(cand_disp - target_disp)))
    return {
        "relative_rmse": rel_clipped,
        "relative_rmse_unclipped": rel_unclipped,
        "display_ssim": ssim_val,
        "display_mae": disp_mae,
        "non_finite_values": non_finite,
    }


def compare_references(
    silica_ref: np.ndarray,
    arnold_ref: np.ndarray,
    *,
    display_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict:
    """Quantify agreement between the high-sample Moldavite and Arnold references."""
    sil_rgb, sil_non_finite = _sanitize_rgb(silica_ref)
    arn_rgb, arn_non_finite = _sanitize_rgb(arnold_ref)
    to_display = display_fn or srgb_display_fallback
    sil_disp = to_display(sil_rgb)
    arn_disp = to_display(arn_rgb)

    sil_mean = [float(v) for v in np.mean(sil_rgb, axis=(0, 1))]
    arn_mean = [float(v) for v in np.mean(arn_rgb, axis=(0, 1))]
    ratios = [
        (sil_mean[c] / arn_mean[c]) if arn_mean[c] > 1e-9 else None
        for c in range(3)
    ]
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    sil_luma = float(np.dot(sil_mean, weights))
    arn_luma = float(np.dot(arn_mean, weights))
    disp_mae = float(np.mean(np.abs(sil_disp - arn_disp)))

    return {
        "relative_rmse": relative_rmse(sil_rgb, arn_rgb, clip_percentile=99.9),
        "relative_rmse_unclipped": relative_rmse(sil_rgb, arn_rgb, clip_percentile=None),
        "display_ssim": compute_ssim(sil_disp, arn_disp),
        "display_mae": disp_mae,
        "display_mae_8bit": disp_mae * 255.0,
        "silica_mean_rgb": sil_mean,
        "arnold_mean_rgb": arn_mean,
        "channel_mean_ratio_silica_over_arnold": ratios,
        "mean_luma_ratio_silica_over_arnold": (sil_luma / arn_luma) if arn_luma > 1e-9 else None,
        "silica_non_finite_values": sil_non_finite,
        "arnold_non_finite_values": arn_non_finite,
    }


# ---------------------------------------------------------------------------
# ASS denoiser & kick log helpers (pure Python)
# ---------------------------------------------------------------------------

_DRIVER_BLOCK_RE = re.compile(r"^driver_(\w+)\s*\{.*?^\}", re.MULTILINE | re.DOTALL)
_FILENAME_LINE_RE = re.compile(r"^([ \t]*filename[ \t]+)(.+)$", re.MULTILINE)
_DENOISER_INPUT_RE = re.compile(r'^[ \t]*input[ \t]+"defaultArnoldDenoiser"[ \t]*\r?\n', re.MULTILINE)
_IMAGER_BLOCK_RE = re.compile(r"^imager_denoiser_\w+\s*\{.*?^\}\r?\n?", re.MULTILINE | re.DOTALL)
_OPTIONS_BLOCK_RE = re.compile(r"^options\s*\{.*?^\}", re.MULTILINE | re.DOTALL)
_IGNORE_IMAGERS_RE = re.compile(r"^([ \t]*ignore_imagers[ \t]+)(?:on|true|1)\b", re.MULTILINE | re.IGNORECASE)
_KICK_RENDER_DONE_RE = re.compile(r"\brender done in\s+(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)\b", re.IGNORECASE)


def relocate_ass_drivers(ass_text: str, prefix: str = "driver") -> str:
    """Relocate driver output filenames inside an ASS file into kick's working directory."""
    count = 0

    def relocate(match: re.Match[str]) -> str:
        nonlocal count
        count += 1

        def target(field: re.Match[str]) -> str:
            ext = re.search(r"\.[A-Za-z0-9]+$", field.group(2).strip().strip('"'))
            suffix = ext.group(0) if ext else ".exr"
            return f'{field.group(1)}"{prefix}-{count:03d}{suffix}"'

        return _FILENAME_LINE_RE.sub(target, match.group(0))

    return _DRIVER_BLOCK_RE.sub(relocate, ass_text)


def prepare_raw_ass_text(ass_text: str) -> str:
    """Strip MtoA's default denoiser imager wiring so kick renders raw, undenoised beauty."""
    cleaned = _DENOISER_INPUT_RE.sub("", ass_text)
    cleaned = _IMAGER_BLOCK_RE.sub("", cleaned)
    return relocate_ass_drivers(cleaned, prefix="raw-driver")


def prepare_oidn_ass_text(
    ass_text: str,
    *,
    imager_name: str = "defaultArnoldDenoiser",
    supported_params: set[str] | None = None,
) -> str:
    """Ensure MtoA's imager_denoiser_oidn is defined, enabled, and wired to the primary EXR driver."""
    text = relocate_ass_drivers(ass_text, prefix="oidn-driver")

    def enable_imagers_in_options(match: re.Match[str]) -> str:
        return _IGNORE_IMAGERS_RE.sub(r"\1off", match.group(0))

    text = _OPTIONS_BLOCK_RE.sub(enable_imagers_in_options, text)

    # Wire input "<imager_name>" onto the beauty driver_exr if MtoA did not already write it.
    already_wired = any(
        m.group(1) == "exr"
        and re.search(rf'^[ \t]*input[ \t]+"{re.escape(imager_name)}"', m.group(0), re.MULTILINE)
        for m in _DRIVER_BLOCK_RE.finditer(text)
    )
    if not already_wired:
        exr_blocks = [m for m in _DRIVER_BLOCK_RE.finditer(text) if m.group(1) == "exr"]
        if not exr_blocks:
            raise ValueError("No driver_exr block found in exported ASS text")
        chosen = next(
            (
                m for m in exr_blocks
                if re.search(r"\bname\s+\"?[^\n\"]*(?:defaultArnoldDriver|\.RGBA)", m.group(0))
            ),
            exr_blocks[0],
        )
        block = chosen.group(0)
        closing = block.rfind("}")
        patched_block = block[:closing] + f' input "{imager_name}"\n' + block[closing:]
        text = text[: chosen.start()] + patched_block + text[chosen.end() :]

    # Update an existing imager_denoiser_oidn block or append one.
    existing_re = re.compile(
        rf"^(imager_denoiser_oidn\s*\{{[^}}]*?\bname\s+\"?{re.escape(imager_name)}\"?\b[^}}]*^\}})",
        re.MULTILINE | re.DOTALL,
    )
    if existing_re.search(text):
        def fix_existing(match: re.Match[str]) -> str:
            block = match.group(1)
            block = re.sub(
                r"^([ \t]*enable[ \t]+)(?:off|false|0)\b",
                r"\1on",
                block,
                flags=re.MULTILINE | re.IGNORECASE,
            )
            block = re.sub(
                r'^([ \t]*output_suffix[ \t]+)"[^"]*"',
                r'\1""',
                block,
                flags=re.MULTILINE,
            )
            return block

        text = existing_re.sub(fix_existing, text, count=1)
    else:
        lines = ["", "imager_denoiser_oidn", "{", f" name {imager_name}"]
        if supported_params is None or "enable" in supported_params:
            lines.append(" enable on")
        if supported_params is None or "output_suffix" in supported_params:
            lines.append(' output_suffix ""')
        lines.append("}")
        text = text.rstrip() + "\n" + "\n".join(lines) + "\n"
    return text


def parse_kick_node_params(info_text: str) -> set[str] | None:
    """Parse parameter names from `kick -info imager_denoiser_oidn`, or None if unsupported."""
    if not re.search(r"^\s*node:\s+imager_denoiser_oidn\b", info_text, re.MULTILINE):
        return None
    params: set[str] = set()
    in_table = False
    for line in info_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("----"):
            in_table = True
            continue
        if not in_table:
            continue
        parts = stripped.split()
        if len(parts) >= 2:
            params.add(parts[1])
    return params


def parse_kick_render_seconds(log_text: str) -> float | None:
    """Extract kick's internal 'render done in [H:]MM:SS.sss' duration from its log."""
    matches = list(_KICK_RENDER_DONE_RE.finditer(log_text))
    if not matches:
        return None
    last = matches[-1]
    hours = int(last.group(1)) if last.group(1) is not None else 0
    minutes = int(last.group(2))
    seconds = float(last.group(3))
    return hours * 3600.0 + minutes * 60.0 + seconds


# ---------------------------------------------------------------------------
# Curve interpolation & equal-noise comparison (pure Python)
# ---------------------------------------------------------------------------

def interpolate_curve_at_error(
    points: list[dict],
    target_error: float,
    *,
    error_key: str = "relative_rmse",
    time_key: str = "wall_seconds",
    samples_key: str = "samples",
) -> dict:
    """Interpolate render time (and sample count) at target_error on a measured (samples, error, time) curve.

    Uses log-log interpolation between the adjacent sample counts bracketing target_error, which is
    exact for power-law Monte Carlo convergence (e ~ s^-alpha, t ~ s). Never extrapolates outside
    the measured error range; instead returns explicit 'below_min_samples' or 'above_max_samples'
    bounds so denoised curves that already beat a loose target at minimum spp are reported honestly.
    """
    if target_error <= 0.0 or not math.isfinite(target_error):
        raise ValueError(f"target_error must be finite and positive, got {target_error}")

    valid = [
        p for p in points
        if p.get(error_key) is not None
        and p.get(time_key) is not None
        and p.get(samples_key) is not None
        and float(p[error_key]) > 0.0
        and float(p[time_key]) > 0.0
        and float(p[samples_key]) > 0.0
    ]
    if not valid:
        return {"status": "no_data", "seconds": None, "samples": None, "display_ssim": None}

    ordered = sorted(valid, key=lambda p: float(p[samples_key]))
    first = ordered[0]
    first_err = float(first[error_key])

    if math.isclose(first_err, target_error, rel_tol=1e-9, abs_tol=1e-12):
        res = {
            "status": "exact",
            "seconds": float(first[time_key]),
            "samples": float(first[samples_key]),
            "display_ssim": first.get("display_ssim"),
        }
        if first.get("aa") is not None:
            res["aa"] = float(first["aa"])
        return res

    if first_err < target_error:
        res = {
            "status": "below_min_samples",
            "seconds": None,
            "upper_bound_seconds": float(first[time_key]),
            "at_samples": float(first[samples_key]),
            "achieved_error": first_err,
            "display_ssim": first.get("display_ssim"),
        }
        if first.get("aa") is not None:
            res["at_aa"] = float(first["aa"])
        return res

    for p0, p1 in zip(ordered, ordered[1:]):
        e0, e1 = float(p0[error_key]), float(p1[error_key])
        t0, t1 = float(p0[time_key]), float(p1[time_key])
        s0, s1 = float(p0[samples_key]), float(p1[samples_key])

        if math.isclose(e1, target_error, rel_tol=1e-9, abs_tol=1e-12):
            res = {
                "status": "exact",
                "seconds": t1,
                "samples": s1,
                "display_ssim": p1.get("display_ssim"),
            }
            if p1.get("aa") is not None:
                res["aa"] = float(p1["aa"])
            return res

        if e0 >= target_error >= e1 and e0 > e1:
            alpha = math.log(target_error / e0) / math.log(e1 / e0)
            interp_sec = t0 * ((t1 / t0) ** alpha)
            interp_spp = s0 * ((s1 / s0) ** alpha)
            ssim0, ssim1 = p0.get("display_ssim"), p1.get("display_ssim")
            interp_ssim = (
                float((1.0 - alpha) * float(ssim0) + alpha * float(ssim1))
                if ssim0 is not None and ssim1 is not None
                else None
            )
            res = {
                "status": "interpolated",
                "seconds": float(interp_sec),
                "samples": float(interp_spp),
                "display_ssim": interp_ssim,
                "bracket_samples": [s0, s1],
                "bracket_errors": [e0, e1],
                "bracket_seconds": [t0, t1],
            }
            if p0.get("aa") is not None and p1.get("aa") is not None:
                aa0, aa1 = float(p0["aa"]), float(p1["aa"])
                res["aa"] = float(aa0 * ((aa1 / aa0) ** alpha))
            return res

    best = min(ordered, key=lambda p: float(p[error_key]))
    last = ordered[-1]
    res = {
        "status": "above_max_samples",
        "seconds": None,
        "lower_bound_seconds": float(last[time_key]),
        "best_samples": float(best[samples_key]),
        "best_error": float(best[error_key]),
        "display_ssim": best.get("display_ssim"),
    }
    if best.get("aa") is not None:
        res["best_aa"] = float(best["aa"])
    return res


def compute_speedup(baseline: dict | None, candidate: dict | None) -> dict:
    """Compute Arnold-time / candidate-time speed ratio from two interpolation results."""
    if not baseline or not candidate:
        return {"ratio": None, "kind": "unavailable"}

    b_sec = baseline.get("seconds")
    c_sec = candidate.get("seconds")
    if b_sec is not None and c_sec is not None and c_sec > 0.0:
        return {"ratio": float(b_sec / c_sec), "kind": "exact"}

    # Candidate already achieved <= target_error at its minimum tested sample count.
    c_upper = candidate.get("upper_bound_seconds")
    if b_sec is not None and candidate.get("status") == "below_min_samples" and c_upper and c_upper > 0.0:
        return {"ratio": None, "lower_bound_ratio": float(b_sec / c_upper), "kind": "lower_bound"}

    # Baseline did not reach target_error even at its highest tested AA, whereas candidate did.
    b_lower = baseline.get("lower_bound_seconds")
    if b_lower is not None and baseline.get("status") == "above_max_samples" and c_sec and c_sec > 0.0:
        return {"ratio": None, "lower_bound_ratio": float(b_lower / c_sec), "kind": "lower_bound"}

    if (
        b_lower is not None
        and baseline.get("status") == "above_max_samples"
        and candidate.get("status") == "below_min_samples"
        and c_upper
        and c_upper > 0.0
    ):
        return {"ratio": None, "lower_bound_ratio": float(b_lower / c_upper), "kind": "lower_bound"}

    # Both already below target at minimum sample count: compare their measured minimum-sample times
    # only as an informational note, not an equal-noise ratio.
    b_upper = baseline.get("upper_bound_seconds")
    if (
        baseline.get("status") == "below_min_samples"
        and candidate.get("status") == "below_min_samples"
        and b_upper
        and c_upper
        and c_upper > 0.0
    ):
        return {
            "ratio": None,
            "at_min_samples_ratio": float(b_upper / c_upper),
            "kind": "both_below_min_samples",
        }

    return {"ratio": None, "kind": "unavailable"}


def build_equal_noise_summary(curves: dict[str, list[dict]], targets: list[float]) -> list[dict]:
    """Interpolate every active renderer curve at each target RMSE and compute speed ratios."""
    present_keys = [k for k in RENDERER_ORDER if k in curves and curves[k]]
    for extra in curves:
        if extra not in present_keys and curves[extra]:
            present_keys.append(extra)

    summary: list[dict] = []
    for target in targets:
        interpolated: dict[str, dict] = {
            key: interpolate_curve_at_error(curves[key], target)
            for key in present_keys
        }
        arnold_raw_interp = interpolated.get("arnold_raw")
        arnold_oidn_interp = interpolated.get("arnold_oidn")

        entries: dict[str, dict] = {}
        for key in present_keys:
            item = dict(interpolated[key])
            is_denoised = key.endswith("_oidn") or "_oidn_" in key
            matched_base = (
                arnold_oidn_interp
                if (is_denoised and arnold_oidn_interp is not None)
                else arnold_raw_interp
            )
            matched_name = (
                "arnold_oidn"
                if (is_denoised and arnold_oidn_interp is not None)
                else ("arnold_raw" if arnold_raw_interp is not None else None)
            )
            item["speedup_vs_arnold_raw"] = compute_speedup(arnold_raw_interp, item)
            item["speedup_vs_arnold_matched"] = compute_speedup(matched_base, item)
            item["matched_baseline"] = matched_name
            entries[key] = item

        summary.append({
            "target_relative_rmse": float(target),
            "target_percent": round(float(target) * 100.0, 6),
            "renderers": entries,
        })
    return summary


# ---------------------------------------------------------------------------
# Console table formatting (pure Python)
# ---------------------------------------------------------------------------

def _fmt_time_cell(entry: dict) -> str:
    status = entry.get("status")
    if status in ("interpolated", "exact") and entry.get("seconds") is not None:
        return f"{entry['seconds']:.2f} s"
    if status == "below_min_samples" and entry.get("upper_bound_seconds") is not None:
        at = entry.get("at_aa")
        tag = f"AA {int(round(at))}" if at is not None else f"{int(round(entry['at_samples']))} spp"
        return f"<= {entry['upper_bound_seconds']:.2f} s (@{tag})"
    if status == "above_max_samples":
        best_err = entry.get("best_error")
        lb = entry.get("lower_bound_seconds")
        if lb is not None and best_err is not None:
            return f"> {lb:.2f} s (min {best_err * 100.0:.2f}%)"
        return "not reached"
    return "n/a"


def _fmt_samples_cell(entry: dict) -> str:
    status = entry.get("status")
    if status in ("interpolated", "exact") and entry.get("samples") is not None:
        if entry.get("aa") is not None:
            return f"AA {entry['aa']:.2f} ({entry['samples']:.1f} cam)"
        return f"{entry['samples']:.1f} spp"
    if status == "below_min_samples":
        if entry.get("at_aa") is not None:
            return f"<= AA {int(round(entry['at_aa']))}"
        return f"<= {int(round(entry['at_samples']))} spp"
    if status == "above_max_samples":
        if entry.get("best_aa") is not None:
            return f"> AA {int(round(entry['best_aa']))}"
        if entry.get("best_samples") is not None:
            return f"> {int(round(entry['best_samples']))} spp"
    return "n/a"


def _fmt_speedup_cell(speedup: dict | None) -> str:
    if not speedup:
        return "—"
    kind = speedup.get("kind")
    if kind == "exact" and speedup.get("ratio") is not None:
        return f"{speedup['ratio']:.2f}x"
    if kind == "lower_bound" and speedup.get("lower_bound_ratio") is not None:
        return f">= {speedup['lower_bound_ratio']:.2f}x"
    if kind == "both_below_min_samples" and speedup.get("at_min_samples_ratio") is not None:
        return f"~{speedup['at_min_samples_ratio']:.2f}x (@min)"
    return "—"


def _render_ascii_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def fmt_row(cells: list[str]) -> str:
        parts = []
        for idx, cell in enumerate(cells):
            if idx == 0:
                parts.append(cell.ljust(widths[idx]))
            else:
                parts.append(cell.rjust(widths[idx]))
        return "  ".join(parts)

    sep = "  ".join("-" * w for w in widths)
    return [fmt_row(headers), sep, *(fmt_row(r) for r in rows)]


def format_benchmark_report(report: dict) -> str:
    """Format the complete benchmark report (metadata, references, sweeps, equal-noise tables)."""
    lines: list[str] = []
    meta = report.get("metadata", {})
    settings = report.get("settings", {})
    timings = report.get("setup_timings", {})
    curves = report.get("curves", {})
    has_arnold = bool(settings.get("arnold")) or any(k.startswith("arnold_") for k in curves)

    if has_arnold:
        lines.append("=== Arnold (CPU) vs Moldavite (Cycles, Metal) Equal-Noise Benchmark ===")
    else:
        lines.append("=== Moldavite (Cycles, Metal) Equal-Noise Benchmark ===")
    if meta.get("scene"):
        lines.append(
            f"Scene: {meta['scene']}  |  Frame: {settings.get('frame')}  |  "
            f"Camera: {settings.get('camera')}  |  Resolution: {settings.get('width')}x{settings.get('height')}"
        )
    if meta.get("cpu_brand") or meta.get("cycles_device"):
        host_parts = [f"Host: {meta.get('cpu_brand', 'unknown')} ({meta.get('logical_cores', '?')} cores)"]
        if has_arnold or meta.get("kick_version"):
            host_parts.append(f"Arnold: {meta.get('kick_version', '?')} (CPU, default threads=0)")
        host_parts.append(f"Moldavite: {meta.get('cycles_device', 'METAL')}")
        lines.append("  |  ".join(host_parts))
    cm = settings.get("color_management", {})
    if cm:
        lines.append(
            f"Colour space: {cm.get('rendering_space', 'unknown')}  |  "
            f"Display/View: {cm.get('display', '?')} / {cm.get('view', '?')}"
        )
    arn_den = settings.get("arnold", {}).get("denoiser", {})
    sil_den = settings.get("silica", {}).get("denoiser", {})
    if arn_den or sil_den:
        den_parts = []
        if arn_den:
            den_parts.append(f"Arnold={arn_den.get('summary', 'none')}")
        if sil_den:
            den_parts.append(f"Moldavite={sil_den.get('summary', 'oidn')}")
        lines.append("Denoisers: " + "  |  ".join(den_parts))
    if timings:
        parts = []
        if timings.get("silica_usd_export_seconds") is not None:
            parts.append(f"Moldavite USD export={timings['silica_usd_export_seconds']:.2f}s")
        if timings.get("arnold_ass_export_seconds") is not None:
            parts.append(f"Arnold ASS export={timings['arnold_ass_export_seconds']:.2f}s")
        if timings.get("serve_startup_seconds") is not None:
            parts.append(f"Serve startup={timings['serve_startup_seconds']:.2f}s")
        if timings.get("raw_warmup_seconds") is not None:
            parts.append(f"Warm-up raw={timings['raw_warmup_seconds']:.2f}s (excluded)")
        if timings.get("oidn_warmup_seconds") is not None:
            parts.append(f"Warm-up OIDN={timings['oidn_warmup_seconds']:.2f}s (excluded)")
        if parts:
            lines.append("Setup / warm-up: " + ", ".join(parts))

    refs = report.get("references", {})
    agreement = refs.get("agreement", {})
    if agreement:
        lines.append("")
        lines.append("--- Reference Agreement (Moldavite vs Arnold) ---")
        sil_ref = refs.get("silica", {})
        arn_ref = refs.get("arnold", {})
        lines.append(
            f"Moldavite ref ({sil_ref.get('samples', '?')} spp, OIDN off): "
            f"{sil_ref.get('wall_seconds', 0.0):.2f} s  |  "
            f"Arnold ref (AA {arn_ref.get('aa', '?')}, denoiser off): "
            f"{arn_ref.get('wall_seconds', 0.0):.2f} s"
        )
        rmse_pct = (
            f"{agreement['relative_rmse'] * 100.0:.2f}%"
            if agreement.get("relative_rmse") is not None
            else "n/a"
        )
        unclipped_pct = (
            f"{agreement['relative_rmse_unclipped'] * 100.0:.2f}%"
            if agreement.get("relative_rmse_unclipped") is not None
            else "n/a"
        )
        luma_ratio = (
            f"{agreement['mean_luma_ratio_silica_over_arnold']:.4f}"
            if agreement.get("mean_luma_ratio_silica_over_arnold") is not None
            else "n/a"
        )
        lines.append(
            f"Difference: Rel RMSE={rmse_pct} (unclipped {unclipped_pct})  |  "
            f"Display SSIM={agreement.get('display_ssim', 0.0):.4f}  |  "
            f"Display MAE={agreement.get('display_mae_8bit', 0.0):.2f}/255  |  "
            f"Mean luma ratio (Moldavite/Arnold)={luma_ratio}"
        )

    curves = report.get("curves", {})
    if curves:
        lines.append("")
        lines.append("--- Measured Sample Sweeps (against each renderer's own reference) ---")
        sweep_rows: list[list[str]] = []
        present = [k for k in RENDERER_ORDER if k in curves] + [k for k in curves if k not in RENDERER_ORDER]
        for key in present:
            label = RENDERER_LABELS.get(key, key)
            for pt in curves[key]:
                samp = f"AA {pt['aa']}" if pt.get("aa") is not None else f"{int(pt['samples'])} spp"
                rmse_s = f"{pt['relative_rmse'] * 100.0:.2f}%" if pt.get("relative_rmse") is not None else "n/a"
                ssim_s = f"{pt['display_ssim']:.4f}" if pt.get("display_ssim") is not None else "n/a"
                inner = pt.get("path_trace_seconds")
                den = pt.get("denoise_seconds")
                if inner is not None:
                    detail = f"{inner:.2f}s" + (f" + {den:.2f}s den" if den else "")
                elif pt.get("kick_render_seconds") is not None:
                    detail = f"{pt['kick_render_seconds']:.2f}s kick"
                else:
                    detail = "—"
                sweep_rows.append([
                    label,
                    samp,
                    f"{pt['wall_seconds']:.2f} s",
                    detail,
                    rmse_s,
                    ssim_s,
                ])
        lines.extend(_render_ascii_table(
            ["Renderer", "Samples", "Wall Time", "Engine Phase", "Rel RMSE", "Display SSIM"],
            sweep_rows,
        ))

    equal_noise = report.get("equal_noise", [])
    for block in equal_noise:
        target_pct = block["target_relative_rmse"] * 100.0
        lines.append("")
        lines.append(f"--- Equal-Noise Comparison @ Target Rel RMSE = {target_pct:g}% ---")
        rows: list[list[str]] = []
        renderers = block.get("renderers", {})
        present = [k for k in RENDERER_ORDER if k in renderers] + [k for k in renderers if k not in RENDERER_ORDER]
        show_arnold_cols = any(k.startswith("arnold_") for k in present)
        for key in present:
            entry = renderers[key]
            ssim_cell = f"{entry['display_ssim']:.4f}" if entry.get("display_ssim") is not None else "—"
            row = [
                RENDERER_LABELS.get(key, key),
                _fmt_time_cell(entry),
                _fmt_samples_cell(entry),
                ssim_cell,
            ]
            if show_arnold_cols:
                row.extend([
                    _fmt_speedup_cell(entry.get("speedup_vs_arnold_raw")),
                    _fmt_speedup_cell(entry.get("speedup_vs_arnold_matched")),
                ])
            rows.append(row)
        headers = [
            "Renderer",
            "Time @ Target",
            "Implied Samples",
            "Est. SSIM",
        ]
        if show_arnold_cols:
            headers.extend(["vs Arnold (raw)", "vs Arnold (matched)"])
        lines.extend(_render_ascii_table(headers, rows))

    return "\n".join(lines)


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
        try:
            tmp.write(text)
            tmp.flush()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Persistent `silica-cycles-render --serve` client for warm measurements
# ---------------------------------------------------------------------------

def _cli_option(argv: list[str], flag: str, default: str = "") -> str:
    for idx, tok in enumerate(argv[:-1]):
        if tok == flag:
            return argv[idx + 1]
    return default


class CyclesServeClient:
    """Persistent `silica-cycles-render --serve` session matching CyclesPreviewSession."""

    def __init__(
        self,
        driver: Path,
        template_argv: list[str],
        *,
        env: dict[str, str],
        pass_fds: tuple[int, ...] = (),
        log_path: Path,
    ) -> None:
        device = _cli_option(template_argv, "--device", "METAL")
        threads = _cli_option(template_argv, "--threads", "0")
        ocio_config = _cli_option(template_argv, "--ocio-config", "")
        bvh = _cli_option(template_argv, "--bvh", "")

        cmd = [str(driver), "--serve", "--device", device, "--threads", threads]
        if ocio_config:
            cmd += ["--ocio-config", ocio_config]
        if bvh:
            cmd += ["--bvh", bvh]

        self._log_file = log_path.open("w", encoding="utf-8")
        t0 = time.perf_counter()
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log_file,
            text=True,
            bufsize=1,
            env=env,
            pass_fds=pass_fds,
        )
        self._next_id = 0
        self.ready_info = self._read_json_line()
        self.startup_seconds = time.perf_counter() - t0
        if not self.ready_info.get("ready"):
            self.close()
            raise RuntimeError(f"silica-cycles-render --serve failed to become ready: {self.ready_info}")

    def _read_json_line(self) -> dict:
        assert self._proc.stdout is not None
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError("silica-cycles-render --serve exited unexpectedly (check serve stderr log)")
        return json.loads(line)

    def render(self, request_argv: list[str]) -> tuple[float, dict]:
        assert self._proc.stdin is not None
        self._next_id += 1
        req_line = "\t".join(["render", str(self._next_id), *request_argv]) + "\n"
        t0 = time.perf_counter()
        self._proc.stdin.write(req_line)
        self._proc.stdin.flush()
        reply = self._read_json_line()
        wall = time.perf_counter() - t0
        if reply.get("status") != "ok":
            raise RuntimeError(f"silica-cycles-render --serve request failed: {reply}")
        return wall, reply

    def close(self) -> None:
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.write("quit\n")
                self._proc.stdin.flush()
                self._proc.stdin.close()
            except OSError:
                pass
        try:
            self._proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        self._log_file.close()

    def __enter__(self) -> "CyclesServeClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Live Maya / MtoA / Cycles benchmark runner (mayapy only)
# ---------------------------------------------------------------------------

def _sysctl_str(key: str) -> str | None:
    try:
        res = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=False)
    except OSError:
        return None
    val = res.stdout.strip()
    return val if res.returncode == 0 and val else None


def collect_host_metadata(kick_meta: dict, cmds) -> dict:
    mem_bytes = _sysctl_str("hw.memsize")
    cores = _sysctl_str("hw.ncpu")
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "macos_version": platform.mac_ver()[0] or None,
        "cpu_brand": _sysctl_str("machdep.cpu.brand_string") or platform.processor(),
        "logical_cores": int(cores) if cores and cores.isdigit() else os.cpu_count(),
        "memory_gb": round(int(mem_bytes) / (1024 ** 3), 2) if mem_bytes and mem_bytes.isdigit() else None,
        "maya_version": cmds.about(version=True),
        **kick_meta,
    }


def probe_kick_oidn(kick: Path) -> tuple[bool, set[str] | None, str]:
    """Check whether `kick` provides `imager_denoiser_oidn` and return its parameter set."""
    try:
        res = subprocess.run(
            [str(kick), "-info", "imager_denoiser_oidn"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return False, None, f"failed to execute kick -info: {exc}"
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    params = parse_kick_node_params(combined)
    if res.returncode != 0 or params is None:
        return False, None, "imager_denoiser_oidn not reported by kick -info"
    return True, params, "imager_denoiser_oidn available in kick"


def find_maya_workspace_for_scene(scene_path: Path) -> Path | None:
    """Locate an enclosing or sibling Maya project directory containing workspace.mel."""
    scene_dir = scene_path.parent
    candidates = (
        scene_dir,
        scene_dir.parent,
        scene_dir.parent / "maya",
    )
    for candidate in candidates:
        if (candidate / "workspace.mel").is_file():
            return candidate
    return None


def _resolve_motion_blur(cmds, silica_existed: bool, mode: str) -> tuple[bool, float]:
    """Determine (enabled, shutter_frames) so Moldavite and Arnold render the exact same shutter."""
    shutter = 0.5
    if silica_existed and cmds.objExists("silicaGlobals.motionBlurShutter"):
        shutter = float(cmds.getAttr("silicaGlobals.motionBlurShutter") or 0.5)
    elif cmds.objExists("defaultArnoldRenderOptions.motion_frames"):
        shutter = float(cmds.getAttr("defaultArnoldRenderOptions.motion_frames") or 0.5)

    if mode == "on":
        return True, max(0.0, shutter) if shutter > 0.0 else 0.5
    if mode == "off":
        return False, shutter

    if silica_existed and cmds.objExists("silicaGlobals.enableMotionBlur"):
        enabled = bool(cmds.getAttr("silicaGlobals.enableMotionBlur"))
    elif cmds.objExists("defaultArnoldRenderOptions.motion_blur_enable"):
        enabled = bool(cmds.getAttr("defaultArnoldRenderOptions.motion_blur_enable"))
    else:
        enabled = False
    return enabled and shutter > 0.0, shutter


def _override_oidn_guides(cmd: list[str], guides_mode: str) -> list[str]:
    if guides_mode == "scene":
        return cmd
    updated = list(cmd)
    for idx, tok in enumerate(updated[:-1]):
        if tok == "--denoise-guides":
            updated[idx + 1] = guides_mode
            return updated
    return updated


def _run_cold_cycles(
    cmd: list[str],
    *,
    stats_path: Path,
    out_exr: Path,
    env: dict[str, str],
    pass_fds: tuple[int, ...],
) -> tuple[float, dict]:
    full_cmd = [*cmd, "--stats", str(stats_path)]
    out_exr.unlink(missing_ok=True)
    stats_path.unlink(missing_ok=True)
    t0 = time.perf_counter()
    res = subprocess.run(full_cmd, env=env, capture_output=True, text=True, pass_fds=pass_fds)
    wall = time.perf_counter() - t0
    if res.returncode != 0 or not (out_exr.is_file() and out_exr.stat().st_size > 0):
        detail = (res.stderr.strip() or res.stdout.strip())[-1500:]
        raise RuntimeError(f"silica-cycles-render failed (exit {res.returncode}): {detail}")
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
    return wall, stats


def _run_timed_kick(
    arnold_reference,
    kick: Path,
    ass: Path,
    output: Path,
    width: int,
    height: int,
    aa: int,
    *,
    clear_ocio: bool,
) -> tuple[float, float | None]:
    """Render an ASS at camera AA `aa` with licence check, timing only the successful kick run."""
    output.unlink(missing_ok=True)
    log_path = output.with_suffix(".kick.log")
    cmd = [
        str(kick), "-dw", "-dp", "-i", str(ass), "-o", str(output),
        "-r", str(width), str(height), "-as", str(aa), "-v", "2",
    ]
    env = {k: v for k, v in os.environ.items() if k != "OCIO"} if clear_ocio else None

    t0 = time.perf_counter()
    returncode, unlicensed = arnold_reference._kick(cmd, log_path, output.parent, env=env)
    wall = time.perf_counter() - t0
    if unlicensed is not None:
        first_log = log_path.with_name(log_path.stem + ".licence-retry" + log_path.suffix)
        log_path.replace(first_log)
        print(
            f"[bench] Arnold licence/watermark hiccup ({unlicensed}); retrying in "
            f"{arnold_reference.LICENCE_RETRY_PAUSE_SEC:g}s...",
            flush=True,
        )
        time.sleep(arnold_reference.LICENCE_RETRY_PAUSE_SEC)
        t0 = time.perf_counter()
        returncode, unlicensed = arnold_reference._kick(cmd, log_path, output.parent, env=env)
        wall = time.perf_counter() - t0
    if unlicensed is not None:
        raise RuntimeError(f"Arnold watermark/licence check failed: {unlicensed} (see {log_path})")
    if returncode != 0 or not (output.is_file() and output.stat().st_size > 0):
        raise RuntimeError(f"kick exited with status {returncode} (see {log_path})")

    kick_internal = parse_kick_render_seconds(log_path.read_text(encoding="utf-8", errors="replace"))
    return wall, kick_internal


def run_benchmark(args: argparse.Namespace) -> dict:
    skip_arnold = bool(getattr(args, "skip_arnold", False))
    scene_path = args.scene.expanduser().resolve(strict=True)
    if scene_path.suffix.lower() not in (".ma", ".mb") or not scene_path.is_file():
        raise ValueError(f"Expected an existing Maya .ma or .mb scene, got {scene_path}")
    kick_path = args.kick.expanduser().resolve()
    if not skip_arnold and not kick_path.is_file():
        raise FileNotFoundError(f"Arnold kick binary not found at {kick_path}")

    for path in (MAYA_SCRIPTS, TESTS_DIR):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    import maya.standalone
    maya.standalone.initialize(name="python")
    from maya import cmds

    import arnold_reference
    import cycles_render
    from maya_usd_lights import is_silica_dome, read_maya_light
    import silica_maya as silica
    import silica_pipeline as pipeline

    # Load MtoA before opening the scene so Arnold plugin node types resolve cleanly.
    if not skip_arnold:
        cmds.loadPlugin("mtoa", quiet=True)
    # Moldavite is used as Python modules (silica_maya, cycles_render), as the other verify scripts do.

    output_json = (
        args.output.expanduser().resolve()
        if args.output is not None
        else (
            args.keep_dir.expanduser().resolve() / "bench_arnold_vs_silica.json"
            if args.keep_dir is not None
            else Path.cwd() / "bench_arnold_vs_silica.json"
        )
    )

    with ExitStack() as stack:
        if args.keep_dir is not None:
            work_dir = args.keep_dir.expanduser().resolve()
            work_dir.mkdir(parents=True, exist_ok=True)
        else:
            work_dir = Path(stack.enter_context(TemporaryDirectory(prefix="silica_bench_arnold_")))

        maya_ws = find_maya_workspace_for_scene(scene_path)
        if maya_ws is None:
            maya_ws = work_dir / "maya_workspace"
            maya_ws.mkdir(parents=True, exist_ok=True)
        cmds.file(prompt=False)
        cmds.workspace(str(maya_ws), openWorkspace=True)

        print(f"[bench] Opening scene {scene_path} ...", flush=True)
        try:
            cmds.file(str(scene_path), open=True, force=True, executeScriptNodes=False)
        except RuntimeError:
            opened = cmds.file(q=True, sceneName=True)
            if not opened or Path(opened).resolve() != scene_path:
                raise
        cmds.workspace(str(maya_ws), openWorkspace=True)

        if args.frame is not None:
            cmds.currentTime(args.frame, edit=True)
        frame = float(cmds.currentTime(q=True))

        silica_existed = bool(cmds.objExists("silicaGlobals"))
        g_node = silica.ensure_globals_node()
        silica.set_render_engine("cycles")

        mb_enabled, mb_shutter = _resolve_motion_blur(cmds, silica_existed, args.motion_blur)
        cmds.setAttr(f"{g_node}.enableMotionBlur", mb_enabled)
        cmds.setAttr(f"{g_node}.motionBlurShutter", mb_shutter)
        cmds.setAttr(f"{g_node}.renderTimeLimitSeconds", 0)
        cmds.setAttr(f"{g_node}.adaptiveSampling", False)

        scene_w = int(cmds.getAttr("defaultResolution.width"))
        scene_h = int(cmds.getAttr("defaultResolution.height"))
        width, height = resolve_dimensions(scene_w, scene_h, args.width, args.height)

        camera = silica.resolve_render_camera(args.camera)
        cam_matches = cmds.ls(camera, long=True) or []
        if len(cam_matches) != 1:
            raise ValueError(f"Expected one camera for {camera!r}, found {len(cam_matches)}")
        camera_node = cam_matches[0]
        cam_shapes = (
            [camera_node]
            if cmds.nodeType(camera_node) == "camera"
            else (cmds.listRelatives(camera_node, shapes=True, type="camera", fullPath=True) or [])
        )
        if len(cam_shapes) != 1:
            raise ValueError(f"Expected one camera shape under {camera_node}, found {len(cam_shapes)}")
        camera_shape = cam_shapes[0]
        camera_transform = (
            (cmds.listRelatives(camera_shape, parent=True, fullPath=True) or [camera_shape])[0]
        )

        # 1. Export Moldavite USD stage FIRST before any Arnold dome node conversion touches the scene.
        silica_dir = work_dir / "silica"
        silica_dir.mkdir(parents=True, exist_ok=True)
        usd_path = silica_dir / "scene.cycles.usd"
        ref_exr_placeholder = silica_dir / "silica_ref.exr"

        print(f"[bench] Exporting Moldavite USD stage ({width}x{height}, frame {frame:g}) ...", flush=True)
        t_export_sil = time.perf_counter()
        _, cycles_env, meta = cycles_render.prepare_cycles_job(
            output_exr=str(ref_exr_placeholder),
            width=width,
            height=height,
            spp=args.silica_ref_spp,
            camera=camera_transform,
            denoise_png=False,
            export_aovs=False,
            export_light_groups=False,
            exec_mode="metal",
            keep_usd=True,
            keep_exr=True,
            image_format="exr",
            adaptive=False,
            usd_path=usd_path,
            enable_motion_blur=mb_enabled,
        )
        silica_export_seconds = time.perf_counter() - t_export_sil

        texture_lease = meta.get("texture_lease")
        if texture_lease is not None:
            stack.callback(texture_lease.close)
        texture_fds = texture_lease.fds() if texture_lease is not None else ()

        install = cycles_render.CyclesInstall.at(meta["cycles"]["root"])
        oiiotool = pipeline.find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
        cfg = silica.read_render_settings()
        bounces = cycles_render.integrator_settings({**cfg, "adaptive": False})

        cm_enabled = bool(cmds.colorManagementPrefs(q=True, cmEnabled=True))
        scene_rendering_space = (
            cmds.colorManagementPrefs(q=True, renderingSpaceName=True) if cm_enabled else "raw"
        )
        ocio_fallback = bool(meta["cycles"].get("warnings", {}).get("color management"))
        keep_arnold_space = cm_enabled and not ocio_fallback

        display_kwargs = {
            k: meta[k]
            for k in (
                "rendering_space",
                "render_ocio_config",
                "maya_display",
                "maya_view",
            )
            if k in meta
        }

        def to_display_float(rgb: np.ndarray) -> np.ndarray:
            rgb8 = pipeline.display_rgb8_np(
                np.asarray(rgb, dtype=np.float32),
                tonemap=meta.get("tonemap", cfg.get("tonemap", "aces")),
                exposure=float(meta.get("exposure", cfg.get("exposure", 1.0))),
                gamma=float(cfg.get("gamma", 2.2)),
                postfx=None,
                **display_kwargs,
            )
            return rgb8.astype(np.float64) / 255.0

        # 2. Prepare and export Arnold ASS with matched settings, bounce depths, shutter, and domes.
        arnold_dir: Path | None = None
        raw_ass: Path | None = None
        oidn_ass: Path | None = None
        arnold_export_seconds: float | None = None
        arnold_denoiser_info: dict | None = None
        arnold_secondary_samples: dict[str, int] = {}
        converted_domes: list = []
        light_links: int | None = None
        shadow_links: int | None = None
        kick_meta: dict = {}

        if not skip_arnold:
            import mtoa.core

            arnold_dir = work_dir / "arnold"
            arnold_dir.mkdir(parents=True, exist_ok=True)

            mtoa.core.createOptions()
            arnold_reference.disable_autotx(cmds)
            cmds.setAttr("defaultArnoldRenderOptions.abortOnLicenseFail", True)
            cmds.setAttr("defaultArnoldRenderOptions.lowLightThreshold", 0.0)
            cmds.setAttr("defaultArnoldRenderOptions.enable_adaptive_sampling", False)
            if cmds.objExists("defaultArnoldRenderOptions.ignore_imagers"):
                cmds.setAttr("defaultArnoldRenderOptions.ignore_imagers", False)
            if cmds.objExists("defaultArnoldRenderOptions.renderDevice"):
                cmds.setAttr("defaultArnoldRenderOptions.renderDevice", 0)  # CPU
            if cmds.objExists("defaultArnoldRenderOptions.threads_autodetect"):
                cmds.setAttr("defaultArnoldRenderOptions.threads_autodetect", True)
            if cmds.objExists("defaultArnoldRenderOptions.threads"):
                cmds.setAttr("defaultArnoldRenderOptions.threads", 0)

            for attr, depth in (
                ("GIDiffuseDepth", bounces["max_diffuse_bounce"]),
                ("GISpecularDepth", bounces["max_glossy_bounce"]),
                ("GITransmissionDepth", bounces["max_transmission_bounce"]),
                ("GITotalDepth", bounces["max_bounce"]),
            ):
                cmds.setAttr(f"defaultArnoldRenderOptions.{attr}", int(depth))

            for attr, val in (
                ("motion_blur_enable", mb_enabled),
                ("mb_objects_enable", mb_enabled),
                ("mb_object_deform_enable", mb_enabled),
                ("mb_camera_enable", mb_enabled),
                ("motion_steps", 3),
                ("range_type", 1),  # Center On Frame (matches Moldavite's -shutter/2 offset)
                ("motion_frames", float(mb_shutter)),
            ):
                if cmds.objExists(f"defaultArnoldRenderOptions.{attr}"):
                    cmds.setAttr(f"defaultArnoldRenderOptions.{attr}", val)

            # Disable custom user AOVs so Arnold renders beauty only, matching Moldavite's export_aovs=False.
            for aov_node in cmds.ls(type="aiAOV") or []:
                if cmds.objExists(f"{aov_node}.enabled"):
                    cmds.setAttr(f"{aov_node}.enabled", False)

            cmds.setAttr("defaultResolution.width", width)
            cmds.setAttr("defaultResolution.height", height)
            pixel_aspect = float(cmds.getAttr("defaultResolution.pixelAspect") or 1.0)
            cmds.setAttr("defaultResolution.deviceAspectRatio", (width / height) * pixel_aspect)
            cmds.setAttr("defaultArnoldDriver.aiTranslator", "exr", type="string")
            if cmds.objExists("defaultArnoldDriver.colorManagement"):
                cmds.setAttr("defaultArnoldDriver.colorManagement", 2)  # scene-linear EXR

            for shape in cmds.ls(type="ambientLight", long=True) or []:
                attrs = read_maya_light(cmds, shape, "ambientLight")
                if attrs.get("texture_node") and is_silica_dome("ambientLight", attrs):
                    converted_domes.append(
                        arnold_reference.replace_with_arnold_dome(
                            cmds,
                            shape,
                            camera_enabled=cfg["lights_visible_in_camera"] and not cfg["transparent_background"],
                        )
                    )

            light_links = (
                int(cmds.getAttr("defaultArnoldRenderOptions.lightLinking"))
                if cmds.objExists("defaultArnoldRenderOptions.lightLinking")
                else 1
            )
            shadow_links = (
                int(cmds.getAttr("defaultArnoldRenderOptions.shadowLinking"))
                if cmds.objExists("defaultArnoldRenderOptions.shadowLinking")
                else 2
            )

            base_ass = arnold_dir / "scene_exported.ass"
            print("[bench] Exporting Arnold ASS via MtoA ...", flush=True)
            t_export_arn = time.perf_counter()
            if keep_arnold_space:
                expected_space = cmds.colorManagementPrefs(q=True, renderingSpaceName=True)
                cmds.arnoldExportAss(
                    f=str(base_ass),
                    cam=camera_shape,
                    mask=arnold_reference.EXPORT_MASK,
                    asciiAss=True,
                    lightLinks=light_links,
                    shadowLinks=shadow_links,
                )
            else:
                prev_space = arnold_reference.use_reference_rendering_space(cmds) if cm_enabled else None
                try:
                    cmds.arnoldExportAss(
                        f=str(base_ass),
                        cam=camera_shape,
                        mask=arnold_reference.EXPORT_MASK,
                        asciiAss=True,
                        lightLinks=light_links,
                        shadowLinks=shadow_links,
                    )
                finally:
                    if prev_space is not None:
                        cmds.colorManagementPrefs(edit=True, renderingSpaceName=prev_space)
                expected_space = arnold_reference.REFERENCE_RENDERING_SPACE if cm_enabled else None
            arnold_export_seconds = time.perf_counter() - t_export_arn

            exported_ass_text = base_ass.read_text(encoding="utf-8", errors="surrogateescape")
            if expected_space is not None:
                arnold_reference.check_ass_color_manager(exported_ass_text, expected_space)

            raw_ass = arnold_dir / "arnold_raw.ass"
            raw_ass.write_text(prepare_raw_ass_text(exported_ass_text), encoding="utf-8", errors="surrogateescape")

            # Check MtoA / kick denoiser availability.
            mtoa_has_denoiser_node = bool(cmds.objExists("defaultArnoldDenoiser"))
            mtoa_denoiser_type = cmds.nodeType("defaultArnoldDenoiser") if mtoa_has_denoiser_node else None
            oidn_supported, oidn_params, oidn_probe_note = (
                probe_kick_oidn(kick_path)
                if args.arnold_denoise != "off"
                else (False, None, "disabled via --arnold-denoise off")
            )
            arnold_denoiser_info = {
                "requested": args.arnold_denoise,
                "mtoa_default_node_present": mtoa_has_denoiser_node,
                "mtoa_default_node_type": mtoa_denoiser_type,
                "kick_imager_denoiser_oidn_available": oidn_supported,
                "kick_imager_params": sorted(oidn_params) if oidn_params else None,
                "used": False,
                "node": None,
                "summary": "off",
                "note": oidn_probe_note,
            }
            if args.arnold_denoise != "off" and oidn_supported:
                oidn_ass = arnold_dir / "arnold_oidn.ass"
                oidn_ass.write_text(
                    prepare_oidn_ass_text(exported_ass_text, supported_params=oidn_params),
                    encoding="utf-8",
                    errors="surrogateescape",
                )

            kick_meta = arnold_reference.refresh_metadata(
                Path(__file__).stem, kick_path, cmds, datetime.now().strftime("%Y-%m-%d")
            )

            for attr in (
                "GIDiffuseSamples",
                "GISpecularSamples",
                "GITransmissionSamples",
                "GISssSamples",
                "GIVolumeSamples",
            ):
                plug = f"defaultArnoldRenderOptions.{attr}"
                if cmds.objExists(plug):
                    arnold_secondary_samples[attr] = int(cmds.getAttr(plug))

        # 3. Render high-sample references.
        print(f"[bench] Rendering Moldavite reference ({args.silica_ref_spp} spp, OIDN off, Metal) ...", flush=True)
        sil_ref_exr = silica_dir / f"ref_{args.silica_ref_spp}spp.exr"
        sil_ref_stats_path = silica_dir / f"ref_{args.silica_ref_spp}spp.stats.json"
        sil_ref_cmd = cycles_render.command_for(meta, exr=sil_ref_exr, spp=args.silica_ref_spp, adaptive=False)
        sil_ref_wall, sil_ref_stats = _run_cold_cycles(
            sil_ref_cmd,
            stats_path=sil_ref_stats_path,
            out_exr=sil_ref_exr,
            env=cycles_env,
            pass_fds=texture_fds,
        )
        sil_ref_rgb = pipeline.read_exr_pixels(sil_ref_exr, oiiotool)
        sil_ref_disp = to_display_float(sil_ref_rgb)

        arn_ref_wall: float | None = None
        arn_ref_kick_sec: float | None = None
        agreement: dict | None = None

        curves: dict[str, list[dict]] = {
            "silica_raw_cold": [],
            "silica_raw_warm": [],
            "silica_oidn_cold": [],
            "silica_oidn_warm": [],
        }

        if not skip_arnold:
            assert arnold_dir is not None and raw_ass is not None and arnold_denoiser_info is not None
            curves = {"arnold_raw": [], **curves}

            print(f"[bench] Rendering Arnold reference (AA {args.arnold_ref_aa}, denoiser off, CPU) ...", flush=True)
            arn_ref_exr = arnold_dir / f"ref_aa{args.arnold_ref_aa}.exr"
            arn_ref_wall, arn_ref_kick_sec = _run_timed_kick(
                arnold_reference,
                kick_path,
                raw_ass,
                arn_ref_exr,
                width,
                height,
                args.arnold_ref_aa,
                clear_ocio=keep_arnold_space,
            )
            arn_ref_rgb = pipeline.read_exr_pixels(arn_ref_exr, oiiotool)
            arn_ref_disp = to_display_float(arn_ref_rgb)

            agreement = compare_references(sil_ref_rgb, arn_ref_rgb, display_fn=to_display_float)

            # 4. Arnold raw sweep (and Arnold + MtoA OIDN sweep if available).
            raw_aa_first_rgb: np.ndarray | None = None
            for aa in args.arnold_aa_list:
                print(f"[bench] Arnold raw AA {aa} ...", flush=True)
                exr = arnold_dir / f"raw_aa{aa}.exr"
                wall, kick_sec = _run_timed_kick(
                    arnold_reference,
                    kick_path,
                    raw_ass,
                    exr,
                    width,
                    height,
                    aa,
                    clear_ocio=keep_arnold_space,
                )
                rgb = pipeline.read_exr_pixels(exr, oiiotool)
                if raw_aa_first_rgb is None:
                    raw_aa_first_rgb = rgb
                metrics = evaluate_against_reference(
                    rgb, arn_ref_rgb, display_fn=to_display_float, ref_display=arn_ref_disp
                )
                curves["arnold_raw"].append({
                    "aa": aa,
                    "samples": aa * aa,
                    "wall_seconds": wall,
                    "kick_render_seconds": kick_sec,
                    **metrics,
                })

            if oidn_ass is not None:
                oidn_points: list[dict] = []
                oidn_ok = True
                for idx, aa in enumerate(args.arnold_aa_list):
                    print(f"[bench] Arnold + imager_denoiser_oidn AA {aa} ...", flush=True)
                    exr = arnold_dir / f"oidn_aa{aa}.exr"
                    try:
                        wall, kick_sec = _run_timed_kick(
                            arnold_reference,
                            kick_path,
                            oidn_ass,
                            exr,
                            width,
                            height,
                            aa,
                            clear_ocio=keep_arnold_space,
                        )
                    except RuntimeError as exc:
                        oidn_ok = False
                        arnold_denoiser_info["note"] = f"imager_denoiser_oidn failed during kick: {exc}"
                        if args.arnold_denoise == "oidn":
                            raise
                        print(f"[bench] Warning: {arnold_denoiser_info['note']}", flush=True)
                        break

                    rgb = pipeline.read_exr_pixels(exr, oiiotool)
                    if idx == 0 and raw_aa_first_rgb is not None:
                        max_diff = float(np.max(np.abs(rgb.astype(np.float64) - raw_aa_first_rgb.astype(np.float64))))
                        arnold_denoiser_info["first_aa_max_abs_diff_vs_raw"] = max_diff
                        if max_diff <= 1e-6:
                            oidn_ok = False
                            arnold_denoiser_info["note"] = (
                                "imager_denoiser_oidn left beauty RGBA unchanged (max diff <= 1e-6); excluded"
                            )
                            if args.arnold_denoise == "oidn":
                                raise RuntimeError(arnold_denoiser_info["note"])
                            print(f"[bench] Warning: {arnold_denoiser_info['note']}", flush=True)
                            break

                    metrics = evaluate_against_reference(
                        rgb, arn_ref_rgb, display_fn=to_display_float, ref_display=arn_ref_disp
                    )
                    oidn_points.append({
                        "aa": aa,
                        "samples": aa * aa,
                        "wall_seconds": wall,
                        "kick_render_seconds": kick_sec,
                        **metrics,
                    })

                if oidn_ok and oidn_points:
                    curves["arnold_oidn"] = oidn_points
                    arnold_denoiser_info.update(
                        used=True,
                        node="imager_denoiser_oidn (defaultArnoldDenoiser)",
                        summary="imager_denoiser_oidn (colour-only beauty HDR)",
                    )

        # 5. Moldavite cold sweeps (fresh process per render, raw and OIDN).
        effective_guides = (
            args.oidn_guides
            if args.oidn_guides != "scene"
            else ("albedo-normal" if cycles_render.denoise_guided(cfg, meta["aov_paths"]) else "none")
        )

        for spp in args.silica_samples_list:
            print(f"[bench] Moldavite raw cold {spp} spp ...", flush=True)
            exr = silica_dir / f"raw_cold_{spp}spp.exr"
            stats_path = silica_dir / f"raw_cold_{spp}spp.stats.json"
            cmd = cycles_render.command_for(meta, exr=exr, spp=spp, adaptive=False)
            wall, stats = _run_cold_cycles(
                cmd, stats_path=stats_path, out_exr=exr, env=cycles_env, pass_fds=texture_fds
            )
            rgb = pipeline.read_exr_pixels(exr, oiiotool)
            metrics = evaluate_against_reference(
                rgb, sil_ref_rgb, display_fn=to_display_float, ref_display=sil_ref_disp
            )
            phases = stats.get("phases", {})
            curves["silica_raw_cold"].append({
                "samples": spp,
                "wall_seconds": wall,
                "driver_render_seconds": stats.get("seconds"),
                "path_trace_seconds": phases.get("path_trace"),
                "denoise_seconds": phases.get("denoise"),
                "phases": phases,
                **metrics,
            })

        for spp in args.silica_samples_list:
            print(f"[bench] Moldavite OIDN cold {spp} spp ...", flush=True)
            base_exr = silica_dir / f"oidn_cold_{spp}spp.exr"
            den_exr = pipeline.denoised_exr_path(base_exr)
            stats_path = silica_dir / f"oidn_cold_{spp}spp.stats.json"
            cmd = _override_oidn_guides(
                cycles_render.command_for(meta, exr=base_exr, spp=spp, adaptive=False, denoiser="oidn"),
                args.oidn_guides,
            )
            den_exr.unlink(missing_ok=True)
            wall, stats = _run_cold_cycles(
                cmd, stats_path=stats_path, out_exr=den_exr, env=cycles_env, pass_fds=texture_fds
            )
            rgb = pipeline.read_exr_pixels(den_exr, oiiotool)
            metrics = evaluate_against_reference(
                rgb, sil_ref_rgb, display_fn=to_display_float, ref_display=sil_ref_disp
            )
            phases = stats.get("phases", {})
            curves["silica_oidn_cold"].append({
                "samples": spp,
                "wall_seconds": wall,
                "driver_render_seconds": stats.get("seconds"),
                "path_trace_seconds": phases.get("path_trace"),
                "denoise_seconds": phases.get("denoise"),
                "phases": phases,
                **metrics,
            })

        # 6. Moldavite warm sweeps (`silica-cycles-render --serve`, warm-up excluded & reported).
        template_cmd = cycles_render.command_for(
            meta, exr=silica_dir / "serve_template.exr", spp=args.warmup_spp, adaptive=False
        )
        print("[bench] Starting silica-cycles-render --serve for warm measurements ...", flush=True)
        with CyclesServeClient(
            install.driver,
            template_cmd[1:],
            env=cycles_env,
            pass_fds=texture_fds,
            log_path=silica_dir / "serve.stderr.log",
        ) as serve:
            serve_startup_seconds = serve.startup_seconds
            ready_info = serve.ready_info

            # Warm-up for raw Metal path tracing (loads stage, builds BVH, warms Metal kernels).
            print(f"[bench] Moldavite warm-up (raw, {args.warmup_spp} spp, excluded from warm curve) ...", flush=True)
            warm_raw_init_exr = silica_dir / f"warmup_raw_{args.warmup_spp}spp.exr"
            warm_raw_cmd = cycles_render.command_for(meta, exr=warm_raw_init_exr, spp=args.warmup_spp, adaptive=False)
            raw_warmup_seconds, raw_warmup_reply = serve.render(warm_raw_cmd[1:])

            for spp in args.silica_samples_list:
                print(f"[bench] Moldavite raw warm {spp} spp ...", flush=True)
                exr = silica_dir / f"raw_warm_{spp}spp.exr"
                exr.unlink(missing_ok=True)
                cmd = cycles_render.command_for(meta, exr=exr, spp=spp, adaptive=False)
                wall, reply = serve.render(cmd[1:])
                rgb = pipeline.read_exr_pixels(exr, oiiotool)
                metrics = evaluate_against_reference(
                    rgb, sil_ref_rgb, display_fn=to_display_float, ref_display=sil_ref_disp
                )
                phases = reply.get("seconds", {})
                curves["silica_raw_warm"].append({
                    "samples": spp,
                    "wall_seconds": wall,
                    "driver_render_seconds": phases.get("render"),
                    "path_trace_seconds": phases.get("path_trace"),
                    "denoise_seconds": phases.get("denoise"),
                    "phases": phases,
                    **metrics,
                })

            # Warm-up for OIDN on Metal (initializes OIDN filter & denoiser buffers for frame size).
            print(f"[bench] Moldavite warm-up (OIDN, {args.warmup_spp} spp, excluded from warm curve) ...", flush=True)
            warm_oidn_init_base = silica_dir / f"warmup_oidn_{args.warmup_spp}spp.exr"
            warm_oidn_cmd = _override_oidn_guides(
                cycles_render.command_for(
                    meta, exr=warm_oidn_init_base, spp=args.warmup_spp, adaptive=False, denoiser="oidn"
                ),
                args.oidn_guides,
            )
            oidn_warmup_seconds, oidn_warmup_reply = serve.render(warm_oidn_cmd[1:])

            for spp in args.silica_samples_list:
                print(f"[bench] Moldavite OIDN warm {spp} spp ...", flush=True)
                base_exr = silica_dir / f"oidn_warm_{spp}spp.exr"
                den_exr = pipeline.denoised_exr_path(base_exr)
                base_exr.unlink(missing_ok=True)
                den_exr.unlink(missing_ok=True)
                cmd = _override_oidn_guides(
                    cycles_render.command_for(meta, exr=base_exr, spp=spp, adaptive=False, denoiser="oidn"),
                    args.oidn_guides,
                )
                wall, reply = serve.render(cmd[1:])
                rgb = pipeline.read_exr_pixels(den_exr, oiiotool)
                metrics = evaluate_against_reference(
                    rgb, sil_ref_rgb, display_fn=to_display_float, ref_display=sil_ref_disp
                )
                phases = reply.get("seconds", {})
                curves["silica_oidn_warm"].append({
                    "samples": spp,
                    "wall_seconds": wall,
                    "driver_render_seconds": phases.get("render"),
                    "path_trace_seconds": phases.get("path_trace"),
                    "denoise_seconds": phases.get("denoise"),
                    "phases": phases,
                    **metrics,
                })

        equal_noise = build_equal_noise_summary(curves, args.target_errors)
        host_meta = collect_host_metadata(kick_meta, cmds)
        host_meta.update(
            scene=str(scene_path),
            cycles_device=ready_info.get("device") or sil_ref_stats.get("device") or "METAL",
            cycles_root=str(install.root),
            kept_artifacts_dir=str(work_dir) if args.keep_dir is not None else None,
        )

        shutter_offset, effective_shutter = cycles_render.motion_window(
            {**cfg, "enable_motion_blur": mb_enabled, "motion_blur_shutter": mb_shutter}
        )
        silica_denoiser_summary = (
            f"Cycles OIDN (quality={cfg.get('oidn_quality', 'high')}, "
            f"device={cfg.get('oidn_device', 'auto')}, guides={effective_guides})"
        )

        settings_dict: dict = {
            "frame": frame,
            "camera": camera_transform,
            "camera_shape": camera_shape,
            "scene_resolution": [scene_w, scene_h],
            "width": width,
            "height": height,
            "rmse_clip_percentile": 99.9,
            "target_relative_rmse": list(args.target_errors),
            "color_management": {
                "cm_enabled": cm_enabled,
                "scene_rendering_space": scene_rendering_space,
                "rendering_space": (
                    arnold_reference.REFERENCE_RENDERING_SPACE
                    if ocio_fallback
                    else scene_rendering_space
                ),
                "ocio_config": meta.get("render_ocio_config") or None,
                "cycles_ocio_config": meta["cycles"]["settings"].get("cycles_ocio_config"),
                "ocio_fallback_rec709": ocio_fallback,
                "display": meta.get("maya_display") or "sRGB",
                "view": meta.get("maya_view") or meta.get("tonemap", cfg.get("tonemap", "aces")),
                "tonemap": meta.get("tonemap", cfg.get("tonemap", "aces")),
                "exposure_gain": float(meta.get("exposure", cfg.get("exposure", 1.0))),
                "gamma": float(cfg.get("gamma", 2.2)),
                "cycles_scene_linear_interop_id": ready_info.get("scene_linear_interop_id"),
            },
            "bounces_matched": {
                "diffuse": bounces["max_diffuse_bounce"],
                "specular_glossy": bounces["max_glossy_bounce"],
                "transmission": bounces["max_transmission_bounce"],
                "total": bounces["max_bounce"],
            },
            "motion_blur": {
                "policy": args.motion_blur,
                "enabled": mb_enabled,
                "shutter_frames": effective_shutter,
                "shutter_offset": shutter_offset,
                "motion_steps": 3 if mb_enabled else 1,
            },
        }
        if not skip_arnold:
            settings_dict["motion_blur"]["arnold_range_type"] = "center_on_frame" if mb_enabled else "off"
            settings_dict["linking"] = {
                "light_links": light_links,
                "shadow_links": shadow_links,
            }
            settings_dict["arnold"] = {
                "kick": str(kick_path),
                "device": "CPU",
                "threads": 0,
                "threads_note": "left at Arnold default (0 = all CPU cores)",
                "adaptive_sampling": False,
                "autotx": False,
                "use_existing_tiled_textures": False,
                "low_light_threshold": 0.0,
                "reference_aa": args.arnold_ref_aa,
                "sweep_aa": list(args.arnold_aa_list),
                "secondary_samples": arnold_secondary_samples,
                "silica_domes_converted_to_aiSkyDomeLight": len(converted_domes),
                "denoiser": arnold_denoiser_info,
            }
        settings_dict["silica"] = {
            "driver": str(install.driver),
            "export_path": "cycles_render.prepare_cycles_job (Moldavite MayaUSD stage)",
            "device": "METAL",
            "adaptive_sampling": False,
            "time_limit_seconds": 0.0,
            "sample_clamping": bounces["clamp"],
            "pixel_filter_type": cfg.get("pixel_filter_type", "blackman_harris"),
            "pixel_filter_width": float(cfg.get("pixel_filter_width", 1.5)),
            "sampling_seed": meta["cycles"]["settings"].get("sampling_seed", 0),
            "sequence_frame_seed": meta["cycles"].get("sequence_frame"),
            "reference_spp": args.silica_ref_spp,
            "sweep_spp": list(args.silica_samples_list),
            "warmup_spp": args.warmup_spp,
            "warnings": meta["cycles"].get("warnings", {}),
            "denoiser": {
                "type": "oidn",
                "quality": cfg.get("oidn_quality", "high"),
                "device": cfg.get("oidn_device", "auto"),
                "prefilter": "accurate" if cfg.get("oidn_clean_aux", True) else "fast",
                "guides": effective_guides,
                "summary": silica_denoiser_summary,
            },
        }

        setup_timings: dict = {
            "silica_usd_export_seconds": silica_export_seconds,
        }
        if not skip_arnold:
            setup_timings["arnold_ass_export_seconds"] = arnold_export_seconds
        setup_timings.update({
            "serve_startup_seconds": serve_startup_seconds,
            "raw_warmup_seconds": raw_warmup_seconds,
            "raw_warmup_phases": raw_warmup_reply.get("seconds", {}),
            "oidn_warmup_seconds": oidn_warmup_seconds,
            "oidn_warmup_phases": oidn_warmup_reply.get("seconds", {}),
            "warmup_excluded_from_warm_curves": True,
        })

        sil_ref_entry: dict = {
            "samples": args.silica_ref_spp,
            "denoised": False,
            "wall_seconds": sil_ref_wall,
            "driver_render_seconds": sil_ref_stats.get("seconds"),
            "phases": sil_ref_stats.get("phases", {}),
        }
        if args.keep_dir is not None:
            sil_ref_entry["exr_path"] = str(sil_ref_exr)

        references: dict = {"silica": sil_ref_entry}
        if not skip_arnold:
            references["arnold"] = {
                "aa": args.arnold_ref_aa,
                "camera_samples": args.arnold_ref_aa * args.arnold_ref_aa,
                "denoised": False,
                "wall_seconds": arn_ref_wall,
                "kick_render_seconds": arn_ref_kick_sec,
            }
            references["agreement"] = agreement

        report = {
            "metadata": host_meta,
            "settings": settings_dict,
            "setup_timings": setup_timings,
            "references": references,
            "curves": curves,
            "equal_noise": equal_noise,
        }

        write_json_atomic(output_json, report)
        print("", flush=True)
        print(format_benchmark_report(report), flush=True)
        print(f"\n[bench] Wrote JSON report to {output_json}", flush=True)
        return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
