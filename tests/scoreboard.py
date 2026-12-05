#!/usr/bin/env python3
"""Moldavite production scoreboard (P0.1 + P0.2).

Renders fixed benchmark shots (tests/bench/shots.json) through Moldavite's real final-frame
(render_frame) and sequence (render_sequence) paths, recording per-phase timings, quality
metrics (MAE + 4 brightness buckets against cached high-spp references, cached kick ratio/corr,
temporal flicker), reliability counters, and environment metadata.

Usage:
  # CPU smoke mode (sandbox-safe: 2 shots, 160x90, 2 frames)
  mayapy tests/scoreboard.py --smoke --device CPU --out /path/to/out

  # Full Metal baseline (run outside sandbox)
  mayapy tests/scoreboard.py --device METAL --out "$SILICA_TEST_ASSETS/bench/baseline"

  # Compare two runs and flag regressions (>5% time or >2% MAE)
  python3 tests/scoreboard.py --compare old/scoreboard.json new/scoreboard.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TESTS_DIR.parent
MAYA_SCRIPTS_DIR = PROJECT_DIR / "maya_scripts"
SHOTS_PATH = TESTS_DIR / "bench" / "shots.json"

TIME_REGRESSION_PCT = 5.0
MAE_REGRESSION_PCT = 2.0


def _expand_assets(value: str) -> str:
    """Expand ${SILICA_TEST_ASSETS} in a shots.json path; fail clearly when the variable is unset."""
    if "${SILICA_TEST_ASSETS}" in value and not os.environ.get("SILICA_TEST_ASSETS"):
        raise RuntimeError("SILICA_TEST_ASSETS is not set: point it at the folder holding the benchmark scenes "
                           "(see tests/bench/shots.json for the relative layout).")
    return os.path.expandvars(value)


def load_shots(path: Path = SHOTS_PATH) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    shots = data.get("shots")
    if not isinstance(shots, dict) or not shots:
        raise ValueError(f"Invalid shots file (missing 'shots' dict): {path}")
    return shots


def select_shots(
    shots: dict[str, dict[str, Any]],
    requested: str | None = None,
    *,
    smoke: bool = False,
) -> list[dict[str, Any]]:
    if requested:
        ids = [s.strip() for s in requested.split(",") if s.strip()]
        missing = [s for s in ids if s not in shots]
        if missing:
            raise ValueError(f"Unknown shot id(s): {missing}. Valid: {sorted(shots)}")
        selected = [dict(shots[i]) for i in ids]
    elif smoke:
        selected = [dict(v) for v in shots.values() if v.get("smoke")]
        if not selected:
            selected = [dict(v) for v in list(shots.values())[:2]]
    else:
        selected = [dict(v) for v in shots.values()]

    if smoke:
        for s in selected:
            s["width"] = 160
            s["height"] = 90
            s["spp"] = 4
            s["ref_spp"] = 16
            start = int(s.get("still_frame", s.get("start_frame", 1)))
            s["still_frame"] = start
            s["start_frame"] = start
            s["end_frame"] = start + 1
    return selected


def extract_phases(export_sec: float, stats: dict[str, Any], wall_sec: float, *, main_thread_blocked_s: float | None = None) -> dict[str, float]:
    """Normalize Moldavite/Cycles driver stats into the P0.2 phase schema."""
    p = stats.get("phases") or {}
    plugins = float(p.get("plugins", 0.0) or 0.0)
    session = float(p.get("session", 0.0) or 0.0)
    load = float(p.get("load", 0.0) or 0.0)
    sync = float(p.get("sync", 0.0) or 0.0)
    setup = float(p.get("setup", 0.0) or 0.0)
    bvh = float(p.get("bvh", 0.0) or 0.0)
    path_trace = float(p.get("path_trace", 0.0) or 0.0)
    denoise = float(p.get("denoise", 0.0) or 0.0)
    output = float(p.get("output", 0.0) or 0.0)
    exp = float(export_sec or 0.0)
    tot = float(wall_sec or (exp + plugins + session + load + sync + setup + bvh + path_trace + denoise + output))
    ttfp = exp + plugins + session + load + sync + setup + bvh
    blocked = exp if main_thread_blocked_s is None else float(main_thread_blocked_s)
    return {
        "export": round(exp, 4),
        "plugins": round(plugins, 4),
        "session": round(session, 4),
        "load": round(load, 4),
        "sync": round(sync, 4),
        "load_sync": round(load + sync, 4),
        "bvh": round(bvh, 4),
        "kernel_texture_setup": round(setup, 4),
        "path_trace": round(path_trace, 4),
        "denoise": round(denoise, 4),
        "write": round(output, 4),
        "total": round(tot, 4),
        "time_to_first_pixel": round(ttfp, 4),
        "maya_main_thread_blocked_s": round(blocked, 4),
    }


def validate_frame_pixels(rgb, expected_size: tuple[int, int] | None = None) -> list[str]:
    """Flag NaN/Inf, wrong size, all-black, constant-color, or magenta fallback frames."""
    import numpy as np

    reasons: list[str] = []
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return [f"invalid_shape:{arr.shape}"]
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if expected_size is not None and (w, h) != (int(expected_size[0]), int(expected_size[1])):
        reasons.append(f"wrong_size:{w}x{h}!=expected_{expected_size[0]}x{expected_size[1]}")
    rgb3 = arr[..., :3]
    if not np.isfinite(rgb3).all():
        reasons.append("nan_or_inf")
        rgb3 = np.nan_to_num(rgb3, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(rgb3.max())
    if peak < 1e-6:
        reasons.append("all_black")
    else:
        spread = float(rgb3.max() - rgb3.min())
        if spread < 1e-6:
            reasons.append("all_one_colour")
    # Magenta fallback detector: strong R & B with near-zero G across >5% of pixels.
    magenta_mask = (rgb3[..., 0] > 0.7) & (rgb3[..., 2] > 0.7) & (rgb3[..., 1] < 0.08)
    magenta_frac = float(np.mean(magenta_mask))
    if magenta_frac > 0.05:
        reasons.append(f"magenta_fallback:{magenta_frac:.3f}")
    return reasons


def compute_quality_vs_ref(img, ref) -> dict[str, Any]:
    """Compute MAE and 4 brightness buckets (bg, dark, mid, high) against a reference image."""
    import numpy as np

    a = np.nan_to_num(np.asarray(img, dtype=np.float64)[..., :3], nan=0.0, posinf=0.0, neginf=0.0)
    r = np.nan_to_num(np.asarray(ref, dtype=np.float64)[..., :3], nan=0.0, posinf=0.0, neginf=0.0)
    mae = float(np.mean(np.abs(a - r)))
    ref_luma = r[..., 0] * 0.2126 + r[..., 1] * 0.7152 + r[..., 2] * 0.0722
    img_luma = a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722
    bucket_masks = (
        ("bg", ref_luma < 0.01),
        ("dark", (ref_luma >= 0.01) & (ref_luma < 0.15)),
        ("mid", (ref_luma >= 0.15) & (ref_luma < 0.5)),
        ("high", ref_luma >= 0.5),
    )
    buckets: dict[str, dict[str, Any]] = {}
    for name, mask in bucket_masks:
        n = int(np.sum(mask))
        if n == 0:
            buckets[name] = {"n": 0, "mae": 0.0, "ratio": None}
            continue
        rm = float(np.mean(ref_luma[mask]))
        im = float(np.mean(img_luma[mask]))
        buckets[name] = {
            "n": n,
            "mae": round(float(np.mean(np.abs(a[mask] - r[mask]))), 6),
            "ratio": round(im / rm, 4) if rm > 1e-6 else None,
        }
    return {"mae": round(mae, 6), "buckets": buckets}


def compute_temporal_flicker(frames: list[Any]) -> float | None:
    """Mean frame-to-frame luminance delta in low-motion/static regions across sequence frames."""
    import numpy as np

    if len(frames) < 2:
        return None
    lumas = []
    for f in frames:
        arr = np.nan_to_num(np.asarray(f, dtype=np.float64)[..., :3], nan=0.0, posinf=0.0, neginf=0.0)
        lumas.append(arr[..., 0] * 0.2126 + arr[..., 1] * 0.7152 + arr[..., 2] * 0.0722)
    deltas = []
    for prev_l, curr_l in zip(lumas[:-1], lumas[1:]):
        if prev_l.shape != curr_l.shape:
            continue
        diff = np.abs(curr_l - prev_l)
        # Restrict to the lower 50% of per-pixel differences (approximating static regions).
        thresh = float(np.percentile(diff, 50.0))
        static_mask = diff <= max(thresh, 1e-6)
        deltas.append(float(np.mean(diff[static_mask])))
    if not deltas:
        return None
    return round(sum(deltas) / len(deltas), 6)


def collect_environment(device: str) -> dict[str, Any]:
    """Capture Moldavite commit, Cycles patch hash, device, RAM, and kernel cache state."""
    commit = "unknown"
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJECT_DIR.parent),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        pass

    patch_hash = "unknown"
    patch_dir = PROJECT_DIR / "spike" / "cycles"
    if patch_dir.is_dir():
        h = hashlib.sha256()
        for p in sorted(patch_dir.glob("*.patch")):
            h.update(p.name.encode("utf-8"))
            h.update(p.read_bytes())
        patch_hash = h.hexdigest()[:12]

    ram_gb = None
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        ram_gb = round(int(out) / (1024 ** 3), 1)
    except Exception:
        pass

    cache_root = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / "Library" / "Caches"))) / "cycles"
    warm = cache_root.is_dir() and any(cache_root.rglob("*.metallib")) if device == "METAL" else None
    return {
        "silica_commit": commit,
        "cycles_patch_hash": patch_hash,
        "device": device,
        "platform": platform.platform(),
        "ram_gb": ram_gb,
        "metal_kernels": ("warm" if warm else "cold") if warm is not None else "n/a",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def compare_runs(
    old_data: dict[str, Any],
    new_data: dict[str, Any],
    *,
    time_threshold_pct: float = TIME_REGRESSION_PCT,
    mae_threshold_pct: float = MAE_REGRESSION_PCT,
) -> dict[str, Any]:
    """Diff two scoreboard runs and flag regressions (>5% time or >2% MAE)."""
    old_shots = old_data.get("shots") or {}
    new_shots = new_data.get("shots") or {}
    rows = []
    regressions = []
    for sid in sorted(set(old_shots) | set(new_shots)):
        o = old_shots.get(sid)
        n = new_shots.get(sid)
        if not o or not n:
            rows.append({"id": sid, "status": "only_in_one"})
            continue
        o_time = (o.get("still") or {}).get("phases", {}).get("total")
        n_time = (n.get("still") or {}).get("phases", {}).get("total")
        o_mae = ((o.get("still") or {}).get("quality") or {}).get("mae")
        n_mae = ((n.get("still") or {}).get("quality") or {}).get("mae")

        time_pct = None
        if o_time and n_time is not None and o_time > 0:
            time_pct = round(((n_time - o_time) / o_time) * 100.0, 2)
        mae_pct = None
        if o_mae and n_mae is not None and o_mae > 0:
            mae_pct = round(((n_mae - o_mae) / o_mae) * 100.0, 2)

        flags = []
        if time_pct is not None and time_pct > time_threshold_pct:
            flags.append(f"TIME_REGRESSION(+{time_pct:.1f}%)")
        if mae_pct is not None and mae_pct > mae_threshold_pct:
            flags.append(f"MAE_REGRESSION(+{mae_pct:.1f}%)")
        if flags:
            regressions.append({"id": sid, "flags": flags})

        rows.append({
            "id": sid,
            "old_total_s": o_time,
            "new_total_s": n_time,
            "time_delta_pct": time_pct,
            "old_mae": o_mae,
            "new_mae": n_mae,
            "mae_delta_pct": mae_pct,
            "flags": flags,
            "status": "REGRESSION" if flags else "ok",
        })
    return {"rows": rows, "regressions": regressions, "has_regressions": bool(regressions)}


def process_footprint_mb(pid: int | None = None) -> float | None:
    """Return macOS unified-memory phys_footprint (includes GPU buffers) in MiB."""
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(
            ["/usr/bin/footprint", "-p", str(pid or os.getpid()), "-f", "bytes"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
        match = re.search(r"phys_footprint:\s*(\d+)\s*B", out)
        return round(int(match.group(1)) / (1024.0 * 1024.0), 1) if match else None
    except Exception:
        return None


def compare_viewport_nav_runs(
    old_summary: dict[str, Any],
    new_summary: dict[str, Any],
    *,
    refresh_regression_pct: float = TIME_REGRESSION_PCT,
    e2p_regression_pct: float = TIME_REGRESSION_PCT,
) -> dict[str, Any]:
    """Compare two Track R0 viewport_nav summaries across refresh p50/p90, edit-to-pixel p50/p90,
    syncs/image, process memory footprint, temporal stability, and per-pixel bias."""
    old_rows = {r["mode"]: r for r in ((old_summary.get("viewport_nav") or old_summary).get("rows") or [])}
    new_rows = {r["mode"]: r for r in ((new_summary.get("viewport_nav") or new_summary).get("rows") or [])}
    rows = []
    regressions = []
    for mode in sorted(set(old_rows) | set(new_rows)):
        o = old_rows.get(mode)
        n = new_rows.get(mode)
        if not o or not n:
            rows.append({"mode": mode, "status": "only_in_one"})
            continue
        flags = []

        def _pct(ov, nv):
            if ov is None or nv is None or ov <= 0:
                return None
            return round(((nv - ov) / ov) * 100.0, 2)

        ref_p50_pct = _pct(o.get("refresh_ms_p50"), n.get("refresh_ms_p50"))
        ref_p90_pct = _pct(o.get("refresh_ms_p90"), n.get("refresh_ms_p90"))
        e2p_p50_pct = _pct(o.get("edit_to_pixel_ms_p50"), n.get("edit_to_pixel_ms_p50"))
        e2p_p90_pct = _pct(o.get("edit_to_pixel_ms_p90"), n.get("edit_to_pixel_ms_p90"))
        if ref_p50_pct is not None and ref_p50_pct > refresh_regression_pct:
            flags.append(f"REFRESH_P50_REGRESSION(+{ref_p50_pct:.1f}%)")
        if ref_p90_pct is not None and ref_p90_pct > refresh_regression_pct:
            flags.append(f"REFRESH_P90_REGRESSION(+{ref_p90_pct:.1f}%)")
        if e2p_p50_pct is not None and e2p_p50_pct > e2p_regression_pct:
            flags.append(f"E2P_P50_REGRESSION(+{e2p_p50_pct:.1f}%)")
        if e2p_p90_pct is not None and e2p_p90_pct > e2p_regression_pct:
            flags.append(f"E2P_P90_REGRESSION(+{e2p_p90_pct:.1f}%)")
        bias = n.get("bias_test")
        if isinstance(bias, dict) and bias.get("passed") is False:
            flags.append("BIAS_TEST_FAILED")
        if flags:
            regressions.append({"mode": mode, "flags": flags})
        rows.append({
            "mode": mode,
            "old_refresh_p50": o.get("refresh_ms_p50"),
            "new_refresh_p50": n.get("refresh_ms_p50"),
            "refresh_p50_pct": ref_p50_pct,
            "old_refresh_p90": o.get("refresh_ms_p90"),
            "new_refresh_p90": n.get("refresh_ms_p90"),
            "refresh_p90_pct": ref_p90_pct,
            "old_e2p_p50": o.get("edit_to_pixel_ms_p50"),
            "new_e2p_p50": n.get("edit_to_pixel_ms_p50"),
            "e2p_p50_pct": e2p_p50_pct,
            "old_e2p_p90": o.get("edit_to_pixel_ms_p90"),
            "new_e2p_p90": n.get("edit_to_pixel_ms_p90"),
            "e2p_p90_pct": e2p_p90_pct,
            "old_syncs": o.get("syncs_per_image_p50"),
            "new_syncs": n.get("syncs_per_image_p50"),
            "old_footprint_mb": o.get("process_footprint_after_mb"),
            "new_footprint_mb": n.get("process_footprint_after_mb"),
            "old_static_mae": (o.get("temporal_stability") or {}).get("mean_mae"),
            "new_static_mae": (n.get("temporal_stability") or {}).get("mean_mae"),
            "bias_passed": bias.get("passed") if isinstance(bias, dict) else None,
            "flags": flags,
            "status": "REGRESSION" if flags else "ok",
        })
    return {"rows": rows, "regressions": regressions, "has_regressions": bool(regressions)}


def format_nav_compare_markdown(diff: dict[str, Any]) -> str:
    lines = [
        "# Track R0 Viewport Navigation Comparison",
        "",
        "| Mode | Refresh p50/p90 (ms) | E2P p50/p90 (ms) | Syncs/img p50 | Footprint MB | Static MAE | Bias | Status |",
        "| --- | --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for r in diff.get("rows") or []:
        if r.get("status") == "only_in_one":
            lines.append(f"| {r['mode']} | — | — | — | — | — | — | only_in_one |")
            continue
        bias_s = "PASS" if r.get("bias_passed") is True else ("FAIL" if r.get("bias_passed") is False else "—")
        st = ", ".join(r["flags"]) if r.get("flags") else "ok"
        lines.append(
            f"| {r['mode']} | {r.get('new_refresh_p50')}/{r.get('new_refresh_p90')} | "
            f"{r.get('new_e2p_p50')}/{r.get('new_e2p_p90')} | {r.get('new_syncs')} | "
            f"{r.get('new_footprint_mb')} | {r.get('new_static_mae')} | {bias_s} | {st} |"
        )
    return "\n".join(lines) + "\n"


def format_scoreboard_markdown(data: dict[str, Any]) -> str:
    env = data.get("environment") or {}
    lines = [
        f"# Moldavite Scoreboard ({env.get('device', '?')} · commit `{env.get('silica_commit', '?')}` · patch `{env.get('cycles_patch_hash', '?')}`)",
        "",
        f"- RAM: {env.get('ram_gb')} GB | Metal kernels: {env.get('metal_kernels')} | Timestamp: {env.get('timestamp')}",
        "",
        "| Shot | Scene | Size | Export | Load+Sync | BVH | Setup | Trace | Denoise | Write | Total | MAE | Bias | Footprint MB | Flicker | Frames (W/R/Flag) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |",
    ]
    for sid, entry in (data.get("shots") or {}).items():
        st = entry.get("still") or {}
        ph = st.get("phases") or {}
        q = st.get("quality") or {}
        seq = entry.get("sequence") or {}
        rel = entry.get("reliability") or {}
        size_s = f"{entry.get('width')}x{entry.get('height')}"
        mae_s = f"{q['mae']:.5f}" if q.get("mae") is not None else "—"
        bias = st.get("bias_test") or {}
        bias_s = ("PASS" if bias.get("passed") else "FAIL") if "passed" in bias else "—"
        footprint_mb = st.get("process_footprint_mb")
        footprint_s = f"{footprint_mb:.1f}" if footprint_mb is not None else "—"
        flk_s = f"{seq['temporal_flicker']:.5f}" if seq.get("temporal_flicker") is not None else "—"
        fr_s = f"{rel.get('frames_written', 0)}/{rel.get('frames_requested', 0)}/{rel.get('frames_flagged', 0)}"
        lines.append(
            f"| {sid} | {entry.get('name')} | {size_s} | "
            f"{ph.get('export', 0):.2f}s | {ph.get('load_sync', 0):.2f}s | {ph.get('bvh', 0):.2f}s | "
            f"{ph.get('kernel_texture_setup', 0):.2f}s | {ph.get('path_trace', 0):.2f}s | "
            f"{ph.get('denoise', 0):.2f}s | {ph.get('write', 0):.2f}s | {ph.get('total', 0):.2f}s | "
            f"{mae_s} | {bias_s} | {footprint_s} | {flk_s} | {fr_s} |"
        )
    return "\n".join(lines) + "\n"


def format_compare_markdown(diff: dict[str, Any]) -> str:
    lines = [
        "# Scoreboard Comparison",
        "",
        "| Shot | Old Total | New Total | Time Δ% | Old MAE | New MAE | MAE Δ% | Status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in diff.get("rows") or []:
        if r.get("status") == "only_in_one":
            lines.append(f"| {r['id']} | — | — | — | — | — | — | only_in_one |")
            continue
        ot = f"{r['old_total_s']:.2f}s" if r.get("old_total_s") is not None else "—"
        nt = f"{r['new_total_s']:.2f}s" if r.get("new_total_s") is not None else "—"
        tp = f"{r['time_delta_pct']:+.1f}%" if r.get("time_delta_pct") is not None else "—"
        om = f"{r['old_mae']:.5f}" if r.get("old_mae") is not None else "—"
        nm = f"{r['new_mae']:.5f}" if r.get("new_mae") is not None else "—"
        mp = f"{r['mae_delta_pct']:+.1f}%" if r.get("mae_delta_pct") is not None else "—"
        st = ", ".join(r["flags"]) if r.get("flags") else "ok"
        lines.append(f"| {r['id']} | {ot} | {nt} | {tp} | {om} | {nm} | {mp} | {st} |")
    return "\n".join(lines) + "\n"


def _build_s6_fire_scene(cmds, silica, shot: dict[str, Any]) -> str:
    """Build the S6 embergen fire VDB scene using aiVolume + aiStandardVolume."""
    cmds.file(new=True, force=True)
    vdb_dir = Path(_expand_assets(shot.get("vdb_dir", "${SILICA_TEST_ASSETS}/vdb/fire")))
    vdb_pattern = _expand_assets(shot.get("vdb_pattern")) if shot.get("vdb_pattern") else str(vdb_dir / "embergen_fire_a_#.vdb")

    vol_tr = cmds.createNode("transform", name="BenchFireVolume")
    vol_shape = cmds.createNode("aiVolume", name="BenchFireVolumeShape", parent=vol_tr)
    cmds.setAttr(f"{vol_shape}.filename", str(vdb_pattern), type="string")
    if cmds.attributeQuery("useFrameExtension", node=vol_shape, exists=True):
        cmds.setAttr(f"{vol_shape}.useFrameExtension", True)
    if cmds.attributeQuery("frame", node=vol_shape, exists=True):
        try:
            cmds.connectAttr("time1.outTime", f"{vol_shape}.frame", force=True)
        except Exception:
            cmds.setAttr(f"{vol_shape}.frame", int(shot.get("still_frame", 10)))
    if cmds.attributeQuery("grids", node=vol_shape, exists=True):
        cmds.setAttr(f"{vol_shape}.grids", "flames temperature", type="string")

    mat = cmds.shadingNode("aiStandardVolume", asShader=True, name="BenchFireMat")
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="BenchFireSG")
    cmds.connectAttr(f"{mat}.outColor", f"{sg}.volumeShader", force=True)
    if cmds.attributeQuery("density", node=mat, exists=True):
        cmds.setAttr(f"{mat}.density", 1.5)
    if cmds.attributeQuery("densityChannel", node=mat, exists=True):
        cmds.setAttr(f"{mat}.densityChannel", "flames", type="string")
    if cmds.attributeQuery("blackbodyIntensity", node=mat, exists=True):
        cmds.setAttr(f"{mat}.blackbodyIntensity", 1.2)
    cmds.sets(vol_tr, edit=True, forceElement=sg)

    key = cmds.shadingNode("directionalLight", asLight=True, name="BenchKeyLight")
    key_tr = (cmds.listRelatives(key, parent=True) or [key])[0]
    key_shape = (cmds.listRelatives(key_tr, shapes=True) or [key])[0]
    cmds.setAttr(f"{key_tr}.rotate", -35.0, 30.0, 0.0, type="double3")
    cmds.setAttr(f"{key_shape}.intensity", 1.5)

    cam_tr, _ = cmds.camera(name=shot.get("camera") or "BenchFireCam")
    cmds.setAttr(f"{cam_tr}.translate", 0.0, 2.5, 10.0, type="double3")
    cmds.setAttr(f"{cam_tr}.rotate", -8.0, 0.0, 0.0, type="double3")
    g = silica.ensure_globals_node()
    silica.set_render_engine("cycles")
    return cam_tr


def _open_shot_scene(cmds, silica, shot: dict[str, Any], work_dir: Path) -> str:
    """Open a copy of a benchmark scene or build a scripted shot (S6)."""
    if shot.get("builder") == "embergen_fire_vdb":
        return _build_s6_fire_scene(cmds, silica, shot)
    source = Path(_expand_assets(shot["scene"])).expanduser().resolve(strict=True)
    from production_scene_check import LocalTextures, open_scene

    work = work_dir / f"scene_{shot['id']}"
    work.mkdir(parents=True, exist_ok=True)
    (work / "workspace.mel").write_text(
        'workspace -fr "scene" "scenes";\n'
        'workspace -fr "sourceImages" "sourceimages";\n'
        'workspace -fr "images" "images";\n',
        encoding="utf-8",
    )
    copy = work / source.name
    shutil.copyfile(source, copy)
    cmds.file(new=True, force=True)
    open_scene(cmds, work_dir, work, copy)
    if cmds.ls(type="file"):
        try:
            LocalTextures(cmds, source, work / "textures").retarget_file_nodes()
        except PermissionError:
            pass
    silica.ensure_globals_node()
    silica.set_render_engine("cycles")
    return shot.get("camera") or silica.resolve_render_camera()


def run_scoreboard(args: argparse.Namespace) -> int:
    shots_map = load_shots(args.shots_file)
    selected = select_shots(shots_map, args.shots, smoke=args.smoke)
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_cache = Path(args.ref_cache).expanduser().resolve() if args.ref_cache else (out_dir / "ref_cache")
    ref_cache.mkdir(parents=True, exist_ok=True)

    import maya.standalone

    maya.standalone.initialize(name="python")
    try:
        from maya import cmds
        import silica_maya as silica
        import silica_pipeline as pipeline

        cmds.loadPlugin("mayaUsdPlugin", quiet=True)
        cmds.loadPlugin("mtoa", quiet=True)
        oiiotool = pipeline.find_tool("oiiotool")
        exec_mode = "cpu" if args.device == "CPU" else "gpu"

        report: dict[str, Any] = {
            "version": 1,
            "smoke": bool(args.smoke),
            "environment": collect_environment(args.device),
            "shots": {},
        }

        for shot in selected:
            sid = shot["id"]
            shot_out = out_dir / sid
            shot_out.mkdir(parents=True, exist_ok=True)
            entry: dict[str, Any] = {
                "id": sid,
                "name": shot["name"],
                "scene": shot.get("scene") or shot.get("builder"),
                "width": shot["width"],
                "height": shot["height"],
                "spp": shot["spp"],
                "still": None,
                "sequence": None,
                "reliability": {
                    "frames_requested": 0,
                    "frames_written": 0,
                    "frames_flagged": 0,
                    "flagged": [],
                    "warnings": [],
                    "crashes": 0,
                },
            }
            try:
                cam = _open_shot_scene(cmds, silica, shot, shot_out)
                g = silica.ensure_globals_node()
                cmds.setAttr(f"{g}.enableDenoise", bool(shot.get("denoise", True)))
                cmds.setAttr(f"{g}.adaptiveSampling", bool(shot.get("adaptive", True)))
                cmds.setAttr(f"{g}.enableMotionBlur", bool(shot.get("motion_blur", False)))
                if shot.get("motion_blur") and cmds.attributeQuery("motionBlurShutter", node=g, exists=True):
                    cmds.setAttr(f"{g}.motionBlurShutter", float(shot.get("shutter", 0.5)))

                # 1. Still frame via render_frame
                still_frame = int(shot.get("still_frame", 1))
                cmds.currentTime(still_frame, edit=True)
                still_exr = shot_out / f"{sid}_still.exr"
                entry["reliability"]["frames_requested"] += 1
                t0 = time.perf_counter()
                out_exr = silica.render_frame(
                    output_exr=str(still_exr),
                    width=shot["width"],
                    height=shot["height"],
                    spp=shot["spp"],
                    camera=cam,
                    denoise_png=bool(shot.get("denoise", True)),
                    write_preview=False,
                    exec_mode=exec_mode,
                )
                wall_still = time.perf_counter() - t0
                cyc = dict(silica._LAST_RENDER_STATE.get("cycles") or {})
                phases = extract_phases(
                    cyc.get("export_sec", 0.0),
                    cyc.get("stats") or {},
                    wall_still,
                    main_thread_blocked_s=wall_still,
                )
                warns = list(cyc.get("warnings") or [])
                entry["reliability"]["warnings"].extend(warns)

                read_path = pipeline.denoised_exr_path(out_exr) if shot.get("denoise") else Path(out_exr)
                if not Path(read_path).is_file():
                    read_path = Path(out_exr)
                still_rgb = pipeline.read_exr_pixels(read_path, oiiotool)
                still_flags = validate_frame_pixels(still_rgb, (shot["width"], shot["height"]))
                entry["reliability"]["frames_written"] += 1
                if still_flags:
                    entry["reliability"]["frames_flagged"] += 1
                    entry["reliability"]["flagged"].append({"frame": still_frame, "kind": "still", "reasons": still_flags})

                # High-spp reference (cached per shot hash)
                quality = None
                if not args.no_ref:
                    ref_key = hashlib.sha256(
                        f"{sid}:{shot['width']}x{shot['height']}:{still_frame}:{shot['ref_spp']}:{args.device}".encode()
                    ).hexdigest()[:12]
                    ref_exr = ref_cache / f"{sid}_{ref_key}_ref.exr"
                    if not ref_exr.is_file():
                        cmds.setAttr(f"{g}.enableDenoise", False)
                        silica.render_frame(
                            output_exr=str(ref_exr),
                            width=shot["width"],
                            height=shot["height"],
                            spp=int(shot["ref_spp"]),
                            camera=cam,
                            denoise_png=False,
                            write_preview=False,
                            exec_mode=exec_mode,
                        )
                        cmds.setAttr(f"{g}.enableDenoise", bool(shot.get("denoise", True)))
                    ref_rgb = pipeline.read_exr_pixels(ref_exr, oiiotool)
                    quality = compute_quality_vs_ref(still_rgb, ref_rgb)

                entry["still"] = {
                    "frame": still_frame,
                    "exr": str(read_path),
                    "phases": phases,
                    "quality": quality,
                    "process_footprint_mb": process_footprint_mb(),
                    "flags": still_flags,
                }

                # 2. Sequence via render_sequence
                if args.mode in ("sequence", "both"):
                    start_f = int(shot["start_frame"])
                    end_f = int(shot["end_frame"])
                    seq_dir = shot_out / "seq"
                    seq_dir.mkdir(parents=True, exist_ok=True)
                    n_frames = max(0, end_f - start_f + 1)
                    entry["reliability"]["frames_requested"] += n_frames
                    t0_seq = time.perf_counter()
                    seq_res = silica.render_sequence(
                        str(seq_dir),
                        name=sid,
                        start_frame=start_f,
                        end_frame=end_f,
                        width=shot["width"],
                        height=shot["height"],
                        spp=shot["spp"],
                        denoise=bool(shot.get("denoise", True)),
                        adaptive=bool(shot.get("adaptive", True)),
                        skip_existing=False,
                        make_video=False,
                        camera=cam,
                        show_progress=False,
                        exec_mode=exec_mode,
                    )
                    wall_seq = time.perf_counter() - t0_seq
                    seq_rgbs = []
                    for fnum in range(start_f, end_f + 1):
                        cand = seq_dir / f"{sid}.{fnum:04d}.denoised.exr"
                        if not cand.is_file():
                            cand = seq_dir / f"{sid}.{fnum:04d}.exr"
                        if cand.is_file():
                            entry["reliability"]["frames_written"] += 1
                            frgb = pipeline.read_exr_pixels(cand, oiiotool)
                            seq_rgbs.append(frgb)
                            fflags = validate_frame_pixels(frgb, (shot["width"], shot["height"]))
                            if fflags:
                                entry["reliability"]["frames_flagged"] += 1
                                entry["reliability"]["flagged"].append({"frame": fnum, "kind": "sequence", "reasons": fflags})
                        else:
                            entry["reliability"]["frames_flagged"] += 1
                            entry["reliability"]["flagged"].append({"frame": fnum, "kind": "sequence", "reasons": ["missing_file"]})
                    entry["sequence"] = {
                        "start_frame": start_f,
                        "end_frame": end_f,
                        "wall_s": round(wall_seq, 3),
                        "frames_rendered_now": seq_res.get("frames_rendered_now"),
                        "temporal_flicker": compute_temporal_flicker(seq_rgbs),
                    }
            except Exception as exc:
                entry["reliability"]["crashes"] += 1
                entry["error"] = f"{type(exc).__name__}: {exc}"
            report["shots"][sid] = entry
            print(
                f"[scoreboard] {sid} ({shot['name']}): "
                f"total={((entry.get('still') or {}).get('phases') or {}).get('total')}s "
                f"mae={((entry.get('still') or {}).get('quality') or {}).get('mae')} "
                f"flicker={(entry.get('sequence') or {}).get('temporal_flicker')} "
                f"flagged={entry['reliability']['frames_flagged']} crashes={entry['reliability']['crashes']}",
                flush=True,
            )

        json_path = out_dir / "scoreboard.json"
        md_path = out_dir / "scoreboard.md"
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        md_path.write_text(format_scoreboard_markdown(report), encoding="utf-8")
        print(f"Wrote {json_path} and {md_path}", flush=True)
        any_crash = any(e["reliability"]["crashes"] > 0 for e in report["shots"].values())
        if any_crash:
            print("FAIL scoreboard: one or more shots crashed", flush=True)
            os._exit(1)
        print(f"PASS scoreboard ({len(report['shots'])} shots, device={args.device}, smoke={args.smoke})", flush=True)
    finally:
        maya.standalone.uninitialize()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Moldavite production scoreboard (P0.1 + P0.2).")
    parser.add_argument("--shots-file", type=Path, default=SHOTS_PATH)
    parser.add_argument("--shots", default="", help="Comma-separated shot IDs (e.g. S5,S6)")
    parser.add_argument("--smoke", action="store_true", help="Run 2 smoke shots at 160x90, 2 frames, 4 spp")
    parser.add_argument("--device", choices=("CPU", "METAL"), default="METAL")
    parser.add_argument("--mode", choices=("still", "sequence", "both"), default="both")
    parser.add_argument("--out", default="", help="Output directory for scoreboard.json and scoreboard.md")
    parser.add_argument("--ref-cache", default="", help="Cache directory for high-spp reference EXRs")
    parser.add_argument("--no-ref", action="store_true", help="Skip high-spp reference comparison")
    parser.add_argument("--compare", nargs=2, metavar=("OLD_JSON", "NEW_JSON"), help="Diff two scoreboard.json files")
    parser.add_argument("--compare-nav", nargs=2, metavar=("OLD_SUMMARY", "NEW_SUMMARY"), help="Diff two Track R0 viewport_nav summaries")
    parser.add_argument("--fail-on-regression", action="store_true", help="Exit 1 when --compare finds regressions")
    args = parser.parse_args(argv)

    if args.compare:
        old_data = json.loads(Path(args.compare[0]).read_text(encoding="utf-8"))
        new_data = json.loads(Path(args.compare[1]).read_text(encoding="utf-8"))
        diff = compare_runs(old_data, new_data)
        print(format_compare_markdown(diff))
        if args.fail_on_regression and diff["has_regressions"]:
            return 1
        return 0

    if args.compare_nav:
        old_nav = json.loads(Path(args.compare_nav[0]).read_text(encoding="utf-8"))
        new_nav = json.loads(Path(args.compare_nav[1]).read_text(encoding="utf-8"))
        diff = compare_viewport_nav_runs(old_nav, new_nav)
        print(format_nav_compare_markdown(diff))
        if args.fail_on_regression and diff["has_regressions"]:
            return 1
        return 0

    if not args.out:
        args.out = str(Path(tempfile.mkdtemp(prefix="silica_scoreboard_")))
    return run_scoreboard(args)


if __name__ == "__main__":
    raise SystemExit(main())
