"""Summarise tests/gui_cycles_viewport.py runs: wiring checks, look ratios, texture refresh, icon survival and edit latency.

  python3 tests/analyze_cycles_viewport.py PASS_DIR...

Latency per edit, from the patched hdCycles timing log (one line per image handed to Hydra) and
Maya's viewport redraws:
  response_s   edit -> first Cycles image after it (any resolution)
  full_res_s   edit -> first image at the viewport's full resolution
  converged_s  edit -> the finished image
  shown_s      edit -> the end of the first viewport draw that reads hdCycles' buffers after the
               response image (timing log "draw" lines; older runs: the first draw ending after it)
  cpu_render   Maya's CPU (cores, all threads) from the edit to the finished image
  cpu_idle     Maya's CPU once the image has finished (0.5 s after it until the edit's window
               ends, SILICA_VP_EDIT_WINDOW, 6 s)
and, over the latency step, the wait from each image hdCycles hands to Hydra to the end of the
panel's first draw that reads hdCycles' buffers after it (redraw_wait_ms: median, p90, max over the
images drawn within 2 s, and "missed": images no draw showed within 2 s). Maya's CPU comes from the
runner's cpu.log.
Writes PASS_DIR/summary.json and prints a short report.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def select_deform_compare_frames(num_frames: int, count: int = 4) -> list[int]:
    """Choose steady-state frame offsets (after temporal warmup) in [0, num_frames - 1]
    to compare against high-sample final renders."""
    if num_frames <= 1 or count <= 0:
        return []
    start = min(max(4, num_frames // 4), num_frames - 1)
    end = num_frames - 1
    span = end - start
    if count == 1 or span == 0:
        return [end]
    chosen = []
    for i in range(count):
        idx = start + round(i * span / (count - 1))
        if idx not in chosen:
            chosen.append(idx)
    return chosen


def image_mae(img_a, img_b) -> float:
    """Mean absolute error over finite pixels of two equal-shape arrays."""
    import numpy as np

    a = np.nan_to_num(np.asarray(img_a, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    b = np.nan_to_num(np.asarray(img_b, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return float(np.mean(np.abs(a - b)))


def evaluate_metalfxdeform_checks(record: dict) -> dict:
    """Compute pass/fail checks for the metalfxdeform GUI pass."""
    if record.get("skipped"):
        return {"skipped": True}
    expected = int(record.get("num_frames") or 0)
    runs = record.get("runs") or {}
    off_frames = (runs.get("off") or {}).get("frames") or []
    on_frames = (runs.get("on") or {}).get("frames") or []
    comparisons = record.get("comparisons") or []
    valid_cmp = [c for c in comparisons
                 if c.get("off_mae") is not None and c.get("on_mae") is not None and not c.get("error")]
    off_mean = record.get("off_mean_mae")
    on_mean = record.get("on_mean_mae")
    orbit = record.get("post_stop_orbit") or {}
    orbit_steps = orbit.get("steps") or []
    return {
        "off_all_frames_converged": expected > 0 and len(off_frames) == expected and all(
            row.get("status") == "ok" for row in off_frames),
        "on_all_frames_converged": expected > 0 and len(on_frames) == expected and all(
            row.get("status") == "ok" for row in on_frames),
        "references_rendered": len(valid_cmp) > 0 and len(valid_cmp) == len(comparisons),
        "on_mae_lower_than_off": (
            off_mean is not None and on_mean is not None and float(on_mean) < float(off_mean)
        ),
        "post_stop_orbit_no_crash": (
            bool(orbit_steps)
            and all(step.get("status") == "ok" for step in orbit_steps)
            and orbit.get("new_errors") == 0
            and bool(orbit.get("override_active"))
        ),
    }


def high_frequency_energy(img) -> float:
    """RMS of the 2-D discrete Laplacian on luminance: measures spatial grain / high-frequency noise."""
    import numpy as np

    arr = np.nan_to_num(np.asarray(img, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 3:
        luma = arr[..., 0] * 0.2126 + arr[..., 1] * 0.7152 + arr[..., 2] * 0.0722
    elif arr.ndim == 2:
        luma = arr
    else:
        raise ValueError(f"expected 2-D or 3-D image, got shape {arr.shape}")
    if luma.shape[0] < 3 or luma.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * luma[1:-1, 1:-1]
        + luma[:-2, 1:-1]
        + luma[2:, 1:-1]
        + luma[1:-1, :-2]
        + luma[1:-1, 2:]
    )
    return float(np.sqrt(np.mean(lap * lap)))


def edge_ghost_mae(motion_img, stop_img) -> float:
    """MAE restricted to silhouette/edge pixels of the converged stop frame (edge ghosting metric)."""
    import numpy as np

    m = np.nan_to_num(np.asarray(motion_img, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    s = np.nan_to_num(np.asarray(stop_img, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if m.shape != s.shape or m.ndim < 2 or m.shape[0] < 3 or m.shape[1] < 3:
        return 0.0
    if s.ndim == 3:
        luma = s[..., 0] * 0.2126 + s[..., 1] * 0.7152 + s[..., 2] * 0.0722
    else:
        luma = s
    gx = np.abs(luma[1:-1, 2:] - luma[1:-1, :-2])
    gy = np.abs(luma[2:, 1:-1] - luma[:-2, 1:-1])
    grad = gx + gy
    thresh = max(0.05, float(np.percentile(grad, 85)))
    mask = grad >= thresh
    if not np.any(mask):
        return float(np.mean(np.abs(m - s)))
    diff = np.abs(m[1:-1, 1:-1] - s[1:-1, 1:-1])
    if diff.ndim == 3:
        diff = np.mean(diff, axis=-1)
    return float(np.mean(diff[mask]))


def percentile(values: list[float], q: float) -> float | None:
    """Compute the q-th percentile (0..100) using linear interpolation."""
    if not values:
        return None
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return s[0]
    pos = max(0.0, min(100.0, float(q))) / 100.0 * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def nav_reset_gen_floor(images: list[dict], draws: list[dict], edit_wall: float) -> int:
    """The largest reset generation the timing log showed up to `edit_wall`: image lines' "reset_gen"
    (the scene data an image was rendered from) and draw lines' "reset_req" (resets requested by
    the host so far). Any image line above it, later, was rendered from data newer than the edit
    time. 0 when the log has no such field."""
    gens = [int(r["reset_gen"]) for r in images if r.get("reset_gen") is not None and r["wall"] <= edit_wall]
    gens += [int(r["reset_req"]) for r in draws if r.get("reset_req") is not None and r["wall"] <= edit_wall]
    return max(gens, default=0)


def nav_step_log_metrics(images: list[dict], draws: list[dict], posts: list[float], *,
                         edit_wall: float, gen_floor: int) -> dict:
    """Timing-log metrics of one viewport_nav step from the log lines emitted in the step's window.

    images: image lines ("kind" final/update) of the window; draws: draw lines; posts: wall times of
    the host's post-render callbacks in the window. syncs_in_window / d2h_in_window are the SUMS of
    the image lines' "syncs" / "d2h" over the window (not per-image counts, see nav_per_image_counts;
    None when there is no image line or one lacks the field, no fallback). edit_to_pixel_ms: the first image line after the edit whose "reset_gen" is above
    `gen_floor` is the first image containing the edit; the time of the first post-render callback
    at or after it (the first draw line if the window has no callback) minus `edit_wall`. None when
    no such image line or callback arrived in the window."""
    images = sorted(images, key=lambda r: r["wall"])

    def total(key):
        if not images or any(r.get(key) is None for r in images):
            return None
        return int(sum(int(r[key]) for r in images))

    marked = next((r for r in images
                   if r["wall"] >= edit_wall and r.get("reset_gen") is not None and int(r["reset_gen"]) > gen_floor),
                  None)
    shown = None
    if marked is not None:
        shown = next((p for p in sorted(posts) if p >= marked["wall"]), None)
        if shown is None:
            shown = next((d["wall"] for d in sorted(draws, key=lambda r: r["wall"]) if d["wall"] >= marked["wall"]),
                         None)
    return {
        "syncs_in_window": total("syncs"),
        "d2h_in_window": total("d2h"),
        "edit_to_pixel_ms": round(max(0.0, (shown - edit_wall) * 1000.0), 2) if shown is not None else None,
        "edit_reset_gen": int(marked["reset_gen"]) if marked is not None else None,
    }


def nav_per_image_counts(images: list[dict], start: float, end: float) -> dict:
    """Per-image GPU queue sync / device-to-host counts (the image lines' "syncs" / "d2h" are counts
    since the previous image line) over the image lines with start <= wall <= end: p50 and p90 of the
    per-image values, no sums. A key is None when no image line in the span carries the field."""
    sel = [r for r in images if start <= float(r["wall"]) <= end]
    out: dict = {"images": len(sel)}
    for key, label in (("syncs", "syncs_per_image"), ("d2h", "d2h_per_image")):
        vals = [float(r[key]) for r in sel if r.get(key) is not None]
        for q in (50, 90):
            v = percentile(vals, float(q))
            out[f"{label}_p{q}"] = round(v, 2) if v is not None else None
    return out


def nav_loop_image_rates(images: list[dict], draws: list[dict], loop_start: float, loop_end: float,
                         excluded: list[tuple[float, float]] | None = None) -> dict:
    """Images that arrive while the camera moves. The loop [loop_start, loop_end] minus the `excluded`
    windows (the capture steps, whose grab blocks the host) is the measured time.
      nav_images_per_s: image lines / measured seconds.
      nav_fresh_images_per_s: image lines whose "reset_gen" equals the largest "reset_req" of the draw
        lines at or before that image's wall (a stale image was rendered from older scene data).
      nav_max_image_gap_ms: the largest gap between consecutive image lines inside one measured
        segment, counted from the segment start and to its end (no image at all: the whole segment).
    All None when the measured time is zero."""
    segments = [(float(loop_start), float(loop_end))]
    for ex_a, ex_b in sorted((float(a), float(b)) for a, b in (excluded or [])):
        nxt = []
        for a, b in segments:
            if ex_b <= a or ex_a >= b:
                nxt.append((a, b))
                continue
            if ex_a > a:
                nxt.append((a, ex_a))
            if ex_b < b:
                nxt.append((ex_b, b))
        segments = nxt
    segments = [(a, b) for a, b in segments if b > a]
    seconds = sum(b - a for a, b in segments)
    if seconds <= 0.0:
        return {"nav_seconds": 0.0, "nav_images": 0, "nav_fresh_images": 0, "nav_images_per_s": None,
                "nav_fresh_images_per_s": None, "nav_max_image_gap_ms": None}
    draws_sorted = sorted((d for d in draws if d.get("reset_req") is not None), key=lambda r: r["wall"])
    imgs = sorted(images, key=lambda r: r["wall"])
    count = fresh = 0
    max_gap = 0.0
    for a, b in segments:
        prev = a
        for r in imgs:
            w = float(r["wall"])
            if not (a <= w <= b):
                continue
            count += 1
            max_gap = max(max_gap, w - prev)
            prev = w
            req = max((int(d["reset_req"]) for d in draws_sorted if d["wall"] <= w), default=0)
            if r.get("reset_gen") is not None and int(r["reset_gen"]) == req:
                fresh += 1
        max_gap = max(max_gap, b - prev)
    return {
        "nav_seconds": round(seconds, 3),
        "nav_images": count,
        "nav_fresh_images": fresh,
        "nav_images_per_s": round(count / seconds, 2),
        "nav_fresh_images_per_s": round(fresh / seconds, 2),
        "nav_max_image_gap_ms": round(max_gap * 1000.0, 1),
    }


def nav_probe_metrics(images: list[dict], posts: list[float], *, edit_wall: float, gen_floor: int,
                      timeout_s: float = 2.0) -> dict:
    """One edit-to-pixel probe. edit_to_image_ms: edit -> the first image line (wall >= edit) with
    "reset_gen" above `gen_floor` (render side only). edit_to_pixel_ms: edit -> the first post-render
    callback at or after that image line. Either is None when it did not happen within `timeout_s`
    of the edit (the probe timed out)."""
    limit = edit_wall + float(timeout_s)
    marked = next((r for r in sorted(images, key=lambda r: r["wall"])
                   if edit_wall <= r["wall"] <= limit and r.get("reset_gen") is not None
                   and int(r["reset_gen"]) > gen_floor), None)
    shown = None
    if marked is not None:
        shown = next((p for p in sorted(posts) if marked["wall"] <= p <= limit), None)
    return {
        "edit_to_image_ms": round(max(0.0, (marked["wall"] - edit_wall) * 1000.0), 2) if marked is not None else None,
        "edit_to_pixel_ms": round(max(0.0, (shown - edit_wall) * 1000.0), 2) if shown is not None else None,
    }


def summarise_nav_probes(probes: list[dict]) -> dict:
    """p50/p90 of edit_to_image_ms and edit_to_pixel_ms over the probes, the number of probes, how many
    produced a pixel value, and the timeout count (probes without an edit_to_pixel_ms)."""
    e2i = [float(p["edit_to_image_ms"]) for p in probes if p.get("edit_to_image_ms") is not None]
    e2p = [float(p["edit_to_pixel_ms"]) for p in probes if p.get("edit_to_pixel_ms") is not None]

    def pq(vals, q):
        v = percentile(vals, float(q))
        return round(v, 2) if v is not None else None

    return {
        "probes": len(probes),
        "e2p_valid": len(e2p),
        "e2p_timeouts": len(probes) - len(e2p),
        "edit_to_image_ms_p50": pq(e2i, 50), "edit_to_image_ms_p90": pq(e2i, 90),
        "edit_to_pixel_ms_p50": pq(e2p, 50), "edit_to_pixel_ms_p90": pq(e2p, 90),
    }


def compute_temporal_stability(frames: list, skip_first: int = 0) -> dict | None:
    """Frame-to-frame difference on a static camera after settling (Track R0). `skip_first` drops
    that many leading frames (the first settled frame) before the pairs are formed; the result
    reports the mean and the p90 of the frame-to-frame MAE over the remaining pairs."""
    import numpy as np

    frames = list(frames)[max(0, int(skip_first)):]
    if len(frames) < 2:
        return None
    arrs = [
        np.nan_to_num(np.asarray(f, dtype=np.float64)[..., :3], nan=0.0, posinf=0.0, neginf=0.0)
        for f in frames
    ]
    pair_maes: list[float] = []
    pair_luma_diffs: list[float] = []
    for prev_a, curr_a in zip(arrs[:-1], arrs[1:]):
        if prev_a.shape != curr_a.shape:
            continue
        pair_maes.append(float(np.mean(np.abs(curr_a - prev_a))))
        prev_l = prev_a[..., 0] * 0.2126 + prev_a[..., 1] * 0.7152 + prev_a[..., 2] * 0.0722
        curr_l = curr_a[..., 0] * 0.2126 + curr_a[..., 1] * 0.7152 + curr_a[..., 2] * 0.0722
        pair_luma_diffs.append(float(np.mean(np.abs(curr_l - prev_l))))
    if not pair_maes:
        return None
    return {
        "frames_used": len(frames),
        "frame_pairs": len(pair_maes),
        "mean_mae": round(sum(pair_maes) / len(pair_maes), 6),
        "p90_mae": round(percentile(pair_maes, 90.0) or 0.0, 6),
        "max_mae": round(max(pair_maes), 6),
        "mean_luma_diff": round(sum(pair_luma_diffs) / len(pair_luma_diffs), 6),
        "max_luma_diff": round(max(pair_luma_diffs), 6),
    }


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """I_x(a, b), 0 <= x <= 1 (no scipy)."""
    import math

    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t: float, df: float) -> float:
    """P(|T| > |t|) for Student's t with df (real, > 0) degrees of freedom."""
    import math

    if math.isnan(t):
        return 1.0
    t = abs(t)
    if math.isinf(t):
        return 0.0
    return regularized_incomplete_beta(df / 2.0, 0.5, df / (df + t * t))


def student_t_critical(df: float, alpha_two_sided: float) -> float:
    """Two-sided critical value c with P(|T| > c) = alpha_two_sided (= t_ppf(1 - alpha/2, df)).

    Safeguarded Newton iteration on log P (bracket + bisection fallback); no scipy."""
    import math
    from statistics import NormalDist

    if not 0.0 < alpha_two_sided < 1.0:
        raise ValueError("alpha_two_sided must be in (0, 1)")
    if df <= 0:
        raise ValueError("df must be positive")
    target = math.log(alpha_two_sided)
    log_norm = math.lgamma((df + 1.0) / 2.0) - math.lgamma(df / 2.0) - 0.5 * math.log(df * math.pi)

    def tail(c: float) -> float:
        return student_t_two_sided_p(c, df)

    z = NormalDist().inv_cdf(1.0 - alpha_two_sided / 2.0)
    c = z + (z ** 3 + z) / (4.0 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96.0 * df * df)
    lo, hi = 0.0, math.inf
    for _ in range(200):
        p = tail(c)
        h = (math.log(p) if p > 0.0 else -745.0) - target
        if abs(h) < 1e-13:
            break
        if h > 0.0:
            lo = c
        else:
            hi = c
        pdf = math.exp(log_norm - (df + 1.0) / 2.0 * math.log1p(c * c / df))
        slope = -2.0 * pdf / p if p > 0.0 else None
        nxt = c - h / slope if slope else None
        if nxt is None or not (lo < nxt < hi):
            nxt = 0.5 * (lo + hi) if math.isfinite(hi) else max(2.0 * c, 1.0)
        if abs(nxt - c) < 1e-13 * max(1.0, c):
            c = nxt
            break
        c = nxt
    return c


def student_t_ppf(p: float, df: float) -> float:
    """Quantile function of Student's t for p in (0.5, 1); e.g. student_t_ppf(0.975, 10) = 2.2281."""
    if not 0.5 < p < 1.0:
        raise ValueError("student_t_ppf supports 0.5 < p < 1")
    return student_t_critical(df, 2.0 * (1.0 - p))


def _welch(mean_c: float, var_c: float, n_c: int, mean_r: float, var_r: float, n_r: int) -> tuple[float, float, float]:
    """Welch's t, Welch-Satterthwaite df and the standard error of the mean difference."""
    import math

    vc, vr = var_c / n_c, var_r / n_r
    se2 = vc + vr
    diff = mean_c - mean_r
    if se2 <= 0.0:
        return (0.0 if diff == 0.0 else math.copysign(math.inf, diff)), float(n_c + n_r - 2), 0.0
    df = se2 * se2 / ((vc * vc / (n_c - 1)) + (vr * vr / (n_r - 1)))
    return diff / math.sqrt(se2), df, math.sqrt(se2)


ESTIMATOR_BIAS_CHANNELS = ("L", "R", "G", "B")


def _tile_seed_means(images, grid: int):
    """(K, grid, grid, 4) tile means of luminance, R, G, B per seed image (non-finite pixels -> 0)."""
    import numpy as np

    out = []
    for img in images:
        a = np.nan_to_num(np.asarray(img, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if a.ndim == 2:
            a = a[..., None]
        if a.shape[2] == 1:
            a = np.repeat(a, 3, axis=2)
        a = a[..., :3]
        lum = a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722
        chans = np.concatenate([lum[..., None], a], axis=2)
        h, w = chans.shape[:2]
        tiles = np.zeros((grid, grid, 4))
        for ty in range(grid):
            y0, y1 = ty * h // grid, (ty + 1) * h // grid
            for tx in range(grid):
                x0, x1 = tx * w // grid, (tx + 1) * w // grid
                if y1 > y0 and x1 > x0:
                    tiles[ty, tx] = chans[y0:y1, x0:x1].mean(axis=(0, 1))
        out.append(tiles)
    return np.stack(out)


def evaluate_estimator_bias(candidate_seeds, reference_seeds, *, grid: int = 8, alpha: float = 0.01,
                            eps: float = 1e-4) -> dict:
    """Statistical bias test of a rendering estimator against plain path tracing (Track R0).

    Inputs: two lists (each K >= 4) of linear float images (H x W x C), every one an independent
    seed of an UNDENOISED render at equal spp; candidate = the estimator under test (RIS, ReSTIR,
    ...), reference = plain path tracing. Denoised or tone-mapped images do not belong here: a
    denoiser's own bias would be mixed into the result.

    Statistic. For each of the grid x grid tiles and each channel (luminance, R, G, B) take every
    seed's tile mean, then Welch's t between the K candidate and K reference seed means, with the
    Welch-Satterthwaite degrees of freedom. A tile fails when |t| exceeds the two-sided Student-t
    critical value at alpha / (number of tests performed) (Bonferroni, so the family-wise false
    alarm rate of the whole image is about alpha; the null stays valid for any pixel noise, since only
    seed-to-seed variation of tile means enters). `passed` means no tile exceeds in any channel. A
    spatially cancelling bias (+3 % here, -3 % there) fails; the image-wide mean ratio is only reported.

    rel_bias = (candidate mean - reference mean) / reference mean. min_detectable_rel_bias is the
    relative bias at which |t| would just reach the critical value given this tile's noise (the
    test's resolution there: noisier tiles or smaller K detect only larger biases).
    Tests whose reference tile mean is below eps are skipped and counted (a tile counts as skipped
    when its luminance is skipped); a candidate that is non-zero where the reference is black is listed
    in skipped_candidate_nonzero (reported, not failed). If nothing could be tested, passed is False.
    """
    import math

    import numpy as np

    cand = list(candidate_seeds)
    ref = list(reference_seeds)
    if len(cand) < 4 or len(ref) < 4:
        raise ValueError(f"need at least 4 seeds per side, got {len(cand)} candidate / {len(ref)} reference")
    shapes = {tuple(np.shape(im)) for im in cand + ref}
    if len(shapes) != 1:
        raise ValueError(f"all seed images must share one shape, got {sorted(shapes)}")
    g = max(1, int(grid))
    kc, kr = len(cand), len(ref)
    tc = _tile_seed_means(cand, g)
    tr = _tile_seed_means(ref, g)
    mc, mr = tc.mean(axis=0), tr.mean(axis=0)
    vc, vr = tc.var(axis=0, ddof=1), tr.var(axis=0, ddof=1)

    # (ty, tx, channel index) -> test; first pass decides which tests run (Bonferroni count).
    tests = [(ty, tx, ci) for ty in range(g) for tx in range(g) for ci in range(4) if mr[ty, tx, ci] >= eps]
    n_tests = len(tests)
    skipped_tiles = [(ty, tx) for ty in range(g) for tx in range(g) if mr[ty, tx, 0] < eps]
    skipped_cand_nonzero = [
        {"tile": [ty, tx], "candidate_mean": round(float(mc[ty, tx, 0]), 8)}
        for ty, tx in skipped_tiles if mc[ty, tx, 0] >= eps
    ]
    alpha_test = alpha / n_tests if n_tests else alpha
    nominal_df = float(kc + kr - 2)
    nominal_critical = student_t_critical(nominal_df, alpha_test) if n_tests else None

    tile_rows: dict[tuple[int, int], dict] = {}
    worst = None
    exceeded = 0
    for ty, tx, ci in tests:
        t, df, se = _welch(float(mc[ty, tx, ci]), float(vc[ty, tx, ci]), kc,
                           float(mr[ty, tx, ci]), float(vr[ty, tx, ci]), kr)
        crit = student_t_critical(df, alpha_test)
        ref_mean = float(mr[ty, tx, ci])
        rel = (float(mc[ty, tx, ci]) - ref_mean) / ref_mean
        entry = {
            "rel_bias": round(rel, 6),
            "t": None if math.isinf(t) else round(t, 4),
            "df": round(df, 3),
            "critical_t": round(crit, 4),
            "min_detectable_rel_bias": round(crit * se / ref_mean, 6),
            "exceeds": bool(abs(t) > crit),
        }
        if math.isinf(t):
            entry["t"] = "inf" if t > 0 else "-inf"
        name = ESTIMATOR_BIAS_CHANNELS[ci]
        row = tile_rows.setdefault((ty, tx), {"tile": [ty, tx]})
        if name == "L":
            row.update(entry)
            row["reference_mean"] = round(ref_mean, 8)
        else:
            row.setdefault("channels", {})[name] = entry
        if entry["exceeds"]:
            exceeded += 1
        score = abs(t) / crit
        if worst is None or score > worst["_score"]:
            worst = {"_score": score, "tile": [ty, tx], "channel": name, **entry}
    if worst is not None:
        worst.pop("_score")

    tiles_out = [tile_rows[k] for k in sorted(tile_rows)]
    for row in tiles_out:
        row["exceeds_any_channel"] = bool(row.get("exceeds") or any(
            c["exceeds"] for c in row.get("channels", {}).values()))
    lum_mean_c, lum_mean_r = float(mc[..., 0].mean()), float(mr[..., 0].mean())
    return {
        "passed": bool(n_tests > 0 and exceeded == 0),
        "reason": None if n_tests > 0 else "no tile had a reference mean above eps: nothing was tested",
        "tiles": tiles_out,
        "tiles_total": g * g,
        "tiles_tested": g * g - len(skipped_tiles),
        "tiles_skipped": len(skipped_tiles),
        "tests_performed": n_tests,
        "tests_exceeding": exceeded,
        "skipped_candidate_nonzero": skipped_cand_nonzero,
        "worst_tile": worst,
        "overall_mean_ratio": round(lum_mean_c / lum_mean_r, 6) if lum_mean_r > 0 else None,
        "K": kc if kc == kr else min(kc, kr),
        "k_candidate": kc,
        "k_reference": kr,
        "grid": g,
        "alpha": alpha,
        "alpha_per_test": alpha_test,
        "critical_t": None if nominal_critical is None else round(nominal_critical, 4),
        "critical_t_df": nominal_df,
        "eps": eps,
        "channels": list(ESTIMATOR_BIAS_CHANNELS),
    }


def summarise_viewport_nav(record: dict) -> dict:
    """Aggregate per-mode navigation timing, latency, syncs, process memory footprint (unified CPU+GPU),
    stability & bias metrics (Track R0)."""
    modes = record.get("modes") or {}
    summary_rows = []
    for mode_key, entry in modes.items():
        steps = entry.get("steps") or []
        refreshes = [float(s["refresh_ms"]) for s in steps if s.get("refresh_ms") is not None]
        probe_sum = summarise_nav_probes(entry.get("nav_probes") or [])
        nav_m = entry.get("nav_metrics") or {}
        copy_vals = [float(s["copy_ms"]) for s in steps if s.get("copy_ms") is not None]
        wait_vals = [float(s["wait_ms"]) for s in steps if s.get("wait_ms") is not None]
        reset_vals = [float(s["reset_ms"]) for s in steps if s.get("reset_ms") is not None]
        draw_vals = [float(s["draw_ms"]) for s in steps if s.get("draw_ms") is not None]
        exec_vals = [float(s["exec_ms"]) for s in steps if s.get("exec_ms") is not None]
        samples = sorted(int(s["sample"]) for s in steps if s.get("sample") is not None)
        hf_motion = [float(s["hf_energy"]) for s in steps if s.get("hf_energy") is not None]
        eff_sizes = [tuple(s["effective_size"]) for s in steps if s.get("effective_size")]
        stop_hf = entry.get("stop_hf_energy")
        motion_hf_mean = (sum(hf_motion) / len(hf_motion)) if hf_motion else None
        hf_ratio = (
            round(motion_hf_mean / max(float(stop_hf), 1e-6), 4)
            if motion_hf_mean is not None and stop_hf is not None
            else None
        )
        p50_refresh = percentile(refreshes, 50.0)
        p90_refresh = percentile(refreshes, 90.0)
        footprint = entry.get("process_footprint_mb") or {}
        stability = entry.get("temporal_stability")
        bias = entry.get("bias_test")
        summary_rows.append({
            "mode": mode_key,
            "denoiser": entry.get("denoiser"),
            "upscale": entry.get("upscale"),
            "steps": len(steps),
            "refresh_ms_median": round(p50_refresh, 2) if p50_refresh is not None else None,
            "refresh_ms_p50": round(p50_refresh, 2) if p50_refresh is not None else None,
            "refresh_ms_p90": round(p90_refresh, 2) if p90_refresh is not None else None,
            "refresh_ms_max": round(max(refreshes), 2) if refreshes else None,
            "refresh_ms_mean": round(sum(refreshes) / len(refreshes), 2) if refreshes else None,
            "edit_to_image_ms_p50": probe_sum["edit_to_image_ms_p50"],
            "edit_to_image_ms_p90": probe_sum["edit_to_image_ms_p90"],
            "edit_to_pixel_ms_p50": probe_sum["edit_to_pixel_ms_p50"],
            "edit_to_pixel_ms_p90": probe_sum["edit_to_pixel_ms_p90"],
            "e2p_probes": probe_sum["probes"],
            "e2p_valid": probe_sum["e2p_valid"],
            "e2p_timeouts": probe_sum["e2p_timeouts"],
            "syncs_per_image_p50": nav_m.get("syncs_per_image_p50"),
            "syncs_per_image_p90": nav_m.get("syncs_per_image_p90"),
            "d2h_per_image_p50": nav_m.get("d2h_per_image_p50"),
            "d2h_per_image_p90": nav_m.get("d2h_per_image_p90"),
            "nav_images_per_s": nav_m.get("nav_images_per_s"),
            "nav_fresh_images_per_s": nav_m.get("nav_fresh_images_per_s"),
            "nav_max_image_gap_ms": nav_m.get("nav_max_image_gap_ms"),
            "process_footprint_before_mb": footprint.get("before_mb"),
            "process_footprint_motion_peak_mb": footprint.get("motion_peak_mb"),
            "process_footprint_after_mb": footprint.get("after_mb"),
            "process_footprint_delta_mb": footprint.get("delta_mb"),
            "temporal_stability": stability,
            "bias_test": bias,
            "copy_ms_mean": round(sum(copy_vals) / len(copy_vals), 2) if copy_vals else None,
            "copy_ms_max": round(max(copy_vals), 2) if copy_vals else None,
            "wait_ms_mean": round(sum(wait_vals) / len(wait_vals), 2) if wait_vals else None,
            "reset_ms_mean": round(sum(reset_vals) / len(reset_vals), 2) if reset_vals else None,
            "draw_ms_mean": round(sum(draw_vals) / len(draw_vals), 2) if draw_vals else None,
            "exec_ms_mean": round(sum(exec_vals) / len(exec_vals), 2) if exec_vals else None,
            "sample_median": samples[len(samples) // 2] if samples else None,
            "effective_size": list(eff_sizes[-1]) if eff_sizes else None,
            "motion_grain_mae": entry.get("motion_grain_mae"),
            "edge_ghost_mae": entry.get("edge_ghost_mae"),
            "motion_hf_energy": round(motion_hf_mean, 6) if motion_hf_mean is not None else None,
            "stop_hf_energy": round(float(stop_hf), 6) if stop_hf is not None else None,
            "hf_energy_ratio": hf_ratio,
            "stop_converge_s": entry.get("stop_converge_s"),
            "stop_status": entry.get("stop_status"),
        })
    return {
        "scene": record.get("scene"),
        "requested_modes": record.get("requested_modes") or list(modes.keys()),
        "rows": summary_rows,
    }


def viewport_nav_check_reasons(record: dict) -> dict:
    """Why a probe-based check is False: {check name: reason}. Empty when both hold. A mode needs at
    least 6 non-None edit_to_pixel_ms probes and per-image sync / d2h counts."""
    requested = list(record.get("requested_modes") or [])
    modes = record.get("modes") or {}
    out: dict = {}
    if not (requested and all(m in modes and modes[m].get("steps") for m in requested)):
        reason = "not all requested modes ran"
        return {"edit_to_pixel_recorded": reason, "syncs_per_image_recorded": reason}
    bad = []
    for m in requested:
        valid = summarise_nav_probes(modes[m].get("nav_probes") or [])["e2p_valid"]
        if valid < 6:
            bad.append(f"{m}: {valid} edit_to_pixel probes (need 6)")
    if bad:
        out["edit_to_pixel_recorded"] = "; ".join(bad)
    bad = []
    for m in requested:
        nm = modes[m].get("nav_metrics") or {}
        if nm.get("syncs_per_image_p50") is None or nm.get("d2h_per_image_p50") is None:
            bad.append(f"{m}: no per-image syncs/d2h counts")
    if bad:
        out["syncs_per_image_recorded"] = "; ".join(bad)
    return out


def evaluate_viewport_nav_checks(record: dict) -> dict:
    """Compute pass/fail checks for the viewport_nav GUI probe (including Track R0 metrics)."""
    requested = list(record.get("requested_modes") or [])
    modes = record.get("modes") or {}
    all_ran = bool(requested) and all(m in modes and bool(modes[m].get("steps")) for m in requested)
    timings_ok = all_ran and all(
        all(s.get("refresh_ms") is not None and float(s["refresh_ms"]) > 0.0 for s in modes[m]["steps"])
        for m in requested
    )
    # The probes (real edit -> pixel) and the per-image counts must exist; a check is never None.
    reasons = viewport_nav_check_reasons(record)
    e2p_ok = all_ran and "edit_to_pixel_recorded" not in reasons
    syncs_ok = all_ran and "syncs_per_image_recorded" not in reasons
    stop_ok = all_ran and all(modes[m].get("stop_status") == "ok" for m in requested)
    grain_ok = all_ran and all(
        modes[m].get("motion_grain_mae") is not None and modes[m].get("stop_hf_energy") is not None
        for m in requested
    )
    stabilities = [modes[m].get("temporal_stability") for m in requested if m in modes]
    stability_ok = (
        (all(isinstance(t, dict) and t.get("mean_mae") is not None for t in stabilities)
         if any(t is not None for t in stabilities) else None)
        if all_ran else False
    )
    checks = {
        "all_modes_ran": all_ran,
        "refresh_timings_recorded": timings_ok,
        "edit_to_pixel_recorded": e2p_ok,
        "syncs_per_image_recorded": syncs_ok,
        "stop_converged": stop_ok,
        "grain_metrics_recorded": grain_ok,
        "temporal_stability_recorded": stability_ok,
        "no_new_errors": int(record.get("new_errors") or 0) == 0,
    }
    bias_entries = [modes[m].get("bias_test") for m in requested if m in modes and modes[m].get("bias_test") is not None]
    if bias_entries:
        checks["bias_test_passed"] = all(bool(b.get("passed")) for b in bias_entries)
    return checks


# --------------------------------------------------------------------------- presentsoak (Track R2)

import re as _re

_METAL_PRESENT_LINE = _re.compile(
    r"\[silica_metal_present\] frames=(\d+) dropped=(\d+) gpu_errors=(\d+) blit_fail=(\d+) "
    r"max_blit_gpu_ms=([0-9.]+)")

# hdCycles' image lines carry fw/fh = the Hydra render buffer size. Measured on audit25/audit26 runs
# (Retina Mac, panel 3630x1398 from M3dView.portWidth/portHeight): fw equals the port width and fh the
# port height (Viewport 2.0 / no MtoA) or 2 px less (MtoA passes), so the ratio is 1.0 (no Retina factor
# between Maya's port size and the buffer) with a 2 px tolerance per axis.
SOAK_SIZE_RATIO = 1.0
SOAK_SIZE_TOL_PX = 2
SOAK_STILL_MAE_MAX = 0.01
SOAK_DURATION_FRACTION = 0.95


def soak_image_valid(img, *, min_mean: float = 0.005, min_std: float = 1e-4) -> tuple[bool, str]:
    """(valid, reason): finite, not (nearly) black and not a uniform fill. img: float array in [0, 1]."""
    import numpy as np

    arr = np.asarray(img, dtype=np.float64)
    if arr.size == 0:
        return False, "empty image"
    if not np.all(np.isfinite(arr)):
        return False, "non-finite pixels"
    mean = float(arr.mean())
    if mean < min_mean:
        return False, f"mean {mean:.5f} is about zero"
    std = float(arr.std())
    if std < min_std:
        return False, f"uniform image (std {std:.6f})"
    return True, ""


def soak_size_matches(fw, fh, port_w, port_h, *, ratio: float = SOAK_SIZE_RATIO,
                      tol_px: int = SOAK_SIZE_TOL_PX) -> bool:
    """The image line's full size against the panel port size: port * ratio within tol_px per axis."""
    try:
        return (abs(float(fw) - float(port_w) * ratio) <= tol_px
                and abs(float(fh) - float(port_h) * ratio) <= tol_px)
    except (TypeError, ValueError):
        return False


def parse_metal_present_lines(text: str) -> list[dict]:
    """The driver teardown lines "[silica_metal_present] frames=.. dropped=.. gpu_errors=.. blit_fail=..
    max_blit_gpu_ms=.." of a maya.log, in order."""
    rows = []
    for m in _METAL_PRESENT_LINE.finditer(text or ""):
        rows.append({"frames": int(m.group(1)), "dropped": int(m.group(2)), "gpu_errors": int(m.group(3)),
                     "blit_fail": int(m.group(4)), "max_blit_gpu_ms": float(m.group(5))})
    return rows


def summarise_metal_present(rows: list[dict]) -> dict | None:
    """All teardown lines of a run in one dict (counts summed, max blit time maximised); None without a line."""
    if not rows:
        return None
    return {"drivers": len(rows),
            "frames": sum(r["frames"] for r in rows),
            "dropped": sum(r["dropped"] for r in rows),
            "gpu_errors": sum(r["gpu_errors"] for r in rows),
            "blit_fail": sum(r["blit_fail"] for r in rows),
            "max_blit_gpu_ms": max(r["max_blit_gpu_ms"] for r in rows)}


def present_soak_check_reasons(record: dict) -> dict:
    """{check name: why it is False} for the presentsoak record; empty when every check holds."""
    out: dict = {}
    duration = float(record.get("duration_s") or 0.0)
    ran = float(record.get("ran_s") or 0.0)
    if duration <= 0 or ran < SOAK_DURATION_FRACTION * duration:
        out["soak_full_duration"] = f"ran {ran:.1f} s of {duration:.1f} s (need {SOAK_DURATION_FRACTION:.0%})"
    events = list(record.get("events") or [])
    resize_s = float(record.get("resize_sec") or 0.0)
    need = max(1, int(duration / resize_s) - 1) if resize_s > 0 else 1
    if len(events) < need:
        out["resize_events_ran"] = f"{len(events)} resize events, need >= {need}"
    bad = [f"#{i} {e.get('kind')}: {e.get('valid_reason') or 'no valid flag'}"
           for i, e in enumerate(events) if e.get("valid") is not True]
    if not events:
        out["frames_valid"] = "no events grabbed"
    elif bad:
        out["frames_valid"] = "; ".join(bad[:5])
    bad = [f"#{i} {e.get('kind')}: image {e.get('fw')}x{e.get('fh')} vs port {e.get('port')}"
           for i, e in enumerate(events) if e.get("size_ok") is not True]
    if not events:
        out["sizes_follow_panel"] = "no events"
    elif bad:
        out["sizes_follow_panel"] = "; ".join(bad[:5])
    bad = [f"#{i} {e.get('kind')}: mae {e.get('still_mae')}"
           for i, e in enumerate(events)
           if e.get("still_mae") is None or not float(e["still_mae"]) < SOAK_STILL_MAE_MAX]
    if not events:
        out["still_image_stable"] = "no events"
    elif bad:
        out["still_image_stable"] = "; ".join(bad[:5])
    present = record.get("present_counts") or {}
    requested = "metal" if record.get("metal_present_requested") else "cpu"
    wrong = {k: v for k, v in present.items() if k != requested}
    if not present.get(requested):
        out["present_as_requested"] = f"no image line with present={requested} after warm-up (counts {present})"
    elif wrong:
        out["present_as_requested"] = f"image lines with another present than {requested}: {wrong}"
    teardown = record.get("teardown")
    if teardown is None:
        if record.get("metal_present_requested"):
            out["no_gpu_errors"] = "no [silica_metal_present] teardown line in maya.log"
    elif int(teardown.get("gpu_errors") or 0) or int(teardown.get("blit_fail") or 0):
        out["no_gpu_errors"] = f"gpu_errors={teardown.get('gpu_errors')} blit_fail={teardown.get('blit_fail')}"
    if int(record.get("new_errors") or 0):
        out["no_new_errors"] = f"{record.get('new_errors')} new errors"
    return out


def evaluate_present_soak_checks(record: dict) -> dict:
    """Pass/fail checks of the presentsoak GUI step (never None). With the CPU path as control
    (metal_present_requested false) no_gpu_errors holds without a teardown line."""
    reasons = present_soak_check_reasons(record)
    names = ["soak_full_duration", "resize_events_ran", "frames_valid", "sizes_follow_panel",
             "still_image_stable", "present_as_requested", "no_gpu_errors", "no_new_errors"]
    return {n: n not in reasons for n in names}


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def load_cpu(path: Path) -> list[tuple[float, float]]:
    """(wall, Maya's CPU seconds) from the runner's samples of `ps -o time=` ([[h:]m:]s.cc)."""
    if not path.is_file():
        return []
    out = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            seconds = 0.0
            for field in parts[1].split(":"):
                seconds = seconds * 60 + float(field)
        except ValueError:
            continue
        if out and seconds < out[-1][1]:
            continue  # a sample while Maya exits reads 0:00.00
        out.append((float(parts[0]), seconds))
    return out


def shown_at(reads: list[float], post: list[float], wall: float) -> float | None:
    """When an image handed over at wall is on screen: the end of the first draw whose read of
    hdCycles' buffers (the timing log's "draw" lines) comes after it; runs without those lines:
    the first draw that ends after it."""
    if reads:
        read = next((t for t in reads if t >= wall), None)
        return next((t for t in post if t >= read), None) if read is not None else None
    return next((t for t in post if t >= wall), None)


def cpu_cores(cpu: list[tuple[float, float]], start: float, end: float) -> float | None:
    """Maya's average CPU in cores between start and end (the samples nearest inside)."""
    inside = [s for s in cpu if start <= s[0] <= end]
    if len(inside) < 2 or inside[-1][0] - inside[0][0] < 0.3:
        return None
    return round((inside[-1][1] - inside[0][1]) / (inside[-1][0] - inside[0][0]), 3)


def latency(results: dict, timing: list[dict], redraws: list[float], cpu=(), draws=()) -> list[dict]:
    edits = results.get("latency_edits") or []
    out = []
    for i, edit in enumerate(edits):
        start = edit["wall"]
        end = edits[i + 1]["wall"] if i + 1 < len(edits) else float("inf")
        rows = [r for r in timing if start < r["wall"] < end]
        first = rows[0] if rows else None
        full = next((r for r in rows if r["ew"] == r["fw"] and r["eh"] == r["fh"]), None)
        final = next((r for r in rows if r["kind"] == "final"), None)
        shown = shown_at(draws, redraws, first["wall"]) if first else None
        # The edit's own window (the step's next action, e.g. turning denoising on, comes after it).
        idle_end = min(end, start + float(results.get("edit_window", 6.0))) - 0.2
        out.append({
            "scene": edit["scene"], "what": edit["what"],
            "response_s": round(first["wall"] - start, 3) if first else None,
            "full_res_s": round(full["wall"] - start, 3) if full else None,
            "converged_s": round(final["wall"] - start, 3) if final else None,
            "shown_s": round(shown - start, 3) if shown and shown < end else None,
            "images": len(rows),
            "cpu_render": cpu_cores(cpu, start, final["wall"]) if final else None,
            "cpu_idle": cpu_cores(cpu, final["wall"] + 0.5, idle_end) if final else None,
        })
    return out


def redraw_wait(results: dict, timing: list[dict], redraws: list[float], draws=()) -> dict | None:
    """Wait from each image hdCycles hands to Hydra during the latency step to the end of the
    panel's first draw that starts after it (ms): median, p90 and max over the images shown within
    2 s, how many, and how many no draw showed within 2 s ("missed": a lost redraw would land
    there; the last images before an edit's idle wait can too when nothing draws again)."""
    edits = results.get("latency_edits") or []
    if not edits or not redraws:
        return None
    start, end = edits[0]["wall"], edits[-1]["wall"] + 30.0
    waits, missed = [], 0
    for row in timing:
        if start < row["wall"] < end:
            shown = shown_at(draws, redraws, row["wall"])
            if shown is not None and shown - row["wall"] < 2.0:
                waits.append((shown - row["wall"]) * 1000)
            else:
                missed += 1
    if not waits:
        return None
    waits.sort()
    return {"median": round(waits[len(waits) // 2], 1), "p90": round(waits[int(len(waits) * 0.9)], 1),
            "max": round(waits[-1], 1), "images": len(waits), "missed": missed,
            "draw_reads": bool(draws)}


def idle_restart_evidence(timing: list[dict], start: float, end: float) -> dict:
    """A restart can emit both a zero-sample update and a new final."""
    updates = finals = paired = 0
    for row in timing:
        if start < row["wall"] <= end:
            if row["kind"] == "update" and row["sample"] == 0:
                updates += 1
            elif row["kind"] == "final":
                finals += 1
                if paired < updates:
                    paired += 1
    return {"idle_restarts": updates + finals - paired, "idle_zero_sample_updates": updates,
            "idle_extra_finals": finals}


def summarise_scene(scene: dict) -> dict:
    steps, scrub = scene.get("frames", []), scene.get("scrub", {})
    samples = scene.get("spp")

    def converged(row):
        return (samples is not None and row.get("status") == "ok" and row.get("samples") == samples
                and row.get("converged_s") is not None)

    def evaluated(row):
        return row.get("rig_evaluation_s") is not None

    comparison = scene.get("view_vs_final", {})
    checks = {
        "adaptive_disabled": scene.get("adaptive") is False,
        "opened_frame_converged": converged(scene.get("opened_frame", {})),
        "final_comparison_recorded": not comparison.get("error") and comparison.get("mean_ratio") is not None,
        "idle_stable": (scene.get("idle_seconds") or 0) >= 9.5 and scene.get("idle_restarts") == 0,
        "ten_frame_steps_converged": len(steps) == 10 and all(
            converged(row) and evaluated(row) and row.get("first_image_s") is not None for row in steps),
        "scrub_converged": converged(scrub) and len(scrub.get("edits", [])) == 10
        and all(evaluated(row) for row in scrub["edits"]),
    }
    return {**scene, "checks": checks}


def summarise(folder: Path) -> dict:
    results = json.loads((folder / "results.json").read_text()) if (folder / "results.json").is_file() else {}
    timing = load_jsonl(folder / "timing.jsonl")
    marks = json.loads((folder / "redraws.json").read_text()) if (folder / "redraws.json").is_file() else {}
    redraws = sorted(marks.get("post", []))
    draws = sorted(r["wall"] for r in timing if r.get("kind") == "draw")
    timing = [r for r in timing if r.get("kind") != "draw"]  # the images
    cpu = load_cpu(folder / "cpu.log")
    summary = {"pass": folder.name, "mtoa": results.get("mtoa_loaded"), "spp": results.get("spp"),
               "app_nap_prevented": results.get("app_nap_prevented"),
               "viewport_pixels": results.get("viewport_pixels"), "errors": results.get("errors", []),
               "wiring": results.get("wiring", {}).get("checks"),
               "module_has_cycles": results.get("wiring", {}).get("module_has_cycles"),
               "look": [{k: r.get(k) for k in ("label", "mean_ratio", "tile_ratio_median", "tile_ratio_p10_p90",
                                               "structure_corr", "pixels_within_10pct", "converge_s", "error")}
                        for r in results.get("look", [])],
               "lights": [{k: r.get(k) for k in ("label", "mean_ratio", "tile_ratio_median", "structure_corr", "error")}
                          for r in results.get("lights", []) + results.get("dome", []) + results.get("camera", []) + results.get("curves", [])
                          + results.get("objects", []) + results.get("motion", []) + results.get("open", [])],
               "look_checks": results.get("look_checks"), "motion_checks": results.get("motion_checks"),
               "texrefresh_checks": results.get("texrefresh_checks"),
               "texrefresh": {key: (results.get("texrefresh") or {}).get(key) for key in
                              ("luminance_ratio", "external_progress", "added_tile_progress")},
               "open_checks": results.get("open_checks"), "open_timing": results.get("open_timing"),
               "scene": summarise_scene(results.get("scene") or {}) if
               ("scene" in results or "scene" in (results.get("ran") or [])) else None,
               "icons": results.get("icons", {}), "icons_env": results.get("icons_env"),
               "icons_checks": results.get("icons_checks"),
               "rslayout": results.get("rslayout"), "rslayout_checks": results.get("rslayout_checks"),
               "displaced_checks": results.get("displaced_checks"), "displaced_look": results.get("displaced_look"),
               "displaced_textured_look": results.get("displaced_textured_look"),
               "displaced_texture_while_hidden_look": results.get("displaced_texture_while_hidden_look"),
               "ran": results.get("ran"),
               "camera_checks": results.get("camera_checks"), "camera_framing": results.get("camera_framing"),
               "curve_checks": results.get("curve_checks"), "object_checks": results.get("object_checks"),
               "light_attr_missing": results.get("light_attr_missing"),
               "metalfx": results.get("metalfx"), "metalfx_checks": results.get("metalfx_checks"),
               "metalfxdeform": results.get("metalfxdeform"),
               "metalfxdeform_checks": results.get("metalfxdeform_checks"),
               "viewport_nav": summarise_viewport_nav(results["viewport_nav"]) if "viewport_nav" in results else None,
               "viewport_nav_checks": results.get("viewport_nav_checks"),
               "heavy": results.get("heavy"), "build_s": results.get("build_s"),
               "latency": latency(results, timing, redraws, cpu, draws),
               "redraw_wait_ms": redraw_wait(results, timing, redraws, draws), "redraw": results.get("redraw")}
    (folder / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main(argv: list[str]) -> int:
    """Exit 1 for recorded errors, failed checks or an unfinished icon case."""
    failed = False
    for arg in argv:
        s = summarise(Path(arg))
        checks = {**(s["wiring"] or {}), **(s["look_checks"] or {}), **(s["camera_checks"] or {}),
                  **(s["curve_checks"] or {}), **(s["object_checks"] or {}), **(s["motion_checks"] or {}),
                  **(s["texrefresh_checks"] or {}), **(s["metalfx_checks"] or {}),
                  **(s["metalfxdeform_checks"] or {}),
                  **(s["open_checks"] or {}), **(s["displaced_checks"] or {}),
                  **(s["rslayout_checks"] or {})}
        failed |= bool(s["errors"]) or any(v is False or v is None for v in checks.values())
        # viewport_nav's optional R0 metrics report None when they were not measured: only False fails.
        failed |= any(v is False for v in (s["viewport_nav_checks"] or {}).values())
        if "displaced" in (s.get("ran") or []) and not s["displaced_checks"]:
            failed = True  # the step ran but left no checks (it stopped early)
            print("  displaced: no checks recorded")
        if "rslayout" in (s.get("ran") or []) and not s["rslayout_checks"]:
            failed = True
            print("  rslayout: no checks recorded")
        if "texrefresh" in (s.get("ran") or []) and not s["texrefresh_checks"]:
            failed = True
            print("  texrefresh: no checks recorded")
        if "metalfx" in (s.get("ran") or []) and not s["metalfx_checks"]:
            failed = True
            print("  metalfx: no checks recorded")
        if "metalfxdeform" in (s.get("ran") or []) and not s["metalfxdeform_checks"]:
            failed = True
            print("  metalfxdeform: no checks recorded")
        if "viewport_nav" in (s.get("ran") or []) and not s["viewport_nav_checks"]:
            failed = True
            print("  viewport_nav: no checks recorded")
        print(f"== {s['pass']} (mtoa={s['mtoa']}, spp={s['spp']}, viewport {s['viewport_pixels']}, "
              f"App Nap prevented: {s['app_nap_prevented']})")
        if s["errors"]:
            print("  errors:", *(e.strip().splitlines()[-1] for e in s["errors"]), sep="\n    ")
        if s["wiring"] is not None:
            print("  module lists HdCyclesPlugin:", s["module_has_cycles"])
            for k, v in s["wiring"].items():
                print(f"  wiring {k}: {v}")
        for k, v in (s["rslayout_checks"] or {}).items():
            print(f"  {k}: {v}")
        for tab, found in (s["rslayout"] or {}).items():
            for item in found["clipped"] + found["overflow"]:
                print(f"  rslayout {tab}: {item}")
        for k, v in (s["look_checks"] or {}).items():
            print(f"  look {k}: {v}")
        for k, v in (s["motion_checks"] or {}).items():
            print(f"  motion {k}: {v}")
        for k, v in (s["texrefresh_checks"] or {}).items():
            print(f"  texrefresh {k}: {v}")
        detail = s.get("texrefresh") or {}
        detail_keys = ("luminance_ratio", "external_progress", "added_tile_progress")
        if any(detail.get(key) is not None for key in detail_keys):
            print(f"  texrefresh detail: {json.dumps({key: detail.get(key) for key in detail_keys})}")
        for k, v in (s["open_checks"] or {}).items():
            print(f"  open {k}: {v}")
        if s["open_timing"]:
            print(f"  open timing: {s['open_timing']}")
        if s["scene"] is not None:
            scene = s["scene"]
            failed |= not all(scene["checks"].values())
            print(f"  scene frame {scene.get('frame')} at {scene.get('spp')} spp · "
                  f"idle {scene.get('idle_seconds')} s · {scene.get('idle_restarts')} restarts")
            for key, value in scene["checks"].items():
                print(f"  scene {key}: {value}")
            if comparison := scene.get("view_vs_final"):
                print(f"  scene look: mean {comparison.get('mean_ratio')}  corr {comparison.get('structure_corr')}  "
                      f"{comparison.get('error') or ''}")
            for row in scene.get("frames", []):
                print(f"  scene {row.get('frame')}: rig {row.get('rig_evaluation_s')} s  "
                      f"first {row.get('first_image_s')} s  converged {row.get('converged_s')} s")
            if scrub := scene.get("scrub"):
                print(f"  scene after scrub: converged {scrub.get('converged_s')} s")
        for name, result in s["icons"].items():
            survived = result["survived"]
            failed |= not survived
            print(f"  icons {name}: {'survived' if survived else 'did not survive'}")
        for k, v in (s["icons_checks"] or {}).items():
            failed |= v is False
            print(f"  icons {k}: {v}")
        for k, v in (s["displaced_checks"] or {}).items():
            print(f"  displaced {k}: {v}")
        for name in ("displaced_look", "displaced_texture_while_hidden_look", "displaced_textured_look"):
            if s.get(name):
                print(f"  {name.replace('_', ' ')}: " + json.dumps({k: s[name].get(k) for k in
                                                                  ("mean_ratio", "structure_corr", "pixels_within_10pct",
                                                                   "pixels_within_10pct_box3", "error")}))
        for k, v in (s["camera_checks"] or {}).items():
            print(f"  camera {k}: {v} (window error {(s['camera_framing'] or {}).get(k.removeprefix('framing_'))})")
        for k, v in (s["curve_checks"] or {}).items():
            print(f"  curves {k}: {v}")
        for k, v in (s["object_checks"] or {}).items():
            print(f"  objects {k}: {v}")
        for k, v in (s["metalfx_checks"] or {}).items():
            print(f"  metalfx {k}: {v}")
        if mfx := s.get("metalfx"):
            for scale_key in ("1x", "2x"):
                if scale_key in mfx:
                    row = mfx[scale_key]
                    cam_t = row.get("camera_move") or {}
                    frm_t = row.get("frame_step") or {}
                    print(f"  metalfx {scale_key}: camera first={cam_t.get('first_image_s')}s "
                          f"conv={cam_t.get('converged_s')}s  "
                          f"frame first={frm_t.get('first_image_s')}s conv={frm_t.get('converged_s')}s")
            if roundtrip := mfx.get("oidn_roundtrip"):
                print(f"  metalfx oidn_roundtrip: mean {roundtrip.get('mean_ratio')}  "
                      f"corr {roundtrip.get('structure_corr')}  {roundtrip.get('error') or ''}")
        for k, v in (s["metalfxdeform_checks"] or {}).items():
            print(f"  metalfxdeform {k}: {v}")
        if mfxd := s.get("metalfxdeform"):
            if mfxd.get("skipped"):
                print(f"  metalfxdeform skipped: {mfxd.get('reason')}")
            else:
                print(f"  metalfxdeform mean MAE: off={mfxd.get('off_mean_mae')}  "
                      f"on={mfxd.get('on_mean_mae')}  "
                      f"frames={mfxd.get('num_frames')}  view_spp={mfxd.get('view_spp')}  "
                      f"final_spp={mfxd.get('final_spp')}")
        for k, v in (s["viewport_nav_checks"] or {}).items():
            print(f"  viewport_nav {k}: {v}")
        if vpnav := s.get("viewport_nav"):
            print(f"  viewport_nav scene: {vpnav.get('scene')}")
            for row in vpnav.get("rows") or []:
                stab = row.get("temporal_stability") or {}
                bias = row.get("bias_test") or {}
                bias_str = f"  bias={'PASS' if bias.get('passed') else 'FAIL'}" if bias else ""
                print(f"  viewport_nav {row['mode']:<12} refresh_ms p50={row.get('refresh_ms_p50')} "
                      f"p90={row['refresh_ms_p90']} max={row['refresh_ms_max']}  "
                      f"e2i_ms p50={row.get('edit_to_image_ms_p50')}/p90={row.get('edit_to_image_ms_p90')}  "
                      f"e2p_ms p50={row.get('edit_to_pixel_ms_p50')}/p90={row.get('edit_to_pixel_ms_p90')} "
                      f"(timeouts {row.get('e2p_timeouts')})  "
                      f"nav_img/s={row.get('nav_images_per_s')} nav_fresh/s={row.get('nav_fresh_images_per_s')}  "
                      f"max_gap_ms={row.get('nav_max_image_gap_ms')}  "
                      f"syncs/img p50={row.get('syncs_per_image_p50')}  d2h/img p50={row.get('d2h_per_image_p50')}  "
                      f"footprint_mb={row.get('process_footprint_after_mb')}(+{row.get('process_footprint_delta_mb')})  "
                      f"static_mae={stab.get('mean_mae')}  "
                      f"grain_mae={row['motion_grain_mae']}  edge_ghost={row.get('edge_ghost_mae')}  "
                      f"stop_conv={row['stop_converge_s']}s{bias_str}")
        for row in s["look"] + s["lights"]:
            print(f"  {row['label']:<28} mean {row.get('mean_ratio')}  tiles {row.get('tile_ratio_median')}  "
                  f"corr {row.get('structure_corr')}  {row.get('error') or ''}")
        for row in s["latency"]:
            print(f"  {row['scene']:<9} {row['what']:<18} response {row['response_s']}  full {row['full_res_s']}  "
                  f"converged {row['converged_s']}  shown {row['shown_s']}  ({row['images']} images)  "
                  f"cpu {row['cpu_render']} / idle {row['cpu_idle']}")
        if s["redraw_wait_ms"]:
            print(f"  image -> redraw ms: {s['redraw_wait_ms']}  redraw: {s['redraw']}")
    if failed:
        print("FAILED: errors or checks that did not pass (above)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
