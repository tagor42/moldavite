"""Auto-triage a Maya scene whose Moldavite render differs in brightness from Arnold (kick).

mayapy tests/auto_triage.py SCENE.ma|mb OUT_DIR [--camera CAM] [--width W] [--spp N]
    [--device cpu|metal] [--stage-timeout SECONDS] [--arnold-cache DIR]
    [--tolerance FLOAT] [--min-light-share FLOAT]

Runs Moldavite and kick via tests/production_scene_check.py (--only final,arnold --arnold):
1. Baseline ratio (mean RGB Cycles/Arnold, luminance correlation).
2. Per visible light: isolate each light (hiding the other lights' transforms).
3. Select the contributing light with the largest deviation from 1.0.
4. Material bisection on that light: grey-lambert baseline, then binary search over
   assigned surface shading groups to find the group carrying the offset.
5. Attribute bisection on that shading group's shader: binary search over non-default
   attributes (queried with cmds.attributeQuery) by resetting halves to defaults.
6. Final verification on the selected light with only that attribute reset, and write
   triage.md and triage.json into OUT_DIR with every intermediate ratio.

Scene variants are saved in a triage_<name>/ subfolder next to the staged scene, never
over the original.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
PROJECT = TESTS_DIR.parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
if str(PROJECT / "maya_scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT / "maya_scripts"))

import production_scene_check as check  # noqa: E402

DEFAULT_WIDTH = 320
DEFAULT_SPP = 16
DEFAULT_TOLERANCE = 0.01
DEFAULT_MIN_LIGHT_SHARE = 0.01
DEFAULT_STAGE_TIMEOUT = 900
DEFAULT_HIGH_THRESHOLD = 0.75
DEFAULT_LOW_THRESHOLD = 0.10
DEFAULT_MATERIAL_MIN_FRACTION = 0.15

_LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)

# Light node types that do not emit light on their own or are skipped by both renderers.
_NON_EMITTING_LIGHT_TYPES = frozenset({"aiLightPortal"})

# Boilerplate DG / shader output attributes never treated as user-authored shader inputs.
_SKIP_SHADER_ATTRS = frozenset({
    "binMembership",
    "caching",
    "frozen",
    "hardwareColor",
    "hardwareShader",
    "isHistoricallyInteresting",
    "materialInfo",
    "message",
    "nodeState",
    "outAlpha",
    "outColor",
    "outGlowColor",
    "outMatteOpacity",
    "outNormal",
    "outTransparency",
    "outValue",
    "swatchRender",
})

_SCALAR_ATTR_TYPES = frozenset({
    "bool",
    "byte",
    "char",
    "double",
    "doubleAngle",
    "doubleLinear",
    "enum",
    "float",
    "long",
    "short",
    "time",
})

_COMPOUND_ATTR_TYPES = frozenset({
    "double2",
    "double3",
    "float2",
    "float3",
    "long2",
    "long3",
    "reflectanceRGB",
    "short2",
    "short3",
    "spectrumRGB",
})

_INT_ATTR_TYPES = frozenset({"byte", "char", "enum", "long", "short"})


# ---------------------------------------------------------------------------
# Pure-Python metrics & path helpers
# ---------------------------------------------------------------------------


def safe_name(name: str) -> str:
    """Sanitize a scene or node name for use in a filesystem path component."""
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._-")
    return clean or "scene"


def short_dag_name(path: str) -> str:
    """Return the leaf node name from a full Maya DAG path."""
    return str(path).rsplit("|", 1)[-1]


def rgb_luminance(rgb) -> float | None:
    """Rec.709 luminance for a 3-channel RGB sequence, or None if unavailable."""
    if not rgb or len(rgb) < 3:
        return None
    vals = rgb[:3]
    if any(v is None or not math.isfinite(float(v)) for v in vals):
        return None
    return float(
        vals[0] * _LUMA_WEIGHTS[0]
        + vals[1] * _LUMA_WEIGHTS[1]
        + vals[2] * _LUMA_WEIGHTS[2]
    )


def scalar_ratio(mean_rgb_ratio) -> float | None:
    """Mean of the valid finite channel ratios in a 3-element Cycles/Arnold RGB ratio."""
    if not mean_rgb_ratio:
        return None
    valid = [float(v) for v in mean_rgb_ratio if v is not None and math.isfinite(float(v)) and float(v) >= 0.0]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 6)


def rgb_deviation(mean_rgb_ratio) -> float | None:
    """Mean per-channel absolute deviation from 1.0 (catches both brightness and tint shifts)."""
    if not mean_rgb_ratio:
        return None
    valid = [float(v) for v in mean_rgb_ratio if v is not None and math.isfinite(float(v)) and float(v) >= 0.0]
    if not valid:
        return None
    return round(sum(abs(v - 1.0) for v in valid) / len(valid), 6)


def ratio_vector(metrics: dict | None) -> tuple[float, float, float] | None:
    """Extract a 3-float ratio vector from a metrics dict, or None if no channel is valid."""
    if not metrics:
        return None
    raw = metrics.get("mean_rgb_ratio")
    if not raw or len(raw) < 3:
        return None
    valid = [v is not None and math.isfinite(float(v)) for v in raw[:3]]
    if not any(valid):
        return None
    fallback = sum(float(v) for v, ok in zip(raw[:3], valid) if ok) / sum(valid)
    return tuple(float(v) if ok else fallback for v, ok in zip(raw[:3], valid))


def diff_vector(metrics: dict | None) -> tuple[float, float, float] | None:
    """Absolute linear RGB difference (Cycles - Arnold), additive across disjoint regions."""
    if not metrics:
        return None
    cy = metrics.get("cycles_mean_rgb")
    ar = metrics.get("arnold_mean_rgb")
    if not cy or not ar or len(cy) < 3 or len(ar) < 3:
        return None
    if any(v is None or not math.isfinite(float(v)) for v in (*cy[:3], *ar[:3])):
        return None
    return (float(cy[0]) - float(ar[0]), float(cy[1]) - float(ar[1]), float(cy[2]) - float(ar[2]))


def projection_fraction(
    measured: tuple[float, ...] | None,
    ref_lo: tuple[float, ...] | None,
    ref_hi: tuple[float, ...] | None,
) -> float | None:
    """Signed projection of (measured - ref_lo) onto (ref_hi - ref_lo).

    Returns ~0.0 when measured == ref_lo, ~1.0 when measured == ref_hi, and None if
    ref_hi and ref_lo are effectively identical.
    """
    if measured is None or ref_lo is None or ref_hi is None:
        return None
    if not (len(measured) == len(ref_lo) == len(ref_hi)):
        return None
    direction = [b - a for a, b in zip(ref_lo, ref_hi)]
    denom = sum(d * d for d in direction)
    if denom <= 1e-12:
        return None
    numer = sum((m - a) * d for m, a, d in zip(measured, ref_lo, direction))
    return float(numer / denom)


def explained_percentage(
    measured_after: dict | None,
    before: dict | None,
    target: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float | None:
    """Percent of the offset (before -> target) eliminated by moving to measured_after."""
    v_after = ratio_vector(measured_after)
    v_before = ratio_vector(before)
    frac = projection_fraction(v_after, v_before, target)
    return round(100.0 * frac, 2) if frac is not None else None


def _extract_beauty_mean_rgb(report: dict, stage_name: str) -> list[float] | None:
    """Read [R, G, B] mean from production_scene_check's image_stats for a stage's beauty EXR."""
    stages = report.get("stages") or {}
    stage = stages.get(stage_name) or {}
    image_stats = (stages.get("images") or {}).get("image_stats") or {}
    beauty_path = None
    for item in stage.get("outputs") or ():
        if item.get("layer") == "beauty" and str(item.get("path", "")).lower().endswith(".exr"):
            beauty_path = item["path"]
            break
    if not beauty_path or beauty_path not in image_stats:
        return None
    subimages = image_stats[beauty_path].get("subimages") or []
    if not subimages:
        return None
    mean = subimages[0].get("mean")
    if isinstance(mean, dict):
        # Match R, G, B case-insensitively.
        lookup = {k.upper(): v for k, v in mean.items()}
        if all(ch in lookup for ch in ("R", "G", "B")):
            vals = [lookup["R"], lookup["G"], lookup["B"]]
        else:
            vals = list(mean.values())[:3]
    elif isinstance(mean, list) and len(mean) >= 3:
        vals = mean[:3]
    else:
        return None
    if len(vals) < 3 or any(v is None or not math.isfinite(float(v)) for v in vals):
        return None
    return [round(float(v), 8) for v in vals[:3]]


def extract_metrics_from_report(
    name: str,
    scene: str | Path,
    out_dir: str | Path,
    exit_code: int,
    wall_seconds: float,
) -> dict:
    """Parse a production_scene_check.py output directory into a structured metrics dict."""
    out_path = Path(out_dir)
    report_json = out_path / "report.json"
    base = {
        "name": name,
        "scene": str(scene),
        "out_dir": str(out_path),
        "report_json": str(report_json),
        "exit_code": int(exit_code),
        "status": "failed",
        "mean_rgb_ratio": None,
        "scalar_ratio": None,
        "deviation": None,
        "correlation": None,
        "cycles_mean_rgb": None,
        "arnold_mean_rgb": None,
        "cycles_luma": None,
        "arnold_luma": None,
        "wall_seconds": round(float(wall_seconds), 3),
        "error": None,
    }
    if not report_json.is_file():
        base["error"] = f"production_scene_check produced no report.json (exit {exit_code})"
        return base
    try:
        report = json.loads(report_json.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        base["error"] = f"Could not read report.json: {exc}"
        return base

    stages = report.get("stages") or {}
    inv_status = (stages.get("inventory") or {}).get("status")
    if inv_status == "refused":
        base["status"] = "refused"
        base["error"] = (stages.get("inventory") or {}).get("error") or "Scene refused by staging check"
        return base

    comparison = (stages.get("images") or {}).get("arnold_comparison")
    cy_rgb = _extract_beauty_mean_rgb(report, "final")
    ar_rgb = _extract_beauty_mean_rgb(report, "arnold")
    base["cycles_mean_rgb"] = cy_rgb
    base["arnold_mean_rgb"] = ar_rgb
    base["cycles_luma"] = round(rgb_luminance(cy_rgb), 8) if rgb_luminance(cy_rgb) is not None else None
    base["arnold_luma"] = round(rgb_luminance(ar_rgb), 8) if rgb_luminance(ar_rgb) is not None else None

    if not comparison:
        final_st = (stages.get("final") or {}).get("status")
        arnold_st = (stages.get("arnold") or {}).get("status")
        base["status"] = "missing_comparison"
        base["error"] = f"No arnold_comparison in report (final={final_st}, arnold={arnold_st})"
        return base

    ratio_rgb = comparison.get("mean_rgb_ratio")
    base["status"] = "ok"
    base["mean_rgb_ratio"] = ratio_rgb
    base["scalar_ratio"] = scalar_ratio(ratio_rgb)
    base["deviation"] = rgb_deviation(ratio_rgb)
    base["correlation"] = comparison.get("structure_correlation")
    return base


def production_check_command(
    scene_path: Path,
    variant_out: Path,
    *,
    camera: str | None = None,
    width: int | None = DEFAULT_WIDTH,
    spp: int | None = DEFAULT_SPP,
    device: str | None = None,
    stage_timeout: int = DEFAULT_STAGE_TIMEOUT,
    arnold_cache: str | None = None,
    python_exe: str | None = None,
) -> list[str]:
    """Build the subprocess command for tests/production_scene_check.py."""
    cmd = [
        str(python_exe or sys.executable),
        str(TESTS_DIR / "production_scene_check.py"),
        str(scene_path),
        str(variant_out),
        "--only",
        "final,arnold",
        "--arnold",
        "--stage-timeout",
        str(stage_timeout),
    ]
    if camera:
        cmd += ["--camera", str(camera)]
    if width is not None:
        cmd += ["--width", str(width)]
    if spp is not None:
        cmd += ["--spp", str(spp)]
    if device:
        cmd += ["--device", str(device)]
    if arnold_cache:
        cmd += ["--arnold-cache", str(arnold_cache)]
    return cmd


# ---------------------------------------------------------------------------
# Pure-Python triage logic (light selection & adaptive binary search)
# ---------------------------------------------------------------------------


def select_culprit_light(
    baseline: dict,
    light_entries: list[dict],
    *,
    min_light_share: float = DEFAULT_MIN_LIGHT_SHARE,
    tolerance: float = DEFAULT_TOLERANCE,
) -> tuple[dict | None, bool]:
    """Pick the contributing light with the largest deviation from 1.0.

    Each element of ``light_entries`` must have a ``"metrics"`` dict (from
    ``extract_metrics_from_report``). Annotates each entry with ``luminance_share``,
    ``negligible``, and ``one_sided`` in-place (on a shallow copy) and returns
    ``(selected_entry, exceeds_tolerance)``.
    """
    if not light_entries:
        return None, False

    base_cy = baseline.get("cycles_luma")
    base_ar = baseline.get("arnold_luma")
    base_luma = max(base_cy or 0.0, base_ar or 0.0) if (base_cy is not None or base_ar is not None) else None
    luma_floor = max(1e-5, min_light_share * base_luma) if (base_luma is not None and base_luma > 1e-12) else None

    annotated = []
    for index, entry in enumerate(light_entries):
        item = dict(entry)
        metrics = item.get("metrics") or {}
        cy_luma = metrics.get("cycles_luma")
        ar_luma = metrics.get("arnold_luma")
        have_luma = cy_luma is not None and ar_luma is not None
        light_luma = max(cy_luma, ar_luma) if have_luma else None
        share = (light_luma / base_luma) if (light_luma is not None and base_luma and base_luma > 1e-12) else None
        one_sided = bool(
            have_luma
            and (luma_floor is None or light_luma >= luma_floor)
            and ((ar_luma <= 1e-12 < cy_luma) or (cy_luma <= 1e-12 < ar_luma))
        )
        negligible = bool(have_luma and luma_floor is not None and light_luma < luma_floor)
        item["luminance_share"] = round(share, 6) if share is not None else None
        item["one_sided"] = one_sided
        item["negligible"] = negligible
        item["_index"] = index
        annotated.append(item)

    # Propagate annotations back to caller's dicts without private keys.
    for orig, item in zip(light_entries, annotated):
        orig["luminance_share"] = item["luminance_share"]
        orig["one_sided"] = item["one_sided"]
        orig["negligible"] = item["negligible"]

    usable = [
        item for item in annotated
        if item["one_sided"] or (item.get("metrics") or {}).get("deviation") is not None
    ]
    if not usable:
        return None, False

    contributing = [item for item in usable if not item["negligible"]]
    pool = contributing if contributing else usable

    def rank_key(item: dict):
        dev = (item.get("metrics") or {}).get("deviation")
        share = item.get("luminance_share")
        return (
            1 if item["one_sided"] else 0,
            float(dev) if dev is not None else -1.0,
            float(share) if share is not None else 0.0,
            -item["_index"],
        )

    best = max(pool, key=rank_key)
    best_orig = light_entries[best["_index"]]
    best_dev = (best.get("metrics") or {}).get("deviation")
    exceeds = bool(best["one_sided"] or (best_dev is not None and best_dev >= tolerance))
    return best_orig, exceeds


def bisect_items(
    items: list,
    evaluate,
    *,
    ref_lo: dict,
    ref_hi: dict,
    use_diff: bool = False,
    high_threshold: float = DEFAULT_HIGH_THRESHOLD,
    low_threshold: float = DEFAULT_LOW_THRESHOLD,
    label_prefix: str = "bisect",
    item_key=None,
) -> tuple[object | None, dict | None, list[dict]]:
    """Adaptive binary search isolating the single item carrying the shift from ref_lo -> ref_hi.

    - ``evaluate(subset, label)`` returns a metrics dict for ``subset``.
    - Evaluates the left half first; skips the right half whenever the left half clearly
      accounts for >= ``high_threshold`` (recurse left) or <= ``low_threshold`` (recurse right).
    - When ``use_diff`` is True (material bisection), both the ratio projection AND the
      additive linear RGB difference projection must agree before short-circuiting, defeating
      denominator dilution when dark geometry is temporarily replaced by bright grey lambert.
    - Guarantees the final single winner is directly evaluated at least once.
    """
    if not items:
        return None, None, []

    key_fn = item_key or (lambda x: x)
    cache: dict[tuple, dict] = {}

    def eval_cached(subset: list, label: str) -> dict:
        key = tuple(key_fn(x) for x in subset)
        if key not in cache:
            cache[key] = evaluate(list(subset), label)
        return cache[key]

    if len(items) == 1:
        res = eval_cached(items, f"{label_prefix}_single")
        return items[0], res, []

    candidates = list(items)
    current_hi = ref_hi
    history: list[dict] = []
    step = 0

    while len(candidates) > 1:
        step += 1
        mid = len(candidates) // 2
        left = candidates[:mid]
        right = candidates[mid:]

        res_left = eval_cached(left, f"{label_prefix}_{step:02d}_left")
        r_lo, r_hi = ratio_vector(ref_lo), ratio_vector(current_hi)
        r_left = ratio_vector(res_left)
        r_frac_left = projection_fraction(r_left, r_lo, r_hi)

        d_lo, d_hi = (diff_vector(ref_lo), diff_vector(current_hi)) if use_diff else (None, None)
        d_left = diff_vector(res_left) if use_diff else None
        d_frac_left = projection_fraction(d_left, d_lo, d_hi) if use_diff else None

        res_right = None
        r_frac_right = None
        d_frac_right = None
        skipped_right = False

        if r_left is None:
            # Left failed to produce a comparison; try right.
            res_right = eval_cached(right, f"{label_prefix}_{step:02d}_right")
            r_right = ratio_vector(res_right)
            if r_right is None:
                history.append({
                    "step": step,
                    "left": [key_fn(x) for x in left],
                    "right": [key_fn(x) for x in right],
                    "left_run": res_left.get("name"),
                    "right_run": res_right.get("name"),
                    "left_ratio": res_left.get("mean_rgb_ratio"),
                    "right_ratio": res_right.get("mean_rgb_ratio"),
                    "chosen": None,
                    "skipped_right": False,
                    "error": "Both halves failed to produce a comparison",
                })
                return None, None, history
            chosen = "right"
            candidates = right
            current_hi = res_right
        elif (
            r_frac_left is not None
            and r_frac_left >= high_threshold
            and (not use_diff or d_frac_left is None or d_frac_left >= high_threshold)
        ):
            chosen = "left"
            skipped_right = True
            candidates = left
            current_hi = res_left
        elif (
            r_frac_left is not None
            and r_frac_left <= low_threshold
            and (
                not use_diff
                or (d_frac_left is not None and d_frac_left <= low_threshold)
            )
        ):
            chosen = "right"
            skipped_right = True
            candidates = right
            # current_hi stays unchanged because left accounted for ~0 of the offset.
        else:
            res_right = eval_cached(right, f"{label_prefix}_{step:02d}_right")
            r_right = ratio_vector(res_right)
            r_frac_right = projection_fraction(r_right, r_lo, r_hi)
            d_right = diff_vector(res_right) if use_diff else None
            d_frac_right = projection_fraction(d_right, d_lo, d_hi) if use_diff else None

            if r_right is None:
                chosen = "left"
                candidates = left
                current_hi = res_left
            else:
                if use_diff and d_frac_left is not None and d_frac_right is not None:
                    score_left = (d_frac_left, r_frac_left if r_frac_left is not None else -1e9)
                    score_right = (d_frac_right, r_frac_right if r_frac_right is not None else -1e9)
                else:
                    score_left = (r_frac_left if r_frac_left is not None else -1e9,)
                    score_right = (r_frac_right if r_frac_right is not None else -1e9,)
                if score_left >= score_right:
                    chosen = "left"
                    candidates = left
                    current_hi = res_left
                else:
                    chosen = "right"
                    candidates = right
                    current_hi = res_right

        history.append({
            "step": step,
            "left": [key_fn(x) for x in left],
            "right": [key_fn(x) for x in right],
            "left_run": res_left.get("name"),
            "right_run": res_right.get("name") if res_right else None,
            "left_ratio": res_left.get("mean_rgb_ratio"),
            "left_scalar_ratio": res_left.get("scalar_ratio"),
            "right_ratio": res_right.get("mean_rgb_ratio") if res_right else None,
            "right_scalar_ratio": res_right.get("scalar_ratio") if res_right else None,
            "left_ratio_fraction": round(r_frac_left, 4) if r_frac_left is not None else None,
            "left_diff_fraction": round(d_frac_left, 4) if d_frac_left is not None else None,
            "right_ratio_fraction": round(r_frac_right, 4) if r_frac_right is not None else None,
            "right_diff_fraction": round(d_frac_right, 4) if d_frac_right is not None else None,
            "chosen": chosen,
            "skipped_right": skipped_right,
        })

    winner = candidates[0]
    winner_res = eval_cached([winner], f"{label_prefix}_leaf")
    return winner, winner_res, history


# ---------------------------------------------------------------------------
# Maya scene inspection & variant mutation helpers (injectable cmds)
# ---------------------------------------------------------------------------


def _disconnect_incoming(cmds, plug: str) -> None:
    """Unlock if needed and break any incoming DG connections on ``plug``."""
    try:
        if cmds.getAttr(plug, lock=True):
            cmds.setAttr(plug, lock=False)
    except Exception:
        pass
    try:
        sources = cmds.listConnections(plug, source=True, destination=False, plugs=True) or []
    except Exception:
        sources = []
    for src in sources:
        try:
            cmds.disconnectAttr(src, plug)
        except Exception:
            pass


def _unlock_plug(cmds, plug: str) -> None:
    try:
        if cmds.getAttr(plug, lock=True):
            cmds.setAttr(plug, lock=False)
    except Exception:
        pass


def open_maya_scene(cmds, scene_path: Path) -> None:
    """Open ``scene_path`` cleanly in standalone Maya without running scriptNodes."""
    cmds.file(prompt=False)
    try:
        cmds.loadPlugin("mtoa", quiet=True)
    except Exception:
        pass
    project = next((parent for parent in scene_path.parents if (parent / "workspace.mel").is_file()), None)
    if project is not None:
        try:
            cmds.workspace(str(project), openWorkspace=True)
        except Exception:
            pass
    try:
        cmds.file(str(scene_path), open=True, force=True, executeScriptNodes=False)
    except RuntimeError:
        current = cmds.file(q=True, sceneName=True) or ""
        if not current or Path(current).resolve() != scene_path.resolve():
            raise


def save_variant_scene(cmds, source: Path, variant_path: Path) -> Path:
    """Save the current Maya scene to ``variant_path``, refusing to overwrite ``source``."""
    source_resolved = Path(source).resolve()
    target_abs = Path(variant_path).expanduser().absolute()
    if target_abs.resolve() == source_resolved:
        raise ValueError(f"Refusing to overwrite original scene: {source_resolved}")
    if target_abs.parent.resolve() == source_resolved.parent:
        raise ValueError(f"Variants must be saved inside a triage_<name>/ subfolder, not {source_resolved.parent}")
    target_abs.parent.mkdir(parents=True, exist_ok=True)
    file_type = "mayaAscii" if target_abs.suffix.lower() == ".ma" else "mayaBinary"
    cmds.file(rename=str(target_abs))
    cmds.file(save=True, type=file_type, force=True)
    return target_abs


def discover_visible_lights(
    cmds,
    *,
    rendered_lights_fn=None,
    is_silica_dome_fn=None,
    mesh_lights_fn=None,
) -> list[dict]:
    """Return sorted visible emitting lights (standard, Arnold, Moldavite dome, aiMeshLight)."""
    if rendered_lights_fn is None or is_silica_dome_fn is None:
        import cycles_render
        import maya_usd_lights

        if rendered_lights_fn is None:
            rendered_lights_fn = cycles_render._rendered_lights
        if is_silica_dome_fn is None:
            is_silica_dome_fn = maya_usd_lights.is_silica_dome

    lights = []
    seen_shapes: set[str] = set()
    for entry in rendered_lights_fn(cmds) or []:
        if not entry.get("visible", True):
            continue
        kind = entry.get("kind") or ""
        attrs = entry.get("attrs") or {}
        if kind in _NON_EMITTING_LIGHT_TYPES:
            continue
        if kind == "ambientLight" and not is_silica_dome_fn(kind, attrs):
            continue
        shape = entry["shape"]
        transform = entry.get("transform") or shape.rsplit("|", 1)[0] or shape
        if shape in seen_shapes:
            continue
        seen_shapes.add(shape)
        lights.append({
            "name": short_dag_name(transform),
            "kind": kind,
            "shape": shape,
            "transform": transform,
        })

    # Include visible MtoA aiMeshLight nodes (maya_usd_lights.maya_lights skips MESH_LIGHTS).
    mesh_entries = mesh_lights_fn(cmds) if mesh_lights_fn is not None else _discover_visible_ai_mesh_lights(cmds)
    for entry in mesh_entries:
        shape = entry["shape"]
        if shape in seen_shapes:
            continue
        seen_shapes.add(shape)
        lights.append(entry)

    lights.sort(key=lambda item: (item["transform"], item["shape"]))
    return lights


def _discover_visible_ai_mesh_lights(cmds) -> list[dict]:
    """Return visible MtoA aiMeshLight nodes in the active render layer."""
    registered = set(cmds.allNodeTypes() or [])
    if "aiMeshLight" not in registered:
        return []
    shapes = cmds.ls(type="aiMeshLight", long=True) or []
    if not shapes:
        return []
    import maya.api.OpenMaya as om2
    import maya_scene

    members = maya_scene.get_active_render_layer_members()
    found = []
    for shape in shapes:
        sel = om2.MSelectionList()
        sel.add(shape)
        if not maya_scene.is_dag_visible(sel.getDagPath(0), members):
            continue
        parents = cmds.listRelatives(shape, parent=True, fullPath=True) or []
        transform = parents[0] if parents else shape
        found.append({
            "name": short_dag_name(transform),
            "kind": "aiMeshLight",
            "shape": shape,
            "transform": transform,
        })
    return found


def _transform_has_non_light_shapes(cmds, transform: str, light_shapes: set[str]) -> bool:
    """True if hiding ``transform`` would also hide any non-light shape (e.g. a mesh)."""
    try:
        descendants = cmds.listRelatives(transform, allDescendents=True, fullPath=True, shapes=True) or []
    except Exception:
        return False
    return any(shape not in light_shapes for shape in descendants)


def isolate_light(cmds, lights: list[dict], target_light: dict) -> list[str]:
    """Hide every light in ``lights`` except ``target_light``.

    Hides each other light's transform unless that transform is shared with or an ancestor of
    ``target_light``, or parents non-light geometry — in those cases hides its shape instead.
    Returns the list of hidden DAG paths.
    """
    target_shape = target_light["shape"]
    target_transform = target_light["transform"]
    all_light_shapes = {item["shape"] for item in lights}
    hidden: list[str] = []
    seen: set[str] = set()

    for other in lights:
        if other["shape"] == target_shape:
            continue
        tr = other["transform"]
        is_same_or_ancestor = (
            tr == target_transform
            or target_transform.startswith(tr + "|")
            or target_shape.startswith(tr + "|")
        )
        if is_same_or_ancestor or _transform_has_non_light_shapes(cmds, tr, all_light_shapes):
            node_to_hide = other["shape"]
        else:
            node_to_hide = tr
        if node_to_hide in seen:
            continue
        seen.add(node_to_hide)
        plug = f"{node_to_hide}.visibility"
        _disconnect_incoming(cmds, plug)
        cmds.setAttr(plug, False)
        hidden.append(node_to_hide)
    return hidden


def discover_surface_shading_groups(cmds) -> list[dict]:
    """Return sorted shadingEngine nodes that have assigned members and a surface shader."""
    groups = []
    for sg in sorted(cmds.ls(type="shadingEngine") or []):
        members = cmds.sets(sg, query=True) or []
        if not members:
            continue
        surf_conns = cmds.listConnections(f"{sg}.surfaceShader", source=True, destination=False, plugs=True) or []
        ai_conns = []
        if cmds.attributeQuery("aiSurfaceShader", node=sg, exists=True):
            ai_conns = cmds.listConnections(f"{sg}.aiSurfaceShader", source=True, destination=False, plugs=True) or []
        if not surf_conns and not ai_conns:
            continue
        effective = ai_conns[0] if ai_conns else surf_conns[0]
        shader = effective.split(".", 1)[0]
        try:
            shader_type = cmds.nodeType(shader)
        except Exception:
            shader_type = "unknown"
        groups.append({
            "sg": sg,
            "shader": shader,
            "shader_type": shader_type,
            "surface_plug": surf_conns[0] if surf_conns else None,
            "ai_surface_plug": ai_conns[0] if ai_conns else None,
            "member_count": len(members),
        })
    return groups


def apply_material_subset(cmds, shading_groups: list[dict], keep_original_sgs: set[str]) -> list[str]:
    """Replace surface shaders on all SGs NOT in ``keep_original_sgs`` with neutral grey lamberts.

    Creates one default-named lambert per replaced SG so MayaUSD's default-group material naming
    cannot collide across shading groups. Disconnects aiSurfaceShader if present so Arnold also
    renders the grey lambert.
    """
    replaced: list[str] = []
    for entry in shading_groups:
        sg = entry["sg"]
        if sg in keep_original_sgs:
            continue
        grey = cmds.shadingNode("lambert", asShader=True)
        cmds.setAttr(f"{grey}.color", 0.5, 0.5, 0.5, type="double3")
        cmds.setAttr(f"{grey}.diffuse", 0.8)
        surf_plug = f"{sg}.surfaceShader"
        _unlock_plug(cmds, surf_plug)
        cmds.connectAttr(f"{grey}.outColor", surf_plug, force=True)
        if cmds.attributeQuery("aiSurfaceShader", node=sg, exists=True):
            _disconnect_incoming(cmds, f"{sg}.aiSurfaceShader")
        replaced.append(sg)
    return replaced


def _unwrap_maya_value(value):
    """Unwrap Maya's 1-element list-of-tuple compound return value ``[(r, g, b)]``."""
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], tuple):
        return value[0]
    return value


def _query_default_value(cmds, shader: str, attr: str, children: list[str]):
    """Query the default value of ``shader.attr`` via cmds.attributeQuery(listDefault=True)."""
    default = None
    try:
        raw = cmds.attributeQuery(attr, node=shader, listDefault=True)
        if raw:
            default = tuple(float(x) for x in raw) if (children or len(raw) > 1) else float(raw[0])
    except (RuntimeError, TypeError, ValueError):
        default = None
    if default is None and children:
        vals = []
        for child in children:
            try:
                raw_c = cmds.attributeQuery(child, node=shader, listDefault=True)
            except (RuntimeError, TypeError, ValueError):
                return None
            if not raw_c:
                return None
            vals.append(float(raw_c[0]))
        if vals:
            default = tuple(vals)
    return default


def _values_differ(current, default, tol: float = 1e-6) -> bool:
    if default is None or current is None:
        return False
    if isinstance(default, tuple) and isinstance(current, (tuple, list)):
        if len(default) != len(current):
            return True
        return any(abs(float(c) - float(d)) > tol for c, d in zip(current, default))
    try:
        return abs(float(current) - float(default)) > tol
    except (TypeError, ValueError):
        return current != default


def discover_non_default_attributes(cmds, shader: str) -> list[dict]:
    """List top-level writable attributes on ``shader`` that are connected or differ from default.

    Uses ``cmds.attributeQuery(..., listDefault=True)`` for defaults (falling back to child
    attributes on compound plugs such as colors/vectors). Compound children are handled via
    their parent attribute so colors are tested as a single unit.
    """
    raw_attrs = cmds.listAttr(shader, write=True, connectable=True) or []
    seen: set[str] = set()
    non_default: list[dict] = []

    for attr in raw_attrs:
        if attr in seen or attr in _SKIP_SHADER_ATTRS or "." in attr or "[" in attr:
            continue
        seen.add(attr)
        try:
            if not cmds.attributeQuery(attr, node=shader, exists=True):
                continue
            if cmds.attributeQuery(attr, node=shader, multi=True):
                continue
            if cmds.attributeQuery(attr, node=shader, listParent=True):
                continue
            children = cmds.attributeQuery(attr, node=shader, listChildren=True) or []
        except (RuntimeError, TypeError, ValueError):
            continue

        plug = f"{shader}.{attr}"
        try:
            attr_type = cmds.getAttr(plug, type=True)
        except Exception:
            continue

        if children:
            if attr_type not in _COMPOUND_ATTR_TYPES:
                # Accept compound plugs whose children are all supported scalar types.
                child_types = []
                for child in children:
                    try:
                        child_types.append(cmds.getAttr(f"{shader}.{child}", type=True))
                    except Exception:
                        child_types.append(None)
                if not child_types or any(t not in _SCALAR_ATTR_TYPES for t in child_types):
                    continue
        elif attr_type not in _SCALAR_ATTR_TYPES:
            continue

        incoming: list[str] = []
        try:
            incoming.extend(cmds.listConnections(plug, source=True, destination=False, plugs=True) or [])
        except Exception:
            pass
        for child in children:
            try:
                incoming.extend(
                    cmds.listConnections(f"{shader}.{child}", source=True, destination=False, plugs=True) or []
                )
            except Exception:
                pass

        default_val = _query_default_value(cmds, shader, attr, list(children))
        try:
            current_val = _unwrap_maya_value(cmds.getAttr(plug))
        except Exception:
            current_val = None

        if default_val is None and not incoming:
            continue
        if incoming or _values_differ(current_val, default_val):
            non_default.append({
                "attr": attr,
                "type": attr_type,
                "children": list(children),
                "default": list(default_val) if isinstance(default_val, tuple) else default_val,
                "current": list(current_val) if isinstance(current_val, tuple) else current_val,
                "connected": bool(incoming),
                "sources": incoming,
            })

    non_default.sort(key=lambda item: item["attr"])
    return non_default


def reset_shader_attributes(cmds, shader: str, attr_specs: list[dict]) -> list[str]:
    """Disconnect and reset the listed attributes on ``shader`` to their queried defaults."""
    reset: list[str] = []
    for spec in attr_specs:
        attr = spec["attr"]
        plug = f"{shader}.{attr}"
        children = spec.get("children") or []
        attr_type = spec.get("type")
        default = spec.get("default")

        _disconnect_incoming(cmds, plug)
        for child in children:
            _disconnect_incoming(cmds, f"{shader}.{child}")

        if default is not None:
            if isinstance(default, (list, tuple)):
                _unlock_plug(cmds, plug)
                for child in children:
                    _unlock_plug(cmds, f"{shader}.{child}")
                try:
                    cmds.setAttr(plug, *[float(v) for v in default], type=attr_type)
                except Exception:
                    for child, val in zip(children, default):
                        try:
                            cmds.setAttr(f"{shader}.{child}", float(val))
                        except Exception as exc:
                            print(f"[auto-triage] warning: could not reset {shader}.{child}: {exc}", file=sys.stderr)
            else:
                _unlock_plug(cmds, plug)
                if attr_type == "bool":
                    coerced = bool(round(float(default)))
                elif attr_type in _INT_ATTR_TYPES:
                    coerced = int(round(float(default)))
                else:
                    coerced = float(default)
                try:
                    cmds.setAttr(plug, coerced)
                except Exception as exc:
                    print(f"[auto-triage] warning: could not reset {plug}: {exc}", file=sys.stderr)
        reset.append(attr)
    return reset


# ---------------------------------------------------------------------------
# Report writing (triage.md and triage.json)
# ---------------------------------------------------------------------------


def _fmt_ratio(ratio) -> str:
    if not ratio:
        return "—"
    parts = [f"{v:.4f}" if v is not None else "—" for v in ratio]
    return f"[{', '.join(parts)}]"


def _fmt_num(value, digits: int = 4) -> str:
    return f"{value:.{digits}f}" if value is not None else "—"


def format_headline(report: dict) -> str:
    """Build the single-line triage conclusion matching the brief."""
    conclusion = report.get("conclusion") or {}
    kind = conclusion.get("status")
    light = conclusion.get("light")
    sg = conclusion.get("shading_group")
    shader = conclusion.get("shader")
    shader_type = conclusion.get("shader_type")
    attr = conclusion.get("attribute")
    explained = conclusion.get("explained_pct")
    sg_explained = conclusion.get("sg_attr_explained_pct")

    if kind == "isolated_attribute":
        shader_desc = f"{shader} ({shader_type})" if shader_type else str(shader)
        pct = f"{explained:.1f}" if explained is not None else "?"
        line = f"light {light}, shading group {sg} (shader {shader_desc}), attribute {attr} explains {pct} % of the offset"
        if sg_explained is not None and explained is not None and abs(sg_explained - explained) >= 5.0:
            line += f" ({sg_explained:.1f} % of {sg}'s isolated offset)"
        return line
    if kind == "within_tolerance":
        return conclusion.get("message") or "Scene matches Arnold within tolerance."
    if kind == "light_or_scene_level":
        return conclusion.get("message") or f"light {light}: offset persists with grey lambert (not surface shaders)."
    if kind == "shader_defaults":
        return (
            conclusion.get("message")
            or f"light {light}, shading group {sg} (shader {shader}): offset persists with all non-default attributes reset."
        )
    return conclusion.get("message") or "Auto-triage did not isolate a single attribute."


def render_triage_markdown(report: dict) -> str:
    """Render a human-readable Markdown summary with every intermediate ratio."""
    headline = format_headline(report)
    lines = [
        "# Moldavite auto-triage report",
        "",
        f"Scene `{report['scene']}`  ",
        f"Variants `{report.get('variant_dir') or '—'}`  ",
        f"Total checks run: {report.get('run_count', len(report.get('runs') or []))} · "
        f"wall time {report.get('wall_seconds', 0.0):.1f} s",
        "",
        "## Conclusion",
        "",
        f"**{headline}**",
        "",
    ]

    baseline = report.get("baseline") or {}
    lines += [
        "## 1. Baseline",
        "",
        f"- Mean RGB ratio (Cycles/Arnold): `{_fmt_ratio(baseline.get('mean_rgb_ratio'))}` "
        f"(scalar `{_fmt_num(baseline.get('scalar_ratio'))}`, deviation `{_fmt_num(baseline.get('deviation'))}`)",
        f"- Luminance correlation: `{_fmt_num(baseline.get('correlation'))}`",
        "",
    ]

    lights = report.get("lights") or []
    selected = report.get("selected_light")
    if lights:
        lines += [
            "## 2. Per-light isolation",
            "",
            "| Light | Type | Mean RGB ratio | Scalar | Deviation | Luma share | Correlation | Notes |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for item in lights:
            m = item.get("metrics") or {}
            notes = []
            if selected and item.get("shape") == selected.get("shape"):
                notes.append("**selected**")
            if item.get("one_sided"):
                notes.append("one-sided")
            if item.get("negligible"):
                notes.append("negligible")
            if m.get("error"):
                notes.append(m["error"])
            share_s = f"{item['luminance_share']:.1%}" if item.get("luminance_share") is not None else "—"
            lines.append(
                f"| `{item['name']}` | `{item['kind']}` | `{_fmt_ratio(m.get('mean_rgb_ratio'))}` | "
                f"`{_fmt_num(m.get('scalar_ratio'))}` | `{_fmt_num(m.get('deviation'))}` | "
                f"{share_s} | `{_fmt_num(m.get('correlation'))}` | {', '.join(notes) or '—'} |"
            )
        lines.append("")

    mat = report.get("material_bisection") or {}
    if mat:
        lines += ["## 3. Material bisection", ""]
        grey = mat.get("grey_all") or {}
        lines.append(
            f"- All-grey lambert: `{_fmt_ratio(grey.get('mean_rgb_ratio'))}` "
            f"(scalar `{_fmt_num(grey.get('scalar_ratio'))}`, correlation `{_fmt_num(grey.get('correlation'))}`)"
        )
        if mat.get("material_explained_pct") is not None:
            lines.append(f"- Surface shaders account for `{mat['material_explained_pct']:.1f} %` of selected light's offset")
        if mat.get("culprit_sg"):
            csg = mat["culprit_sg"]
            leaf = mat.get("culprit_metrics") or {}
            lines.append(
                f"- Isolated shading group: `{csg['sg']}` (`{csg['shader']}` / `{csg['shader_type']}`) · "
                f"ratio `{_fmt_ratio(leaf.get('mean_rgb_ratio'))}` (scalar `{_fmt_num(leaf.get('scalar_ratio'))}`)"
            )
        steps = mat.get("steps") or []
        if steps:
            lines += [
                "",
                "| Step | Left count | Left ratio | Left frac | Right count | Right ratio | Right frac | Chosen |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
            for s in steps:
                lines.append(
                    f"| {s['step']} | {len(s['left'])} | `{_fmt_ratio(s.get('left_ratio'))}` | "
                    f"`{_fmt_num(s.get('left_ratio_fraction'), 3)}` | {len(s['right'])} | "
                    f"`{_fmt_ratio(s.get('right_ratio'))}` | `{_fmt_num(s.get('right_ratio_fraction'), 3)}` | "
                    f"`{s.get('chosen')}`{' (skipped right)' if s.get('skipped_right') else ''} |"
                )
        lines.append("")

    attr_sec = report.get("attribute_bisection") or {}
    if attr_sec:
        lines += ["## 4. Attribute bisection", ""]
        all_reset = attr_sec.get("all_reset") or {}
        lines.append(
            f"- Shader `{attr_sec.get('shader')}` (`{attr_sec.get('shader_type')}`): "
            f"{len(attr_sec.get('non_default_attributes') or [])} non-default attribute(s)"
        )
        if all_reset:
            lines.append(
                f"- All non-default attributes reset: `{_fmt_ratio(all_reset.get('mean_rgb_ratio'))}` "
                f"(scalar `{_fmt_num(all_reset.get('scalar_ratio'))}`, correlation `{_fmt_num(all_reset.get('correlation'))}`)"
            )
        if attr_sec.get("culprit_attribute"):
            ca = attr_sec["culprit_attribute"]
            leaf = attr_sec.get("culprit_metrics") or {}
            lines.append(
                f"- Isolated attribute: `{ca['attr']}` (current=`{ca['current']}`, default=`{ca['default']}`, "
                f"connected={ca['connected']}) · reset ratio `{_fmt_ratio(leaf.get('mean_rgb_ratio'))}` "
                f"(scalar `{_fmt_num(leaf.get('scalar_ratio'))}`)"
            )
        steps = attr_sec.get("steps") or []
        if steps:
            lines += [
                "",
                "| Step | Left attrs | Left ratio | Left frac | Right attrs | Right ratio | Right frac | Chosen |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
            for s in steps:
                left_names = ", ".join(s["left"])
                right_names = ", ".join(s["right"])
                lines.append(
                    f"| {s['step']} | `{left_names}` | `{_fmt_ratio(s.get('left_ratio'))}` | "
                    f"`{_fmt_num(s.get('left_ratio_fraction'), 3)}` | `{right_names}` | "
                    f"`{_fmt_ratio(s.get('right_ratio'))}` | `{_fmt_num(s.get('right_ratio_fraction'), 3)}` | "
                    f"`{s.get('chosen')}`{' (skipped right)' if s.get('skipped_right') else ''} |"
                )
        lines.append("")

    verify = report.get("final_verify")
    if verify:
        lines += [
            "## 5. End-to-end verification",
            "",
            f"- Selected light with all original materials and ONLY culprit attribute reset: "
            f"`{_fmt_ratio(verify.get('mean_rgb_ratio'))}` "
            f"(scalar `{_fmt_num(verify.get('scalar_ratio'))}`, correlation `{_fmt_num(verify.get('correlation'))}`)",
            "",
        ]

    runs = report.get("runs") or []
    if runs:
        lines += [
            "## All intermediate runs",
            "",
            "| # | Run | Status | Mean RGB ratio | Scalar | Deviation | Correlation | Wall (s) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for idx, run in enumerate(runs, 1):
            lines.append(
                f"| {idx} | `{run.get('name')}` | {run.get('status')} | "
                f"`{_fmt_ratio(run.get('mean_rgb_ratio'))}` | `{_fmt_num(run.get('scalar_ratio'))}` | "
                f"`{_fmt_num(run.get('deviation'))}` | `{_fmt_num(run.get('correlation'))}` | "
                f"{run.get('wall_seconds', 0.0):.2f} |"
            )
        lines.append("")

    return "\n".join(lines)


def write_triage_report(out_dir: Path, report: dict) -> tuple[Path, Path]:
    """Atomically write triage.json and triage.md into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "triage.json"
    md_path = out_dir / "triage.md"
    check.write_json(json_path, report)
    check.atomic_text(md_path, render_triage_markdown(report))
    return json_path, md_path


# ---------------------------------------------------------------------------
# End-to-end orchestrator (injectable backend for pure-Python testing)
# ---------------------------------------------------------------------------


class MayaVariantRunner:
    """Creates Maya scene variants in triage_<name>/ and evaluates them via production_scene_check.py."""

    def __init__(
        self,
        source: Path,
        out_dir: Path,
        variant_dir: Path,
        *,
        camera: str | None = None,
        width: int | None = DEFAULT_WIDTH,
        spp: int | None = DEFAULT_SPP,
        device: str | None = None,
        stage_timeout: int = DEFAULT_STAGE_TIMEOUT,
        arnold_cache: str | None = None,
        python_exe: str | None = None,
    ):
        self.source = Path(source).resolve()
        self.out_dir = Path(out_dir).resolve()
        self.variant_dir = Path(variant_dir).resolve()
        self.camera = camera
        self.width = width
        self.spp = spp
        self.device = device
        self.stage_timeout = stage_timeout
        self.arnold_cache = arnold_cache
        self.python_exe = python_exe or sys.executable
        self.run_index = 0
        self.runs: list[dict] = []

    def _next_out_dir(self, label: str) -> Path:
        self.run_index += 1
        folder = self.out_dir / "runs" / f"{self.run_index:03d}_{safe_name(label)}"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _variant_path(self, label: str) -> Path:
        return self.variant_dir / f"{self.run_index + 1:03d}_{safe_name(label)}{self.source.suffix.lower()}"

    def inspect_scene(self) -> tuple[list[dict], list[dict]]:
        from maya import cmds

        open_maya_scene(cmds, self.source)
        lights = discover_visible_lights(cmds)
        shading_groups = discover_surface_shading_groups(cmds)
        cmds.file(new=True, force=True)
        return lights, shading_groups

    def inspect_shader_attributes(self, shader: str) -> list[dict]:
        from maya import cmds

        open_maya_scene(cmds, self.source)
        attrs = discover_non_default_attributes(cmds, shader)
        cmds.file(new=True, force=True)
        return attrs

    def run_check(self, scene_path: Path, label: str) -> dict:
        variant_out = self._next_out_dir(label)
        cmd = production_check_command(
            scene_path,
            variant_out,
            camera=self.camera,
            width=self.width,
            spp=self.spp,
            device=self.device,
            stage_timeout=self.stage_timeout,
            arnold_cache=self.arnold_cache,
            python_exe=self.python_exe,
        )
        print(f"[auto-triage] #{self.run_index:02d} {label}: {scene_path.name}", flush=True)
        start = time.monotonic()
        completed = subprocess.run(cmd, check=False)
        wall = time.monotonic() - start
        metrics = extract_metrics_from_report(label, scene_path, variant_out, completed.returncode, wall)
        self.runs.append(metrics)
        print(
            f"[auto-triage] #{self.run_index:02d} {label}: ratio={metrics.get('mean_rgb_ratio')} "
            f"scalar={metrics.get('scalar_ratio')} corr={metrics.get('correlation')} ({wall:.1f}s)",
            flush=True,
        )
        return metrics

    def evaluate_variant(
        self,
        label: str,
        *,
        lights: list[dict],
        keep_light: dict | None = None,
        shading_groups: list[dict] | None = None,
        keep_original_sgs: set[str] | None = None,
        reset_shader: str | None = None,
        reset_attrs: list[dict] | None = None,
    ) -> dict:
        """Open source, apply the requested edits, save to triage_<name>/, and run check."""
        from maya import cmds

        variant_path = self._variant_path(label)
        open_maya_scene(cmds, self.source)
        if keep_light is not None and len(lights) > 1:
            isolate_light(cmds, lights, keep_light)
        if shading_groups is not None and keep_original_sgs is not None:
            apply_material_subset(cmds, shading_groups, keep_original_sgs)
        if reset_shader and reset_attrs:
            reset_shader_attributes(cmds, reset_shader, reset_attrs)
        saved = save_variant_scene(cmds, self.source, variant_path)
        cmds.file(new=True, force=True)
        return self.run_check(saved, label)


def run_triage(
    source: Path,
    out_dir: Path,
    runner,
    *,
    variant_dir: Path | None = None,
    options: dict | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
    min_light_share: float = DEFAULT_MIN_LIGHT_SHARE,
    material_min_fraction: float = DEFAULT_MATERIAL_MIN_FRACTION,
) -> dict:
    """Execute the 6-step auto-triage pipeline using ``runner`` and write triage.md/.json."""
    t0 = time.monotonic()
    report: dict = {
        "scene": str(source),
        "out_dir": str(out_dir),
        "variant_dir": str(variant_dir) if variant_dir else None,
        "options": dict(options or {}),
        "baseline": None,
        "lights": [],
        "selected_light": None,
        "material_bisection": None,
        "attribute_bisection": None,
        "final_verify": None,
        "conclusion": {"status": "in_progress", "message": "Running"},
        "runs": runner.runs,
        "run_count": 0,
        "wall_seconds": 0.0,
    }

    def checkpoint():
        report["runs"] = list(runner.runs)
        report["run_count"] = len(runner.runs)
        report["wall_seconds"] = round(time.monotonic() - t0, 3)
        write_triage_report(out_dir, report)

    # Step 1: Baseline on the original staged scene.
    baseline = runner.run_check(Path(source), "baseline")
    report["baseline"] = baseline
    if baseline.get("status") != "ok":
        report["conclusion"] = {
            "status": "error",
            "message": f"Baseline check failed: {baseline.get('error') or baseline.get('status')}",
        }
        checkpoint()
        return report

    # Inspect scene lights and assigned surface shading groups.
    lights, shading_groups = runner.inspect_scene()
    checkpoint()

    # Step 2: Per-light variants.
    light_entries: list[dict] = []
    if len(lights) == 1:
        # Single visible light is identical to the baseline scene; avoid a duplicate render.
        light_entries.append({**lights[0], "metrics": baseline, "reused_baseline": True})
    else:
        for idx, light in enumerate(lights):
            label = f"light_{idx:02d}_{light['name']}"
            metrics = runner.evaluate_variant(label, lights=lights, keep_light=light)
            light_entries.append({**light, "metrics": metrics})
            report["lights"] = light_entries
            checkpoint()
    report["lights"] = light_entries

    # Step 3: Select light with largest deviation from 1.0.
    selected_light = None
    if light_entries:
        selected_light, exceeds = select_culprit_light(
            baseline, light_entries, min_light_share=min_light_share, tolerance=tolerance
        )
        report["selected_light"] = selected_light
        if selected_light is None:
            report["conclusion"] = {
                "status": "error",
                "message": "No per-light variant produced a usable Cycles/Arnold comparison.",
            }
            checkpoint()
            return report
        if not exceeds:
            dev = (selected_light.get("metrics") or {}).get("deviation")
            report["conclusion"] = {
                "status": "within_tolerance",
                "light": selected_light["name"],
                "message": (
                    f"No light exceeds tolerance ({tolerance:.1%}); worst light {selected_light['name']} "
                    f"has deviation {dev:.4f}."
                ),
            }
            checkpoint()
            return report
        light_metrics = selected_light["metrics"]
    else:
        # No visible lights (e.g. purely emissive scene): fall back to baseline.
        if baseline.get("deviation") is not None and baseline["deviation"] < tolerance:
            report["conclusion"] = {
                "status": "within_tolerance",
                "message": f"No visible lights and baseline deviation {baseline['deviation']:.4f} < {tolerance:.1%}.",
            }
            checkpoint()
            return report
        light_metrics = baseline

    light_label = selected_light["name"] if selected_light else "(no light)"

    # Step 4: Material bisection on the selected light's variant.
    if not shading_groups:
        report["conclusion"] = {
            "status": "light_or_scene_level",
            "light": light_label,
            "message": f"light {light_label}: no assigned surface shading groups found to bisect.",
        }
        checkpoint()
        return report

    grey_all = runner.evaluate_variant(
        "mat_grey_all",
        lights=lights,
        keep_light=selected_light,
        shading_groups=shading_groups,
        keep_original_sgs=set(),
    )
    mat_explained = explained_percentage(grey_all, light_metrics)
    mat_section: dict = {
        "shading_groups": shading_groups,
        "grey_all": grey_all,
        "material_explained_pct": mat_explained,
        "steps": [],
        "culprit_sg": None,
        "culprit_metrics": None,
    }
    report["material_bisection"] = mat_section
    checkpoint()

    if grey_all.get("status") != "ok":
        report["conclusion"] = {
            "status": "error",
            "light": light_label,
            "message": f"All-grey lambert variant failed: {grey_all.get('error')}",
        }
        checkpoint()
        return report

    # Check whether replacing all surface shaders with grey lambert materially reduced the offset.
    if mat_explained is not None and mat_explained < material_min_fraction * 100.0:
        report["conclusion"] = {
            "status": "light_or_scene_level",
            "light": light_label,
            "explained_pct": mat_explained,
            "message": (
                f"light {light_label}: offset persists with grey lambert "
                f"(light ratio {light_metrics.get('scalar_ratio')}, grey ratio {grey_all.get('scalar_ratio')}); "
                "cause is light, geometry, camera, or integrator rather than surface shaders."
            ),
        }
        checkpoint()
        return report

    if len(shading_groups) == 1:
        culprit_sg = shading_groups[0]
        culprit_sg_metrics = light_metrics
        mat_steps = []
    else:
        def eval_sg_subset(subset: list[dict], label: str) -> dict:
            keep = {item["sg"] for item in subset}
            res = runner.evaluate_variant(
                label,
                lights=lights,
                keep_light=selected_light,
                shading_groups=shading_groups,
                keep_original_sgs=keep,
            )
            checkpoint()
            return res

        culprit_sg, culprit_sg_metrics, mat_steps = bisect_items(
            shading_groups,
            eval_sg_subset,
            ref_lo=grey_all,
            ref_hi=light_metrics,
            use_diff=True,
            label_prefix="mat_bisect",
            item_key=lambda item: item["sg"],
        )

    mat_section["steps"] = mat_steps
    mat_section["culprit_sg"] = culprit_sg
    mat_section["culprit_metrics"] = culprit_sg_metrics
    checkpoint()

    if culprit_sg is None or culprit_sg_metrics is None:
        report["conclusion"] = {
            "status": "error",
            "light": light_label,
            "message": f"light {light_label}: material bisection could not isolate a shading group.",
        }
        checkpoint()
        return report

    # Step 5: Attribute bisection on the culprit shading group's shader.
    shader = culprit_sg["shader"]
    shader_type = culprit_sg["shader_type"]
    non_default_attrs = runner.inspect_shader_attributes(shader)
    attr_section: dict = {
        "shading_group": culprit_sg["sg"],
        "shader": shader,
        "shader_type": shader_type,
        "non_default_attributes": non_default_attrs,
        "all_reset": None,
        "steps": [],
        "culprit_attribute": None,
        "culprit_metrics": None,
    }
    report["attribute_bisection"] = attr_section
    checkpoint()

    if not non_default_attrs:
        report["conclusion"] = {
            "status": "shader_defaults",
            "light": light_label,
            "shading_group": culprit_sg["sg"],
            "shader": shader,
            "shader_type": shader_type,
            "message": (
                f"light {light_label}, shading group {culprit_sg['sg']} (shader {shader} [{shader_type}]): "
                "no non-default attributes found; offset comes from shader defaults or non-surface plugs."
            ),
        }
        checkpoint()
        return report

    keep_only_culprit = {culprit_sg["sg"]}
    all_reset = runner.evaluate_variant(
        "attr_all_reset",
        lights=lights,
        keep_light=selected_light,
        shading_groups=shading_groups,
        keep_original_sgs=keep_only_culprit,
        reset_shader=shader,
        reset_attrs=non_default_attrs,
    )
    attr_section["all_reset"] = all_reset
    checkpoint()

    if all_reset.get("status") != "ok":
        report["conclusion"] = {
            "status": "error",
            "light": light_label,
            "shading_group": culprit_sg["sg"],
            "shader": shader,
            "message": f"Resetting all attributes on {shader} failed: {all_reset.get('error')}",
        }
        checkpoint()
        return report

    v_sg = ratio_vector(culprit_sg_metrics)
    v_ar = ratio_vector(all_reset)
    attr_delta = math.sqrt(sum((a - b) ** 2 for a, b in zip(v_sg, v_ar)) / 3.0) if (v_sg and v_ar) else None
    if attr_delta is not None and attr_delta < tolerance * 0.5:
        report["conclusion"] = {
            "status": "shader_defaults",
            "light": light_label,
            "shading_group": culprit_sg["sg"],
            "shader": shader,
            "shader_type": shader_type,
            "message": (
                f"light {light_label}, shading group {culprit_sg['sg']} (shader {shader} [{shader_type}]): "
                f"resetting all non-default attributes barely changed ratio "
                f"({culprit_sg_metrics.get('scalar_ratio')} -> {all_reset.get('scalar_ratio')})."
            ),
        }
        checkpoint()
        return report

    if len(non_default_attrs) == 1:
        culprit_attr = non_default_attrs[0]
        culprit_attr_metrics = all_reset
        attr_steps = []
    else:
        def eval_attr_subset(subset: list[dict], label: str) -> dict:
            res = runner.evaluate_variant(
                label,
                lights=lights,
                keep_light=selected_light,
                shading_groups=shading_groups,
                keep_original_sgs=keep_only_culprit,
                reset_shader=shader,
                reset_attrs=subset,
            )
            checkpoint()
            return res

        culprit_attr, culprit_attr_metrics, attr_steps = bisect_items(
            non_default_attrs,
            eval_attr_subset,
            ref_lo=culprit_sg_metrics,
            ref_hi=all_reset,
            use_diff=False,
            label_prefix="attr_bisect",
            item_key=lambda item: item["attr"],
        )

    attr_section["steps"] = attr_steps
    attr_section["culprit_attribute"] = culprit_attr
    attr_section["culprit_metrics"] = culprit_attr_metrics
    checkpoint()

    if culprit_attr is None or culprit_attr_metrics is None:
        report["conclusion"] = {
            "status": "error",
            "light": light_label,
            "shading_group": culprit_sg["sg"],
            "shader": shader,
            "message": f"Attribute bisection on {shader} could not isolate a single attribute.",
        }
        checkpoint()
        return report

    # Step 6: End-to-end verification on selected light with ALL original materials, only S.A reset.
    if len(shading_groups) == 1:
        final_verify = culprit_attr_metrics
    else:
        final_verify = runner.evaluate_variant(
            "final_verify",
            lights=lights,
            keep_light=selected_light,
            shading_groups=None,
            keep_original_sgs=None,
            reset_shader=shader,
            reset_attrs=[culprit_attr],
        )
    report["final_verify"] = final_verify

    end_to_end_pct = explained_percentage(final_verify, light_metrics)
    sg_attr_pct = explained_percentage(
        culprit_attr_metrics,
        culprit_sg_metrics,
        target=ratio_vector(all_reset) or (1.0, 1.0, 1.0),
    )

    report["conclusion"] = {
        "status": "isolated_attribute",
        "light": light_label,
        "light_shape": selected_light["shape"] if selected_light else None,
        "shading_group": culprit_sg["sg"],
        "shader": shader,
        "shader_type": shader_type,
        "attribute": culprit_attr["attr"],
        "attribute_current": culprit_attr["current"],
        "attribute_default": culprit_attr["default"],
        "attribute_connected": culprit_attr["connected"],
        "explained_pct": end_to_end_pct,
        "sg_attr_explained_pct": sg_attr_pct,
        "baseline_ratio": baseline.get("mean_rgb_ratio"),
        "selected_light_ratio": light_metrics.get("mean_rgb_ratio"),
        "final_verify_ratio": final_verify.get("mean_rgb_ratio"),
    }
    report["conclusion"]["message"] = format_headline(report)
    checkpoint()
    return report


# ---------------------------------------------------------------------------
# CLI entry point (mayapy)
# ---------------------------------------------------------------------------


def make_variant_dir(source: Path) -> Path:
    """Create a fresh run subfolder inside ``<scene_dir>/triage_<name>/``."""
    triage_root = source.parent / f"triage_{safe_name(source.stem)}"
    triage_root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="run-", dir=triage_root))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scene", help="staged Maya .ma or .mb scene path")
    parser.add_argument("out_dir", help="output directory (outside the scene folder and ~/Documents)")
    parser.add_argument("--camera", help="render camera override passed to production_scene_check.py")
    parser.add_argument("--width", type=check.positive_int, default=DEFAULT_WIDTH,
                        help=f"render width in pixels (default: {DEFAULT_WIDTH})")
    parser.add_argument("--spp", type=check.positive_int, default=DEFAULT_SPP,
                        help=f"Cycles samples per pixel (default: {DEFAULT_SPP})")
    parser.add_argument("--device", choices=("cpu", "metal"), help="Cycles device override")
    parser.add_argument("--stage-timeout", type=check.positive_int, default=DEFAULT_STAGE_TIMEOUT,
                        metavar="SECONDS", help=f"per-stage timeout (default: {DEFAULT_STAGE_TIMEOUT})")
    parser.add_argument("--arnold-cache", metavar="DIR",
                        help="optional kick EXR cache directory passed to production_scene_check.py")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE,
                        help=f"minimum deviation from 1.0 to bisect (default: {DEFAULT_TOLERANCE})")
    parser.add_argument("--min-light-share", type=float, default=DEFAULT_MIN_LIGHT_SHARE,
                        help=f"minimum luminance share of baseline for light selection (default: {DEFAULT_MIN_LIGHT_SHARE})")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        source, out_dir = check.checked_paths(args.scene, args.out_dir)
        if args.arnold_cache:
            args.arnold_cache = str(
                check._checked_cache_dir(args.arnold_cache, Path(args.scene).expanduser().absolute(), source)
            )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    variant_dir = make_variant_dir(source)

    os.environ.setdefault("MAYA_SKIP_USERSETUP_PY", "1")
    import maya.standalone

    maya.standalone.initialize(name="python")
    try:
        runner = MayaVariantRunner(
            source,
            out_dir,
            variant_dir,
            camera=args.camera,
            width=args.width,
            spp=args.spp,
            device=args.device,
            stage_timeout=args.stage_timeout,
            arnold_cache=args.arnold_cache,
        )
        report = run_triage(
            source,
            out_dir,
            runner,
            variant_dir=variant_dir,
            options=vars(args),
            tolerance=args.tolerance,
            min_light_share=args.min_light_share,
        )
    finally:
        maya.standalone.uninitialize()

    print(format_headline(report))
    print(out_dir / "triage.md")
    return 0 if (report.get("conclusion") or {}).get("status") != "error" else 1


if __name__ == "__main__":
    sys.exit(main())
