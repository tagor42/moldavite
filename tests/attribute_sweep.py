"""Sweep render-affecting Maya shader and light attributes in Moldavite (Cycles) against Arnold (kick).

Runs a fixed orthographic sphere-on-ground-plane rig (curves for aiStandardHair, aiVolume for
aiStandardVolume when test VDBs are present) across three lighting setups (distant 30 deg,
distant 70 deg grazing, procedural/custom HDR dome) plus 8 light types and ~22 hand-picked
interaction pairs.

Moldavite renders through one persistent ``silica-cycles-render --serve`` session
(``cycles_preview.CyclesPreviewSession``) so there is no driver process startup per case.
Arnold renders through MtoA's ASCII ASS export + licensed ``kick`` (``tests/arnold_reference.py``
and ``tests/production_scene_check.py``), caching kick EXRs by a hash of the normalized exported
ASS plus the MtoA version.

Usage (mayapy):
  mayapy tests/attribute_sweep.py OUT --subset first20
  mayapy tests/attribute_sweep.py OUT --subset pinned40
  mayapy tests/attribute_sweep.py OUT --subset first20 --mutate
  python3 tests/attribute_sweep.py --list --subset pinned40
"""

from __future__ import annotations

import argparse
import contextlib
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
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
for _p in (str(HERE), str(PROJECT / "maya_scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import production_scene_check as psc  # noqa: E402

CASES_PATH = HERE / "attribute_sweep_cases.json"
DEFAULT_SIZE = 160
DEFAULT_SPP = 64
DEFAULT_AA = 4
DEFAULT_SEED = 17
DEFAULT_KICK = "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"
DEFAULT_OIIOTOOL_FALLBACKS = ("/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool",)
DEFAULT_CACHE_DIR = Path.home() / "Library/Caches/Silica/attribute_sweep_kick"
DEFAULT_VDB_DIR = Path("/tmp/silica_test_vdb")
# Extra place to look for make_test_vdb output: $SILICA_TEST_ASSETS/vdb/generated.
DEV_VDB_DIR = Path(os.environ.get("SILICA_TEST_ASSETS", "SILICA_TEST_ASSETS-not-set")) / "vdb" / "generated"

MAX_BOUNCES = 8
DIFFUSE_BOUNCES = 2
GLOSSY_BOUNCES = 4
TRANSMISSION_BOUNCES = 6
VOLUME_BOUNCES = 7  # Match Cycles' default max_volume_bounce=7 (see verify_cycles_volume.py)

RATIO_MIN = 0.97
RATIO_MAX = 1.03
P95_MAX = 0.05
REC709_LUMA = (0.2126, 0.7152, 0.0722)
CACHE_SCHEMA_VERSION = 1

MUTATION_NAMES = (
    "diffuse_roughness_sign",
    "specular_roughness_squared",
    "coat_weight_dropped",
)

_REC709_SPACES = (
    "scene-linear Rec.709-sRGB",
    "Linear Rec.709 (sRGB)",
    "scene-linear Rec 709/sRGB",
)


# ---------------------------------------------------------------------------
# Case table & pure-Python expansion / selection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SweepCase:
    case_id: str
    node: str
    maya_type: str
    category: str
    rig: str
    attribute: str
    level: str
    value: object
    lighting: str
    attrs: dict
    is_pair: bool = False
    vdb: str | None = None
    grids: str | None = None
    use_hdr: bool = False


def load_case_table(path: str | Path = CASES_PATH) -> dict:
    """Load and validate the sweep case table JSON."""
    table = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("rig", "lightings", "nodes", "pairs", "subsets", "mutations"):
        if key not in table:
            raise ValueError(f"Case table {path} is missing required section {key!r}")
    return table


def expand_cases(table: dict) -> list[SweepCase]:
    """Expand the node attribute table and hand-picked pairs into concrete SweepCase entries."""
    lightings = tuple(table["lightings"].keys())
    cases: list[SweepCase] = []
    seen: set[str] = set()

    for node_name, spec in table["nodes"].items():
        category = str(spec["category"])
        maya_type = str(spec["maya_type"])
        rig = str(spec["rig"])
        base_attrs = dict(spec.get("base_attrs") or {})
        node_lightings = ("self",) if category == "light" else lightings

        for attr_spec in spec["attributes"]:
            attr_name = str(attr_spec["name"])
            setup = dict(attr_spec.get("setup") or {})
            vdb = attr_spec.get("vdb")
            grids = attr_spec.get("grids")
            use_hdr = bool(attr_spec.get("use_hdr", False))

            for level, value in attr_spec["values"].items():
                merged = {**base_attrs, **setup, attr_name: value}
                for lighting in node_lightings:
                    case_id = f"{node_name}__{attr_name}__{level}__{lighting}"
                    if case_id in seen:
                        raise ValueError(f"Duplicate case_id generated: {case_id}")
                    seen.add(case_id)
                    cases.append(
                        SweepCase(
                            case_id=case_id,
                            node=node_name,
                            maya_type=maya_type,
                            category=category,
                            rig=rig,
                            attribute=attr_name,
                            level=str(level),
                            value=value,
                            lighting=lighting,
                            attrs=merged,
                            is_pair=False,
                            vdb=vdb,
                            grids=grids,
                            use_hdr=use_hdr,
                        )
                    )

    for pair in table["pairs"]:
        pair_id = str(pair["id"])
        node_name = str(pair["node"])
        if node_name not in table["nodes"]:
            raise ValueError(f"Pair {pair_id!r} references unknown node {node_name!r}")
        spec = table["nodes"][node_name]
        lighting = str(pair["lighting"])
        if spec["category"] != "light" and lighting not in table["lightings"]:
            raise ValueError(f"Pair {pair_id!r} references unknown lighting {lighting!r}")
        case_id = f"pair__{pair_id}__{lighting}"
        if case_id in seen:
            raise ValueError(f"Duplicate pair case_id generated: {case_id}")
        seen.add(case_id)
        merged = {**dict(spec.get("base_attrs") or {}), **dict(pair.get("setup") or {}), **dict(pair["attrs"])}
        cases.append(
            SweepCase(
                case_id=case_id,
                node=node_name,
                maya_type=str(spec["maya_type"]),
                category=str(spec["category"]),
                rig=str(pair.get("rig") or spec["rig"]),
                attribute=str(pair.get("label") or "+".join(pair["attrs"].keys())),
                level="pair",
                value=dict(pair["attrs"]),
                lighting=lighting,
                attrs=merged,
                is_pair=True,
                vdb=pair.get("vdb"),
                grids=pair.get("grids"),
                use_hdr=bool(pair.get("use_hdr", False)),
            )
        )

    return cases


def select_cases(
    table: dict,
    *,
    subset: str = "all",
    nodes: Iterable[str] = (),
    lightings: Iterable[str] = (),
    case_ids: Iterable[str] = (),
) -> list[SweepCase]:
    """Select cases by subset name ('all', 'first20', 'pinned40') and optional filters."""
    all_cases = expand_cases(table)
    by_id = {c.case_id: c for c in all_cases}

    if subset == "all":
        selected = list(all_cases)
    else:
        subsets = table.get("subsets") or {}
        if subset not in subsets:
            valid = ", ".join(("all", *sorted(subsets)))
            raise ValueError(f"Unknown subset {subset!r}; expected one of: {valid}")
        missing = [cid for cid in subsets[subset] if cid not in by_id]
        if missing:
            raise ValueError(f"Subset {subset!r} references unknown case_id(s): {missing}")
        selected = [by_id[cid] for cid in subsets[subset]]

    node_set = {n.strip() for n in nodes if n.strip()}
    if node_set:
        known_nodes = set(table["nodes"].keys())
        unknown = sorted(node_set - known_nodes)
        if unknown:
            raise ValueError(f"Unknown node(s): {', '.join(unknown)}")
        selected = [c for c in selected if c.node in node_set]

    lighting_set = {l.strip() for l in lightings if l.strip()}
    if lighting_set:
        valid_lightings = set(table["lightings"].keys()) | {"self"}
        unknown = sorted(lighting_set - valid_lightings)
        if unknown:
            raise ValueError(f"Unknown lighting(s): {', '.join(unknown)}")
        selected = [c for c in selected if c.lighting in lighting_set]

    explicit_ids = [cid.strip() for cid in case_ids if cid.strip()]
    if explicit_ids:
        unknown = [cid for cid in explicit_ids if cid not in by_id]
        if unknown:
            raise ValueError(f"Unknown case_id(s): {', '.join(unknown)}")
        explicit_set = set(explicit_ids)
        selected = [c for c in selected if c.case_id in explicit_set]

    return selected


def count_cases_by_node(cases: Iterable[SweepCase]) -> dict[str, int]:
    """Count expanded cases per node name, preserving first-seen order."""
    counts: dict[str, int] = {}
    for case in cases:
        counts[case.node] = counts.get(case.node, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Pure-Python geometry, rig math & deterministic assets
# ---------------------------------------------------------------------------


def camera_position(distance: float, tilt_deg: float) -> tuple[float, float, float]:
    """Camera position looking at the origin with rotateX = tilt_deg (negative tilts downward)."""
    rad = math.radians(-float(tilt_deg))
    return (0.0, float(distance) * math.sin(rad), float(distance) * math.cos(rad))


def distant_light_rotation(angle_from_view_deg: float, camera_tilt_deg: float = -15.0) -> tuple[float, float, float]:
    """Maya xyz Euler rotation (deg) for a directionalLight at exact angle_from_view_deg from view axis.

    Default Maya directionalLight shines along -Z, so the direction toward the light is R * (0, 0, 1).
    The camera's view axis (from origin toward camera) is (0, sin(-tilt), cos(-tilt)). Rotating the
    light toward +X in the (right, view_axis) plane keeps it above the ground plane for all angles.
    """
    alpha = math.radians(float(angle_from_view_deg))
    elev = math.radians(-float(camera_tilt_deg))
    lx = math.sin(alpha)
    ly = math.cos(alpha) * math.sin(elev)
    lz = math.cos(alpha) * math.cos(elev)
    # R = Ry(ry) * Rx(rx) -> R * (0, 0, 1) = (cos(rx) * sin(ry), -sin(rx), cos(rx) * cos(ry))
    rx = -math.degrees(math.asin(max(-1.0, min(1.0, ly))))
    ry = math.degrees(math.atan2(lx, lz))
    return (rx, ry, 0.0)


def aim_rotation(pos: tuple[float, float, float], target: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> tuple[float, float, float]:
    """Maya xyz Euler rotation (deg) aiming a -Z-emitting node at pos toward target."""
    dx = float(target[0]) - float(pos[0])
    dy = float(target[1]) - float(pos[1])
    dz = float(target[2]) - float(pos[2])
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length < 1e-12:
        return (0.0, 0.0, 0.0)
    dx, dy, dz = dx / length, dy / length, dz / length
    # R = Ry(ry) * Rx(rx) -> R * (0, 0, -1) = (-cos(rx) * sin(ry), sin(rx), -cos(rx) * cos(ry))
    rx = math.degrees(math.asin(max(-1.0, min(1.0, dy))))
    ry = math.degrees(math.atan2(-dx, -dz))
    return (rx, ry, 0.0)


def hair_strand_points(
    radius: float = 0.55,
    n_rings: int = 7,
    per_ring: int = 16,
    length: float = 0.42,
    n_cvs: int = 6,
) -> list[list[tuple[float, float, float]]]:
    """Deterministic curved strand CVs arranged around a sphere inside radius ~1.0."""
    strands: list[list[tuple[float, float, float]]] = []
    for r_idx in range(n_rings):
        v = (r_idx + 0.5) / n_rings
        theta = math.pi * (0.14 + 0.72 * v)
        for p_idx in range(per_ring):
            u = (p_idx + 0.5 * (r_idx % 2)) / per_ring
            phi = 2.0 * math.pi * u
            nx = math.sin(theta) * math.cos(phi)
            ny = math.cos(theta)
            nz = math.sin(theta) * math.sin(phi)
            pts: list[tuple[float, float, float]] = []
            for k in range(n_cvs):
                t = k / (n_cvs - 1)
                droop = -0.32 * length * (t * t)
                pts.append((
                    radius * nx + length * t * nx,
                    radius * ny + length * t * ny + droop,
                    radius * nz + length * t * nz,
                ))
            strands.append(pts)
    return strands


def write_dome_hdr(path: Path, width: int = 256, height: int = 128) -> str:
    """Write a deterministic Radiance .hdr lat-long environment map and return its SHA-256 digest.

    Features an asymmetric sky gradient plus a warm soft key sun lobe in the upper-right hemisphere
    and a neutral lower hemisphere so glossy, metallic, coat, anisotropic, and transmissive surfaces
    exhibit clear directional structure.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Key sun direction in unit spherical coords (upper-front-right)
    sun_theta = math.radians(52.0)
    sun_phi = math.radians(130.0)
    sx = math.sin(sun_theta) * math.cos(sun_phi)
    sy = math.cos(sun_theta)
    sz = math.sin(sun_theta) * math.sin(sun_phi)

    rows = []
    for y in range(height):
        v = (y + 0.5) / height
        theta = math.pi * v
        sin_t = math.sin(theta)
        cos_t = math.cos(theta)
        sky_t = max(0.0, cos_t)
        row = bytearray()
        for x in range(width):
            u = (x + 0.5) / width
            phi = 2.0 * math.pi * u
            dx = sin_t * math.cos(phi)
            dy = cos_t
            dz = sin_t * math.sin(phi)

            # Soft sky-to-ground gradient
            base_r = 0.22 + 0.28 * sky_t + 0.08 * u
            base_g = 0.24 + 0.34 * sky_t + 0.05 * (1.0 - u)
            base_b = 0.28 + 0.50 * sky_t

            # Warm directional key spot + cool fill spot for rich specular/anisotropic response
            dot_sun = max(0.0, dx * sx + dy * sy + dz * sz)
            sun = 4.5 * (dot_sun ** 24)
            rgb = (base_r + sun * 1.15, base_g + sun * 0.98, base_b + sun * 0.75)

            peak = max(rgb)
            if peak <= 1e-32:
                row += b"\x00\x00\x00\x00"
            else:
                mantissa, exponent = math.frexp(peak)
                scale = mantissa * 256.0 / peak
                row += bytes((
                    min(255, int(rgb[0] * scale)),
                    min(255, int(rgb[1] * scale)),
                    min(255, int(rgb[2] * scale)),
                    exponent + 128,
                ))
        rows.append(bytes(row))
    header = f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n".encode("ascii")
    payload = header + b"".join(rows)
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def write_ies_fixture(path: Path) -> str:
    """Write a deterministic LM-63-2002 Type C IES profile and return its SHA-256 digest."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vertical = list(range(0, 181, 15))
    horizontal = list(range(0, 361, 30))
    lines = [
        "IESNA:LM-63-2002",
        "[TEST] Moldavite attribute sweep photometric fixture",
        "TILT=NONE",
        f"1 1000 1 {len(vertical)} {len(horizontal)} 1 2 0 0 0 1 1 10",
        " ".join(map(str, vertical)),
        " ".join(map(str, horizontal)),
    ]
    for h in horizontal:
        azimuth = 0.65 + 0.35 * math.cos(math.radians(h - 45.0))
        candela = []
        for v in vertical:
            if v <= 90:
                val = 120.0 + 780.0 * azimuth * (math.cos(math.radians(v)) ** 2)
            else:
                val = 15.0 * max(0.0, 1.0 - (v - 90.0) / 90.0)
            candela.append(f"{val:.4f}")
        lines.append(" ".join(candela))
    payload = ("\n".join(lines) + "\n").encode("ascii")
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def parse_maya_enum(enum_list: list[str] | None) -> dict[int, str]:
    """Parse Maya's cmds.attributeQuery(..., listEnum=True) output into {index: label}."""
    if not enum_list:
        return {}
    raw = str(enum_list[0] or "")
    mapping: dict[int, str] = {}
    next_idx = 0
    for entry in raw.split(":"):
        entry = entry.strip()
        if not entry:
            continue
        if "=" in entry:
            label, idx_str = entry.rsplit("=", 1)
            try:
                next_idx = int(idx_str.strip())
            except ValueError:
                pass
            mapping[next_idx] = label.strip()
        else:
            mapping[next_idx] = entry
        next_idx += 1
    return mapping


# ---------------------------------------------------------------------------
# ASS normalization & kick EXR cache keys (reusing production_scene_check)
# ---------------------------------------------------------------------------

_DRIVER_BLOCK_RE = re.compile(r"^driver_\w+\s*\{.*?^\}", re.MULTILINE | re.DOTALL)
_DRIVER_FILENAME_RE = re.compile(r'^([ \t]*filename[ \t]+)"[^"]*"', re.MULTILINE)


def normalize_ass_for_hash(ass_text: str, *, asset_hashes: dict[str, str] | None = None) -> str:
    """Normalize an exported Arnold ASS string so volatile comments/output paths do not bust caches."""
    # Drop comment lines (MtoA writes timestamps and local scene paths in header comments).
    lines = [
        line for line in ass_text.splitlines()
        if not line.lstrip().startswith("#")
    ]
    text = "\n".join(lines) + "\n"

    # Normalize driver output filenames (which contain the run's output directory).
    def _scrub_driver(match: re.Match) -> str:
        return _DRIVER_FILENAME_RE.sub(r'\1"<driver_output>"', match.group(0))

    text = _DRIVER_BLOCK_RE.sub(_scrub_driver, text)

    # Replace volatile paths to generated assets (dome HDR, IES fixture, VDBs) with content hashes.
    if asset_hashes:
        for asset_path, digest in sorted(asset_hashes.items(), key=lambda kv: -len(kv[0])):
            if asset_path:
                text = text.replace(asset_path, f"<asset:{digest}>")
    return text


def ass_content_hash(ass_text: str, *, asset_hashes: dict[str, str] | None = None) -> str:
    """SHA-256 hex digest of a normalized Arnold ASS string."""
    normalized = normalize_ass_for_hash(ass_text, asset_hashes=asset_hashes)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def kick_exr_cache_key(
    ass_text: str,
    mtoa_version: str,
    *,
    width: int,
    height: int,
    aa: int,
    asset_hashes: dict[str, str] | None = None,
) -> str:
    """Cache key for a kick EXR from the exported ASS hash, MtoA version, and render resolution/AA."""
    ass_hash = ass_content_hash(ass_text, asset_hashes=asset_hashes)
    settings = {
        "cache_schema": CACHE_SCHEMA_VERSION,
        "width": int(width),
        "height": int(height),
        "aa": int(aa),
    }
    return psc.kick_cache_key(ass_hash, str(mtoa_version), settings)


def load_cached_kick_exr(cache_dir: Path | None, cache_key: str) -> Path | None:
    """Return cached kick EXR path if present and non-empty, else None."""
    if cache_dir is None:
        return None
    candidate = Path(cache_dir) / f"{cache_key}.exr"
    if candidate.is_file() and candidate.stat().st_size > 0:
        return candidate
    return None


def store_cached_kick_exr(cache_dir: Path, cache_key: str, exr_path: Path, metadata: dict) -> Path:
    """Atomically store a rendered kick EXR and its JSON metadata in cache_dir."""
    return psc._store_kick_cache(cache_dir, cache_key, exr_path, metadata)


# ---------------------------------------------------------------------------
# Metrics over the lit sphere
# ---------------------------------------------------------------------------


def sphere_interior_mask(
    height: int,
    width: int,
    *,
    ortho_width: float = 2.6,
    sphere_radius: float = 1.0,
    interior_fraction: float = 0.92,
) -> np.ndarray:
    """Boolean mask selecting pixels strictly inside the orthographic sphere silhouette."""
    j, i = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    x = (j + 0.5) / width * ortho_width - 0.5 * ortho_width
    y = 0.5 * ortho_width - (i + 0.5) / height * ortho_width
    return (x * x + y * y) < (sphere_radius * interior_fraction) ** 2


def compute_case_metrics(
    cycles_rgb: np.ndarray,
    kick_rgb: np.ndarray,
    *,
    ortho_width: float = 2.6,
    sphere_radius: float = 1.0,
    interior_fraction: float = 0.92,
    lit_threshold_fraction: float = 0.05,
    ratio_min: float = RATIO_MIN,
    ratio_max: float = RATIO_MAX,
    p95_max: float = P95_MAX,
    mask: np.ndarray | None = None,
) -> dict:
    """Compute mean luminance ratio and per-pixel relative error p95 over the lit sphere.

    Pass rule: ratio in [0.97, 1.03] and p95 < 0.05 (5 %) with no non-finite pixels.
    """
    c = np.asarray(cycles_rgb, dtype=np.float64)
    k = np.asarray(kick_rgb, dtype=np.float64)
    if c.shape != k.shape or c.ndim != 3 or c.shape[2] < 3:
        raise ValueError(f"Expected matching (H, W, 3) RGB arrays, got Cycles {c.shape} vs kick {k.shape}")

    c = c[..., :3]
    k = k[..., :3]
    h, w, _ = k.shape

    inside = (
        np.asarray(mask, dtype=bool)
        if mask is not None
        else sphere_interior_mask(h, w, ortho_width=ortho_width, sphere_radius=sphere_radius, interior_fraction=interior_fraction)
    )
    if inside.shape != (h, w):
        raise ValueError(f"Mask shape {inside.shape} does not match image {(h, w)}")

    finite_c = np.isfinite(c).all(axis=2)
    finite_k = np.isfinite(k).all(axis=2)
    non_finite_cycles = int((inside & ~finite_c).sum())
    non_finite_kick = int((inside & ~finite_k).sum())
    valid = inside & finite_c & finite_k

    if not valid.any():
        return {
            "lit_pixels": 0,
            "non_finite_cycles": non_finite_cycles,
            "non_finite_kick": non_finite_kick,
            "mean_luma_cycles": None,
            "mean_luma_kick": None,
            "mean_luma_ratio": None,
            "p95_rel_err": 1.0,
            "p95_luma_rel_err": 1.0,
            "p95_rgb_rel_err": 1.0,
            "error_score": 1.0,
            "passed": False,
            "reason": "no valid finite pixels inside sphere mask",
        }

    weights = np.asarray(REC709_LUMA, dtype=np.float64)
    c_luma = c @ weights
    k_luma = k @ weights

    c_peak = float(np.max(c_luma[valid]))
    k_peak = float(np.max(k_luma[valid]))

    # Handle dark / black spheres cleanly (e.g. base=0, specular=0, or zero intensity).
    if k_peak <= 1e-4 and c_peak <= 1e-4:
        passed = (non_finite_cycles == 0) and (non_finite_kick == 0)
        return {
            "lit_pixels": int(valid.sum()),
            "non_finite_cycles": non_finite_cycles,
            "non_finite_kick": non_finite_kick,
            "mean_luma_cycles": round(float(c_luma[valid].mean()), 6),
            "mean_luma_kick": round(float(k_luma[valid].mean()), 6),
            "mean_luma_ratio": 1.0,
            "p95_rel_err": 0.0,
            "p95_luma_rel_err": 0.0,
            "p95_rgb_rel_err": 0.0,
            "error_score": 0.0 if passed else 1.0,
            "passed": passed,
            "reason": "" if passed else "non-finite pixels on dark sphere",
        }

    if k_peak <= 1e-4:
        return {
            "lit_pixels": int(valid.sum()),
            "non_finite_cycles": non_finite_cycles,
            "non_finite_kick": non_finite_kick,
            "mean_luma_cycles": round(float(c_luma[valid].mean()), 6),
            "mean_luma_kick": round(float(k_luma[valid].mean()), 6),
            "mean_luma_ratio": None,
            "p95_rel_err": 1.0,
            "p95_luma_rel_err": 1.0,
            "p95_rgb_rel_err": 1.0,
            "error_score": 1.0,
            "passed": False,
            "reason": f"kick rendered black (peak {k_peak:.2e}) while Cycles was lit (peak {c_peak:.4g})",
        }

    # Use p90 inside the sphere (not max) as scale so a bright specular highlight does not mask out
    # the lit diffuse body of the sphere.
    k_p90 = float(np.percentile(k_luma[valid], 90.0))
    ref_scale = k_p90 if k_p90 > 1e-4 else k_peak
    lit_thresh = max(ref_scale * float(lit_threshold_fraction), 1e-4)
    lit = valid & (k_luma > lit_thresh)
    if not lit.any():
        lit = valid & (k_luma > 1e-5)
    if not lit.any():
        lit = valid

    c_lit_luma = c_luma[lit]
    k_lit_luma = k_luma[lit]
    mean_c = float(c_lit_luma.mean())
    mean_k = float(k_lit_luma.mean())
    ratio = float(mean_c / mean_k) if mean_k > 1e-7 else None

    # Denominator floored at 15 % of mean_k so dark terminator pixels do not amplify 1 % MC noise.
    luma_denom = np.maximum(k_lit_luma, 0.15 * mean_k)
    luma_rel = np.abs(c_lit_luma - k_lit_luma) / luma_denom
    p95_luma = float(np.percentile(luma_rel, 95.0))

    c_lit_rgb = c[lit]
    k_lit_rgb = k[lit]
    k_norm = np.linalg.norm(k_lit_rgb, axis=-1)
    mean_k_norm = float(k_norm.mean())
    rgb_denom = np.maximum(k_norm, 0.15 * mean_k_norm)
    rgb_rel = np.linalg.norm(c_lit_rgb - k_lit_rgb, axis=-1) / np.maximum(rgb_denom, 1e-7)
    p95_rgb = float(np.percentile(rgb_rel, 95.0))

    p95 = max(p95_luma, p95_rgb)
    ratio_err = abs(ratio - 1.0) if ratio is not None else 1.0
    error_score = max(ratio_err, p95)

    reasons: list[str] = []
    if non_finite_cycles > 0 or non_finite_kick > 0:
        reasons.append(f"non-finite pixels (cycles={non_finite_cycles}, kick={non_finite_kick})")
    if ratio is None or not (ratio_min <= ratio <= ratio_max):
        reasons.append(f"ratio={ratio if ratio is None else f'{ratio:.4f}'} outside [{ratio_min}, {ratio_max}]")
    if p95 >= p95_max:
        reasons.append(f"p95={p95 * 100.0:.2f}% >= {p95_max * 100.0:.1f}%")

    passed = not reasons
    return {
        "lit_pixels": int(lit.sum()),
        "non_finite_cycles": non_finite_cycles,
        "non_finite_kick": non_finite_kick,
        "mean_luma_cycles": round(mean_c, 6),
        "mean_luma_kick": round(mean_k, 6),
        "mean_luma_ratio": round(ratio, 5) if ratio is not None else None,
        "p95_rel_err": round(p95, 5),
        "p95_luma_rel_err": round(p95_luma, 5),
        "p95_rgb_rel_err": round(p95_rgb, 5),
        "error_score": round(error_score, 5),
        "passed": passed,
        "reason": "; ".join(reasons),
    }


# ---------------------------------------------------------------------------
# Mutation self-test (runtime monkeypatches on cycles_materials)
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def apply_mutations(materials_module, mutations: Iterable[str] = MUTATION_NAMES):
    """Monkeypatch cycles_materials.standard_to_principled with deliberate translator bugs.

    Supported mutations:
      - ``diffuse_roughness_sign``: flip negative qualitative Oren-Nayar diffuse_roughness to positive EON.
      - ``specular_roughness_squared``: square specular roughness (e.g. 0.5 -> 0.25).
      - ``coat_weight_dropped``: zero coat_weight so the clearcoat lobe is dropped.
    """
    active = tuple(mutations)
    unknown = [m for m in active if m not in MUTATION_NAMES]
    if unknown:
        raise ValueError(f"Unknown mutation(s): {', '.join(unknown)}; expected subset of {MUTATION_NAMES}")
    if not active:
        yield ()
        return

    original = materials_module.standard_to_principled

    def mutated_standard_to_principled(get) -> dict:
        out = dict(original(get))
        if "diffuse_roughness_sign" in active:
            out["diffuse_roughness"] = abs(float(out.get("diffuse_roughness", 0.0)))
        if "specular_roughness_squared" in active:
            r = float(out.get("roughness", 0.0))
            out["roughness"] = r * r
        if "coat_weight_dropped" in active:
            out["coat_weight"] = 0.0
        return out

    materials_module.standard_to_principled = mutated_standard_to_principled
    try:
        yield active
    finally:
        materials_module.standard_to_principled = original


def evaluate_mutation_self_test(
    results: list[dict],
    table: dict,
    active_mutations: Iterable[str] = MUTATION_NAMES,
) -> dict:
    """Check whether each active mutation caused at least one of its sentinel cases to fail."""
    by_id = {r["case_id"]: r for r in results}
    mut_specs = table.get("mutations") or {}
    checks: dict[str, dict] = {}
    all_detected = True

    for name in active_mutations:
        spec = mut_specs.get(name) or {}
        sentinels = list(spec.get("sentinel_cases") or ())
        ran = [cid for cid in sentinels if cid in by_id and by_id[cid].get("status") in ("pass", "fail")]
        flagged = [cid for cid in ran if by_id[cid].get("status") == "fail"]
        detected = bool(flagged)
        if not detected:
            all_detected = False
        checks[name] = {
            "description": spec.get("description", ""),
            "sentinels_ran": ran,
            "sentinels_flagged": flagged,
            "detected": detected,
        }

    return {
        "active_mutations": list(active_mutations),
        "all_detected": all_detected,
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Report generation (JSON + Markdown)
# ---------------------------------------------------------------------------


def _format_value(value) -> str:
    if isinstance(value, dict):
        return ", ".join(f"{k}={_format_value(v)}" for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return "(" + ", ".join(f"{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v) for v in value) + ")"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def sort_failures(results: list[dict]) -> list[dict]:
    """Return failed/errored case records sorted descending by error_score."""
    failed = [r for r in results if r.get("status") in ("fail", "error")]
    return sorted(
        failed,
        key=lambda r: (
            -(float(r["error_score"]) if r.get("error_score") is not None else 1e9),
            r.get("case_id", ""),
        ),
    )


def build_report_payload(
    results: list[dict],
    *,
    metadata: dict,
    table: dict,
    mutation_summary: dict | None = None,
) -> dict:
    """Assemble the structured sweep_report.json payload."""
    status_counts = Counter(r.get("status", "unknown") for r in results)
    failures = sort_failures(results)

    per_node: dict[str, dict] = {}
    for r in results:
        node = r["node"]
        bucket = per_node.setdefault(node, {"total": 0, "pass": 0, "fail": 0, "skip": 0, "error": 0, "max_error": 0.0})
        bucket["total"] += 1
        st = r.get("status", "error")
        if st in bucket:
            bucket[st] += 1
        err = r.get("error_score")
        if err is not None and float(err) > bucket["max_error"]:
            bucket["max_error"] = round(float(err), 5)

    render_times = [float(r["total_sec"]) for r in results if r.get("total_sec") is not None and r.get("status") in ("pass", "fail")]
    cache_hits = sum(1 for r in results if r.get("kick_cached") is True)
    cache_misses = sum(1 for r in results if r.get("kick_cached") is False)

    return {
        "schema_version": 1,
        "metadata": metadata,
        "thresholds": {
            "ratio_min": RATIO_MIN,
            "ratio_max": RATIO_MAX,
            "p95_max": P95_MAX,
        },
        "summary": {
            "total": len(results),
            "passed": status_counts.get("pass", 0),
            "failed": status_counts.get("fail", 0),
            "skipped": status_counts.get("skip", 0),
            "errored": status_counts.get("error", 0),
            "kick_cache_hits": cache_hits,
            "kick_cache_misses": cache_misses,
            "avg_case_sec": round(sum(render_times) / len(render_times), 3) if render_times else 0.0,
        },
        "mutation_self_test": mutation_summary,
        "per_node": per_node,
        "failures": [
            {
                "case_id": r["case_id"],
                "node": r["node"],
                "attribute": r["attribute"],
                "level": r["level"],
                "value": r["value"],
                "lighting": r["lighting"],
                "status": r["status"],
                "mean_luma_ratio": r.get("mean_luma_ratio"),
                "p95_rel_err": r.get("p95_rel_err"),
                "error_score": r.get("error_score"),
                "reason": r.get("reason", ""),
            }
            for r in failures
        ],
        "cases": results,
    }


def format_report_markdown(payload: dict) -> str:
    """Format sweep_report.md with failures sorted by error plus per-node summary."""
    meta = payload["metadata"]
    summary = payload["summary"]
    thresh = payload["thresholds"]
    lines = [
        "# Moldavite vs Arnold Attribute Sweep Report",
        "",
        f"- **Subset:** `{meta.get('subset', 'all')}`",
        f"- **Image / Samples:** `{meta.get('size')}x{meta.get('size')}`, Cycles `{meta.get('spp')}` spp (`{meta.get('device')}`), Arnold AA `{meta.get('aa')}`",
        f"- **Thresholds:** mean luminance ratio `{thresh['ratio_min']:.2f}–{thresh['ratio_max']:.2f}`, per-pixel p95 `< {thresh['p95_max'] * 100:.0f}%`",
        f"- **Totals:** {summary['total']} cases — **{summary['passed']} passed**, **{summary['failed']} failed**, {summary['skipped']} skipped, {summary['errored']} errored",
        f"- **Kick EXR cache:** {summary['kick_cache_hits']} hits, {summary['kick_cache_misses']} misses",
        f"- **Timing:** {meta.get('wall_sec', 0.0):.2f} s wall, {summary['avg_case_sec']:.2f} s/case avg",
    ]
    if meta.get("mtoa_version"):
        lines.append(f"- **MtoA version:** `{meta['mtoa_version']}`")
    lines.append("")

    mut = payload.get("mutation_self_test")
    if mut:
        verdict = "PASS" if mut["all_detected"] else "FAIL"
        lines.extend([
            f"## Mutation Self-Test: **{verdict}**",
            "",
            "| Mutation | Detected | Flagged Sentinels |",
            "| --- | --- | --- |",
        ])
        for name, info in mut["checks"].items():
            flagged = ", ".join(f"`{c}`" for c in info["sentinels_flagged"]) or "none"
            lines.append(f"| `{name}` | {'YES' if info['detected'] else 'NO'} | {flagged} |")
        lines.append("")

    failures = payload["failures"]
    lines.append(f"## Failures Sorted by Error ({len(failures)})")
    lines.append("")
    if not failures:
        lines.append("No failures.")
        lines.append("")
    else:
        lines.extend([
            "| Node | Attribute | Value | Lighting | Ratio | p95 (%) | Notes |",
            "| --- | --- | --- | --- | ---: | ---: | --- |",
        ])
        for f in failures:
            ratio_s = "—" if f["mean_luma_ratio"] is None else f"{f['mean_luma_ratio']:.4f}"
            p95_s = "—" if f["p95_rel_err"] is None else f"{f['p95_rel_err'] * 100.0:.2f}%"
            val_s = _format_value(f["value"])
            lines.append(
                f"| `{f['node']}` | `{f['attribute']}` ({f['level']}) | `{val_s}` | `{f['lighting']}` "
                f"| {ratio_s} | {p95_s} | {f.get('reason', '')} |"
            )
        lines.append("")

    lines.extend([
        "## Per-Node Summary",
        "",
        "| Node | Total | Pass | Fail | Skip | Error | Max Error |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for node, stats in payload["per_node"].items():
        lines.append(
            f"| `{node}` | {stats['total']} | {stats['pass']} | {stats['fail']} "
            f"| {stats['skip']} | {stats['error']} | {stats['max_error']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_reports(out_dir: Path, payload: dict) -> tuple[Path, Path]:
    """Write sweep_report.json and sweep_report.md atomically."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sweep_report.json"
    md_path = out_dir / "sweep_report.md"
    psc.atomic_text(json_path, json.dumps(payload, indent=2, allow_nan=False) + "\n")
    psc.atomic_text(md_path, format_report_markdown(payload))
    return json_path, md_path


# ---------------------------------------------------------------------------
# Maya / mayapy scene construction & rendering
# ---------------------------------------------------------------------------


def _resolve_vdb_dir(cli_dir: Path | None) -> Path | None:
    candidates = []
    if cli_dir is not None:
        candidates.append(Path(cli_dir).expanduser().resolve())
    env_dir = os.environ.get("SILICA_TEST_VDB_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser().resolve())
    candidates.extend((DEFAULT_VDB_DIR, DEV_VDB_DIR))
    for path in candidates:
        if (path / "fog_sphere.vdb").is_file():
            return path
    return None


def _set_attr(cmds, node: str, attr: str, value) -> bool:
    """Safely set a Maya attribute by type; returns False if the attribute does not exist."""
    if not cmds.attributeQuery(attr, node=node, exists=True):
        return False
    plug = f"{node}.{attr}"
    if isinstance(value, str):
        cmds.setAttr(plug, value, type="string")
        return True
    if isinstance(value, (list, tuple)):
        attr_type = cmds.getAttr(plug, type=True)
        cmds.setAttr(plug, *(float(v) for v in value), type=attr_type)
        return True
    if isinstance(value, bool):
        cmds.setAttr(plug, bool(value))
        return True
    attr_type = cmds.getAttr(plug, type=True)
    if attr_type == "enum" and isinstance(value, int):
        enum_map = parse_maya_enum(cmds.attributeQuery(attr, node=node, listEnum=True))
        if enum_map and value not in enum_map:
            raise ValueError(f"{plug}: enum value {value} not in valid values {sorted(enum_map)}")
    cmds.setAttr(plug, value)
    return True


def _set_rec709_rendering_space(cmds) -> None:
    """Configure Maya's colour management to linear Rec.709 (matching Cycles and arnold_reference)."""
    cmds.colorManagementPrefs(edit=True, cmEnabled=True)
    for space in _REC709_SPACES:
        try:
            cmds.colorManagementPrefs(edit=True, renderingSpaceName=space)
            if cmds.colorManagementPrefs(q=True, renderingSpaceName=True) == space:
                return
        except RuntimeError:
            continue
    raise RuntimeError(f"Could not set Maya rendering space to linear Rec.709 (tried {_REC709_SPACES})")


def _create_light_shape(cmds, maya_type: str, name: str) -> tuple[str, str]:
    """Create a Maya/MtoA light via shadingNode(asLight=True) and return (transform, shape)."""
    xform = cmds.shadingNode(maya_type, asLight=True, name=name)
    xform = cmds.ls(xform, long=True)[0]
    shapes = cmds.listRelatives(xform, shapes=True, fullPath=True) or []
    if shapes:
        shape = shapes[0]
    else:
        shape = xform
        parents = cmds.listRelatives(shape, parent=True, fullPath=True) or [shape]
        xform = parents[0]
    if not cmds.sets(xform, isMember="defaultLightSet"):
        cmds.sets(xform, add="defaultLightSet")
    return xform, shape


def _connect_dome_hdr(cmds, dome_shape: str, hdr_path: Path) -> None:
    file_node = cmds.shadingNode("file", asTexture=True, name="SweepDomeFile")
    cmds.setAttr(f"{file_node}.fileTextureName", str(hdr_path), type="string")
    cmds.setAttr(f"{file_node}.ignoreColorSpaceFileRules", True)
    cmds.setAttr(f"{file_node}.colorSpace", "Raw", type="string")
    cmds.connectAttr(f"{file_node}.outColor", f"{dome_shape}.color", force=True)


def _add_rig_lighting(cmds, lighting_name: str, lightings_cfg: dict, rig_cfg: dict, dome_hdr: Path) -> None:
    spec = lightings_cfg[lighting_name]
    if spec["kind"] == "directional":
        xform, shape = _create_light_shape(cmds, "directionalLight", f"SweepLight_{lighting_name}")
        if "elevation_deg" in spec:
            # Explicit elevation above the ground: azimuth from the view axis (180 = behind the subject, a back light).
            alpha, elev = math.radians(float(spec["angle_from_view_deg"])), math.radians(float(spec["elevation_deg"]))
            lx, ly, lz = math.cos(elev) * math.sin(alpha), math.sin(elev), math.cos(elev) * math.cos(alpha)
            rot = (-math.degrees(math.asin(ly)), math.degrees(math.atan2(lx, lz)), 0.0)
        else:
            rot = distant_light_rotation(spec["angle_from_view_deg"], rig_cfg["camera_tilt_deg"])
        cmds.setAttr(f"{xform}.rotate", *rot, type="double3")
        _set_attr(cmds, shape, "intensity", float(spec["intensity"]))
        _set_attr(cmds, shape, "color", tuple(spec["color"]))
        _set_attr(cmds, shape, "aiAngle", 0.0)
        _set_attr(cmds, shape, "aiExposure", 0.0)
    elif spec["kind"] == "dome":
        _xform, shape = _create_light_shape(cmds, "aiSkyDomeLight", "SweepLight_dome")
        _set_attr(cmds, shape, "intensity", float(spec["intensity"]))
        _set_attr(cmds, shape, "aiExposure", 0.0)
        _set_attr(cmds, shape, "camera", 0.0)
        if spec.get("use_hdr"):
            _connect_dome_hdr(cmds, shape, dome_hdr)
        else:
            _set_attr(cmds, shape, "color", tuple(spec["color"]))
    else:
        raise ValueError(f"Unsupported lighting kind {spec['kind']!r}")


def _build_light_under_test(cmds, case: SweepCase, rig_cfg: dict, *, dome_hdr: Path, ies_file: Path) -> list[str]:
    """Create and position the light node under test, returning any missing attribute names."""
    missing: list[str] = []
    maya_type = case.maya_type

    if maya_type == "aiMeshLight":
        import mtoa.utils

        pos = (2.5, 2.5, 3.0)
        emitter = cmds.polyPlane(
            name="SweepMeshLightEmitter", width=2.0, height=2.0,
            subdivisionsX=1, subdivisionsY=1, axis=(0.0, 0.0, -1.0), constructionHistory=False,
        )[0]
        cmds.select(emitter, replace=True)
        mtoa.utils.createMeshLight()
        shape = cmds.ls(type="aiMeshLight", long=True)[0]
        cmds.move(*pos, emitter)
        rot = aim_rotation(pos, (0.0, 0.0, 0.0))
        cmds.setAttr(f"{emitter}.rotate", *rot, type="double3")
        for attr, val in case.attrs.items():
            if not _set_attr(cmds, shape, attr, val):
                missing.append(attr)
        return missing

    xform, shape = _create_light_shape(cmds, maya_type, f"SweepTest_{case.node}")
    if maya_type == "pointLight":
        cmds.move(2.5, 2.5, 3.0, xform)
    elif maya_type == "spotLight":
        pos = (2.5, 2.5, 3.5)
        cmds.move(*pos, xform)
        cmds.setAttr(f"{xform}.rotate", *aim_rotation(pos, (0.0, 0.0, 0.0)), type="double3")
    elif maya_type in ("areaLight", "aiAreaLight"):
        pos = (2.5, 2.5, 3.0)
        cmds.move(*pos, xform)
        cmds.setAttr(f"{xform}.rotate", *aim_rotation(pos, (0.0, 0.0, 0.0)), type="double3")
        cmds.scale(1.5, 1.5, 1.0, xform)
    elif maya_type == "directionalLight":
        rot = distant_light_rotation(30.0, rig_cfg["camera_tilt_deg"])
        cmds.setAttr(f"{xform}.rotate", *rot, type="double3")
    elif maya_type == "aiSkyDomeLight":
        _set_attr(cmds, shape, "camera", 0.0)
        if case.use_hdr:
            _connect_dome_hdr(cmds, shape, dome_hdr)
    elif maya_type == "aiPhotometricLight":
        pos = (2.0, 2.5, 2.5)
        cmds.move(*pos, xform)
        cmds.setAttr(f"{xform}.rotate", *aim_rotation(pos, (0.0, 0.0, 0.0)), type="double3")
        _set_attr(cmds, shape, "aiFilename", str(ies_file))

    for attr, val in case.attrs.items():
        if attr == "color" and maya_type == "aiSkyDomeLight" and case.use_hdr:
            continue
        if not _set_attr(cmds, shape, attr, val):
            missing.append(attr)
    return missing


def _diffuse_shader(cmds, name: str, colour, *, roughness: float = 0.5, specular: float = 0.3) -> str:
    """A matte aiStandardSurface in its own shading group; returns the shading group."""
    mat = cmds.shadingNode("aiStandardSurface", asShader=True, name=f"{name}Mat")
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}SG")
    cmds.connectAttr(f"{mat}.outColor", f"{sg}.surfaceShader", force=True)
    _set_attr(cmds, mat, "base", 1.0)
    _set_attr(cmds, mat, "baseColor", tuple(colour))
    _set_attr(cmds, mat, "specular", specular)
    _set_attr(cmds, mat, "specularRoughness", roughness)
    return sg


def _add_eye_interior(cmds, radius: float) -> None:
    """Eye rig (character regime): the case material is the cornea, a shell of radius ``radius``; inside it
    a white sclera sphere (0.85 r), a brown iris disc and a black pupil disc face the camera. The sphere is
    a closed transmissive shell like a glass ball: light refracts into the aqueous gap and onto the iris."""
    sclera = cmds.polySphere(name="EyeSclera", radius=0.85 * radius, subdivisionsAxis=64,
                             subdivisionsHeight=48, constructionHistory=False)[0]
    cmds.sets(sclera, edit=True, forceElement=_diffuse_shader(cmds, "EyeSclera", (0.8, 0.78, 0.72), roughness=0.4))
    for name, disc_radius, z, colour in (("EyeIris", 0.42, 0.855, (0.30, 0.17, 0.08)),
                                         ("EyePupil", 0.16, 0.862, (0.01, 0.01, 0.01))):
        disc = cmds.polyCylinder(name=name, radius=disc_radius * radius, height=0.01 * radius, axis=(0, 0, 1),
                                 subdivisionsX=48, subdivisionsY=1, subdivisionsCaps=1,
                                 constructionHistory=False)[0]
        cmds.move(0.0, 0.0, z * radius, disc)
        cmds.sets(disc, edit=True, forceElement=_diffuse_shader(cmds, name, colour, roughness=0.5, specular=0.2))


def _build_case_scene(
    cmds,
    silica,
    case: SweepCase,
    table: dict,
    *,
    dome_hdr: Path,
    ies_file: Path,
    vdb_dir: Path | None,
) -> tuple[str, str, list[str]]:
    """Build the Maya scene for one SweepCase. Returns (cam_xform, cam_shape, missing_attrs)."""
    rig_cfg = table["rig"]
    lightings_cfg = table["lightings"]
    missing: list[str] = []

    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm")
    cmds.currentTime(1, edit=True)
    _set_rec709_rendering_space(cmds)

    g = silica.ensure_globals_node()
    for attr in ("exportAovs", "exportLightGroups", "adaptiveSampling", "enableDenoise",
                 "enableMotionBlur", "enableDof"):
        if cmds.attributeQuery(attr, node=g, exists=True):
            cmds.setAttr(f"{g}.{attr}", False)
    for attr, val in (
        ("lightsVisibleInCamera", False),
        ("transparentBackground", False),
        ("lockSamplingPattern", True),
        ("samplingSeed", DEFAULT_SEED),
    ):
        if cmds.attributeQuery(attr, node=g, exists=True):
            cmds.setAttr(f"{g}.{attr}", val)

    # Orthographic camera aimed at the origin, tilted slightly downward so the ground plane is visible
    # while the unit sphere still projects to an exact circle of radius 1.0 at the image centre.
    cam, cam_shape = cmds.camera(
        name="SweepCam",
        orthographic=True,
        orthographicWidth=float(rig_cfg["ortho_width"]),
    )
    cmds.setAttr(f"{cam_shape}.horizontalFilmAperture", 36.0 / 25.4)
    cmds.setAttr(f"{cam_shape}.verticalFilmAperture", 36.0 / 25.4)
    cmds.setAttr(f"{cam_shape}.filmFit", 1)
    cmds.setAttr(f"{cam_shape}.nearClipPlane", 0.1)
    cmds.setAttr(f"{cam_shape}.farClipPlane", 500.0)
    cam_pos = camera_position(rig_cfg["camera_distance"], rig_cfg["camera_tilt_deg"])
    cmds.move(*cam_pos, cam)
    cmds.setAttr(f"{cam}.rotate", float(rig_cfg["camera_tilt_deg"]), 0.0, 0.0, type="double3")

    # Large matte grey 0.5 ground plane resting beneath the unit sphere.
    ground = cmds.polyPlane(
        name="SweepGround",
        width=float(rig_cfg["ground_size"]),
        height=float(rig_cfg["ground_size"]),
        subdivisionsX=1,
        subdivisionsY=1,
        constructionHistory=False,
    )[0]
    cmds.move(0.0, float(rig_cfg["ground_y"]), 0.0, ground)
    ground_mat = cmds.shadingNode("aiStandardSurface", asShader=True, name="SweepGroundMat")
    ground_sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="SweepGroundSG")
    cmds.connectAttr(f"{ground_mat}.outColor", f"{ground_sg}.surfaceShader", force=True)
    _set_attr(cmds, ground_mat, "base", 1.0)
    _set_attr(cmds, ground_mat, "baseColor", tuple(rig_cfg["base_grey"]))
    _set_attr(cmds, ground_mat, "specular", 0.0)
    cmds.sets(ground, edit=True, forceElement=ground_sg)

    if case.rig in ("sphere", "eye", "eye_dark"):
        sphere = cmds.polySphere(
            name="SweepSphere",
            radius=float(rig_cfg["sphere_radius"]),
            subdivisionsAxis=int(rig_cfg["sphere_subdivisions_axis"]),
            subdivisionsHeight=int(rig_cfg["sphere_subdivisions_height"]),
            constructionHistory=False,
        )[0]
        mat = cmds.shadingNode(case.maya_type, asShader=True, name="SweepMat")
        sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="SweepSG")
        cmds.connectAttr(f"{mat}.outColor", f"{sg}.surfaceShader", force=True)
        cmds.sets(sphere, edit=True, forceElement=sg)
        for attr, val in case.attrs.items():
            if not _set_attr(cmds, mat, attr, val):
                missing.append(attr)
        if case.rig in ("eye", "eye_dark"):
            _add_eye_interior(cmds, float(rig_cfg["sphere_radius"]))
        if case.rig == "eye_dark":
            cmds.setAttr(f"{ground_mat}.baseColor", 0.0, 0.0, 0.0, type="double3")   # no ground bounce
        _add_rig_lighting(cmds, case.lighting, lightings_cfg, rig_cfg, dome_hdr)

    elif case.rig == "curves":
        # Dark camera-invisible scalp + dense spherical bundle of curved nurbsCurves shaded by aiStandardHair.
        scalp = cmds.polySphere(
            name="SweepHairScalp", radius=0.55, subdivisionsAxis=24, subdivisionsHeight=16,
            constructionHistory=False,
        )[0]
        scalp_shape = cmds.listRelatives(scalp, shapes=True, fullPath=True)[0]
        cmds.setAttr(f"{scalp_shape}.primaryVisibility", False)
        cmds.setAttr(f"{scalp_shape}.castsShadows", True)
        scalp_mat = cmds.shadingNode("aiStandardSurface", asShader=True, name="SweepScalpMat")
        scalp_sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="SweepScalpSG")
        cmds.connectAttr(f"{scalp_mat}.outColor", f"{scalp_sg}.surfaceShader", force=True)
        _set_attr(cmds, scalp_mat, "baseColor", (0.05, 0.05, 0.05))
        _set_attr(cmds, scalp_mat, "specular", 0.0)
        cmds.sets(scalp_shape, edit=True, forceElement=scalp_sg)

        hair_mat = cmds.shadingNode("aiStandardHair", asShader=True, name="SweepHairMat")
        for attr, val in case.attrs.items():
            if not _set_attr(cmds, hair_mat, attr, val):
                missing.append(attr)

        grp = cmds.group(empty=True, name="SweepHairCurves")
        for idx, pts in enumerate(hair_strand_points()):
            tr = cmds.curve(name=f"SweepStrand_{idx}", degree=3, point=pts)
            cmds.parent(tr, grp)
            sh = cmds.listRelatives(tr, shapes=True, fullPath=True)[0]
            if cmds.attributeQuery("aiRenderCurve", node=sh, exists=True):
                cmds.setAttr(f"{sh}.aiRenderCurve", True)
                cmds.setAttr(f"{sh}.aiCurveWidth", 0.055)
            cmds.connectAttr(f"{hair_mat}.outColor", f"{sh}.aiCurveShader", force=True)
        _add_rig_lighting(cmds, case.lighting, lightings_cfg, rig_cfg, dome_hdr)

    elif case.rig == "volume":
        if vdb_dir is None or not case.vdb:
            raise FileNotFoundError("VDB directory or file unavailable")
        vdb_path = vdb_dir / case.vdb
        if not vdb_path.is_file():
            raise FileNotFoundError(f"Missing VDB asset {vdb_path}")

        vol_xform = cmds.createNode("transform", name="SweepVolume")
        vol_shape = cmds.createNode("aiVolume", name="SweepVolumeShape", parent=vol_xform)
        vol_shape = cmds.ls(vol_shape, long=True)[0]
        cmds.setAttr(f"{vol_shape}.filename", str(vdb_path), type="string")
        cmds.setAttr(f"{vol_shape}.grids", str(case.grids or "density"), type="string")
        # make_test_vdb's fog_sphere/flame span ~[-1.36, 1.36]; scale 0.73 fits inside the unit sphere radius.
        cmds.setAttr(f"{vol_xform}.scale", 0.73, 0.73, 0.73, type="double3")

        vol_mat = cmds.shadingNode("aiStandardVolume", asShader=True, name="SweepVolumeMat")
        vol_sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="SweepVolumeSG")
        cmds.connectAttr(f"{vol_mat}.outColor", f"{vol_sg}.volumeShader", force=True)
        for attr, val in case.attrs.items():
            if not _set_attr(cmds, vol_mat, attr, val):
                missing.append(attr)
        cmds.sets(vol_shape, edit=True, forceElement=vol_sg)
        _add_rig_lighting(cmds, case.lighting, lightings_cfg, rig_cfg, dome_hdr)

    elif case.rig == "light":
        # Smooth sphere with grey 0.5 base material + default specular so both diffuse and specular light
        # attributes are exercised cleanly.
        sphere = cmds.polySphere(
            name="SweepSphere",
            radius=float(rig_cfg["sphere_radius"]),
            subdivisionsAxis=int(rig_cfg["sphere_subdivisions_axis"]),
            subdivisionsHeight=int(rig_cfg["sphere_subdivisions_height"]),
            constructionHistory=False,
        )[0]
        mat = cmds.shadingNode("aiStandardSurface", asShader=True, name="SweepBaseGreyMat")
        sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="SweepBaseGreySG")
        cmds.connectAttr(f"{mat}.outColor", f"{sg}.surfaceShader", force=True)
        _set_attr(cmds, mat, "base", 1.0)
        _set_attr(cmds, mat, "baseColor", tuple(rig_cfg["base_grey"]))
        cmds.sets(sphere, edit=True, forceElement=sg)
        missing.extend(_build_light_under_test(cmds, case, rig_cfg, dome_hdr=dome_hdr, ies_file=ies_file))
    else:
        raise ValueError(f"Unsupported rig {case.rig!r}")

    return cam, cam_shape, missing


def _cycles_command(
    install,
    usd_path: Path,
    camera_path: str,
    out_exr: Path,
    *,
    size: int,
    spp: int,
    device: str,
    ocio_config: str | None = None,
) -> list[str]:
    ocio = ["--ocio-config", str(ocio_config)] if ocio_config else []
    return [
        str(install.driver),
        *ocio,
        "--quiet",
        "--input", str(usd_path),
        "--camera", camera_path,
        "--device", device,
        "--width", str(size),
        "--height", str(size),
        "--samples", str(spp),
        "--seed", str(DEFAULT_SEED),
        "--adaptive-threshold", "0",
        "--max-bounces", str(MAX_BOUNCES),
        "--diffuse-bounces", str(DIFFUSE_BOUNCES),
        "--glossy-bounces", str(GLOSSY_BOUNCES),
        "--transmission-bounces", str(TRANSMISSION_BOUNCES),
        "--opaque",
        "--output", f"beauty={out_exr}",
    ]


def _render_cycles_case(
    cmds,
    session,
    install,
    cycles_render,
    pipeline,
    cam: str,
    case_dir: Path,
    *,
    size: int,
    spp: int,
    device: str,
    oiiotool: str,
    keep_exr: bool,
    keep_usd: bool,
) -> tuple[np.ndarray, float, float, dict, bool]:
    """Export USD and render via the kept --serve CyclesPreviewSession (with CLI fallback)."""
    t_exp = time.perf_counter()
    session.forget_scene()
    usd_path = (case_dir / "cycles.usda") if keep_usd else session.stage_path()
    report = cycles_render.export_stage(cmds, usd_path, camera=cam, width=size, height=size, spp=spp)
    export_sec = time.perf_counter() - t_exp

    ocio_path, _ocio_warn = cycles_render.resolve_maya_ocio_config(cmds)
    cycles_exr = case_dir / "cycles.exr"
    cmd = _cycles_command(
        install, usd_path, report["camera"], cycles_exr,
        size=size, spp=spp, device=device, ocio_config=ocio_path,
    )
    env = install.env()
    cancelled = threading.Event()

    t_ren = time.perf_counter()
    reply = session.render(cmd, env, cancelled, assets=report.get("assets", ()), pixels=not keep_exr)
    used_serve = reply is not None and reply.status == "ok"

    try:
        if used_serve and reply.pixels is not None:
            rgb = np.asarray(reply.pixels, dtype=np.float64)
        else:
            if not used_serve:
                with (case_dir / "cycles.log").open("w", encoding="utf-8") as log:
                    subprocess.run(cmd, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
            rgb = pipeline.read_exr_pixels(cycles_exr, oiiotool, ("R", "G", "B")).astype(np.float64)
            if not keep_exr:
                cycles_exr.unlink(missing_ok=True)
    finally:
        if not keep_usd:
            try:
                usd_path.unlink(missing_ok=True)
            except OSError:
                pass

    render_sec = time.perf_counter() - t_ren
    return rgb, export_sec, render_sec, report.get("warnings", {}), used_serve


def _render_kick_case(
    cmds,
    cam_shape: str,
    case_dir: Path,
    arnold_reference,
    pipeline,
    *,
    size: int,
    aa: int,
    kick: str,
    mtoa_version: str,
    cache_dir: Path | None,
    asset_hashes: dict[str, str],
    oiiotool: str,
    is_volume: bool,
    keep_exr: bool,
) -> tuple[np.ndarray, float, float, bool, str]:
    """Export MtoA ASS and render via licensed kick, reusing cached EXRs by ASS hash + MtoA version."""
    import mtoa.core

    t_exp = time.perf_counter()
    mtoa.core.createOptions()
    arnold_reference.disable_autotx(cmds)
    cmds.setAttr("defaultArnoldRenderOptions.abortOnLicenseFail", True)
    cmds.setAttr("defaultArnoldRenderOptions.lowLightThreshold", 0.0)
    if cmds.attributeQuery("enable_adaptive_sampling", node="defaultArnoldRenderOptions", exists=True):
        cmds.setAttr("defaultArnoldRenderOptions.enable_adaptive_sampling", False)
    if cmds.attributeQuery("ignore_imagers", node="defaultArnoldRenderOptions", exists=True):
        cmds.setAttr("defaultArnoldRenderOptions.ignore_imagers", True)
    for attr, depth in (
        ("GITotalDepth", MAX_BOUNCES),
        ("GIDiffuseDepth", DIFFUSE_BOUNCES),
        ("GISpecularDepth", GLOSSY_BOUNCES),
        ("GITransmissionDepth", TRANSMISSION_BOUNCES),
    ):
        if cmds.attributeQuery(attr, node="defaultArnoldRenderOptions", exists=True):
            cmds.setAttr(f"defaultArnoldRenderOptions.{attr}", depth)
    if is_volume:
        if cmds.attributeQuery("GIVolumeDepth", node="defaultArnoldRenderOptions", exists=True):
            cmds.setAttr("defaultArnoldRenderOptions.GIVolumeDepth", VOLUME_BOUNCES)
        if cmds.attributeQuery("GIVolumeSamples", node="defaultArnoldRenderOptions", exists=True):
            cmds.setAttr("defaultArnoldRenderOptions.GIVolumeSamples", 4)

    cmds.setAttr("defaultRenderGlobals.animation", 0)
    cmds.setAttr("defaultRenderGlobals.outFormatControl", 0)
    cmds.setAttr("defaultResolution.width", size)
    cmds.setAttr("defaultResolution.height", size)
    cmds.setAttr("defaultResolution.deviceAspectRatio", size / size)
    cmds.setAttr("defaultArnoldDriver.aiTranslator", "exr", type="string")
    if cmds.attributeQuery("colorManagement", node="defaultArnoldDriver", exists=True):
        cmds.setAttr("defaultArnoldDriver.colorManagement", 2)

    ass = case_dir / "arnold.ass"
    kick_exr = case_dir / "arnold.exr"
    previous = arnold_reference.use_reference_rendering_space(cmds)
    try:
        cmds.arnoldExportAss(
            f=str(ass), cam=cam_shape, mask=arnold_reference.EXPORT_MASK,
            asciiAss=True, lightLinks=False, shadowLinks=False,
        )
    finally:
        cmds.colorManagementPrefs(edit=True, renderingSpaceName=previous)

    psc.isolate_arnold_outputs(ass)
    ass_text = ass.read_text(encoding="utf-8", errors="surrogateescape")
    cache_key = kick_exr_cache_key(
        ass_text, mtoa_version, width=size, height=size, aa=aa, asset_hashes=asset_hashes,
    )
    export_sec = time.perf_counter() - t_exp

    t_ren = time.perf_counter()
    cached_exr = load_cached_kick_exr(cache_dir, cache_key)
    if cached_exr is not None:
        cached = True
        exr_to_read = cached_exr
        if keep_exr:
            shutil.copy2(cached_exr, kick_exr)
            exr_to_read = kick_exr
    else:
        cached = False
        arnold_reference.render_ass(kick, ass, kick_exr, size, size, aa, clear_ocio=False)
        if cache_dir is not None:
            store_cached_kick_exr(
                cache_dir, cache_key, kick_exr,
                {
                    "cache_key": cache_key,
                    "mtoa_version": mtoa_version,
                    "width": size,
                    "height": size,
                    "aa": aa,
                },
            )
        exr_to_read = kick_exr

    rgb = pipeline.read_exr_pixels(exr_to_read, oiiotool, ("R", "G", "B")).astype(np.float64)
    if not keep_exr:
        kick_exr.unlink(missing_ok=True)
        ass.unlink(missing_ok=True)
    render_sec = time.perf_counter() - t_ren
    return rgb, export_sec, render_sec, cached, cache_key


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _export_ass_and_key(
    cmds,
    cam_shape: str,
    case_dir: Path,
    arnold_reference,
    *,
    size: int,
    aa: int,
    mtoa_version: str,
    asset_hashes: dict[str, str],
    is_volume: bool,
    keep_ass: bool = False,
) -> tuple[Path, str, float]:
    """Export MtoA ASS and compute its kick cache key without invoking kick."""
    import mtoa.core

    t_exp = time.perf_counter()
    mtoa.core.createOptions()
    arnold_reference.disable_autotx(cmds)
    cmds.setAttr("defaultArnoldRenderOptions.abortOnLicenseFail", True)
    cmds.setAttr("defaultArnoldRenderOptions.lowLightThreshold", 0.0)
    if cmds.attributeQuery("enable_adaptive_sampling", node="defaultArnoldRenderOptions", exists=True):
        cmds.setAttr("defaultArnoldRenderOptions.enable_adaptive_sampling", False)
    if cmds.attributeQuery("ignore_imagers", node="defaultArnoldRenderOptions", exists=True):
        cmds.setAttr("defaultArnoldRenderOptions.ignore_imagers", True)
    for attr, depth in (
        ("GITotalDepth", MAX_BOUNCES),
        ("GIDiffuseDepth", DIFFUSE_BOUNCES),
        ("GISpecularDepth", GLOSSY_BOUNCES),
        ("GITransmissionDepth", TRANSMISSION_BOUNCES),
    ):
        if cmds.attributeQuery(attr, node="defaultArnoldRenderOptions", exists=True):
            cmds.setAttr(f"defaultArnoldRenderOptions.{attr}", depth)
    if is_volume:
        if cmds.attributeQuery("GIVolumeDepth", node="defaultArnoldRenderOptions", exists=True):
            cmds.setAttr("defaultArnoldRenderOptions.GIVolumeDepth", VOLUME_BOUNCES)
        if cmds.attributeQuery("GIVolumeSamples", node="defaultArnoldRenderOptions", exists=True):
            cmds.setAttr("defaultArnoldRenderOptions.GIVolumeSamples", 4)

    cmds.setAttr("defaultRenderGlobals.animation", 0)
    cmds.setAttr("defaultRenderGlobals.outFormatControl", 0)
    cmds.setAttr("defaultResolution.width", size)
    cmds.setAttr("defaultResolution.height", size)
    cmds.setAttr("defaultResolution.deviceAspectRatio", size / size)
    cmds.setAttr("defaultArnoldDriver.aiTranslator", "exr", type="string")
    if cmds.attributeQuery("colorManagement", node="defaultArnoldDriver", exists=True):
        cmds.setAttr("defaultArnoldDriver.colorManagement", 2)

    ass = case_dir / "arnold.ass"
    previous = arnold_reference.use_reference_rendering_space(cmds)
    try:
        cmds.arnoldExportAss(
            f=str(ass), cam=cam_shape, mask=arnold_reference.EXPORT_MASK,
            asciiAss=True, lightLinks=False, shadowLinks=False,
        )
    finally:
        cmds.colorManagementPrefs(edit=True, renderingSpaceName=previous)

    psc.isolate_arnold_outputs(ass)
    ass_text = ass.read_text(encoding="utf-8", errors="surrogateescape")
    cache_key = kick_exr_cache_key(
        ass_text, mtoa_version, width=size, height=size, aa=aa, asset_hashes=asset_hashes,
    )
    if not keep_ass:
        ass.unlink(missing_ok=True)
    return ass, cache_key, time.perf_counter() - t_exp


def run_sweep(args) -> int:
    """Execute the attribute sweep under mayapy and write sweep_report.md/.json."""
    table = load_case_table(args.cases_file)
    nodes = [x for x in args.node.split(",") if x.strip()] if args.node else ()
    lightings = [x for x in args.lighting.split(",") if x.strip()] if args.lighting else ()
    case_ids = [x for x in args.case.split(",") if x.strip()] if args.case else ()
    selected = select_cases(table, subset=args.subset, nodes=nodes, lightings=lightings, case_ids=case_ids)

    if args.list:
        counts = count_cases_by_node(selected)
        print(f"Selected {len(selected)} case(s) (subset={args.subset}):")
        for node, cnt in counts.items():
            print(f"  {node:22s}: {cnt}")
        return 0

    if not args.out:
        raise SystemExit("OUT directory is required unless --list is passed")

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = None if args.no_cache else Path(args.cache_dir).expanduser().resolve()
    vdb_dir = _resolve_vdb_dir(args.vdb_dir)

    active_mutations: tuple[str, ...] = ()
    if args.mutate_only:
        active_mutations = tuple(m.strip() for m in args.mutate_only.split(",") if m.strip())
    elif args.mutate:
        active_mutations = MUTATION_NAMES

    scratch = TemporaryDirectory(prefix="silica-attr-sweep-assets-")
    assets_root = Path(scratch.name)
    asset_hashes: dict[str, str] = {}

    if args.dome_hdr:
        dome_hdr = Path(args.dome_hdr).expanduser().resolve()
        if not dome_hdr.is_file():
            raise FileNotFoundError(f"--dome-hdr not found: {dome_hdr}")
        asset_hashes[str(dome_hdr)] = _hash_file(dome_hdr)
    else:
        dome_hdr = assets_root / "sweep_dome.hdr"
        asset_hashes[str(dome_hdr)] = write_dome_hdr(dome_hdr)

    ies_file = assets_root / "sweep_fixture.ies"
    asset_hashes[str(ies_file)] = write_ies_fixture(ies_file)

    if vdb_dir is not None:
        for vdb_name in ("fog_sphere.vdb", "flame.vdb"):
            vp = vdb_dir / vdb_name
            if vp.is_file():
                asset_hashes[str(vp)] = _hash_file(vp)

    import maya.standalone

    t_wall = time.monotonic()
    maya.standalone.initialize(name="python")
    try:
        from maya import cmds

        import arnold_reference
        import cycles_materials
        import cycles_preview
        import cycles_render
        import silica_maya as silica
        import silica_pipeline as pipeline

        cmds.loadPlugin("mayaUsdPlugin", quiet=True)
        cmds.loadPlugin("mtoa", quiet=True)

        mtoa_version = str(cmds.pluginInfo("mtoa", q=True, version=True) or "unknown")
        kick = args.kick or shutil.which("kick") or DEFAULT_KICK
        if not args.no_kick and not shutil.which(str(kick)) and not Path(kick).is_file():
            raise RuntimeError(f"kick binary not found: {kick}")
        oiiotool = args.oiiotool or pipeline.find_tool("oiiotool", DEFAULT_OIIOTOOL_FALLBACKS)
        if not oiiotool:
            raise RuntimeError("oiiotool not found; pass --oiiotool PATH")
        install = cycles_render.require_install()

        rig_cfg = table["rig"]
        thresh = table.get("thresholds") or {}
        ratio_min = float(thresh.get("ratio_min", RATIO_MIN))
        ratio_max = float(thresh.get("ratio_max", RATIO_MAX))
        p95_max = float(thresh.get("p95_max", P95_MAX))

        session = cycles_preview.CyclesPreviewSession()
        results: list[dict] = []

        try:
            for idx, case in enumerate(selected, 1):
                t_case = time.perf_counter()
                case_dir = out_dir / "cases" / case.case_id
                case_dir.mkdir(parents=True, exist_ok=True)

                if case.rig == "volume" and (vdb_dir is None or not case.vdb or not (vdb_dir / case.vdb).is_file()):
                    record = {
                        "case_id": case.case_id,
                        "node": case.node,
                        "maya_type": case.maya_type,
                        "attribute": case.attribute,
                        "level": case.level,
                        "value": case.value,
                        "lighting": case.lighting,
                        "status": "skip",
                        "reason": f"VDB asset {case.vdb!r} not found (set --vdb-dir or SILICA_TEST_VDB_DIR)",
                        "total_sec": 0.0,
                    }
                    results.append(record)
                    print(f"[{idx}/{len(selected)}] SKIP {case.case_id}: {record['reason']}", flush=True)
                    continue

                try:
                    cam, cam_shape, missing_attrs = _build_case_scene(
                        cmds, silica, case, table,
                        dome_hdr=dome_hdr, ies_file=ies_file, vdb_dir=vdb_dir,
                    )
                    if case.attribute in missing_attrs:
                        record = {
                            "case_id": case.case_id,
                            "node": case.node,
                            "maya_type": case.maya_type,
                            "attribute": case.attribute,
                            "level": case.level,
                            "value": case.value,
                            "lighting": case.lighting,
                            "status": "skip",
                            "reason": f"attribute {case.maya_type}.{case.attribute} does not exist in this Maya/MtoA",
                            "total_sec": round(time.perf_counter() - t_case, 3),
                        }
                        results.append(record)
                        print(f"[{idx}/{len(selected)}] SKIP {case.case_id}: {record['reason']}", flush=True)
                        continue

                    if args.no_kick:
                        ref_rgb = None
                        if active_mutations:
                            ref_rgb, _, _, _, _ = _render_cycles_case(
                                cmds, session, install, cycles_render, pipeline, cam, case_dir,
                                size=args.size, spp=args.spp, device=args.device, oiiotool=oiiotool,
                                keep_exr=False, keep_usd=False,
                            )
                        with apply_mutations(cycles_materials, active_mutations):
                            cycles_rgb, cyc_exp_s, cyc_ren_s, warnings, used_serve = _render_cycles_case(
                                cmds, session, install, cycles_render, pipeline, cam, case_dir,
                                size=args.size, spp=args.spp, device=args.device, oiiotool=oiiotool,
                                keep_exr=args.keep_exr, keep_usd=args.keep_usd,
                            )
                        _, cache_key, kick_exp_s = _export_ass_and_key(
                            cmds, cam_shape, case_dir, arnold_reference,
                            size=args.size, aa=args.aa, mtoa_version=mtoa_version,
                            asset_hashes=asset_hashes, is_volume=(case.rig == "volume"),
                        )
                        kick_rgb = ref_rgb if ref_rgb is not None else cycles_rgb
                        kick_ren_s = 0.0
                        kick_cached = None
                    else:
                        with apply_mutations(cycles_materials, active_mutations):
                            cycles_rgb, cyc_exp_s, cyc_ren_s, warnings, used_serve = _render_cycles_case(
                                cmds, session, install, cycles_render, pipeline, cam, case_dir,
                                size=args.size, spp=args.spp, device=args.device, oiiotool=oiiotool,
                                keep_exr=args.keep_exr, keep_usd=args.keep_usd,
                            )
                        kick_rgb, kick_exp_s, kick_ren_s, kick_cached, cache_key = _render_kick_case(
                            cmds, cam_shape, case_dir, arnold_reference, pipeline,
                            size=args.size, aa=args.aa, kick=str(kick), mtoa_version=mtoa_version,
                            cache_dir=cache_dir, asset_hashes=asset_hashes, oiiotool=oiiotool,
                            is_volume=(case.rig == "volume"), keep_exr=args.keep_exr,
                        )
                    metrics = compute_case_metrics(
                        cycles_rgb, kick_rgb,
                        ortho_width=float(rig_cfg["ortho_width"]),
                        sphere_radius=float(rig_cfg["sphere_radius"]),
                        interior_fraction=float(rig_cfg["interior_fraction"]),
                        ratio_min=ratio_min, ratio_max=ratio_max, p95_max=p95_max,
                    )
                    total_s = time.perf_counter() - t_case
                    status = "pass" if metrics["passed"] else "fail"
                    record = {
                        "case_id": case.case_id,
                        "node": case.node,
                        "maya_type": case.maya_type,
                        "attribute": case.attribute,
                        "level": case.level,
                        "value": case.value,
                        "lighting": case.lighting,
                        "status": status,
                        "missing_setup_attrs": missing_attrs,
                        "used_serve": used_serve,
                        "kick_cached": kick_cached,
                        "kick_cache_key": cache_key,
                        "cycles_export_sec": round(cyc_exp_s, 3),
                        "cycles_render_sec": round(cyc_ren_s, 3),
                        "kick_export_sec": round(kick_exp_s, 3),
                        "kick_render_sec": round(kick_ren_s, 3),
                        "total_sec": round(total_s, 3),
                        "warnings": warnings,
                        **metrics,
                    }
                    results.append(record)
                    tag = "PASS" if status == "pass" else "FAIL"
                    r_str = "None" if metrics["mean_luma_ratio"] is None else f"{metrics['mean_luma_ratio']:.4f}"
                    p_str = f"{metrics['p95_rel_err'] * 100.0:.2f}%"
                    cache_tag = "no-kick" if args.no_kick else ("cache-hit" if kick_cached else f"kick {kick_ren_s:.2f}s")
                    print(
                        f"[{idx}/{len(selected)}] {tag} {case.case_id} "
                        f"ratio={r_str} p95={p_str} (cyc {cyc_ren_s:.2f}s, {cache_tag})",
                        flush=True,
                    )
                except Exception as exc:
                    total_s = time.perf_counter() - t_case
                    record = {
                        "case_id": case.case_id,
                        "node": case.node,
                        "maya_type": case.maya_type,
                        "attribute": case.attribute,
                        "level": case.level,
                        "value": case.value,
                        "lighting": case.lighting,
                        "status": "error",
                        "mean_luma_ratio": None,
                        "p95_rel_err": None,
                        "error_score": 1.0,
                        "reason": f"{type(exc).__name__}: {exc}",
                        "total_sec": round(total_s, 3),
                    }
                    results.append(record)
                    print(f"[{idx}/{len(selected)}] ERROR {case.case_id}: {record['reason']}", flush=True)
                finally:
                    if not args.keep_exr and not args.keep_usd:
                        shutil.rmtree(case_dir, ignore_errors=True)
        finally:
            session.close()

        wall_sec = round(time.monotonic() - t_wall, 3)
        mutation_summary = (
            evaluate_mutation_self_test(results, table, active_mutations)
            if active_mutations
            else None
        )
        metadata = {
            "subset": args.subset,
            "size": int(args.size),
            "spp": int(args.spp),
            "aa": int(args.aa),
            "device": args.device,
            "no_kick": bool(args.no_kick),
            "mtoa_version": mtoa_version,
            "cache_dir": str(cache_dir) if cache_dir is not None else None,
            "vdb_dir": str(vdb_dir) if vdb_dir is not None else None,
            "mutations": list(active_mutations),
            "wall_sec": wall_sec,
        }
        payload = build_report_payload(results, metadata=metadata, table=table, mutation_summary=mutation_summary)
        json_path, md_path = write_reports(out_dir, payload)
        summary = payload["summary"]
        print(
            f"\nSweep complete in {wall_sec:.2f}s: {summary['passed']} passed, {summary['failed']} failed, "
            f"{summary['skipped']} skipped, {summary['errored']} errored "
            f"(avg {summary['avg_case_sec']:.2f} s/case)\n"
            f"Reports: {md_path} and {json_path}",
            flush=True,
        )

        if mutation_summary is not None:
            if mutation_summary["all_detected"]:
                print("PASS mutation self-test: all injected mutations were flagged.", flush=True)
                return 0
            missed = [m for m, info in mutation_summary["checks"].items() if not info["detected"]]
            print(f"FAIL mutation self-test: missed mutation(s): {', '.join(missed)}", flush=True)
            return 1

        if args.strict and (summary["failed"] > 0 or summary["errored"] > 0):
            return 1
        return 0
    finally:
        maya.standalone.uninitialize()
        scratch.cleanup()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", nargs="?", type=Path, help="Output directory for sweep_report.md/.json")
    parser.add_argument("--subset", default="all", help="Case subset: all, first20, pinned40 (default: all)")
    parser.add_argument("--node", default="", help="Comma-separated node filter (e.g. aiStandardSurface,spot)")
    parser.add_argument("--lighting", default="", help="Comma-separated lighting filter (distant_30,distant_70,dome,self)")
    parser.add_argument("--case", default="", help="Comma-separated explicit case_id filter")
    parser.add_argument("--cases-file", type=Path, default=CASES_PATH, help="Path to attribute_sweep_cases.json")
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE, help=f"Square image size in px (default: {DEFAULT_SIZE})")
    parser.add_argument("--spp", type=int, default=DEFAULT_SPP, help=f"Cycles samples per pixel (default: {DEFAULT_SPP})")
    parser.add_argument("--aa", type=int, default=DEFAULT_AA, help=f"Arnold camera AA samples (default: {DEFAULT_AA})")
    parser.add_argument("--device", choices=("METAL", "CPU"), default="METAL", help="Cycles render device (default: METAL)")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Directory for cached kick EXRs")
    parser.add_argument("--no-cache", action="store_true", help="Disable kick EXR caching")
    parser.add_argument("--no-kick", action="store_true", help="Skip kick render (verify Maya scenes, Cycles --serve, ASS export, and --mutate vs Cycles baseline)")
    parser.add_argument("--vdb-dir", type=Path, default=None, help="Directory with fog_sphere.vdb and flame.vdb")
    parser.add_argument("--dome-hdr", type=Path, default=None, help="Optional custom HDR file for dome lighting")
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK", DEFAULT_KICK), help="Path to kick binary")
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"), help="Path to oiiotool binary")
    parser.add_argument("--mutate", action="store_true", help="Run mutation self-test (inject all 3 translator bugs)")
    parser.add_argument("--mutate-only", default="", help="Comma-separated subset of mutations to inject")
    parser.add_argument("--keep-exr", action="store_true", help="Retain per-case Cycles and Arnold EXR files")
    parser.add_argument("--keep-usd", action="store_true", help="Retain per-case exported USD stages")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any case fails or errors")
    parser.add_argument("--list", action="store_true", help="List selected cases and counts without starting Maya")
    return parser


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = [a for a in sys.argv[1:] if a != __file__]
    args = build_parser().parse_args(argv)
    return run_sweep(args)


if __name__ == "__main__":
    raise SystemExit(main())
