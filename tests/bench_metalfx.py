"""Benchmark MetalFX temporal denoising/upscaling vs OIDN in `--serve` sessions.

Not part of the pure-Python unittest suite (requires Maya/mayapy + a built `silica-cycles-render`
with MetalFX support on macOS 26+).

Usage (from the repository root):
  mayapy tests/bench_metalfx.py --scene /path/to/character_walk.ma
  mayapy tests/bench_metalfx.py --scene /path/to/character_walk.ma --still-character
  mayapy tests/bench_metalfx.py --scene /path/to/character_walk.ma --out /tmp/metalfx_bench
  mayapy tests/bench_metalfx.py --scene /path/to/stages.json --cases metalfx_1.5x_1spp,metalfx_1.5x_1spp_nomotion,metalfx_1.5x_1spp_deformaov
  python3 tests/bench_metalfx.py --deforming-test --deforming-variant subdiv --cases metalfx_1.5x_1spp_viewport,metalfx_1.5x_1spp_deformaov
  python3 tests/bench_metalfx.py --static-camera --cases metalfx_1.5x_1spp
  python3 tests/bench_metalfx.py --still-character --cases metalfx_1.5x_1spp,metalfx_1.5x_1spp_nomotion

What it measures at 960x540 output across a 30-frame camera orbit (with a fast move on the last
two frames to stress temporal disocclusion/ghosting):
  (a) OIDN at full resolution (1.0x): 1, 4, 16 spp
  (b) MetalFX at 1.5x and 2.0x upscale with `--motion-pass`: 1 and 2 spp (per-sample)
  (c) Viewport-like MetalFX at 1.5x and 2.0x upscale WITHOUT `--motion-pass` (1 spp):
      - `*_nomotion`: original stage without `--motion-pass` (pure camera reprojection)
      - `*_viewport`: per-frame time-sample-stripped stages (matches live MayaHydra)
      - `*_deformaov`: `*_viewport` stages plus per-vertex `primvars:silica_dP` (P_prev - P_curr)
        rendered with `SILICA_METALFX_DEFORM_AOV=1` (approach A shader AOV deformation delta)

With `--still-character`, holds the character/scene at its start frame (all scene time samples
stripped to defaults) while keying the same 30-frame camera orbit. Comparing `*_nomotion` (no
motion samples, pure camera reprojection) against the `--motion-pass` rows isolates camera
reprojection accuracy from missing deforming-mesh vectors.

With `--static-camera` (default 16 frames), uses a stage with zero USD time samples (either a
Maya scene exported at one frame with all time samples stripped and baked to defaults, or a
built-in self-contained static USDA scene when `--scene` is omitted) and reports per-frame MAE
(f000..f015) against the reference, so `SILICA_METALFX_JITTER_SCALE` sign conventions (e.g.
`1,1`, `-1,1`, `1,-1`, `-1,-1`, `0,0`) can be compared directly.

With `--deforming-test` (optional `--deforming-variant poly|subdiv|displaced`), renders a
self-contained per-frame zero-time-sample USDA orbit without Maya to exercise ordinary meshes,
Catmull-Clark + uniform-cage subdivided meshes, and true-displaced meshes.

For each case, reports per-frame render time (ms: mean, median, p95, and warm frames 1..29),
mean absolute error (MAE) against a high-spp OIDN reference frame on:
  - history accumulation frames 5, 10, and 20 of the slow orbit (MAE should fall as temporal
    history accumulates),
  - the mid-orbit steady frame, and
  - the final frame immediately after the fast move (ghosting check).

When `*_deformaov` cases run on time-sampled stages (and `--no-motion-error` is not passed),
also performs a separate un-timed pass with `SILICA_METALFX_DUMP_MOTION_DIR` to measure per-pixel
motion vector endpoint error (px) against `--motion-pass` without polluting warm frame timings.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))

DEFORM_AOV_PRIMVAR_NAME = "silica_dP"
DEFORMING_VARIANTS: tuple[str, ...] = ("poly", "subdiv", "displaced")
MFXM_MAGIC = b"MFXM"
MFXM_VERSION = 1
MFXM_HEADER_STRUCT = struct.Struct("<4s5I")


@dataclass(frozen=True)
class BenchCase:
    name: str
    denoiser: str
    upscale: float
    spp: int
    motion_pass: bool = True
    strip_time_samples: bool = False
    deform_aov: bool = False


BENCH_CASES: tuple[BenchCase, ...] = (
    BenchCase("oidn_1.0x_1spp", "oidn", 1.0, 1, motion_pass=True),
    BenchCase("oidn_1.0x_4spp", "oidn", 1.0, 4, motion_pass=True),
    BenchCase("oidn_1.0x_16spp", "oidn", 1.0, 16, motion_pass=True),
    BenchCase("metalfx_1.5x_1spp", "metalfx", 1.5, 1, motion_pass=True),
    BenchCase("metalfx_1.5x_2spp", "metalfx", 1.5, 2, motion_pass=True),
    BenchCase("metalfx_2.0x_1spp", "metalfx", 2.0, 1, motion_pass=True),
    BenchCase("metalfx_2.0x_2spp", "metalfx", 2.0, 2, motion_pass=True),
    BenchCase("metalfx_1.5x_1spp_nomotion", "metalfx", 1.5, 1, motion_pass=False),
    BenchCase("metalfx_2.0x_1spp_nomotion", "metalfx", 2.0, 1, motion_pass=False),
    BenchCase("metalfx_1.5x_1spp_viewport", "metalfx", 1.5, 1, motion_pass=False, strip_time_samples=True),
    BenchCase("metalfx_2.0x_1spp_viewport", "metalfx", 2.0, 1, motion_pass=False, strip_time_samples=True),
    BenchCase(
        "metalfx_1.5x_1spp_deformaov",
        "metalfx",
        1.5,
        1,
        motion_pass=False,
        strip_time_samples=True,
        deform_aov=True,
    ),
    BenchCase(
        "metalfx_2.0x_1spp_deformaov",
        "metalfx",
        2.0,
        1,
        motion_pass=False,
        strip_time_samples=True,
        deform_aov=True,
    ),
)


def select_cases(names: list[str] | None) -> tuple[BenchCase, ...]:
    """Filter `BENCH_CASES` by exact case names (or return all cases when empty/None)."""
    if not names:
        return BENCH_CASES
    by_name = {c.name: c for c in BENCH_CASES}
    unknown = [n for n in names if n not in by_name]
    if unknown:
        raise ValueError(f"Unknown benchmark case(s): {', '.join(unknown)}. "
                         f"Valid: {', '.join(by_name)}")
    return tuple(by_name[n] for n in names)


HISTORY_FRAME_TARGETS: tuple[int, ...] = (5, 10, 20)


def history_frame_indices(num_frames: int) -> list[int]:
    """Return the subset of target history-accumulation frame indices (5, 10, 20) valid for
    `num_frames`."""
    return [idx for idx in HISTORY_FRAME_TARGETS if 0 <= idx < num_frames]


def orbit_angles_deg(num_frames: int = 30) -> list[float]:
    """Orbit angles in degrees: smooth 4 deg/frame orbit for frames 0..N-3, then a fast 25 deg/frame
    whip on the last two frames to expose temporal ghosting on moving geometry."""
    angles: list[float] = []
    angle = 0.0
    for idx in range(num_frames):
        angles.append(angle)
        step = 25.0 if idx >= num_frames - 3 else 4.0
        angle += step
    return angles


def _mat4_mul(a: tuple[tuple[float, ...], ...],
              b: tuple[tuple[float, ...], ...]) -> tuple[tuple[float, ...], ...]:
    """Row-vector 4x4 matrix multiplication (matching USD Gf.Matrix4d convention)."""
    return tuple(
        tuple(sum(a[r][k] * b[k][c] for k in range(4)) for c in range(4))
        for r in range(4)
    )


def _mat4_near_equal(
    a: tuple[tuple[float, ...], ...],
    b: tuple[tuple[float, ...], ...],
    tol: float = 1e-9,
) -> bool:
    for r in range(4):
        for c in range(4):
            if abs(float(a[r][c]) - float(b[r][c])) > tol:
                return False
    return True


def _mat4_invert(m: tuple[tuple[float, ...], ...]) -> tuple[tuple[float, ...], ...] | None:
    """Invert a 4x4 matrix via Gauss-Jordan elimination. Returns None if singular."""
    aug = [
        [float(m[r][c]) for c in range(4)] + [1.0 if r == c else 0.0 for c in range(4)]
        for r in range(4)
    ]
    for col in range(4):
        pivot_row = max(range(col, 4), key=lambda r: abs(aug[r][col]))
        pivot_val = aug[pivot_row][col]
        if abs(pivot_val) <= 1e-12:
            return None
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        inv_p = 1.0 / pivot_val
        for j in range(8):
            aug[col][j] *= inv_p
        for r in range(4):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                for j in range(8):
                    aug[r][j] -= factor * aug[col][j]
    return tuple(tuple(aug[r][4 + c] for c in range(4)) for r in range(4))


def _mat4_transform_point(m: tuple[tuple[float, ...], ...], p: tuple[float, float, float]) -> tuple[float, float, float]:
    """Transform a 3D point by a row-vector 4x4 affine matrix (matching USD Gf.Matrix4d.Transform)."""
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    ox = x * m[0][0] + y * m[1][0] + z * m[2][0] + m[3][0]
    oy = x * m[0][1] + y * m[1][1] + z * m[2][1] + m[3][1]
    oz = x * m[0][2] + y * m[1][2] + z * m[2][2] + m[3][2]
    return (ox, oy, oz)


def orbit_matrix_4x4(
    base_matrix: tuple[tuple[float, ...], ...],
    pivot: tuple[float, float, float],
    angle_deg: float,
) -> tuple[tuple[float, ...], ...]:
    """Orbit a row-vector 4x4 camera local-to-world matrix by `angle_deg` around +Y about `pivot`,
    matching Maya's `pivot.rotateY = angle_deg` (M(theta) = M0 * T(-C) * Ry(theta) * T(C))."""
    cx, cy, cz = pivot
    rad = math.radians(angle_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    t_neg = (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (-cx, -cy, -cz, 1.0),
    )
    rot_y = (
        (c, 0.0, -s, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (s, 0.0, c, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )
    t_pos = (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (cx, cy, cz, 1.0),
    )
    return _mat4_mul(_mat4_mul(_mat4_mul(base_matrix, t_neg), rot_y), t_pos)


def _format_usda_matrix4d(m: tuple[tuple[float, ...], ...]) -> str:
    rows = ", ".join(f"({r[0]:.9g}, {r[1]:.9g}, {r[2]:.9g}, {r[3]:.9g})" for r in m)
    return f"( {rows} )"


def _still_orbit_keyed_angles(angles: list[float]) -> list[tuple[float, float]]:
    """Return `(time_code, angle_deg)` samples covering `-1 .. len(angles)` so `--motion-pass`
    has valid T-1 and T+1 camera samples at every frame `0 .. len(angles) - 1`."""
    if not angles:
        return []
    first_step = (angles[1] - angles[0]) if len(angles) > 1 else 4.0
    last_step = (angles[-1] - angles[-2]) if len(angles) > 1 else 4.0
    samples: list[tuple[float, float]] = [(-1.0, angles[0] - first_step)]
    samples.extend((float(idx), float(ang)) for idx, ang in enumerate(angles))
    samples.append((float(len(angles)), angles[-1] + last_step))
    return samples


def compute_mesh_deform_deltas(
    prev_pts,
    curr_pts,
    prev_xform: tuple[tuple[float, ...], ...] | None = None,
    curr_xform: tuple[tuple[float, ...], ...] | None = None,
) -> list[tuple[float, float, float]]:
    """Compute per-vertex object-space deformation deltas `P_prev - P_curr`.

    When `prev_pts` is None (first frame) or vertex counts differ (topology change), returns
    zero vectors. When `prev_xform` and `curr_xform` are both given and differ (rigid parent
    transform changed alongside or without deformation), expresses `M_prev * P_prev - M_curr * P_curr`
    in the current object's vector space as `(M_prev * M_curr^-1) * P_prev - P_curr`, so the
    shader's `VectorTransformNode` (Object -> World, VECTOR) reproduces the exact world-space
    displacement `P_prev_world - P_curr_world`.
    """
    n = len(curr_pts)
    if n == 0:
        return []
    if prev_pts is None or len(prev_pts) != n:
        return [(0.0, 0.0, 0.0)] * n

    rel_xform: tuple[tuple[float, ...], ...] | None = None
    if (
        prev_xform is not None
        and curr_xform is not None
        and not _mat4_near_equal(prev_xform, curr_xform)
    ):
        curr_inv = _mat4_invert(curr_xform)
        if curr_inv is not None:
            rel_xform = _mat4_mul(prev_xform, curr_inv)

    try:
        import numpy as np

        curr_arr = np.asarray(curr_pts, dtype=np.float64).reshape(n, 3)
        prev_arr = np.asarray(prev_pts, dtype=np.float64).reshape(n, 3)
        if rel_xform is not None:
            m = np.asarray(rel_xform, dtype=np.float64)
            prev_in_curr = prev_arr @ m[:3, :3] + m[3, :3]
            delta_arr = prev_in_curr - curr_arr
        else:
            delta_arr = prev_arr - curr_arr
        return [(float(row[0]), float(row[1]), float(row[2])) for row in delta_arr]
    except Exception:
        pass

    deltas: list[tuple[float, float, float]] = []
    if rel_xform is not None:
        for p, c in zip(prev_pts, curr_pts):
            pp = _mat4_transform_point(rel_xform, (float(p[0]), float(p[1]), float(p[2])))
            deltas.append((pp[0] - float(c[0]), pp[1] - float(c[1]), pp[2] - float(c[2])))
    else:
        for p, c in zip(prev_pts, curr_pts):
            deltas.append((float(p[0]) - float(c[0]),
                           float(p[1]) - float(c[1]),
                           float(p[2]) - float(c[2])))
    return deltas


def author_deform_delta_primvar_on_stage(
    stage,
    prev_meshes: dict[str, tuple[object, tuple[tuple[float, ...], ...] | None]] | None = None,
    *,
    primvar_name: str = DEFORM_AOV_PRIMVAR_NAME,
) -> dict[str, tuple[object, tuple[tuple[float, ...], ...] | None]]:
    """Author per-vertex `primvars:<primvar_name>` (`vector3f[]`, `vertex` interpolation) on every
    Mesh prim in `stage`, using `prev_meshes` (from the preceding frame) or zero on the first frame.

    Works on both real `pxr.Usd.Stage` objects and lightweight fake stages used in unit tests.
    Returns `{prim_path: (curr_points, curr_xform)}` for passing into the next frame.
    """
    prev_map = prev_meshes or {}
    curr_map: dict[str, tuple[object, tuple[tuple[float, ...], ...] | None]] = {}

    pxr_usd = None
    pxr_usdgeom = None
    pxr_sdf = None
    pxr_gf = None
    pxr_vt = None
    xform_cache = None
    try:
        from pxr import Gf, Sdf, Usd, UsdGeom, Vt

        if isinstance(stage, Usd.Stage):
            pxr_usd = Usd
            pxr_usdgeom = UsdGeom
            pxr_sdf = Sdf
            pxr_gf = Gf
            pxr_vt = Vt
            xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    except ImportError:
        pass

    for prim in stage.TraverseAll():
        if pxr_usdgeom is not None:
            if not prim.IsA(pxr_usdgeom.Mesh):
                continue
        else:
            if prim.GetTypeName() != "Mesh":
                continue

        pts_attr = prim.GetAttribute("points")
        if not pts_attr:
            continue
        curr_pts = pts_attr.Get()
        if curr_pts is None or len(curr_pts) == 0:
            continue

        prim_path = str(prim.GetPath())
        curr_xform: tuple[tuple[float, ...], ...] | None = None
        if xform_cache is not None:
            curr_xform = _gf_matrix_to_tuple(xform_cache.GetLocalToWorldTransform(prim))
        elif hasattr(prim, "GetLocalToWorldTransform"):
            curr_xform = prim.GetLocalToWorldTransform()

        prev_entry = prev_map.get(prim_path)
        prev_pts = prev_entry[0] if prev_entry is not None else None
        prev_xform = prev_entry[1] if prev_entry is not None else None
        deltas = compute_mesh_deform_deltas(prev_pts, curr_pts, prev_xform, curr_xform)

        if pxr_usdgeom is not None:
            pv = pxr_usdgeom.PrimvarsAPI(prim).CreatePrimvar(
                primvar_name,
                pxr_sdf.ValueTypeNames.Vector3fArray,
                pxr_usdgeom.Tokens.vertex,
            )
            pv.Set(pxr_vt.Vec3fArray([pxr_gf.Vec3f(x, y, z) for x, y, z in deltas]))
            curr_pts_copy = [(float(p[0]), float(p[1]), float(p[2])) for p in curr_pts]
        else:
            pv = prim.CreatePrimvar(primvar_name, "vector3f[]", "vertex")
            pv.Set(deltas)
            curr_pts_copy = [(float(p[0]), float(p[1]), float(p[2])) for p in curr_pts]

        curr_map[prim_path] = (curr_pts_copy, curr_xform)

    return curr_map


def build_deform_aov_orbit_from_stages(
    viewport_stages: list[dict],
    work_dir: Path,
    *,
    primvar_name: str = DEFORM_AOV_PRIMVAR_NAME,
) -> list[dict]:
    """Author per-vertex `primvars:silica_dP` on every mesh of each stripped per-frame stage
    (zero on frame 0, `P_prev - P_curr` on frames `1..N-1`) and write the resulting stages."""
    from pxr import Usd

    out_dir = work_dir / "deformaov_stages"
    out_dir.mkdir(parents=True, exist_ok=True)
    authored: list[dict] = []
    prev_meshes: dict[str, tuple[object, tuple[tuple[float, ...], ...] | None]] | None = None

    for idx, entry in enumerate(viewport_stages):
        src_usd = Path(entry["usd"])
        src_stage = Usd.Stage.Open(str(src_usd))
        if not src_stage:
            raise RuntimeError(f"Could not open stripped viewport stage: {src_usd}")
        flat_layer = src_stage.Flatten()
        stage = Usd.Stage.Open(flat_layer)
        if count_stage_time_samples(stage) != 0:
            strip_stage_time_samples(stage, Usd.TimeCode.Default())
        prev_meshes = author_deform_delta_primvar_on_stage(
            stage,
            prev_meshes,
            primvar_name=primvar_name,
        )
        remaining = count_stage_time_samples(stage)
        if remaining != 0:
            raise RuntimeError(f"Deform-AOV stage still has {remaining} time-sampled attribute(s)")
        dst_usd = out_dir / f"deformaov_{idx:03d}.cycles.usd"
        flat_layer.Export(str(dst_usd))
        authored.append({
            **entry,
            "index": idx,
            "usd": str(dst_usd),
            "time": None,
            "viewport_stripped": True,
            "deform_aov_authored": True,
        })
    return authored


def export_orbit_stages_from_maya(
    scene_path: Path,
    work_dir: Path,
    *,
    num_frames: int = 30,
    width: int = 960,
    height: int = 540,
    camera: str | None = None,
) -> list[dict]:
    """Open a Maya scene in mayapy, advance timeline + orbit camera over `num_frames`, and export
    each frame to a Cycles USD stage."""
    import maya.standalone

    maya.standalone.initialize(name="python")
    from maya import cmds
    import cycles_render

    cmds.file(str(scene_path), open=True, force=True)

    cam_tr = camera
    if not cam_tr:
        for shape in cmds.ls(type="camera", long=True) or []:
            if not cmds.getAttr(f"{shape}.orthographic") and cmds.getAttr(f"{shape}.renderable"):
                cam_tr = (cmds.listRelatives(shape, parent=True, fullPath=True) or [shape])[0]
                break
        cam_tr = cam_tr or "persp"

    # Compute scene center for orbiting.
    meshes = cmds.ls(type="mesh", long=True, noIntermediate=True) or []
    # Frame the character, not the ground: leave out flat meshes (height under a tenth of the width).
    def _not_flat(mesh: str) -> bool:
        b = cmds.exactWorldBoundingBox(mesh)
        return (b[4] - b[1]) >= 0.1 * max(b[3] - b[0], b[5] - b[2], 1e-6)
    meshes = [m for m in meshes if _not_flat(m)] or meshes
    if meshes:
        bb = cmds.exactWorldBoundingBox(*meshes)
        cx, cy, cz = (bb[0] + bb[3]) * 0.5, (bb[1] + bb[4]) * 0.5, (bb[2] + bb[5]) * 0.5
        radius = max(10.0, math.hypot(bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2]) * 0.5)
    else:
        cx, cy, cz, radius = 0.0, 90.0, 0.0, 150.0

    # Create a dedicated orbit camera so we don't fight existing camera keyframes.
    pivot = cmds.spaceLocator(name="Bench_MetalFX_OrbitPivot")[0]
    cmds.setAttr(f"{pivot}.translate", cx, cy, cz, type="double3")
    orbit_cam, orbit_shape = cmds.camera(name="Bench_MetalFX_Cam")
    cmds.setAttr(f"{orbit_shape}.focalLength", 50.0)
    cmds.setAttr(f"{orbit_shape}.nearClipPlane", max(0.1, radius * 0.01))
    cmds.setAttr(f"{orbit_shape}.farClipPlane", max(10000.0, radius * 40.0))
    orbit_cam = cmds.parent(orbit_cam, pivot)[0]
    cmds.setAttr(f"{orbit_cam}.translate", 0.0, radius * 0.25, radius * 2.6, type="double3")
    cmds.setAttr(f"{orbit_cam}.rotate", -6.0, 0.0, 0.0, type="double3")

    start_frame = int(cmds.playbackOptions(q=True, minTime=True) or 1)
    angles = orbit_angles_deg(num_frames)
    stages_dir = work_dir / "stages"
    stages_dir.mkdir(parents=True, exist_ok=True)

    # Keyed (linear), so the motion-pass export samples the previous frame's camera at T-1 and
    # Cycles' backward motion vectors (MetalFX's reprojection) see the orbit.
    for idx, angle in enumerate(angles):
        cmds.setKeyframe(pivot, attribute="rotateY", time=start_frame + idx, value=float(angle),
                         inTangentType="linear", outTangentType="linear")
    cmds.setKeyframe(pivot, attribute="rotateY", time=start_frame - 1, value=-4.0,
                     inTangentType="linear", outTangentType="linear")

    exported: list[dict] = []
    for idx, angle in enumerate(angles):
        frame = start_frame + idx
        cmds.currentTime(frame, edit=True)
        usd_path = stages_dir / f"orbit_{idx:03d}.cycles.usd"
        report = cycles_render.export_stage(
            cmds,
            usd_path,
            camera=orbit_cam,
            width=width,
            height=height,
            spp=1,
            enable_dof=False,
            shading_mode="full_pathtracing",
            enable_shadows=True,
            shutter=0.0,
            shutter_offset=0.0,
            motion_pass=True,
            keep_usd=True,
        )
        exported.append({
            "index": idx,
            "frame": frame,
            "angle_deg": angle,
            "usd": str(usd_path),
            "camera_prim": report["camera"],
            "time": report["time"],
        })
    return exported


def strip_stage_time_samples(stage, sample_time: float | None = None) -> int:
    """Bake every time-sampled attribute on `stage` to its default value at `sample_time` and
    clear all time samples so Cycles sees a strictly static scene (zero motion vectors)."""
    stripped = 0
    for prim in stage.TraverseAll():
        for attr in prim.GetAttributes():
            samples = attr.GetTimeSamples()
            if not samples:
                continue
            value = attr.Get(sample_time) if sample_time is not None else attr.Get(samples[0])
            attr.Clear()
            if value is not None:
                attr.Set(value)
            stripped += 1
    root_layer = stage.GetRootLayer()
    if root_layer is not None:
        if hasattr(root_layer, "ClearStartTimeCode"):
            root_layer.ClearStartTimeCode()
        if hasattr(root_layer, "ClearEndTimeCode"):
            root_layer.ClearEndTimeCode()
    return stripped


def count_stage_time_samples(stage) -> int:
    """Return the number of attributes on `stage` that still carry USD time samples."""
    return sum(1 for prim in stage.TraverseAll() for attr in prim.GetAttributes() if attr.GetTimeSamples())


def strip_usd_file_time_samples(src_usd: Path, dst_usd: Path, sample_time: float | None = None) -> int:
    """Flatten `src_usd`, bake all time-sampled attributes at `sample_time` into default values,
    clear all time samples, write `dst_usd`, and assert zero time-sampled attributes remain."""
    from pxr import Usd

    src_stage = Usd.Stage.Open(str(src_usd))
    if not src_stage:
        raise RuntimeError(f"Could not open USD stage: {src_usd}")
    flat_layer = src_stage.Flatten()
    stage = Usd.Stage.Open(flat_layer)
    time_code = Usd.TimeCode(float(sample_time)) if sample_time is not None else Usd.TimeCode.Default()
    stripped = strip_stage_time_samples(stage, time_code)
    remaining = count_stage_time_samples(stage)
    if remaining != 0:
        raise RuntimeError(f"Static stage still has {remaining} time-sampled attribute(s): {dst_usd}")
    dst_usd.parent.mkdir(parents=True, exist_ok=True)
    flat_layer.Export(str(dst_usd))
    return stripped


def write_static_test_stage(usd_path: Path, *, width: int = 960, height: int = 540) -> dict:
    """Write a self-contained static USDA scene with high-frequency geometric detail and zero time
    samples so `--static-camera` can run without Maya or animated source assets."""
    usd_path.parent.mkdir(parents=True, exist_ok=True)
    bars: list[str] = []
    for i in range(-10, 11):
        x = i * 0.35
        bars.append(f'''
    def Cube "Bar_{i + 10:02d}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
        double size = 0.12
        double3 xformOp:translate = ({x:.3f}, 0.6, -1.5)
        float3 xformOp:scale = (0.35, 10.0, 0.35)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        rel material:binding = </Looks/{"Dark" if i % 2 == 0 else "Light"}>
    }}''')
    usda = f'''#usda 1.0
(
    metersPerUnit = 0.01
    upAxis = "Y"
)

def Scope "World" {{
    def Camera "StaticCam" {{
        float focalLength = 50
        float horizontalAperture = 36
        float verticalAperture = {36.0 * height / max(width, 1):.4f}
        float2 clippingRange = (0.1, 1000)
        double3 xformOp:translate = (0, 1.4, 5.2)
        float3 xformOp:rotateXYZ = (-12, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
    }}

    def DistantLight "Key" {{
        float inputs:intensity = 4.0
        color3f inputs:color = (1.0, 0.96, 0.90)
        float inputs:angle = 2.0
        float3 xformOp:rotateXYZ = (-42, 30, 0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}

    def RectLight "Fill" {{
        float inputs:intensity = 3.0
        color3f inputs:color = (0.72, 0.84, 1.0)
        float inputs:width = 3.0
        float inputs:height = 2.0
        double3 xformOp:translate = (-3.0, 2.2, 2.5)
        float3 xformOp:rotateXYZ = (-25, -45, 0)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
    }}

    def Mesh "Ground" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
        point3f[] points = [(-10, 0, -10), (10, 0, -10), (10, 0, 10), (-10, 0, 10)]
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        uniform token subdivisionScheme = "none"
        rel material:binding = </Looks/Ground>
    }}

    def Sphere "HeroSphere" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
        double radius = 0.75
        double3 xformOp:translate = (-0.9, 0.75, 0.4)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel material:binding = </Looks/Metal>
    }}

    def Sphere "MatteSphere" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
        double radius = 0.65
        double3 xformOp:translate = (1.0, 0.65, 0.8)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel material:binding = </Looks/Red>
    }}{''.join(bars)}
}}

def Scope "Looks" {{
    def Material "Ground" {{
        token outputs:surface.connect = </Looks/Ground/Surface.outputs:surface>
        def Shader "Surface" {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.35, 0.35, 0.37)
            float inputs:roughness = 0.65
            token outputs:surface
        }}
    }}
    def Material "Metal" {{
        token outputs:surface.connect = </Looks/Metal/Surface.outputs:surface>
        def Shader "Surface" {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.85, 0.76, 0.55)
            float inputs:metallic = 0.9
            float inputs:roughness = 0.2
            token outputs:surface
        }}
    }}
    def Material "Red" {{
        token outputs:surface.connect = </Looks/Red/Surface.outputs:surface>
        def Shader "Surface" {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.72, 0.18, 0.14)
            float inputs:roughness = 0.45
            token outputs:surface
        }}
    }}
    def Material "Dark" {{
        token outputs:surface.connect = </Looks/Dark/Surface.outputs:surface>
        def Shader "Surface" {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.08, 0.09, 0.11)
            float inputs:roughness = 0.35
            token outputs:surface
        }}
    }}
    def Material "Light" {{
        token outputs:surface.connect = </Looks/Light/Surface.outputs:surface>
        def Shader "Surface" {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.82, 0.82, 0.80)
            float inputs:roughness = 0.35
            token outputs:surface
        }}
    }}
}}
'''
    usd_path.write_text(usda, encoding="utf-8")
    return {
        "index": 0,
        "frame": 1,
        "angle_deg": 0.0,
        "usd": str(usd_path),
        "camera_prim": "/World/StaticCam",
        "time": None,
    }


def write_still_orbit_test_stage(
    usd_path: Path,
    *,
    num_frames: int = 30,
    width: int = 960,
    height: int = 540,
) -> list[dict]:
    """Write a self-contained USDA scene with strictly static geometry (zero geometry time samples)
    and a keyed orbiting camera, so `--still-character` can run without Maya or external assets."""
    base_usd = usd_path.parent / "still_base.cycles.usda"
    write_static_test_stage(base_usd, width=width, height=height)

    # StaticCam base transform: translate (0, 1.4, 5.2), rotateX (-12 deg).
    pitch = math.radians(-12.0)
    cp = math.cos(pitch)
    sp = math.sin(pitch)
    # Row-vector Rx(-12 deg): (0,1,0)->(0,cp,sp), (0,0,1)->(0,-sp,cp)
    base_matrix = (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, cp, sp, 0.0),
        (0.0, -sp, cp, 0.0),
        (0.0, 1.4, 5.2, 1.0),
    )
    pivot = (0.0, 0.6, 0.0)
    angles = orbit_angles_deg(num_frames)
    keyed = _still_orbit_keyed_angles(angles)
    samples_lines = [
        f"            {t:.6g}: {_format_usda_matrix4d(orbit_matrix_4x4(base_matrix, pivot, ang))},"
        for t, ang in keyed
    ]
    orbit_usda = f'''#usda 1.0
(
    metersPerUnit = 0.01
    upAxis = "Y"
    startTimeCode = 0
    endTimeCode = {max(num_frames - 1, 0)}
    subLayers = [@./{base_usd.name}@]
)

def Camera "Bench_MetalFX_StillCam" {{
    float focalLength = 50
    float horizontalAperture = 36
    float verticalAperture = {36.0 * height / max(width, 1):.4f}
    float2 clippingRange = (0.1, 1000)
    matrix4d xformOp:transform.timeSamples = {{
{chr(10).join(samples_lines)}
    }}
    uniform token[] xformOpOrder = ["xformOp:transform"]
}}
'''
    usd_path.parent.mkdir(parents=True, exist_ok=True)
    usd_path.write_text(orbit_usda, encoding="utf-8")
    return [
        {
            "index": idx,
            "frame": idx + 1,
            "angle_deg": angle,
            "usd": str(usd_path),
            "camera_prim": "/Bench_MetalFX_StillCam",
            "time": float(idx),
        }
        for idx, angle in enumerate(angles)
    ]


def build_still_character_orbit_stage(
    base_usd: Path,
    orbit_usd: Path,
    *,
    base_camera_prim: str,
    camera_matrices: list[tuple[float, tuple[tuple[float, ...], ...]]],
    num_frames: int,
) -> Path:
    """Create `orbit_usd` sublayering the time-sample-free `base_usd` with a root-level camera
    `/Bench_MetalFX_StillCam` carrying the static lens attributes of `base_camera_prim` and
    keyed `xformOp:transform` samples from `camera_matrices`."""
    from pxr import Gf, Usd, UsdGeom

    base_stage = Usd.Stage.Open(str(base_usd))
    if not base_stage:
        raise RuntimeError(f"Could not open frozen base USD stage: {base_usd}")
    src_cam_prim = base_stage.GetPrimAtPath(base_camera_prim)
    if not src_cam_prim:
        raise RuntimeError(f"Camera prim not found in base stage: {base_camera_prim}")

    orbit_usd.parent.mkdir(parents=True, exist_ok=True)
    if orbit_usd.exists():
        orbit_usd.unlink()
    orbit_stage = Usd.Stage.CreateNew(str(orbit_usd))
    orbit_stage.GetRootLayer().subLayerPaths.append(f"./{base_usd.name}")
    UsdGeom.SetStageMetersPerUnit(orbit_stage, UsdGeom.GetStageMetersPerUnit(base_stage))
    UsdGeom.SetStageUpAxis(orbit_stage, UsdGeom.GetStageUpAxis(base_stage))
    orbit_stage.SetStartTimeCode(0.0)
    orbit_stage.SetEndTimeCode(float(max(num_frames - 1, 0)))

    dst_cam = UsdGeom.Camera.Define(orbit_stage, "/Bench_MetalFX_StillCam")
    dst_prim = dst_cam.GetPrim()
    for attr in src_cam_prim.GetAttributes():
        name = attr.GetName()
        if name == "xformOpOrder" or name.startswith("xformOp:"):
            continue
        if not attr.HasAuthoredValue():
            continue
        val = attr.Get()
        if val is not None:
            dst_attr = dst_prim.GetAttribute(name)
            if not dst_attr:
                dst_attr = dst_prim.CreateAttribute(name, attr.GetTypeName())
            dst_attr.Set(val)

    xform_op = dst_cam.AddTransformOp()
    for t, mat in camera_matrices:
        gf_mat = Gf.Matrix4d(
            mat[0][0], mat[0][1], mat[0][2], mat[0][3],
            mat[1][0], mat[1][1], mat[1][2], mat[1][3],
            mat[2][0], mat[2][1], mat[2][2], mat[2][3],
            mat[3][0], mat[3][1], mat[3][2], mat[3][3],
        )
        xform_op.Set(gf_mat, Usd.TimeCode(float(t)))

    orbit_stage.GetRootLayer().Save()
    return orbit_usd


def build_viewport_orbit_from_stages(
    src_stages: list[dict],
    work_dir: Path,
) -> list[dict]:
    """Bake each frame of `src_stages` into its own zero-time-sample USD stage (`time = None`),
    matching MayaHydra's live viewport where only current-frame points and transforms exist."""
    vp_dir = work_dir / "viewport_stages"
    vp_dir.mkdir(parents=True, exist_ok=True)
    baked: list[dict] = []
    for idx, entry in enumerate(src_stages):
        dst_usd = vp_dir / f"viewport_{idx:03d}.cycles.usd"
        strip_usd_file_time_samples(Path(entry["usd"]), dst_usd, sample_time=entry.get("time"))
        baked.append({
            **entry,
            "index": idx,
            "usd": str(dst_usd),
            "time": None,
            "viewport_stripped": True,
        })
    return baked


def write_deforming_orbit_test_stages(
    work_dir: Path,
    *,
    num_frames: int = 30,
    width: int = 960,
    height: int = 540,
    variant: str = "poly",
) -> list[dict]:
    """Write self-contained per-frame USDA stages with ZERO time samples, an orbiting camera,
    a deforming mesh (waving grid with fixed topology), and a rigidly translating/rotating box,
    so MetalFX deformation paths can be benchmarked without Maya or external assets.

    `variant` selects the mesh/material path exercised:
      - `"poly"` (default): ordinary polygon mesh (`subdivisionScheme = "none"`).
      - `"subdiv"`: Catmull-Clark subdivided `DeformingFlag` (`cycles:subdivision:level = 2`) plus
        a uniform-cage Catmull-Clark `DeformingUniformFlag` (`cycles:subdivision:uniform = 1`),
        covering both `SUBDIVISION_CATMULL_CLARK` and OpenSubdiv `_uniformCage` paths.
      - `"displaced"`: polygon `DeformingFlag` (20x20) bound to a native Cycles true-displacement
        material (`cycles:displacement`, `silica:displacement_method = "true"`).
    """
    if variant not in DEFORMING_VARIANTS:
        raise ValueError(f"Unknown deforming variant {variant!r}. Valid: {', '.join(DEFORMING_VARIANTS)}")

    stages_dir = work_dir / "stages"
    stages_dir.mkdir(parents=True, exist_ok=True)
    pitch = math.radians(-12.0)
    cp, sp = math.cos(pitch), math.sin(pitch)
    base_matrix = (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, cp, sp, 0.0),
        (0.0, -sp, cp, 0.0),
        (0.0, 1.5, 5.4, 1.0),
    )
    pivot = (0.0, 0.7, 0.0)
    angles = orbit_angles_deg(num_frames)
    nx, ny = (20, 20) if variant == "displaced" else (10, 10)
    face_counts = [4] * ((nx - 1) * (ny - 1))
    face_indices: list[int] = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v0 = j * nx + i
            face_indices.extend((v0, v0 + 1, v0 + nx + 1, v0 + nx))
    counts_str = ", ".join(str(c) for c in face_counts)
    indices_str = ", ".join(str(i) for i in face_indices)

    if variant == "displaced":
        red_material = '''    def Material "Red" {
        token outputs:cycles:surface.connect = </Looks/Red/Surface.outputs:BSDF>
        token outputs:cycles:displacement.connect = </Looks/Red/Disp.outputs:Displacement>
        def Shader "Surface" {
            uniform token info:id = "cycles:principled_bsdf"
            color3f inputs:base_color = (0.72, 0.18, 0.14)
            float inputs:roughness = 0.45
            token outputs:BSDF
        }
        def Shader "Noise" {
            uniform token info:id = "cycles:noise_texture"
            float inputs:scale = 4.0
            float inputs:detail = 3.0
            float outputs:fac
        }
        def Shader "Disp" {
            uniform token info:id = "cycles:displacement"
            float inputs:height.connect = </Looks/Red/Noise.outputs:fac>
            float inputs:midlevel = 0.5
            float inputs:scale = 0.08
            string inputs:space = "object"
            string inputs:silica:displacement_method = "true"
            token outputs:Displacement
        }
    }'''
    else:
        red_material = '''    def Material "Red" {
        token outputs:surface.connect = </Looks/Red/Surface.outputs:surface>
        def Shader "Surface" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.72, 0.18, 0.14)
            float inputs:roughness = 0.45
            token outputs:surface
        }
    }'''

    stages: list[dict] = []
    for idx, angle in enumerate(angles):
        phase = idx * 0.35
        pts: list[str] = []
        pts_uniform: list[str] = []
        for j in range(ny):
            v = j / float(ny - 1)
            for i in range(nx):
                u = i / float(nx - 1)
                x = -1.1 + u * 1.4
                y = 0.25 + v * 1.4
                z = 0.35 + 0.22 * math.sin(u * 4.0 + phase) * math.cos(v * 2.5 + 0.5 * phase)
                pts.append(f"({x:.6f}, {y:.6f}, {z:.6f})")
                if variant == "subdiv":
                    ux = 0.55 + u * 1.2
                    uz = -0.35 + 0.20 * math.cos(u * 3.5 + phase) * math.sin(v * 2.5 + 0.4 * phase)
                    pts_uniform.append(f"({ux:.6f}, {y:.6f}, {uz:.6f})")

        rigid_x = 0.95 + 0.55 * math.sin(phase * 0.7)
        rigid_y = 0.65 + 0.20 * math.cos(phase * 0.9)
        rigid_rot_y = idx * 8.0
        cam_mat = _format_usda_matrix4d(orbit_matrix_4x4(base_matrix, pivot, angle))

        if variant == "subdiv":
            flag_subdiv_attrs = '''        uniform token subdivisionScheme = "catmullClark"
        int primvars:cycles:subdivision:level = 2 (
            interpolation = "constant"
        )'''
            extra_mesh = f'''

    def Mesh "DeformingUniformFlag" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
        point3f[] points = [{", ".join(pts_uniform)}]
        int[] faceVertexCounts = [{counts_str}]
        int[] faceVertexIndices = [{indices_str}]
        uniform token subdivisionScheme = "catmullClark"
        int primvars:cycles:subdivision:level = 2 (
            interpolation = "constant"
        )
        int primvars:cycles:subdivision:uniform = 1 (
            interpolation = "constant"
        )
        rel material:binding = </Looks/Metal>
    }}'''
        else:
            flag_subdiv_attrs = '        uniform token subdivisionScheme = "none"'
            extra_mesh = ""

        usda = f'''#usda 1.0
(
    metersPerUnit = 0.01
    upAxis = "Y"
)

def Scope "World" {{
    def Camera "DeformCam" {{
        float focalLength = 50
        float horizontalAperture = 36
        float verticalAperture = {36.0 * height / max(width, 1):.4f}
        float2 clippingRange = (0.1, 1000)
        matrix4d xformOp:transform = {cam_mat}
        uniform token[] xformOpOrder = ["xformOp:transform"]
    }}

    def DistantLight "Key" {{
        float inputs:intensity = 4.0
        color3f inputs:color = (1.0, 0.96, 0.90)
        float inputs:angle = 2.0
        float3 xformOp:rotateXYZ = (-42, 30, 0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}

    def RectLight "Fill" {{
        float inputs:intensity = 3.0
        color3f inputs:color = (0.72, 0.84, 1.0)
        float inputs:width = 3.0
        float inputs:height = 2.0
        double3 xformOp:translate = (-3.0, 2.2, 2.5)
        float3 xformOp:rotateXYZ = (-25, -45, 0)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
    }}

    def Mesh "Ground" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
        point3f[] points = [(-10, 0, -10), (10, 0, -10), (10, 0, 10), (-10, 0, 10)]
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        uniform token subdivisionScheme = "none"
        rel material:binding = </Looks/Ground>
    }}

    def Mesh "DeformingFlag" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
        point3f[] points = [{", ".join(pts)}]
        int[] faceVertexCounts = [{counts_str}]
        int[] faceVertexIndices = [{indices_str}]
{flag_subdiv_attrs}
        rel material:binding = </Looks/Red>
    }}{extra_mesh}

    def Cube "RigidMover" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
        double size = 0.7
        double3 xformOp:translate = ({rigid_x:.6f}, {rigid_y:.6f}, 0.2)
        float3 xformOp:rotateXYZ = (0, {rigid_rot_y:.4f}, 0)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
        rel material:binding = </Looks/Metal>
    }}
}}

def Scope "Looks" {{
    def Material "Ground" {{
        token outputs:surface.connect = </Looks/Ground/Surface.outputs:surface>
        def Shader "Surface" {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.35, 0.35, 0.37)
            float inputs:roughness = 0.65
            token outputs:surface
        }}
    }}
    def Material "Metal" {{
        token outputs:surface.connect = </Looks/Metal/Surface.outputs:surface>
        def Shader "Surface" {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.85, 0.76, 0.55)
            float inputs:metallic = 0.9
            float inputs:roughness = 0.2
            token outputs:surface
        }}
    }}
{red_material}
}}
'''
        usd_path = stages_dir / f"deform_{idx:03d}.cycles.usda"
        usd_path.write_text(usda, encoding="utf-8")
        stages.append({
            "index": idx,
            "frame": idx + 1,
            "angle_deg": angle,
            "usd": str(usd_path),
            "camera_prim": "/World/DeformCam",
            "time": None,
            "viewport_stripped": True,
            "deforming_variant": variant,
        })
    return stages


def _gf_matrix_to_tuple(m) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(m[r][c]) for c in range(4)) for r in range(4))


def build_still_character_orbit_from_stages(
    src_stages: list[dict],
    work_dir: Path,
    *,
    num_frames: int = 30,
) -> list[dict]:
    """Freeze the scene at `src_stages[0]` (stripping all USD time samples) and author a keyed
    orbit camera matching `src_stages`' camera transforms (or orbiting around the scene bbox if
    `src_stages` has fewer frames than `num_frames`)."""
    from pxr import Usd, UsdGeom

    first = src_stages[0]
    stages_dir = work_dir / "stages"
    stages_dir.mkdir(parents=True, exist_ok=True)
    base_usd = stages_dir / "still_base.cycles.usd"
    strip_usd_file_time_samples(Path(first["usd"]), base_usd, sample_time=first.get("time"))

    angles = orbit_angles_deg(num_frames)
    camera_matrices: list[tuple[float, tuple[tuple[float, ...], ...]]] = []

    if len(src_stages) >= num_frames:
        # Reuse the exact camera transforms already exported in the orbit manifest.
        per_frame_mats: list[tuple[tuple[float, ...], ...]] = []
        pre_mat: tuple[tuple[float, ...], ...] | None = None
        for idx in range(num_frames):
            entry = src_stages[idx]
            st = Usd.Stage.Open(str(entry["usd"]))
            cam_prim = st.GetPrimAtPath(entry["camera_prim"])
            xformable = UsdGeom.Xformable(cam_prim)
            tc = Usd.TimeCode(float(entry["time"])) if entry.get("time") is not None else Usd.TimeCode.Default()
            per_frame_mats.append(_gf_matrix_to_tuple(xformable.ComputeLocalToWorldTransform(tc)))
            if idx == 0 and entry.get("time") is not None:
                pre_mat = _gf_matrix_to_tuple(
                    xformable.ComputeLocalToWorldTransform(Usd.TimeCode(float(entry["time"]) - 1.0))
                )
        camera_matrices.append((-1.0, pre_mat if pre_mat is not None else per_frame_mats[0]))
        for idx, mat in enumerate(per_frame_mats):
            camera_matrices.append((float(idx), mat))
        camera_matrices.append((float(num_frames), per_frame_mats[-1]))
    else:
        base_stage = Usd.Stage.Open(str(base_usd))
        cam_prim = base_stage.GetPrimAtPath(first["camera_prim"])
        base_mat = _gf_matrix_to_tuple(
            UsdGeom.Xformable(cam_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        )
        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        world_bb = bbox_cache.ComputeWorldBound(base_stage.GetPseudoRoot()).ComputeAlignedRange()
        if not world_bb.IsEmpty():
            mid = world_bb.GetMidpoint()
            pivot = (float(mid[0]), float(mid[1]), float(mid[2]))
        else:
            pivot = (0.0, 90.0, 0.0)
        for t, ang in _still_orbit_keyed_angles(angles):
            camera_matrices.append((t, orbit_matrix_4x4(base_mat, pivot, ang)))

    orbit_usd = stages_dir / "still_orbit.cycles.usd"
    build_still_character_orbit_stage(
        base_usd,
        orbit_usd,
        base_camera_prim=first["camera_prim"],
        camera_matrices=camera_matrices,
        num_frames=num_frames,
    )
    return [
        {
            "index": idx,
            "frame": first.get("frame", 1),
            "angle_deg": float(src_stages[idx].get("angle_deg", angles[idx])) if idx < len(src_stages) else angles[idx],
            "usd": str(orbit_usd),
            "camera_prim": "/Bench_MetalFX_StillCam",
            "time": float(idx),
        }
        for idx in range(num_frames)
    ]


def export_still_character_orbit_stages_from_maya(
    scene_path: Path,
    work_dir: Path,
    *,
    num_frames: int = 30,
    width: int = 960,
    height: int = 540,
    camera: str | None = None,
) -> list[dict]:
    """Open a Maya scene in mayapy, hold the character/scene at its start frame (stripping all USD
    time samples), and key the exact same orbit camera around the character so camera reprojection
    (`*_nomotion`, no motion samples) can be compared directly against `--motion-pass` without
    missing character-deformation vectors."""
    import maya.standalone

    maya.standalone.initialize(name="python")
    from maya import cmds
    from pxr import Usd, UsdGeom
    import cycles_render

    cmds.file(str(scene_path), open=True, force=True)
    start_frame = int(cmds.playbackOptions(q=True, minTime=True) or 1)
    cmds.currentTime(start_frame, edit=True)

    # Compute character center for orbiting (identical framing to export_orbit_stages_from_maya).
    meshes = cmds.ls(type="mesh", long=True, noIntermediate=True) or []
    def _not_flat(mesh: str) -> bool:
        b = cmds.exactWorldBoundingBox(mesh)
        return (b[4] - b[1]) >= 0.1 * max(b[3] - b[0], b[5] - b[2], 1e-6)
    meshes = [m for m in meshes if _not_flat(m)] or meshes
    if meshes:
        bb = cmds.exactWorldBoundingBox(*meshes)
        cx, cy, cz = (bb[0] + bb[3]) * 0.5, (bb[1] + bb[4]) * 0.5, (bb[2] + bb[5]) * 0.5
        radius = max(10.0, math.hypot(bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2]) * 0.5)
    else:
        cx, cy, cz, radius = 0.0, 90.0, 0.0, 150.0

    pivot_loc = cmds.spaceLocator(name="Bench_MetalFX_OrbitPivot")[0]
    cmds.setAttr(f"{pivot_loc}.translate", cx, cy, cz, type="double3")
    orbit_cam, orbit_shape = cmds.camera(name="Bench_MetalFX_Cam")
    cmds.setAttr(f"{orbit_shape}.focalLength", 50.0)
    cmds.setAttr(f"{orbit_shape}.nearClipPlane", max(0.1, radius * 0.01))
    cmds.setAttr(f"{orbit_shape}.farClipPlane", max(10000.0, radius * 40.0))
    orbit_cam = cmds.parent(orbit_cam, pivot_loc)[0]
    cmds.setAttr(f"{orbit_cam}.translate", 0.0, radius * 0.25, radius * 2.6, type="double3")
    cmds.setAttr(f"{orbit_cam}.rotate", -6.0, 0.0, 0.0, type="double3")

    stages_dir = work_dir / "stages"
    stages_dir.mkdir(parents=True, exist_ok=True)
    raw_usd = stages_dir / "still_base.raw.usd"
    base_usd = stages_dir / "still_base.cycles.usd"
    report = cycles_render.export_stage(
        cmds,
        raw_usd,
        camera=orbit_cam,
        width=width,
        height=height,
        spp=1,
        enable_dof=False,
        shading_mode="full_pathtracing",
        enable_shadows=True,
        shutter=0.0,
        shutter_offset=0.0,
        motion_pass=False,
        keep_usd=True,
    )
    strip_usd_file_time_samples(raw_usd, base_usd, sample_time=report["time"])
    raw_usd.unlink(missing_ok=True)

    base_stage = Usd.Stage.Open(str(base_usd))
    base_cam_prim = base_stage.GetPrimAtPath(report["camera"])
    base_mat = _gf_matrix_to_tuple(
        UsdGeom.Xformable(base_cam_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    )
    angles = orbit_angles_deg(num_frames)
    camera_matrices = [
        (t, orbit_matrix_4x4(base_mat, (cx, cy, cz), ang))
        for t, ang in _still_orbit_keyed_angles(angles)
    ]
    orbit_usd = stages_dir / "still_orbit.cycles.usd"
    build_still_character_orbit_stage(
        base_usd,
        orbit_usd,
        base_camera_prim=report["camera"],
        camera_matrices=camera_matrices,
        num_frames=num_frames,
    )
    return [
        {
            "index": idx,
            "frame": start_frame,
            "angle_deg": angle,
            "usd": str(orbit_usd),
            "camera_prim": "/Bench_MetalFX_StillCam",
            "time": float(idx),
        }
        for idx, angle in enumerate(angles)
    ]


def export_static_stage_from_maya(
    scene_path: Path,
    work_dir: Path,
    *,
    num_frames: int = 16,
    width: int = 960,
    height: int = 540,
    camera: str | None = None,
) -> list[dict]:
    """Open a Maya scene in mayapy, export a single frame, strip every USD time sample so the
    stage is strictly static (zero motion vectors), and repeat that stage `num_frames` times."""
    import maya.standalone

    maya.standalone.initialize(name="python")
    from maya import cmds
    import cycles_render

    cmds.file(str(scene_path), open=True, force=True)

    cam_tr = camera
    if not cam_tr:
        for shape in cmds.ls(type="camera", long=True) or []:
            if not cmds.getAttr(f"{shape}.orthographic") and cmds.getAttr(f"{shape}.renderable"):
                cam_tr = (cmds.listRelatives(shape, parent=True, fullPath=True) or [shape])[0]
                break
        cam_tr = cam_tr or "persp"

    start_frame = int(cmds.playbackOptions(q=True, minTime=True) or 1)
    cmds.currentTime(start_frame, edit=True)
    stages_dir = work_dir / "stages"
    stages_dir.mkdir(parents=True, exist_ok=True)
    raw_usd = stages_dir / "static_000.raw.usd"
    usd_path = stages_dir / "static_000.cycles.usd"
    report = cycles_render.export_stage(
        cmds,
        raw_usd,
        camera=cam_tr,
        width=width,
        height=height,
        spp=1,
        enable_dof=False,
        shading_mode="full_pathtracing",
        enable_shadows=True,
        shutter=0.0,
        shutter_offset=0.0,
        motion_pass=False,
        keep_usd=True,
    )
    strip_usd_file_time_samples(raw_usd, usd_path, sample_time=report["time"])
    raw_usd.unlink(missing_ok=True)
    return [
        {
            "index": idx,
            "frame": start_frame,
            "angle_deg": 0.0,
            "usd": str(usd_path),
            "camera_prim": report["camera"],
            "time": None,
        }
        for idx in range(num_frames)
    ]


class ServeSession:
    """Persistent `silica-cycles-render --serve` client."""

    def __init__(self, driver_bin: Path, device: str = "METAL", ocio_config: str = "", *,
                 env: dict | None = None, log_path: Path | None = None):
        cmd = [str(driver_bin), "--serve", "--device", device]
        if ocio_config:
            cmd += ["--ocio-config", ocio_config]
        # stderr goes to a file: an undrained pipe would block the driver once it fills.
        self._log = open(log_path, "w", encoding="utf-8") if log_path else subprocess.DEVNULL
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            text=True,
            bufsize=1,
            env=env,
        )
        self._next_id = 0
        ready = self._read_line()
        if not ready.get("ready"):
            raise RuntimeError(f"silica-cycles-render --serve did not start: {ready}")

    def _read_line(self) -> dict:
        assert self._proc.stdout is not None
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError("silica-cycles-render --serve exited unexpectedly (see the serve log)")
        return json.loads(line)

    def render(self, argv: list[str]) -> dict:
        """One request: a tab-separated `render <id> <args>` line; the reply is one JSON line."""
        assert self._proc.stdin is not None
        self._next_id += 1
        t0 = time.perf_counter()
        self._proc.stdin.write("\t".join(["render", str(self._next_id), *argv]) + "\n")
        self._proc.stdin.flush()
        resp = self._read_line()
        resp["wall_ms"] = (time.perf_counter() - t0) * 1000.0
        if resp.get("status") != "ok":
            raise RuntimeError(f"serve request failed: {resp.get('error', resp)}")
        return resp

    def close(self) -> None:
        if self._proc.stdin:
            try:
                self._proc.stdin.write("quit\n")
                self._proc.stdin.flush()
                self._proc.stdin.close()
            except OSError:
                pass
        self._proc.wait(timeout=15)
        if self._log is not subprocess.DEVNULL:
            self._log.close()

    def __enter__(self) -> "ServeSession":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def _read_exr_rgb(path: Path, oiiotool: str | None) -> "object":
    import numpy as np
    import silica_pipeline as pipeline

    arr = pipeline.read_exr_pixels(path, oiiotool, (0, 1, 2))
    return np.asarray(arr, dtype=np.float32)


def _mae(img_a, img_b) -> float:
    import numpy as np

    diff = np.abs(np.nan_to_num(img_a, nan=0.0, posinf=0.0, neginf=0.0) -
                  np.nan_to_num(img_b, nan=0.0, posinf=0.0, neginf=0.0))
    return float(np.mean(diff))


def read_mfxm_file(path: Path) -> dict:
    """Read a packed MetalFX motion + depth dump written by `SILICA_METALFX_DUMP_MOTION_DIR`.

    Binary format (little-endian):
      - 24-byte header: magic "MFXM", uint32 version (1), width, height, flags, frame_index
      - width * height * 2 float16 motion vectors (mx, my) in input-res MetalFX pixels
      - width * height float32 reversed device depth (0.0 for background, > 0 for foreground)
    """
    data = path.read_bytes()
    if len(data) < MFXM_HEADER_STRUCT.size:
        raise ValueError(f"Truncated MFXM header in {path}: {len(data)} bytes")
    magic, version, width, height, flags, frame_index = MFXM_HEADER_STRUCT.unpack_from(data, 0)
    if magic != MFXM_MAGIC:
        raise ValueError(f"Invalid MFXM magic in {path}: {magic!r}")
    if version != MFXM_VERSION:
        raise ValueError(f"Unsupported MFXM version in {path}: {version}")
    motion_bytes = width * height * 4
    depth_bytes = width * height * 4
    expected_size = MFXM_HEADER_STRUCT.size + motion_bytes + depth_bytes
    if len(data) != expected_size:
        raise ValueError(f"MFXM payload size mismatch in {path}: got {len(data)}, expected {expected_size}")

    try:
        import numpy as np

        motion = (
            np.frombuffer(data, dtype="<f2", count=width * height * 2, offset=MFXM_HEADER_STRUCT.size)
            .reshape(height, width, 2)
            .astype(np.float32)
        )
        depth = (
            np.frombuffer(
                data,
                dtype="<f4",
                count=width * height,
                offset=MFXM_HEADER_STRUCT.size + motion_bytes,
            )
            .reshape(height, width)
            .copy()
        )
    except ImportError:
        motion_vals = struct.unpack_from(f"<{width * height * 2}e", data, MFXM_HEADER_STRUCT.size)
        depth_vals = struct.unpack_from(
            f"<{width * height}f", data, MFXM_HEADER_STRUCT.size + motion_bytes
        )
        motion = [
            [(motion_vals[(y * width + x) * 2], motion_vals[(y * width + x) * 2 + 1]) for x in range(width)]
            for y in range(height)
        ]
        depth = [[depth_vals[y * width + x] for x in range(width)] for y in range(height)]

    return {
        "width": width,
        "height": height,
        "flags": flags,
        "frame_index": frame_index,
        "should_reset": bool(flags & 1),
        "use_cam_reproj": bool(flags & 2),
        "has_deform_aov": bool(flags & 4),
        "motion": motion,
        "depth": depth,
    }


def compute_motion_vector_error(ref_dump: dict, cand_dump: dict) -> dict:
    """Compute per-pixel Euclidean motion vector endpoint error (in input-res pixels) between a
    `--motion-pass` reference dump and a candidate dump on valid finite pixels."""
    if ref_dump["width"] != cand_dump["width"] or ref_dump["height"] != cand_dump["height"]:
        raise ValueError(
            f"Motion dump size mismatch: ref={ref_dump['width']}x{ref_dump['height']} "
            f"vs cand={cand_dump['width']}x{cand_dump['height']}"
        )

    total_pixels = int(ref_dump["width"]) * int(ref_dump["height"])
    try:
        import numpy as np

        ref_m = np.asarray(ref_dump["motion"], dtype=np.float32)
        cand_m = np.asarray(cand_dump["motion"], dtype=np.float32)
        ref_d = np.asarray(ref_dump["depth"], dtype=np.float32)
        cand_d = np.asarray(cand_dump["depth"], dtype=np.float32)

        valid = np.isfinite(ref_m).all(axis=-1) & np.isfinite(cand_m).all(axis=-1)
        fg = valid & (ref_d > 0.0) & (cand_d > 0.0)

        diff = cand_m - ref_m
        epe = np.hypot(diff[..., 0], diff[..., 1])

        valid_epe = epe[valid]
        fg_epe = epe[fg]

        return {
            "total_pixels": total_pixels,
            "valid_pixels": int(valid_epe.size),
            "mean_epe_px": float(np.mean(valid_epe)) if valid_epe.size else 0.0,
            "p95_epe_px": float(np.percentile(valid_epe, 95)) if valid_epe.size else 0.0,
            "max_epe_px": float(np.max(valid_epe)) if valid_epe.size else 0.0,
            "fg_pixels": int(fg_epe.size),
            "fg_mean_epe_px": float(np.mean(fg_epe)) if fg_epe.size else 0.0,
            "fg_p95_epe_px": float(np.percentile(fg_epe, 95)) if fg_epe.size else 0.0,
        }
    except ImportError:
        valid_vals: list[float] = []
        fg_vals: list[float] = []
        for y in range(ref_dump["height"]):
            for x in range(ref_dump["width"]):
                rmx, rmy = ref_dump["motion"][y][x]
                cmx, cmy = cand_dump["motion"][y][x]
                if not (math.isfinite(rmx) and math.isfinite(rmy) and math.isfinite(cmx) and math.isfinite(cmy)):
                    continue
                err = math.hypot(cmx - rmx, cmy - rmy)
                valid_vals.append(err)
                if ref_dump["depth"][y][x] > 0.0 and cand_dump["depth"][y][x] > 0.0:
                    fg_vals.append(err)
        valid_vals.sort()
        fg_vals.sort()
        p95_v = valid_vals[min(len(valid_vals) - 1, int(0.95 * len(valid_vals)))] if valid_vals else 0.0
        p95_fg = fg_vals[min(len(fg_vals) - 1, int(0.95 * len(fg_vals)))] if fg_vals else 0.0
        return {
            "total_pixels": total_pixels,
            "valid_pixels": len(valid_vals),
            "mean_epe_px": (sum(valid_vals) / len(valid_vals)) if valid_vals else 0.0,
            "p95_epe_px": p95_v,
            "max_epe_px": valid_vals[-1] if valid_vals else 0.0,
            "fg_pixels": len(fg_vals),
            "fg_mean_epe_px": (sum(fg_vals) / len(fg_vals)) if fg_vals else 0.0,
            "fg_p95_epe_px": p95_fg,
        }


def compare_motion_dump_dirs(ref_dir: Path, cand_dir: Path) -> dict:
    """Compare per-frame `motion_fNNNN.mfxm` files between `ref_dir` (`--motion-pass`) and
    `cand_dir` (`*_deformaov`), skipping reset frames (`should_reset`, e.g. frame 0)."""
    ref_files = {p.name: p for p in sorted(ref_dir.glob("motion_f*.mfxm"))}
    cand_files = {p.name: p for p in sorted(cand_dir.glob("motion_f*.mfxm"))}
    common = sorted(ref_files.keys() & cand_files.keys())

    per_frame: dict[str, dict] = {}
    sum_valid_err = 0.0
    sum_valid_px = 0
    sum_fg_err = 0.0
    sum_fg_px = 0
    max_epe = 0.0
    p95_vals: list[float] = []
    fg_p95_vals: list[float] = []

    for name in common:
        ref_dump = read_mfxm_file(ref_files[name])
        cand_dump = read_mfxm_file(cand_files[name])
        if ref_dump["should_reset"] or cand_dump["should_reset"]:
            continue
        metrics = compute_motion_vector_error(ref_dump, cand_dump)
        key = f"f{ref_dump['frame_index']:03d}"
        per_frame[key] = {
            "mean_epe_px": round(metrics["mean_epe_px"], 5),
            "fg_mean_epe_px": round(metrics["fg_mean_epe_px"], 5),
            "p95_epe_px": round(metrics["p95_epe_px"], 5),
            "valid_pixels": metrics["valid_pixels"],
            "fg_pixels": metrics["fg_pixels"],
            "cand_has_deform_aov": cand_dump["has_deform_aov"],
        }
        sum_valid_err += metrics["mean_epe_px"] * metrics["valid_pixels"]
        sum_valid_px += metrics["valid_pixels"]
        sum_fg_err += metrics["fg_mean_epe_px"] * metrics["fg_pixels"]
        sum_fg_px += metrics["fg_pixels"]
        max_epe = max(max_epe, metrics["max_epe_px"])
        p95_vals.append(metrics["p95_epe_px"])
        fg_p95_vals.append(metrics["fg_p95_epe_px"])

    return {
        "frames_compared": len(per_frame),
        "valid_pixels": sum_valid_px,
        "fg_pixels": sum_fg_px,
        "mean_epe_px": round((sum_valid_err / sum_valid_px) if sum_valid_px else 0.0, 5),
        "fg_mean_epe_px": round((sum_fg_err / sum_fg_px) if sum_fg_px else 0.0, 5),
        "p95_epe_px_median": round(statistics.median(p95_vals), 5) if p95_vals else 0.0,
        "fg_p95_epe_px_median": round(statistics.median(fg_p95_vals), 5) if fg_p95_vals else 0.0,
        "max_epe_px": round(max_epe, 5),
        "per_frame": per_frame,
    }


_DEFORM_SYNC_RE = re.compile(
    r"\[silica_deform_aov\]\s+mesh=(\S+)\s+sync_ms=([0-9.]+)\s+topo_ms=([0-9.]+)\s+"
    r"pts_ms=([0-9.]+)\s+nrm_ms=([0-9.]+)\s+primvar_ms=([0-9.]+)\s+"
    r"forced_rebuild=(\d+)\s+subdiv=(\d+)\s+uniform_cage=(\d+)\s+true_disp=(\d+)\s+rebuild=(\d+)"
)


def parse_deform_aov_sync_log(log_text: str) -> dict:
    """Parse `[silica_deform_aov]` mesh sync timing lines written by `HdCyclesMesh::Populate`."""
    entries: list[dict] = []
    by_mesh: dict[str, list[dict]] = {}
    for line in log_text.splitlines():
        m = _DEFORM_SYNC_RE.search(line)
        if not m:
            continue
        item = {
            "mesh": m.group(1),
            "sync_ms": float(m.group(2)),
            "topo_ms": float(m.group(3)),
            "pts_ms": float(m.group(4)),
            "nrm_ms": float(m.group(5)),
            "primvar_ms": float(m.group(6)),
            "forced_rebuild": int(m.group(7)) != 0,
            "subdiv": int(m.group(8)) != 0,
            "uniform_cage": int(m.group(9)) != 0,
            "true_disp": int(m.group(10)) != 0,
            "rebuild": int(m.group(11)) != 0,
        }
        entries.append(item)
        by_mesh.setdefault(item["mesh"], []).append(item)

    sync_vals = [e["sync_ms"] for e in entries]
    mesh_summary: dict[str, dict] = {}
    for mesh, rows in sorted(by_mesh.items()):
        warm_rows = rows[1:] if len(rows) > 1 else rows
        mesh_summary[mesh] = {
            "sync_count": len(rows),
            "warm_mean_sync_ms": round(statistics.mean(r["sync_ms"] for r in warm_rows), 3),
            "warm_max_sync_ms": round(max(r["sync_ms"] for r in warm_rows), 3),
            "forced_rebuilds": sum(1 for r in rows if r["forced_rebuild"]),
            "subdiv": any(r["subdiv"] for r in rows),
            "uniform_cage": any(r["uniform_cage"] for r in rows),
            "true_disp": any(r["true_disp"] for r in rows),
        }

    return {
        "entry_count": len(entries),
        "forced_rebuild_count": sum(1 for e in entries if e["forced_rebuild"]),
        "mean_sync_ms": round(statistics.mean(sync_vals), 3) if sync_vals else 0.0,
        "max_sync_ms": round(max(sync_vals), 3) if sync_vals else 0.0,
        "by_mesh": mesh_summary,
    }


def _driver_argv(
    stage: dict,
    out_exr: Path,
    *,
    width: int,
    height: int,
    spp: int,
    denoiser: str,
    upscale: float,
    fresh: bool,
    motion_pass: bool = True,
) -> list[str]:
    argv = [
        "--input", stage["usd"],
        "--camera", stage["camera_prim"],
    ]
    if stage.get("time") is not None:
        argv.extend(["--time", str(stage["time"])])
    argv.extend([
        "--width", str(width),
        "--height", str(height),
        "--samples", str(spp),
        "--denoiser", denoiser,
        "--upscale", f"{upscale:.3f}",
        "--output", f"denoised={out_exr}",
    ])
    if motion_pass:
        argv.append("--motion-pass")
    if fresh:
        argv.append("--fresh")
    return argv


def _env_with(base_env: dict | None, *, set_vars: dict[str, str] | None = None,
              unset_vars: tuple[str, ...] = ()) -> dict[str, str]:
    merged = dict(os.environ if base_env is None else base_env)
    for key in unset_vars:
        merged.pop(key, None)
    if set_vars:
        merged.update(set_vars)
    return merged


def run_benchmark(
    stages: list[dict],
    work_dir: Path,
    *,
    driver_bin: Path,
    width: int = 960,
    height: int = 540,
    ref_spp: int = 128,
    device: str = "METAL",
    ocio_config: str = "",
    env: dict | None = None,
    cases: tuple[BenchCase, ...] = BENCH_CASES,
    static_camera: bool = False,
    still_character: bool = False,
    deforming_test: bool = False,
    deforming_variant: str = "poly",
    measure_motion_error: bool | None = None,
) -> dict:
    import silica_pipeline as pipeline

    oiiotool = pipeline.find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
    if not oiiotool:
        raise RuntimeError("oiiotool is required to compute MAE against the reference EXRs.")

    renders_dir = work_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    # Evaluate MAE on history-accumulation frames (5, 10, 20), mid-orbit steady frame, and
    # the final fast-move frame (ghosting check). In --static-camera mode, all frames share a
    # single reference image and per-frame MAE is recorded for every frame.
    hist_indices = history_frame_indices(len(stages))
    mid_idx = len(stages) // 2
    last_idx = len(stages) - 1
    ref_indices = [0] if static_camera else sorted({*hist_indices, mid_idx, last_idx})
    ref_imgs: dict[int, object] = {}

    viewport_stages: list[dict] | None = None
    if not static_camera and any(c.strip_time_samples or c.deform_aov for c in cases):
        if stages and all(s.get("viewport_stripped") for s in stages):
            viewport_stages = stages
        else:
            viewport_stages = build_viewport_orbit_from_stages(stages, work_dir)

    deformaov_stages: list[dict] | None = None
    if not static_camera and any(c.deform_aov for c in cases):
        assert viewport_stages is not None
        deformaov_stages = build_deform_aov_orbit_from_stages(viewport_stages, work_dir)

    def _ref_for(frame_idx: int):
        return ref_imgs[0] if static_camera else ref_imgs[frame_idx]

    def _run_case_in_session(srv: ServeSession, case: BenchCase) -> dict:
        case_dir = renders_dir / case.name
        case_dir.mkdir(parents=True, exist_ok=True)
        if case.deform_aov and deformaov_stages is not None:
            case_stages = deformaov_stages
        elif case.strip_time_samples and viewport_stages is not None:
            case_stages = viewport_stages
        else:
            case_stages = stages
        frame_ms: list[float] = []
        denoise_ms: list[float] = []
        path_trace_ms: list[float] = []
        stage_update_paths: dict[str, int] = {}
        for idx, stage in enumerate(case_stages):
            out_exr = case_dir / f"f{idx:03d}.exr"
            use_motion_pass = (
                False
                if (static_camera or case.strip_time_samples or case.deform_aov or stage.get("time") is None)
                else case.motion_pass
            )
            resp = srv.render(_driver_argv(
                stage, out_exr,
                width=width, height=height, spp=case.spp,
                denoiser=case.denoiser, upscale=case.upscale,
                fresh=(idx == 0),
                motion_pass=use_motion_pass,
            ))
            timing = resp.get("seconds") or {}
            update_path = timing.get("stage_update_path")
            if update_path:
                stage_update_paths[update_path] = stage_update_paths.get(update_path, 0) + 1
            total_ms = float(timing.get("render", resp["wall_ms"] / 1000.0)) * 1000.0
            frame_ms.append(total_ms)
            denoise_ms.append(float(timing.get("denoise", 0.0)) * 1000.0)
            path_trace_ms.append(float(timing.get("path_trace", 0.0)) * 1000.0)

        warm_ms = frame_ms[1:] if len(frame_ms) > 1 else frame_ms
        mae_per_frame: dict[str, float] = {}
        if static_camera:
            for idx in range(len(stages)):
                f_img = _read_exr_rgb(case_dir / f"f{idx:03d}.exr", oiiotool)
                mae_per_frame[f"f{idx:03d}"] = round(_mae(f_img, _ref_for(idx)), 6)
            mae_mid = mae_per_frame[f"f{mid_idx:03d}"]
            mae_last_ghosting = mae_per_frame[f"f{last_idx:03d}"]
            mae_history = {f"f{hidx:03d}": mae_per_frame[f"f{hidx:03d}"] for hidx in hist_indices}
        else:
            mid_img = _read_exr_rgb(case_dir / f"f{mid_idx:03d}.exr", oiiotool)
            last_img = _read_exr_rgb(case_dir / f"f{last_idx:03d}.exr", oiiotool)
            mae_mid = _mae(mid_img, _ref_for(mid_idx))
            mae_last_ghosting = _mae(last_img, _ref_for(last_idx))
            mae_history = {}
            for hidx in hist_indices:
                h_img = _read_exr_rgb(case_dir / f"f{hidx:03d}.exr", oiiotool)
                mae_history[f"f{hidx:03d}"] = round(_mae(h_img, _ref_for(hidx)), 6)

        sorted_warm = sorted(warm_ms)
        p95_idx = min(len(sorted_warm) - 1, int(0.95 * len(sorted_warm)))
        row = {
            "denoiser": case.denoiser,
            "upscale": case.upscale,
            "spp": case.spp,
            "motion_pass": (
                False
                if (static_camera or case.strip_time_samples or case.deform_aov or deforming_test)
                else case.motion_pass
            ),
            "strip_time_samples": case.strip_time_samples,
            "deform_aov": case.deform_aov,
            "stage_update_paths": stage_update_paths,
            "frames": len(case_stages),
            "cold_frame0_ms": round(frame_ms[0], 2),
            "warm_mean_ms": round(statistics.mean(warm_ms), 2),
            "warm_median_ms": round(statistics.median(warm_ms), 2),
            "warm_p95_ms": round(sorted_warm[p95_idx], 2),
            "warm_path_trace_mean_ms": round(statistics.mean(path_trace_ms[1:] or path_trace_ms), 2),
            "warm_denoise_mean_ms": round(statistics.mean(denoise_ms[1:] or denoise_ms), 2),
            "mae_history": mae_history,
            "mae_steady_mid_frame": round(mae_mid, 6),
            "mae_last_frame_ghosting": round(mae_last_ghosting, 6),
        }
        if static_camera:
            row["mae_per_frame"] = mae_per_frame
        return row

    base_cases = tuple(c for c in cases if not c.deform_aov)
    deform_cases = tuple(c for c in cases if c.deform_aov)
    # Keep baseline cases strictly variable-off (neither deform AOV nor motion dump set).
    base_env = _env_with(
        env,
        unset_vars=("SILICA_METALFX_DEFORM_AOV", "SILICA_METALFX_DUMP_MOTION_DIR"),
    )

    raw_results: dict[str, dict] = {}
    with ServeSession(driver_bin, device=device, ocio_config=ocio_config, env=base_env,
                      log_path=work_dir / "serve.log") as srv:
        # 1. High-spp reference frames.
        for idx in ref_indices:
            ref_exr = renders_dir / f"ref_{ref_spp}spp_f{idx:03d}.exr"
            srv.render(_driver_argv(
                stages[idx], ref_exr,
                width=width, height=height, spp=ref_spp,
                denoiser="oidn", upscale=1.0, fresh=(idx == ref_indices[0]),
                motion_pass=(not static_camera and not deforming_test and stages[idx].get("time") is not None),
            ))
            ref_imgs[idx] = _read_exr_rgb(ref_exr, oiiotool)

        # 2. Variable-off benchmark cases.
        for case in base_cases:
            raw_results[case.name] = _run_case_in_session(srv, case)

    # 3. Deform-AOV cases in their own `--serve` session with SILICA_METALFX_DEFORM_AOV=1.
    deform_sync_summary: dict | None = None
    if deform_cases:
        deform_env = _env_with(
            env,
            set_vars={"SILICA_METALFX_DEFORM_AOV": "1"},
            unset_vars=("SILICA_METALFX_DUMP_MOTION_DIR",),
        )
        deform_log_path = work_dir / "serve_deformaov.log"
        with ServeSession(driver_bin, device=device, ocio_config=ocio_config, env=deform_env,
                          log_path=deform_log_path) as srv:
            for case in deform_cases:
                raw_results[case.name] = _run_case_in_session(srv, case)
        if deform_log_path.is_file():
            deform_sync_summary = parse_deform_aov_sync_log(deform_log_path.read_text(encoding="utf-8", errors="replace"))

    # Preserve requested case ordering in the report.
    results = {c.name: raw_results[c.name] for c in cases if c.name in raw_results}

    # 4. Optional un-timed motion-vector endpoint error comparison against `--motion-pass`.
    has_time_samples = bool(stages) and all(s.get("time") is not None for s in stages)
    do_motion_error = (
        bool(deform_cases) and not static_camera and has_time_samples
        if measure_motion_error is None
        else (measure_motion_error and bool(deform_cases) and not static_camera and has_time_samples)
    )
    motion_errors: dict[str, dict] = {}
    if do_motion_error and deformaov_stages is not None:
        dump_root = work_dir / "motion_dumps"
        dump_root.mkdir(parents=True, exist_ok=True)
        # Deduplicate reference dumps by (upscale, spp).
        ref_dump_dirs: dict[tuple[float, int], Path] = {}
        for case in deform_cases:
            key = (case.upscale, case.spp)
            if key not in ref_dump_dirs:
                ref_dir = dump_root / f"ref_motion_{case.upscale:.1f}x_{case.spp}spp"
                ref_dir.mkdir(parents=True, exist_ok=True)
                ref_env = _env_with(
                    env,
                    set_vars={"SILICA_METALFX_DUMP_MOTION_DIR": str(ref_dir)},
                    unset_vars=("SILICA_METALFX_DEFORM_AOV",),
                )
                ref_exr_dir = dump_root / f"ref_exr_{case.upscale:.1f}x_{case.spp}spp"
                ref_exr_dir.mkdir(parents=True, exist_ok=True)
                with ServeSession(driver_bin, device=device, ocio_config=ocio_config, env=ref_env,
                                  log_path=dump_root / f"serve_ref_{case.upscale:.1f}x_{case.spp}spp.log") as srv:
                    for idx, stage in enumerate(stages):
                        srv.render(_driver_argv(
                            stage, ref_exr_dir / f"f{idx:03d}.exr",
                            width=width, height=height, spp=case.spp,
                            denoiser="metalfx", upscale=case.upscale,
                            fresh=(idx == 0), motion_pass=True,
                        ))
                ref_dump_dirs[key] = ref_dir

            cand_dir = dump_root / f"cand_{case.name}"
            cand_dir.mkdir(parents=True, exist_ok=True)
            cand_env = _env_with(
                env,
                set_vars={
                    "SILICA_METALFX_DEFORM_AOV": "1",
                    "SILICA_METALFX_DUMP_MOTION_DIR": str(cand_dir),
                },
            )
            cand_exr_dir = dump_root / f"cand_exr_{case.name}"
            cand_exr_dir.mkdir(parents=True, exist_ok=True)
            with ServeSession(driver_bin, device=device, ocio_config=ocio_config, env=cand_env,
                              log_path=dump_root / f"serve_cand_{case.name}.log") as srv:
                for idx, stage in enumerate(deformaov_stages):
                    srv.render(_driver_argv(
                        stage, cand_exr_dir / f"f{idx:03d}.exr",
                        width=width, height=height, spp=case.spp,
                        denoiser="metalfx", upscale=case.upscale,
                        fresh=(idx == 0), motion_pass=False,
                    ))

            err_report = compare_motion_dump_dirs(ref_dump_dirs[key], cand_dir)
            motion_errors[case.name] = err_report
            results[case.name]["motion_vector_error"] = err_report

    report = {
        "width": width,
        "height": height,
        "frames": len(stages),
        "ref_spp": ref_spp,
        "device": device,
        "static_camera": static_camera,
        "still_character": still_character,
        "deforming_test": deforming_test,
        "deforming_variant": deforming_variant if deforming_test else None,
        "history_frames": hist_indices,
        "cases": results,
    }
    if deform_sync_summary is not None:
        report["deform_aov_sync"] = deform_sync_summary
    if motion_errors:
        report["motion_vector_errors"] = motion_errors
    return report


def _format_table(report: dict) -> str:
    hist_frames = report.get("history_frames") or []
    hist_headers = "".join(f" {'MAE(f' + str(i) + ')':>9}" for i in hist_frames)
    if report.get("static_camera"):
        mode_label = " [static-camera]"
    elif report.get("still_character"):
        mode_label = " [still-character]"
    elif report.get("deforming_test"):
        variant = report.get("deforming_variant") or "poly"
        mode_label = f" [deforming-test:{variant}]" if variant != "poly" else " [deforming-test]"
    else:
        mode_label = ""
    lines = [
        f"\nMetalFX Benchmark{mode_label} ({report['width']}x{report['height']}, "
        f"{report['frames']} frames, ref={report['ref_spp']} spp OIDN)",
    ]
    header = (f"{'Case':<28} {'Cold ms':>8} {'Warm ms':>8} {'Med ms':>8} {'P95 ms':>8} "
              f"{'PT ms':>7}{hist_headers} {'MAE(mid)':>10} {'Ghost(last)':>11}")
    lines.append(header)
    lines.append("-" * len(header))
    for name, row in report["cases"].items():
        hist = row.get("mae_history") or {}
        hist_vals = "".join(
            f" {hist[f'f{i:03d}']:>9.5f}" if f"f{i:03d}" in hist else f" {'-':>9}"
            for i in hist_frames
        )
        lines.append(
            f"{name:<28} {row['cold_frame0_ms']:>8.1f} {row['warm_mean_ms']:>8.1f} "
            f"{row['warm_median_ms']:>8.1f} {row['warm_p95_ms']:>8.1f} "
            f"{row['warm_path_trace_mean_ms']:>7.1f}{hist_vals} "
            f"{row['mae_steady_mid_frame']:>10.5f} {row['mae_last_frame_ghosting']:>11.5f}"
        )

    motion_errors = report.get("motion_vector_errors") or {}
    if motion_errors:
        lines.append("")
        lines.append("Motion Vector Endpoint Error (vs --motion-pass, input-res px, frames 1..N-1):")
        mv_header = f"{'Case':<28} {'Frames':>6} {'Mean EPE':>10} {'FG Mean':>10} {'Med P95':>10} {'Max EPE':>10}"
        lines.append(mv_header)
        lines.append("-" * len(mv_header))
        for name, err in motion_errors.items():
            lines.append(
                f"{name:<28} {err['frames_compared']:>6d} {err['mean_epe_px']:>10.4f} "
                f"{err['fg_mean_epe_px']:>10.4f} {err['p95_epe_px_median']:>10.4f} "
                f"{err['max_epe_px']:>10.4f}"
            )

    sync_info = report.get("deform_aov_sync") or {}
    if sync_info.get("entry_count"):
        lines.append("")
        lines.append(
            f"Deform-AOV Mesh Sync (SILICA_METALFX_DEFORM_AOV=1): "
            f"{sync_info['entry_count']} syncs, {sync_info['forced_rebuild_count']} forced rebuilds, "
            f"mean={sync_info['mean_sync_ms']:.3f} ms, max={sync_info['max_sync_ms']:.3f} ms"
        )
        for mesh, info in (sync_info.get("by_mesh") or {}).items():
            flags = []
            if info.get("subdiv"):
                flags.append("subdiv")
            if info.get("uniform_cage"):
                flags.append("uniform_cage")
            if info.get("true_disp"):
                flags.append("true_disp")
            tag = f" [{','.join(flags)}]" if flags else ""
            lines.append(
                f"  {mesh}{tag}: count={info['sync_count']}, warm_mean={info['warm_mean_sync_ms']:.3f} ms, "
                f"warm_max={info['warm_max_sync_ms']:.3f} ms, forced_rebuilds={info['forced_rebuilds']}"
            )

    if report.get("static_camera"):
        per_frame_cases = [(n, r["mae_per_frame"]) for n, r in report["cases"].items() if r.get("mae_per_frame")]
        if per_frame_cases:
            keys = sorted(per_frame_cases[0][1].keys())
            lines.append("")
            lines.append("Per-frame MAE (static camera):")
            pf_header = f"{'Case':<28}" + "".join(f" {k:>8}" for k in keys)
            lines.append(pf_header)
            lines.append("-" * len(pf_header))
            for name, pf in per_frame_cases:
                lines.append(f"{name:<28}" + "".join(f" {pf[k]:>8.5f}" if k in pf else f" {'-':>8}" for k in keys))
    return "\n".join(lines)


def _print_table(report: dict) -> None:
    print(_format_table(report))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark MetalFX vs OIDN over an orbit or static camera in --serve mode.")
    parser.add_argument("--scene", default="",
                        help="Path to Maya scene (.ma/.mb) or pre-exported stages manifest JSON "
                             "(optional with --static-camera, --still-character, or --deforming-test, "
                             "which otherwise build a built-in USDA scene).")
    parser.add_argument("--out", default="", help="Working/output directory (default: temporary directory).")
    parser.add_argument("--frames", type=int, default=None,
                        help="Number of frames (default: 16 with --static-camera, else 30).")
    parser.add_argument("--width", type=int, default=960, help="Output width (default: 960).")
    parser.add_argument("--height", type=int, default=540, help="Output height (default: 540).")
    parser.add_argument("--ref-spp", type=int, default=128, help="Reference OIDN sample count (default: 128).")
    parser.add_argument("--camera", default="", help="Optional Maya camera transform name.")
    parser.add_argument("--device", default="METAL", help="Cycles device (default: METAL).")
    parser.add_argument("--cycles-dir", default="", help="Optional override for SILICA_CYCLES_DIR.")
    parser.add_argument("--static-camera", action="store_true",
                        help="Render a stage with zero USD time samples and a static camera for --frames "
                             "(default 16) and report per-frame MAE (for SILICA_METALFX_JITTER_SCALE testing).")
    parser.add_argument("--still-character", action="store_true",
                        help="Hold the character/scene at its start frame (zero scene time samples) "
                             "and key the camera orbit so *_nomotion (no motion samples, pure camera "
                             "reprojection) is isolated from missing deformation vectors.")
    parser.add_argument("--deforming-test", action="store_true",
                        help="Render a built-in per-frame zero-time-sample USDA orbit with a "
                             "deforming mesh and moving rigid box (no Maya required).")
    parser.add_argument("--deforming-variant", choices=DEFORMING_VARIANTS, default="poly",
                        help="Synthetic deforming scene variant for --deforming-test "
                             "(poly, subdiv, or displaced; default: poly).")
    parser.add_argument("--motion-error", dest="motion_error", action="store_true", default=None,
                        help="Measure per-pixel motion vector endpoint error of *_deformaov against "
                             "--motion-pass via SILICA_METALFX_DUMP_MOTION_DIR (default: enabled when "
                             "*_deformaov cases run on time-sampled stages).")
    parser.add_argument("--no-motion-error", dest="motion_error", action="store_false",
                        help="Skip the post-timing motion vector endpoint error dump pass.")
    parser.add_argument("--cases", default="",
                        help="Optional comma-separated list of BENCH_CASES names to run.")
    args = parser.parse_args(argv)

    mode_flags = sum(bool(f) for f in (args.static_camera, args.still_character, args.deforming_test))
    if mode_flags > 1:
        parser.error("--static-camera, --still-character, and --deforming-test cannot be used together")
    if not args.scene and not (args.static_camera or args.still_character or args.deforming_test):
        parser.error("--scene is required unless --static-camera, --still-character, or --deforming-test is set")

    num_frames = args.frames if args.frames is not None else (16 if args.static_camera else 30)
    case_names = [c.strip() for c in args.cases.split(",") if c.strip()] if args.cases else None
    cases = select_cases(case_names)

    import cycles_render

    install = cycles_render.CyclesInstall.at(args.cycles_dir) if args.cycles_dir else cycles_render.require_install()
    driver_bin = install.driver
    if not driver_bin.is_file():
        raise FileNotFoundError(f"silica-cycles-render not found at {driver_bin}")

    scene_path = Path(args.scene).expanduser().resolve() if args.scene else None
    if scene_path is not None and not scene_path.is_file():
        raise FileNotFoundError(f"Scene not found: {scene_path}")

    if args.out:
        work_dir = Path(args.out).expanduser().resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        cleanup = None
    else:
        cleanup = tempfile.TemporaryDirectory(prefix="silica_bench_metalfx_")
        work_dir = Path(cleanup.name)

    try:
        if args.deforming_test:
            stages = write_deforming_orbit_test_stages(
                work_dir,
                num_frames=num_frames,
                width=args.width,
                height=args.height,
                variant=args.deforming_variant,
            )
            (work_dir / "stages.json").write_text(json.dumps(stages, indent=2), encoding="utf-8")
        elif scene_path is None:
            if args.still_character:
                orbit_usd = work_dir / "stages" / "still_orbit.cycles.usda"
                stages = write_still_orbit_test_stage(
                    orbit_usd,
                    num_frames=num_frames,
                    width=args.width,
                    height=args.height,
                )
            else:
                static_usd = work_dir / "stages" / "static_000.cycles.usda"
                base = write_static_test_stage(static_usd, width=args.width, height=args.height)
                stages = [{**base, "index": idx} for idx in range(num_frames)]
            (work_dir / "stages.json").write_text(json.dumps(stages, indent=2), encoding="utf-8")
        elif scene_path.suffix.lower() == ".json":
            stages = json.loads(scene_path.read_text(encoding="utf-8"))
            if args.static_camera:
                first = stages[0]
                static_usd = work_dir / "stages" / "static_000.cycles.usd"
                strip_usd_file_time_samples(Path(first["usd"]), static_usd, sample_time=first.get("time"))
                stages = [
                    {**first, "index": idx, "angle_deg": 0.0, "usd": str(static_usd), "time": None}
                    for idx in range(num_frames)
                ]
            elif args.still_character:
                stages = build_still_character_orbit_from_stages(
                    stages,
                    work_dir,
                    num_frames=num_frames,
                )
                (work_dir / "stages.json").write_text(json.dumps(stages, indent=2), encoding="utf-8")
        elif args.static_camera:
            stages = export_static_stage_from_maya(
                scene_path,
                work_dir,
                num_frames=num_frames,
                width=args.width,
                height=args.height,
                camera=args.camera or None,
            )
            (work_dir / "stages.json").write_text(json.dumps(stages, indent=2), encoding="utf-8")
        elif args.still_character:
            stages = export_still_character_orbit_stages_from_maya(
                scene_path,
                work_dir,
                num_frames=num_frames,
                width=args.width,
                height=args.height,
                camera=args.camera or None,
            )
            (work_dir / "stages.json").write_text(json.dumps(stages, indent=2), encoding="utf-8")
        else:
            stages = export_orbit_stages_from_maya(
                scene_path,
                work_dir,
                num_frames=num_frames,
                width=args.width,
                height=args.height,
                camera=args.camera or None,
            )
            (work_dir / "stages.json").write_text(json.dumps(stages, indent=2), encoding="utf-8")

        report = run_benchmark(
            stages,
            work_dir,
            driver_bin=driver_bin,
            width=args.width,
            height=args.height,
            ref_spp=args.ref_spp,
            device=args.device,
            env=install.env(),
            cases=cases,
            static_camera=args.static_camera,
            still_character=args.still_character,
            deforming_test=args.deforming_test,
            deforming_variant=args.deforming_variant,
            measure_motion_error=args.motion_error,
        )
        report_path = work_dir / "bench_metalfx_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        _print_table(report)
        print(f"\nReport written to: {report_path}")
    finally:
        if cleanup is not None:
            cleanup.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
