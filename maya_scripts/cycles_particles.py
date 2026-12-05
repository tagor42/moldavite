"""Maya nParticle and classic particle translation to USD/Cycles geometry.

MayaUSD 0.38 exports ``nParticle`` and ``particle`` shapes as empty ``UsdGeom.Points``
prims (0 points, no widths, no per-particle primvars). This module reads Maya's evaluated
per-particle arrays and populates the exported USD prims so Cycles renders all Maya
particle render types alongside MtoA:

- ``points`` (3), ``spheres`` (4), ``blobbySurface`` (7), ``cloud`` (8): ``UsdGeom.Points``
  with world-space positions, per-particle ``widths`` (``2 * radius``), ``rgbPP`` /
  ``displayColor``, ``opacityPP`` / ``displayOpacity``, and ``particleId``.
- ``multiPoint`` (0): deterministic seeded scatter of ``multiCount`` sub-points within
  ``multiRadius`` around each particle as ``UsdGeom.Points``.
- ``streak`` (6), ``multiStreak`` (1), ``tube`` (9): ``UsdGeom.BasisCurves`` (linear
  2-point segments along ``-velocity * tailSize / fps`` with per-vertex widths, colours
  and opacities; tapered ``radius1 -> radius0`` for ``tube``) when velocity is nonzero,
  falling back to ``UsdGeom.Points`` when stationary.
- ``sprites`` (5): camera-facing quad ``UsdGeom.Mesh`` (2 triangles per sprite oriented
  to the render camera, sized by ``spriteScaleXPP``/``spriteScaleYPP`` with
  ``spriteTwistPP`` roll and ``[0, 1]`` UVs).
- ``numeric`` (2): viewport-only diagnostic display; omitted with a warning.
- ``particleInstancer``: handled natively via MayaUSD ``UsdGeom.PointInstancer`` +
  ``cycles_render._bind_prototype_materials``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

RENDER_TYPE_NAMES: dict[int, str] = {
    0: "multiPoint",
    1: "multiStreak",
    2: "numeric",
    3: "points",
    4: "spheres",
    5: "sprites",
    6: "streak",
    7: "blobbySurface",
    8: "cloud",
    9: "tube",
}

_POINTS_FAMILY_TYPES = frozenset(("points", "multiPoint", "multiStreak", "streak"))

DEFAULT_RADII: dict[str, float] = {
    "multiPoint": 0.01,
    "multiStreak": 0.01,
    "points": 0.01,
    "spheres": 0.5,
    "sprites": 0.5,
    "streak": 0.01,
    "blobbySurface": 0.5,
    "cloud": 0.5,
    "tube": 0.5,
}


@dataclass
class ParticleData:
    render_type: str
    positions: list[tuple[float, float, float]]
    velocities: list[tuple[float, float, float]] | None = None
    radii: list[float] | None = None
    colors: list[tuple[float, float, float]] | None = None
    opacities: list[float] | None = None
    particle_ids: list[float] | None = None
    multi_count: int = 1
    multi_radius: float = 0.3
    tail_size: float = 1.0
    radius0: float | None = None
    radius1: float | None = None
    sprite_scale_x: list[float] | None = None
    sprite_scale_y: list[float] | None = None
    sprite_twist: list[float] | None = None


def effective_radii(
    count: int,
    *,
    radius_pp: list[float] | None = None,
    scalar_radius: float = 0.05,
    multiplier: float = 1.0,
    min_radius: float = 0.0,
    max_radius: float = 0.0,
) -> list[float]:
    """Compute per-particle radii applying MtoA's radius multiplier and min/max clamps."""
    if count <= 0:
        return []
    mult = max(0.0, float(multiplier))
    lo = max(0.0, float(min_radius))
    hi = max(0.0, float(max_radius))
    base = [float(r) for r in radius_pp] if radius_pp and len(radius_pp) == count else [float(scalar_radius)] * count
    out = []
    for r in base:
        val = max(0.0, r * mult)
        if lo > 0.0:
            val = max(val, lo)
        if hi > 0.0:
            val = min(val, hi)
        out.append(val)
    return out


def expand_multipoints(
    positions: list[tuple[float, float, float]],
    radii: list[float],
    colors: list[tuple[float, float, float]] | None,
    opacities: list[float] | None,
    particle_ids: list[float] | None,
    *,
    multi_count: int,
    multi_radius: float,
    velocities: list[tuple[float, float, float]] | None = None,
) -> tuple[
    list[tuple[float, float, float]],
    list[float],
    list[tuple[float, float, float]] | None,
    list[float] | None,
    list[float] | None,
    list[tuple[float, float, float]] | None,
]:
    """Deterministically scatter ``multi_count`` sub-points inside ``multi_radius`` per particle."""
    mc = max(1, int(multi_count))
    mr = max(0.0, float(multi_radius))
    if mc == 1 or not positions:
        return positions, radii, colors, opacities, particle_ids, velocities

    out_pos: list[tuple[float, float, float]] = []
    out_rad: list[float] = []
    out_col: list[tuple[float, float, float]] | None = [] if colors is not None else None
    out_opa: list[float] | None = [] if opacities is not None else None
    out_ids: list[float] | None = [] if particle_ids is not None else None
    out_vel: list[tuple[float, float, float]] | None = [] if velocities is not None else None

    for idx, (px, py, pz) in enumerate(positions):
        pid = int(particle_ids[idx]) if particle_ids is not None else idx
        rng = random.Random(pid * 2654435761 + 17)
        for sub in range(mc):
            if sub == 0 or mr <= 0.0:
                dx = dy = dz = 0.0
            else:
                # Uniformly distributed point inside sphere of radius mr.
                u = rng.uniform(-1.0, 1.0)
                theta = rng.uniform(0.0, 2.0 * math.pi)
                s = math.sqrt(max(0.0, 1.0 - u * u))
                dist = mr * (rng.random() ** (1.0 / 3.0))
                dx = dist * s * math.cos(theta)
                dy = dist * s * math.sin(theta)
                dz = dist * u
            out_pos.append((px + dx, py + dy, pz + dz))
            out_rad.append(radii[idx])
            if out_col is not None and colors is not None:
                out_col.append(colors[idx])
            if out_opa is not None and opacities is not None:
                out_opa.append(opacities[idx])
            if out_ids is not None and particle_ids is not None:
                out_ids.append(particle_ids[idx])
            if out_vel is not None and velocities is not None:
                out_vel.append(velocities[idx])

    return out_pos, out_rad, out_col, out_opa, out_ids, out_vel


def has_nonzero_velocity(velocities: list[tuple[float, float, float]] | None) -> bool:
    if not velocities:
        return False
    return any((vx * vx + vy * vy + vz * vz) > 1e-10 for vx, vy, vz in velocities)


def build_streak_curves(
    positions: list[tuple[float, float, float]],
    velocities: list[tuple[float, float, float]],
    radii: list[float],
    colors: list[tuple[float, float, float]] | None,
    opacities: list[float] | None,
    *,
    tail_size: float = 1.0,
    fps: float = 24.0,
    radius0: float | None = None,
    radius1: float | None = None,
) -> tuple[
    list[int],
    list[tuple[float, float, float]],
    list[float],
    list[tuple[float, float, float]] | None,
    list[float] | None,
]:
    """Build linear 2-vertex BasisCurves segments from ``P - vel * dt`` to ``P``."""
    dt = max(1e-4, float(tail_size)) / max(1.0, float(fps))
    counts: list[int] = []
    pts: list[tuple[float, float, float]] = []
    widths: list[float] = []
    vcols: list[tuple[float, float, float]] | None = [] if colors is not None else None
    vopas: list[float] | None = [] if opacities is not None else None

    for i, (px, py, pz) in enumerate(positions):
        vx, vy, vz = velocities[i]
        speed = math.sqrt(vx * vx + vy * vy + vz * vz)
        r_head = float(radius0) if radius0 is not None else radii[i]
        r_tail = float(radius1) if radius1 is not None else radii[i]
        if speed > 1e-6:
            tx, ty, tz = px - vx * dt, py - vy * dt, pz - vz * dt
        else:
            # Tiny degenerate-safe segment along +Y when a single particle is stationary.
            eps = max(1e-4, r_head * 0.5)
            tx, ty, tz = px, py - eps, pz
        counts.append(2)
        pts.append((tx, ty, tz))
        pts.append((px, py, pz))
        widths.append(2.0 * max(1e-5, r_tail))
        widths.append(2.0 * max(1e-5, r_head))
        if vcols is not None and colors is not None:
            vcols.append(colors[i])
            vcols.append(colors[i])
        if vopas is not None and opacities is not None:
            vopas.append(opacities[i])
            vopas.append(opacities[i])
    return counts, pts, widths, vcols, vopas


def build_sprite_quads(
    positions: list[tuple[float, float, float]],
    scale_x: list[float],
    scale_y: list[float],
    twists: list[float] | None,
    colors: list[tuple[float, float, float]] | None,
    opacities: list[float] | None,
    *,
    cam_right: tuple[float, float, float] = (1.0, 0.0, 0.0),
    cam_up: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> tuple[
    list[tuple[float, float, float]],
    list[int],
    list[int],
    list[tuple[float, float]],
    list[tuple[float, float, float]] | None,
    list[float] | None,
]:
    """Build camera-facing quad mesh arrays for Maya ``sprites`` particles."""
    rx, ry, rz = cam_right
    ux, uy, uz = cam_up
    pts: list[tuple[float, float, float]] = []
    face_counts: list[int] = []
    face_indices: list[int] = []
    uvs: list[tuple[float, float]] = []
    vcols: list[tuple[float, float, float]] | None = [] if colors is not None else None
    vopas: list[float] | None = [] if opacities is not None else None

    for i, (px, py, pz) in enumerate(positions):
        hx = 0.5 * max(1e-5, float(scale_x[i]))
        hy = 0.5 * max(1e-5, float(scale_y[i]))
        ang = math.radians(float(twists[i])) if twists is not None else 0.0
        ca, sa = math.cos(ang), math.sin(ang)
        # Rotated right & up vectors in camera plane.
        rrx = (ca * rx + sa * ux) * hx
        rry = (ca * ry + sa * uy) * hx
        rrz = (ca * rz + sa * uz) * hx
        uux = (-sa * rx + ca * ux) * hy
        uuy = (-sa * ry + ca * uy) * hy
        uuz = (-sa * rz + ca * uz) * hy

        base = len(pts)
        pts.append((px - rrx - uux, py - rry - uuy, pz - rrz - uuz))  # bottom-left (0, 0)
        pts.append((px + rrx - uux, py + rry - uuy, pz + rrz - uuz))  # bottom-right (1, 0)
        pts.append((px + rrx + uux, py + rry + uuy, pz + rrz + uuz))  # top-right (1, 1)
        pts.append((px - rrx + uux, py - rry + uuy, pz - rrz + uuz))  # top-left (0, 1)
        face_counts.append(4)
        face_indices.extend((base, base + 1, base + 2, base + 3))
        uvs.extend(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
        if vcols is not None and colors is not None:
            vcols.extend((colors[i],) * 4)
        if vopas is not None and opacities is not None:
            vopas.extend((opacities[i],) * 4)

    return pts, face_counts, face_indices, uvs, vcols, vopas


# ---------------------------------------------------------------------------
# Maya particle readers
# ---------------------------------------------------------------------------

def _safe_attr(cmds, node: str, attr: str, default=None):
    try:
        if cmds.attributeQuery(attr, node=node, exists=True):
            return cmds.getAttr(f"{node}.{attr}")
    except Exception:
        pass
    return default


def _read_vector_pp(cmds, shape: str, attr: str, count: int) -> list[tuple[float, float, float]] | None:
    if not cmds.attributeQuery(attr, node=shape, exists=True):
        return None
    try:
        raw = cmds.getParticleAttr(shape, at=attr, array=True) or []
    except Exception:
        return None
    if len(raw) == count * 3:
        return [(float(raw[3 * i]), float(raw[3 * i + 1]), float(raw[3 * i + 2])) for i in range(count)]
    return None


def _read_scalar_pp(cmds, shape: str, attr: str, count: int) -> list[float] | None:
    if not cmds.attributeQuery(attr, node=shape, exists=True):
        return None
    try:
        raw = cmds.getParticleAttr(shape, at=attr, array=True) or []
    except Exception:
        return None
    if len(raw) == count:
        return [float(v) for v in raw]
    return None


def read_particle_data(cmds, shape: str) -> ParticleData | None:
    """Read evaluated per-particle arrays and render-type settings from a Maya particle/nParticle shape."""
    try:
        count = int(cmds.particle(shape, query=True, count=True) or 0)
    except Exception:
        count = 0
    rt_idx = int(_safe_attr(cmds, shape, "particleRenderType", 3) or 0)
    render_type = RENDER_TYPE_NAMES.get(rt_idx, "points")
    if count <= 0:
        return ParticleData(render_type=render_type, positions=[])

    positions = _read_vector_pp(cmds, shape, "worldPosition", count)
    if positions is None:
        positions = _read_vector_pp(cmds, shape, "position", count)
    if not positions:
        return ParticleData(render_type=render_type, positions=[])

    velocities = _read_vector_pp(cmds, shape, "worldVelocity", count)
    if velocities is None:
        velocities = _read_vector_pp(cmds, shape, "velocity", count)

    radius_pp = _read_scalar_pp(cmds, shape, "radiusPP", count)
    is_nparticle = False
    try:
        is_nparticle = cmds.nodeType(shape) == "nParticle"
    except Exception:
        pass
    if render_type in _POINTS_FAMILY_TYPES:
        # MtoA 5.6 points-family rule: radius = pointSize * 0.01 (0.01 without pointSize); ignores radius.
        point_size = _safe_attr(cmds, shape, "pointSize", None)
        scalar_r = float(point_size) * 0.01 if (point_size is not None and float(point_size) > 0.0) else 0.01
    elif render_type in ("spheres", "tube"):
        default_r = 0.2 if is_nparticle else 0.5
        scalar_r = _safe_attr(cmds, shape, "radius", None)
        if scalar_r is None:
            scalar_r = default_r
    elif render_type == "sprites":
        scalar_r = 0.5
    else:
        default_r = DEFAULT_RADII.get(render_type, 0.01)
        scalar_r = _safe_attr(cmds, shape, "radius", None)
        if scalar_r is None:
            scalar_r = default_r
    mult = _safe_attr(cmds, shape, "aiRadiusMultiplier", 1.0)
    min_r = _safe_attr(cmds, shape, "aiMinParticleRadius", 0.0)
    max_r = _safe_attr(cmds, shape, "aiMaxParticleRadius", 0.0)
    radii = effective_radii(
        count,
        radius_pp=radius_pp,
        scalar_radius=float(scalar_r),
        multiplier=float(mult if mult is not None else 1.0),
        min_radius=float(min_r or 0.0),
        max_radius=float(max_r or 0.0),
    )

    colors = _read_vector_pp(cmds, shape, "rgbPP", count)
    opacities = _read_scalar_pp(cmds, shape, "opacityPP", count)
    if opacities is None:
        scalar_op = _safe_attr(cmds, shape, "opacity", None)
        if scalar_op is not None and abs(float(scalar_op) - 1.0) > 1e-6:
            opacities = [float(scalar_op)] * count
    particle_ids = _read_scalar_pp(cmds, shape, "particleId", count)

    multi_count = int(_safe_attr(cmds, shape, "multiCount", 1) or 1)
    multi_radius = float(_safe_attr(cmds, shape, "multiRadius", 0.3) or 0.3)
    tail_size = float(_safe_attr(cmds, shape, "tailSize", 1.0) or 1.0)
    radius0 = _safe_attr(cmds, shape, "radius0", None)
    radius1 = _safe_attr(cmds, shape, "radius1", None)

    sprite_sx = _read_scalar_pp(cmds, shape, "spriteScaleXPP", count)
    if sprite_sx is None:
        sx_val = _safe_attr(cmds, shape, "spriteScaleX", None)
        sprite_sx = [float(sx_val) if sx_val is not None else 2.0 * r for r in radii]
    sprite_sy = _read_scalar_pp(cmds, shape, "spriteScaleYPP", count)
    if sprite_sy is None:
        sy_val = _safe_attr(cmds, shape, "spriteScaleY", None)
        sprite_sy = [float(sy_val) if sy_val is not None else 2.0 * r for r in radii]
    sprite_twist = _read_scalar_pp(cmds, shape, "spriteTwistPP", count)
    if sprite_twist is None:
        tw_val = _safe_attr(cmds, shape, "spriteTwist", 0.0) or 0.0
        sprite_twist = [float(tw_val)] * count

    return ParticleData(
        render_type=render_type,
        positions=positions,
        velocities=velocities,
        radii=radii,
        colors=colors,
        opacities=opacities,
        particle_ids=particle_ids,
        multi_count=multi_count,
        multi_radius=multi_radius,
        tail_size=tail_size,
        radius0=float(radius0) if radius0 is not None else None,
        radius1=float(radius1) if radius1 is not None else None,
        sprite_scale_x=sprite_sx,
        sprite_scale_y=sprite_sy,
        sprite_twist=sprite_twist,
    )


# ---------------------------------------------------------------------------
# USD authoring
# ---------------------------------------------------------------------------

def _camera_basis(stage, camera_path: str | None) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return world-space (right, up) unit vectors for the active USD camera."""
    if not camera_path:
        return (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    from pxr import UsdGeom

    cam_prim = stage.GetPrimAtPath(camera_path)
    if not cam_prim:
        return (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    mat = UsdGeom.Xformable(cam_prim).ComputeLocalToWorldTransform(0.0)
    right = mat.GetRow3(0).GetNormalized()
    up = mat.GetRow3(1).GetNormalized()
    return (float(right[0]), float(right[1]), float(right[2])), (float(up[0]), float(up[1]), float(up[2]))


def _clear_gprim_attrs(prim) -> None:
    for attr_name in (
        "points", "widths", "extent", "faceVertexCounts", "faceVertexIndices",
        "curveVertexCounts", "type", "wrap", "subdivisionScheme",
        "primvars:displayColor", "primvars:displayOpacity",
        "primvars:rgbPP", "primvars:opacityPP", "primvars:particleId", "primvars:st",
    ):
        if prim.HasProperty(attr_name):
            prim.RemoveProperty(attr_name)


def _author_common_primvars(prim, colors, opacities, particle_ids=None, interp=None) -> None:
    from pxr import Gf, Sdf, UsdGeom, Vt

    api = UsdGeom.PrimvarsAPI(prim)
    token = interp or UsdGeom.Tokens.vertex
    if colors:
        arr = Vt.Vec3fArray([Gf.Vec3f(*c) for c in colors])
        api.CreatePrimvar("rgbPP", Sdf.ValueTypeNames.Color3fArray, token).Set(arr)
        api.CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, token).Set(arr)
    if opacities:
        arr = Vt.FloatArray([float(o) for o in opacities])
        api.CreatePrimvar("opacityPP", Sdf.ValueTypeNames.FloatArray, token).Set(arr)
        api.CreatePrimvar("displayOpacity", Sdf.ValueTypeNames.FloatArray, token).Set(arr)
    if particle_ids:
        api.CreatePrimvar("particleId", Sdf.ValueTypeNames.FloatArray, token).Set(
            Vt.FloatArray([float(p) for p in particle_ids])
        )


def _compute_extent(pts: list[tuple[float, float, float]]):
    from pxr import Gf, Vt

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    return Vt.Vec3fArray([Gf.Vec3f(min(xs), min(ys), min(zs)), Gf.Vec3f(max(xs), max(ys), max(zs))])


def _author_points_prim(prim, positions, radii, colors, opacities, particle_ids) -> None:
    from pxr import Gf, UsdGeom, Vt

    prim.SetTypeName("Points")
    pts_schema = UsdGeom.Points(prim)
    pts_schema.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in positions]))
    widths = [2.0 * max(1e-5, float(r)) for r in radii]
    if len(set(round(w, 6) for w in widths)) == 1:
        pts_schema.CreateWidthsAttr(Vt.FloatArray([widths[0]]))
        pts_schema.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    else:
        pts_schema.CreateWidthsAttr(Vt.FloatArray(widths))
        pts_schema.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
    pts_schema.CreateExtentAttr(_compute_extent(positions))
    _author_common_primvars(prim, colors, opacities, particle_ids, UsdGeom.Tokens.vertex)


def _author_curves_prim(prim, counts, points, widths, colors, opacities) -> None:
    from pxr import Gf, UsdGeom, Vt

    prim.SetTypeName("BasisCurves")
    curves = UsdGeom.BasisCurves(prim)
    curves.CreateTypeAttr(UsdGeom.Tokens.linear)
    curves.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
    curves.CreateCurveVertexCountsAttr(Vt.IntArray(counts))
    curves.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in points]))
    curves.CreateWidthsAttr(Vt.FloatArray(widths))
    curves.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
    curves.CreateExtentAttr(_compute_extent(points))
    _author_common_primvars(prim, colors, opacities, None, UsdGeom.Tokens.vertex)


def _author_sprite_mesh_prim(prim, pts, face_counts, face_indices, uvs, colors, opacities) -> None:
    from pxr import Gf, Sdf, UsdGeom, Vt

    prim.SetTypeName("Mesh")
    mesh = UsdGeom.Mesh(prim)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(face_counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(face_indices))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr(_compute_extent(pts))
    api = UsdGeom.PrimvarsAPI(prim)
    api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(
        Vt.Vec2fArray([Gf.Vec2f(*uv) for uv in uvs])
    )
    _author_common_primvars(prim, colors, opacities, None, UsdGeom.Tokens.vertex)


def _visible_particle_shapes(cmds) -> list[str]:
    registered = set(cmds.allNodeTypes() or [])
    kinds = [k for k in ("nParticle", "particle") if k in registered]
    if not kinds:
        return []
    shapes = cmds.ls(type=kinds, long=True, allPaths=True, noIntermediate=True) or []
    if not shapes:
        return []
    if getattr(cmds, "__name__", "") == "maya.cmds":
        import cycles_render

        return cycles_render._visible_scene_paths(shapes)
    return sorted(set(shapes))


def author_particle_shapes(
    cmds,
    stage,
    *,
    camera_path: str | None = None,
    fps: float = 24.0,
) -> list[str]:
    """Populate USD prims for all visible Maya ``nParticle`` and ``particle`` shapes.

    Returns diagnostic warnings for unsupported or approximated render types.
    """
    from pxr import UsdGeom

    import cycles_render

    shapes = _visible_particle_shapes(cmds)
    if not shapes:
        return []

    warnings: list[str] = []
    cam_right, cam_up = _camera_basis(stage, camera_path)

    for shape in shapes:
        data = read_particle_data(cmds, shape)
        if data is None:
            continue
        usd_path = cycles_render._usd_path_of(cmds, shape)
        prim = stage.GetPrimAtPath(usd_path)
        if not prim:
            prim = UsdGeom.Points.Define(stage, usd_path).GetPrim()

        if data.render_type == "numeric":
            UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            warnings.append(f"{shape}: particleRenderType 'numeric' is a viewport diagnostic display only and is not rendered")
            continue

        if not data.positions:
            UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            continue

        _clear_gprim_attrs(prim)
        # Particle worldPosition is already in world space: reset inherited xforms.
        UsdGeom.Xformable(prim).SetResetXformStack(True)

        positions = data.positions
        radii = data.radii or [DEFAULT_RADII.get(data.render_type, 0.05)] * len(positions)
        colors = data.colors
        opacities = data.opacities
        particle_ids = data.particle_ids
        velocities = data.velocities

        if data.render_type in ("multiPoint", "multiStreak"):
            positions, radii, colors, opacities, particle_ids, velocities = expand_multipoints(
                positions, radii, colors, opacities, particle_ids,
                multi_count=data.multi_count,
                multi_radius=data.multi_radius,
                velocities=velocities,
            )

        if data.render_type == "sprites":
            sx = data.sprite_scale_x or [2.0 * r for r in radii]
            sy = data.sprite_scale_y or [2.0 * r for r in radii]
            pts, fvc, fvi, uvs, vcols, vopas = build_sprite_quads(
                positions, sx, sy, data.sprite_twist, colors, opacities,
                cam_right=cam_right, cam_up=cam_up,
            )
            _author_sprite_mesh_prim(prim, pts, fvc, fvi, uvs, vcols, vopas)
        elif data.render_type in ("streak", "multiStreak", "tube") and has_nonzero_velocity(velocities):
            r0 = data.radius0 if data.render_type == "tube" else None
            r1 = data.radius1 if data.render_type == "tube" else None
            counts, pts, widths, vcols, vopas = build_streak_curves(
                positions, velocities, radii, colors, opacities,
                tail_size=data.tail_size, fps=fps, radius0=r0, radius1=r1,
            )
            _author_curves_prim(prim, counts, pts, widths, vcols, vopas)
        else:
            if data.render_type == "blobbySurface":
                warnings.append(
                    f"{shape}: particleRenderType 'blobbySurface' is approximated as Cycles sphere points "
                    "(implicit metaball blending is not available)"
                )
            elif data.render_type == "cloud":
                warnings.append(
                    f"{shape}: particleRenderType 'cloud' is approximated as Cycles sphere points"
                )
            _author_points_prim(prim, positions, radii, colors, opacities, particle_ids)

    return warnings
