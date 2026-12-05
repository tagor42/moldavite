"""Subdivision boundary rules, UV interpolation rules, holes and valence-2 creases in Cycles vs Arnold (mayapy).

Scene: an orthographic 5x6 grid of meshes under a front camera (100 px per world unit):
- Row 0 (cols 0..3): UV-mapped 3x3 plane with high-contrast checker and a bowed interior UV seam,
  subdivided with MtoA Catmull-Clark (aiSubdivType=1, aiSubdivIterations=2) for each
  aiSubdivUvSmoothing mode (pin_corners, pin_borders, linear, smooth);
  cols 4..5: same UV-mapped plane under smooth preview (aiSubdivType=0, displaySmoothMesh=2,
  smoothLevel=2) with osdFvarBoundary=0 (None -> all) and 3 (Maya Catmull-Clark -> boundaries).
- Row 1 (cols 0..3): UV-mapped 2x2x2 cube (rotated so 3 faces and an interior front-face UV seam
  are visible) with the same checker, aiSubdivType=1, aiSubdivIterations=2, for each
  aiSubdivUvSmoothing mode (pin_corners, pin_borders, linear, smooth);
  cols 4..5: UV-mapped plane under smooth preview with osdFvarBoundary=1 (Preserve Edges and Corners
  -> cornersPlus1) and 2 (Preserve Edges -> none).
- Row 2 (cols 0..1, 3..4): 3x3 open plane with each Maya 2027 osdVertBoundary value (1 edgeAndCorner,
  2 edgeOnly), first under smooth preview (cols 0..1), then under aiSubdivType=1 catclark (cols 3..4).
- Row 3 (cols 0..5):
  - Hole_Smooth: 3x3 plane with polyHole on the middle face, smooth preview level 2 (MtoA does not
    export holes — a known Arnold difference that Moldavite must not copy);
  - Hole_Arnold: 3x3 plane with polyHole on the middle face, aiSubdivType=1 catclark level 2;
  - Hole_Arnold_Linear: 3x3 plane with polyHole on the middle face, aiSubdivType=2 linear level 2;
  - Hole_Poly: 3x3 plane with polyHole on the middle face, unsubdivided polygon control;
  - Valence2_Smooth: 2x2 open plane, osdVertBoundary=2 (edgeOnly), all outer boundary edges creased
    (sharpness 2.0), smooth preview level 2;
  - Valence2_Arnold: same creased 2x2 open plane with aiSubdivType=1 catclark level 2.
- Row 4 (cols 0..4):
  - UVJunction_pin_corners: 4x4 plane with a three-island UV junction at the centre where a 2-quad
    bottom island meets two top islands (UV valence 3 in the bottom island with a sharp UV V-kink
    at the junction), aiSubdivType=1 catclark level 2, aiSubdivUvSmoothing=0 (pin_corners), to check
    cornersPlus1 vs cornersOnly against kick;
  - Hole_All, Hole_All_Linear: 2x2 plane with all 4 faces marked as holes (catclark and linear);
  - Hole_Disconnected, Hole_Disconnected_Linear: single mesh with a visible quad beside a
    disconnected holed triangle (catclark and linear).

Measured per tile on both engines:
- silhouette area from alpha;
- checker Pearson correlation (24x24 interior luminance grid) and normalized seam-strip mean error
  for UV-mapped meshes;
- hole alpha for holed meshes.

  mayapy tests/verify_cycles_subdivision_rules.py [--keep DIR]
  SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_subdivision_rules.py [--keep DIR]

Skips (exit 0) without the Cycles driver. Refresh mode also skips without MtoA or kick.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tests"))

import arnold_reference  # noqa: E402
from verify_cycles_displacement import KICK, _file, _grey, _set_arnold_attr  # noqa: E402
from verify_cycles_final_frame import read  # noqa: E402

TEST = Path(__file__).stem
W, H = 1150, 930
ORTHO_WIDTH = 11.5  # 100 px per world unit (horizontal fit)
PPU = W / ORTHO_WIDTH
SPP = 16
PITCH = 1.8
TILE_HALF = 75  # 150x150 tile around each mesh centre (180 px pitch)
GRID = 24
HOLE_HALF = 8  # 16x16 px sample box inside the ~40x40 px middle face hole

UV_MODES = (
    ("pin_corners", 0, "cornersPlus1"),
    ("pin_borders", 1, "boundaries"),
    ("linear", 2, "all"),
    ("smooth", 3, "none"),
)
# Maya 2027's osdVertBoundary enum has only 1 "Sharp edges and corners" and 2 "Sharp edges" (no 0).
VERT_BOUNDARY_MODES = (
    ("edgeAndCorner", 1, "edgeAndCorner"),
    ("edgeOnly", 2, "edgeOnly"),
)


def _specs() -> list[dict]:
    specs = []
    # Row 0 cols 0..3: UV-mapped plane under MtoA catclark for all 4 aiSubdivUvSmoothing modes.
    for col, (tag, mode, usd_fvar) in enumerate(UV_MODES):
        specs.append({
            "name": f"UVPlane_{tag}", "row": 0, "col": col, "geom": "uv_plane",
            "mode": "arnold_catclark", "level": 2, "ai_uv": mode, "vert_boundary": 1,
            "expected_boundary": "edgeAndCorner", "expected_fvar": usd_fvar,
            "measure_uv": True, "seam_x_offset": -0.2,
        })
    # Row 0 cols 4..5 & Row 1 cols 4..5: UV-mapped plane under smooth preview for osdFvarBoundary 0..3.
    for (row, col, tag, fvar_val, usd_fvar) in (
        # Maya 2027 labels: 0 None, 1 Preserve Edges and Corners, 2 Preserve Edges, 3 Maya Catmull-Clark.
        (0, 4, "mayaNone", 0, "all"),
        (0, 5, "mayaCatmullClark", 3, "boundaries"),
        (1, 4, "edgesAndCorners", 1, "cornersPlus1"),
        (1, 5, "edges", 2, "none"),
    ):
        specs.append({
            "name": f"SmoothUV_{tag}", "row": row, "col": col, "geom": "uv_plane",
            "mode": "smooth_preview", "level": 2, "osd_fvar": fvar_val, "vert_boundary": 1,
            "expected_boundary": "edgeAndCorner", "expected_fvar": usd_fvar,
            "measure_uv": True, "seam_x_offset": -0.2,
        })
    # Row 1 cols 0..3: UV-mapped cube under MtoA catclark for all 4 aiSubdivUvSmoothing modes.
    for col, (tag, mode, usd_fvar) in enumerate(UV_MODES):
        specs.append({
            "name": f"UVCube_{tag}", "row": 1, "col": col, "geom": "uv_cube",
            "mode": "arnold_catclark", "level": 2, "ai_uv": mode, "vert_boundary": 1,
            "expected_boundary": "edgeAndCorner", "expected_fvar": usd_fvar,
            "measure_uv": True, "seam_x_offset": 0.0,
        })
    # Row 2 cols 0..2: open plane under smooth preview for each osdVertBoundary value.
    for col, (tag, vb, usd_vb) in enumerate(VERT_BOUNDARY_MODES):
        specs.append({
            "name": f"Bound_Smooth_{tag}", "row": 2, "col": col, "geom": "open_plane",
            "mode": "smooth_preview", "level": 2, "vert_boundary": vb, "osd_fvar": 1,
            "expected_boundary": usd_vb, "expected_fvar": "cornersPlus1",
        })
    # Row 2 cols 3..5: open plane under MtoA catclark for each osdVertBoundary value.
    for offset, (tag, vb, _usd_vb) in enumerate(VERT_BOUNDARY_MODES):
        specs.append({
            "name": f"Bound_Arnold_{tag}", "row": 2, "col": 3 + offset, "geom": "open_plane",
            "mode": "arnold_catclark", "level": 2, "vert_boundary": vb, "ai_uv": 0,
            "expected_boundary": "edgeAndCorner", "expected_fvar": "cornersPlus1",
        })
    # Row 3 cols 0..3: holed 3x3 planes.
    specs.extend([
        {
            "name": "Hole_Smooth", "row": 3, "col": 0, "geom": "holed_plane",
            "mode": "smooth_preview", "level": 2, "vert_boundary": 1, "osd_fvar": 1,
            "expected_boundary": "edgeAndCorner", "expected_fvar": "cornersPlus1",
            "measure_hole": True, "known_arnold_fill": True, "expected_holes": [4],
        },
        {
            "name": "Hole_Arnold", "row": 3, "col": 1, "geom": "holed_plane",
            "mode": "arnold_catclark", "level": 2, "vert_boundary": 1, "ai_uv": 0,
            "expected_boundary": "edgeAndCorner", "expected_fvar": "cornersPlus1",
            "measure_hole": True, "expected_holes": [4],
        },
        {
            "name": "Hole_Arnold_Linear", "row": 3, "col": 2, "geom": "holed_plane",
            "mode": "arnold_linear", "level": 2, "vert_boundary": 1, "ai_uv": 0,
            "measure_hole": True, "expected_holes": [4],
        },
        {
            "name": "Hole_Poly", "row": 3, "col": 3, "geom": "holed_plane",
            "mode": "poly", "level": 0, "vert_boundary": 1,
            "measure_hole": True, "expected_holes": [4],
        },
        # Row 3 cols 4..5: creased open 2x2 planes for the valence-2 rule.
        {
            "name": "Valence2_Smooth", "row": 3, "col": 4, "geom": "creased_plane",
            "mode": "smooth_preview", "level": 2, "vert_boundary": 2, "osd_fvar": 1,
            "expected_boundary": "edgeOnly", "expected_fvar": "cornersPlus1",
        },
        {
            "name": "Valence2_Arnold", "row": 3, "col": 5, "geom": "creased_plane",
            "mode": "arnold_catclark", "level": 2, "vert_boundary": 2, "ai_uv": 0,
            "expected_boundary": "edgeAndCorner", "expected_fvar": "cornersPlus1",
        },
        # Row 4 col 0: three-island UV junction (checks cornersPlus1 vs cornersOnly for pin_corners).
        {
            "name": "UVJunction_pin_corners", "row": 4, "col": 0, "geom": "uv_junction_plane",
            "mode": "arnold_catclark", "level": 2, "ai_uv": 0, "vert_boundary": 1,
            "expected_boundary": "edgeAndCorner", "expected_fvar": "cornersPlus1",
            "measure_uv": True, "seam_x_offset": 0.0,
        },
        # Row 4 cols 1..2: all-hole planes (catclark & linear) — zero emitted patches, finite bounds.
        {
            "name": "Hole_All", "row": 4, "col": 1, "geom": "all_hole_plane",
            "mode": "arnold_catclark", "level": 2, "vert_boundary": 1, "ai_uv": 0,
            "expected_boundary": "edgeAndCorner", "expected_fvar": "cornersPlus1",
            "measure_hole": True, "all_hole": True, "expected_holes": [0, 1, 2, 3],
        },
        {
            "name": "Hole_All_Linear", "row": 4, "col": 2, "geom": "all_hole_plane",
            "mode": "arnold_linear", "level": 2, "vert_boundary": 1, "ai_uv": 0,
            "measure_hole": True, "all_hole": True, "expected_holes": [0, 1, 2, 3],
        },
        # Row 4 cols 3..4: visible quad beside a disconnected holed triangle (catclark & linear).
        {
            "name": "Hole_Disconnected", "row": 4, "col": 3, "geom": "disconnected_holed",
            "mode": "arnold_catclark", "level": 2, "vert_boundary": 1, "ai_uv": 0,
            "expected_boundary": "edgeAndCorner", "expected_fvar": "cornersPlus1",
            "measure_hole": True, "hole_x_offset": 0.35, "disconnected_hole": True,
            "expected_holes": [1],
        },
        {
            "name": "Hole_Disconnected_Linear", "row": 4, "col": 4, "geom": "disconnected_holed",
            "mode": "arnold_linear", "level": 2, "vert_boundary": 1, "ai_uv": 0,
            "measure_hole": True, "hole_x_offset": 0.35, "disconnected_hole": True,
            "expected_holes": [1],
        },
    ])
    return specs


SPECS = _specs()


def _world_xy(row: int, col: int) -> tuple[float, float]:
    return (col - 2.5) * PITCH, (2.0 - row) * PITCH


def _checker_material(cmds, oiiotool: str, root: Path) -> str:
    tex = root / "checker.png"
    subprocess.run(
        [
            oiiotool,
            "--pattern", "checker:width=16:height=16:color1=0.95,0.95,0.95:color2=0.05,0.05,0.05",
            "256x256", "3", "-d", "uint8", "-o", str(tex),
        ],
        check=True,
        capture_output=True,
    )
    lam = cmds.shadingNode("lambert", asShader=True, name="SubdivRuleCheckerMtl")
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="SubdivRuleCheckerMtlSG")
    cmds.connectAttr(f"{lam}.outColor", f"{sg}.surfaceShader")
    cmds.setAttr(f"{lam}.diffuse", 1.0)
    file_node = _file(cmds, "SubdivRuleCheckerFile", tex)  # _file already connects <name>Place
    cmds.connectAttr(f"{file_node}.outColor", f"{lam}.color", force=True)
    return sg


def _set_plane_seam_uvs(shape: str) -> None:
    """Author a 2-shell UV map on a 3x3 XY plane (width=height=1.2) with a bowed interior vertical seam
    at x = -0.2 and bowed outer boundaries so pin_corners, pin_borders, linear and smooth all differ."""
    import maya.api.OpenMaya as om2

    sel = om2.MSelectionList()
    sel.add(shape)
    fn = om2.MFnMesh(sel.getDagPath(0))
    pts = fn.getPoints(om2.MSpace.kObject)
    counts, indices = fn.getVertices()

    uv_map: dict[tuple[int, float, float], int] = {}
    u_list: list[float] = []
    v_list: list[float] = []
    uv_ids: list[int] = []
    offset = 0
    for c in counts:
        verts = [int(indices[offset + i]) for i in range(c)]
        offset += c
        cx = sum(pts[v].x for v in verts) / c
        shell = 0 if cx < -0.15 else 1
        for v in verts:
            x, y = float(pts[v].x), float(pts[v].y)
            ty = (y + 0.6) / 1.2
            if shell == 0:
                tx = (x + 0.6) / 0.4
                u = 0.04 + 0.36 * tx - 0.09 * (tx * tx) * math.sin(math.pi * ty)
                v_coord = 0.04 + 0.92 * ty + 0.06 * math.sin(math.pi * tx) * (ty - 0.5)
            else:
                tx = (x + 0.2) / 0.8
                u = 0.56 + 0.40 * tx + 0.09 * ((1.0 - tx) ** 2) * math.sin(math.pi * ty)
                v_coord = 0.04 + 0.92 * ty - 0.08 * math.sin(math.pi * tx) * (ty - 0.5)
            key = (shell, round(u, 6), round(v_coord, 6))
            uid = uv_map.get(key)
            if uid is None:
                uid = len(u_list)
                uv_map[key] = uid
                u_list.append(u)
                v_list.append(v_coord)
            uv_ids.append(uid)

    fn.clearUVs()
    fn.setUVs(u_list, v_list)
    fn.assignUVs([int(c) for c in counts], uv_ids)


def _set_three_island_junction_uvs(shape: str) -> None:
    """Author a 3-island UV map on a 4x4 XY plane (width=height=1.2) meeting at the centre vertex
    (0, 0). Shell 0 spans the bottom half (UV valence 3 at (0, 0), with a sharp V-kink upward in v
    at (0, 0)); shells 1 and 2 occupy the top-left and top-right quadrants (UV valence 2 at (0, 0)).
    Under cornersPlus1 the 3-way junction pins Shell 0's peak (v=0.56); under cornersOnly it rounds
    off to v=0.50."""
    import maya.api.OpenMaya as om2

    sel = om2.MSelectionList()
    sel.add(shape)
    fn = om2.MFnMesh(sel.getDagPath(0))
    pts = fn.getPoints(om2.MSpace.kObject)
    counts, indices = fn.getVertices()

    uv_map: dict[tuple[int, float, float], int] = {}
    u_list: list[float] = []
    v_list: list[float] = []
    uv_ids: list[int] = []
    offset = 0
    for c in counts:
        verts = [int(indices[offset + i]) for i in range(c)]
        offset += c
        cx = sum(pts[v].x for v in verts) / c
        cy = sum(pts[v].y for v in verts) / c
        if cy < 0.0:
            shell = 0
        elif cx < 0.0:
            shell = 1
        else:
            shell = 2
        for v in verts:
            x, y = float(pts[v].x), float(pts[v].y)
            if shell == 0:
                tx = (x + 0.6) / 1.2
                ty = (y + 0.6) / 0.6
                u = 0.05 + 0.90 * tx
                v_coord = 0.04 + 0.34 * ty
                if abs(x) < 1e-4 and abs(y) < 1e-4:
                    v_coord += 0.18
            elif shell == 1:
                tx = (x + 0.6) / 0.6
                ty = y / 0.6
                u = 0.04 + 0.42 * tx
                v_coord = 0.60 + 0.36 * ty
            else:
                tx = x / 0.6
                ty = y / 0.6
                u = 0.54 + 0.42 * tx
                v_coord = 0.60 + 0.36 * ty
            key = (shell, round(u, 6), round(v_coord, 6))
            uid = uv_map.get(key)
            if uid is None:
                uid = len(u_list)
                uv_map[key] = uid
                u_list.append(u)
                v_list.append(v_coord)
            uv_ids.append(uid)

    fn.clearUVs()
    fn.setUVs(u_list, v_list)
    fn.assignUVs([int(c) for c in counts], uv_ids)


def _create_disconnected_holed_mesh(cmds, name: str) -> tuple[str, str]:
    """Create a single mesh with a visible quad on the left and a disconnected holed triangle on
    the right (7 vertices, 2 faces, face 1 marked as a hole)."""
    import maya.api.OpenMaya as om2

    xform = cmds.createNode("transform", name=name)
    sel = om2.MSelectionList()
    sel.add(xform)
    parent_obj = sel.getDependNode(0)

    pts = [
        om2.MPoint(-0.55, -0.45, 0.0),
        om2.MPoint(0.15, -0.45, 0.0),
        om2.MPoint(0.15, 0.45, 0.0),
        om2.MPoint(-0.55, 0.45, 0.0),
        om2.MPoint(0.25, -0.35, 0.0),
        om2.MPoint(0.55, 0.0, 0.0),
        om2.MPoint(0.25, 0.35, 0.0),
    ]
    fn = om2.MFnMesh()
    fn.create(pts, [4, 3], [0, 1, 2, 3, 4, 5, 6], parent=parent_obj)
    shape = cmds.listRelatives(xform, shapes=True, fullPath=True)[0]
    cmds.polyHole(f"{xform}.f[1]", assignHole=True)
    return xform, shape


def _set_cube_seam_uvs(shape: str) -> None:
    """Author a multi-shell UV map on a 2x2x2 cube (size 1.0) with a bowed interior vertical seam
    splitting the +Z front face at x = 0 so all 4 UV smoothing modes differ visibly on the front face."""
    import maya.api.OpenMaya as om2

    sel = om2.MSelectionList()
    sel.add(shape)
    fn = om2.MFnMesh(sel.getDagPath(0))
    pts = fn.getPoints(om2.MSpace.kObject)
    counts, indices = fn.getVertices()

    uv_map: dict[tuple[str, float, float], int] = {}
    u_list: list[float] = []
    v_list: list[float] = []
    uv_ids: list[int] = []
    offset = 0
    for c in counts:
        verts = [int(indices[offset + i]) for i in range(c)]
        offset += c
        cx = sum(pts[v].x for v in verts) / c
        cy = sum(pts[v].y for v in verts) / c
        cz = sum(pts[v].z for v in verts) / c
        ax, ay, az = abs(cx), abs(cy), abs(cz)
        if az >= ax and az >= ay and cz > 0:
            shell = "+Z_L" if cx < 0.0 else "+Z_R"
        elif az >= ax and az >= ay:
            shell = "-Z"
        elif ax >= ay:
            shell = "+X" if cx > 0 else "-X"
        else:
            shell = "+Y" if cy > 0 else "-Y"
        for v in verts:
            x, y, z = float(pts[v].x), float(pts[v].y), float(pts[v].z)
            if shell == "+Z_L":
                tx = (x + 0.5) / 0.5
                ty = y + 0.5
                u = 0.04 + 0.38 * tx - 0.10 * (tx * tx) * math.sin(math.pi * ty)
                v_coord = 0.04 + 0.92 * ty + 0.06 * math.sin(math.pi * tx) * (ty - 0.5)
            elif shell == "+Z_R":
                tx = x / 0.5
                ty = y + 0.5
                u = 0.58 + 0.38 * tx + 0.10 * ((1.0 - tx) ** 2) * math.sin(math.pi * ty)
                v_coord = 0.04 + 0.92 * ty - 0.06 * math.sin(math.pi * tx) * (ty - 0.5)
            else:
                if shell in ("+X", "-X"):
                    tx, ty = z + 0.5, y + 0.5
                elif shell in ("+Y", "-Y"):
                    tx, ty = x + 0.5, z + 0.5
                else:
                    tx, ty = x + 0.5, y + 0.5
                u = 0.06 + 0.88 * tx + 0.06 * math.sin(math.pi * ty) * (tx - 0.5)
                v_coord = 0.06 + 0.88 * ty + 0.06 * math.sin(math.pi * tx) * (ty - 0.5)
            key = (shell, round(u, 6), round(v_coord, 6))
            uid = uv_map.get(key)
            if uid is None:
                uid = len(u_list)
                uv_map[key] = uid
                u_list.append(u)
                v_list.append(v_coord)
            uv_ids.append(uid)

    fn.clearUVs()
    fn.setUVs(u_list, v_list)
    fn.assignUVs([int(c) for c in counts], uv_ids)


def _center_face_index(shape: str) -> int:
    import maya.api.OpenMaya as om2

    sel = om2.MSelectionList()
    sel.add(shape)
    fn = om2.MFnMesh(sel.getDagPath(0))
    pts = fn.getPoints(om2.MSpace.kObject)
    counts, indices = fn.getVertices()
    best_face, best_dist = 0, float("inf")
    offset = 0
    for f, c in enumerate(counts):
        verts = [int(indices[offset + i]) for i in range(c)]
        offset += c
        cx = sum(pts[v].x for v in verts) / c
        cy = sum(pts[v].y for v in verts) / c
        dist = cx * cx + cy * cy
        if dist < best_dist:
            best_dist = dist
            best_face = f
    return best_face


def _boundary_edges(shape: str) -> list[int]:
    import maya.api.OpenMaya as om2

    sel = om2.MSelectionList()
    sel.add(shape)
    fn = om2.MFnMesh(sel.getDagPath(0))
    counts, indices = fn.getVertices()
    edge_count: dict[tuple[int, int], int] = {}
    offset = 0
    for c in counts:
        verts = [int(indices[offset + i]) for i in range(c)]
        offset += c
        for i in range(c):
            a, b = verts[i], verts[(i + 1) % c]
            key = (a, b) if a < b else (b, a)
            edge_count[key] = edge_count.get(key, 0) + 1
    out = []
    for eid in range(fn.numEdges):
        v0, v1 = fn.getEdgeVertices(eid)
        key = (v0, v1) if v0 < v1 else (v1, v0)
        if edge_count.get(key, 0) == 1:
            out.append(eid)
    return out


def build_scene(cmds, oiiotool: str, root: Path) -> str:
    checker_sg = _checker_material(cmds, oiiotool, root)
    grey_sg = _grey(cmds, "SubdivRuleGrey")
    enum_logged = False

    for spec in SPECS:
        name = spec["name"]
        geom = spec["geom"]
        if geom == "uv_plane":
            obj = cmds.polyPlane(name=name, width=1.2, height=1.2, subdivisionsX=3, subdivisionsY=3,
                                 axis=(0, 0, 1))[0]
            shape = cmds.listRelatives(obj, shapes=True, fullPath=True)[0]
            _set_plane_seam_uvs(shape)
            cmds.sets(obj, edit=True, forceElement=checker_sg)
        elif geom == "uv_cube":
            obj = cmds.polyCube(name=name, width=1.0, height=1.0, depth=1.0,
                                subdivisionsWidth=2, subdivisionsHeight=2, subdivisionsDepth=2)[0]
            shape = cmds.listRelatives(obj, shapes=True, fullPath=True)[0]
            _set_cube_seam_uvs(shape)
            cmds.rotate(-22, 32, 0, obj)
            cmds.sets(obj, edit=True, forceElement=checker_sg)
        elif geom == "open_plane":
            obj = cmds.polyPlane(name=name, width=1.2, height=1.2, subdivisionsX=3, subdivisionsY=3,
                                 axis=(0, 0, 1))[0]
            shape = cmds.listRelatives(obj, shapes=True, fullPath=True)[0]
            cmds.sets(obj, edit=True, forceElement=grey_sg)
        elif geom == "holed_plane":
            obj = cmds.polyPlane(name=name, width=1.2, height=1.2, subdivisionsX=3, subdivisionsY=3,
                                 axis=(0, 0, 1))[0]
            shape = cmds.listRelatives(obj, shapes=True, fullPath=True)[0]
            mid = _center_face_index(shape)
            assert mid == 4, (name, mid)
            cmds.polyHole(f"{obj}.f[{mid}]", assignHole=True)
            cmds.sets(obj, edit=True, forceElement=grey_sg)
        elif geom == "creased_plane":
            obj = cmds.polyPlane(name=name, width=1.2, height=1.2, subdivisionsX=2, subdivisionsY=2,
                                 axis=(0, 0, 1))[0]
            shape = cmds.listRelatives(obj, shapes=True, fullPath=True)[0]
            edges = [f"{obj}.e[{eid}]" for eid in _boundary_edges(shape)]
            assert len(edges) == 8, (name, len(edges))
            cmds.polyCrease(*edges, value=2.0)
            cmds.sets(obj, edit=True, forceElement=grey_sg)
        elif geom == "uv_junction_plane":
            obj = cmds.polyPlane(name=name, width=1.2, height=1.2, subdivisionsX=4, subdivisionsY=4,
                                 axis=(0, 0, 1))[0]
            shape = cmds.listRelatives(obj, shapes=True, fullPath=True)[0]
            _set_three_island_junction_uvs(shape)
            cmds.sets(obj, edit=True, forceElement=checker_sg)
        elif geom == "all_hole_plane":
            obj = cmds.polyPlane(name=name, width=1.2, height=1.2, subdivisionsX=2, subdivisionsY=2,
                                 axis=(0, 0, 1))[0]
            shape = cmds.listRelatives(obj, shapes=True, fullPath=True)[0]
            cmds.polyHole(f"{obj}.f[0:3]", assignHole=True)
            cmds.sets(obj, edit=True, forceElement=grey_sg)
        elif geom == "disconnected_holed":
            obj, shape = _create_disconnected_holed_mesh(cmds, name)
            cmds.sets(obj, edit=True, forceElement=grey_sg)
        else:
            raise ValueError(geom)

        if not enum_logged:
            enum_logged = True
            for attr in ("osdVertBoundary", "osdFvarBoundary"):
                if cmds.attributeQuery(attr, node=shape, exists=True):
                    print(f"Maya {attr} enum: {cmds.attributeQuery(attr, node=shape, listEnum=True)}")

        x, y = _world_xy(spec["row"], spec["col"])
        cmds.move(x, y, 0.0, obj)

        if cmds.attributeQuery("osdVertBoundary", node=shape, exists=True):
            cmds.setAttr(f"{shape}.osdVertBoundary", spec["vert_boundary"])
        if "osd_fvar" in spec and cmds.attributeQuery("osdFvarBoundary", node=shape, exists=True):
            cmds.setAttr(f"{shape}.osdFvarBoundary", spec["osd_fvar"])

        mode = spec["mode"]
        if mode == "arnold_catclark":
            _set_arnold_attr(cmds, shape, "aiSubdivType", 1, "long")  # catclark
            _set_arnold_attr(cmds, shape, "aiSubdivIterations", spec["level"], "long")
            _set_arnold_attr(cmds, shape, "aiSubdivUvSmoothing", spec.get("ai_uv", 0), "long")
        elif mode == "arnold_linear":
            _set_arnold_attr(cmds, shape, "aiSubdivType", 2, "long")  # linear
            _set_arnold_attr(cmds, shape, "aiSubdivIterations", spec["level"], "long")
            _set_arnold_attr(cmds, shape, "aiSubdivUvSmoothing", spec.get("ai_uv", 0), "long")
        elif mode == "smooth_preview":
            _set_arnold_attr(cmds, shape, "aiSubdivType", 0, "long")  # none
            cmds.setAttr(f"{shape}.displaySmoothMesh", 2)
            cmds.setAttr(f"{shape}.smoothLevel", spec["level"])
        else:
            _set_arnold_attr(cmds, shape, "aiSubdivType", 0, "long")
            cmds.setAttr(f"{shape}.displaySmoothMesh", 0)

    sun = cmds.directionalLight(name="Sun", intensity=2.0)
    cmds.rotate(-15, 15, 0, cmds.listRelatives(sun, parent=True)[0])
    cam, cam_shape = cmds.camera(name="SubdivRulesCam")
    cmds.move(0.0, 0.0, 20.0, cam)
    cmds.setAttr(f"{cam_shape}.orthographic", True)
    cmds.setAttr(f"{cam_shape}.orthographicWidth", ORTHO_WIDTH)
    cmds.setAttr(f"{cam_shape}.filmFit", 1)  # Horizontal: width = ORTHO_WIDTH exactly
    cmds.setAttr(f"{cam_shape}.farClipPlane", 1000.0)
    cmds.select(clear=True)
    return cam


def measure(rgb: np.ndarray, alpha: np.ndarray) -> dict:
    """Silhouette area, plus checker grid & seam strip for UV tiles and center alpha for holed tiles."""
    half_w = ORTHO_WIDTH / 2.0
    half_h = half_w * H / W
    luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    out = {}
    for spec in SPECS:
        wx, wy = _world_xy(spec["row"], spec["col"])
        cx = int(round((wx + half_w) * PPU))
        cy = int(round((half_h - wy) * PPU))
        x0, x1 = cx - TILE_HALF, cx + TILE_HALF
        y0, y1 = cy - TILE_HALF, cy + TILE_HALF
        tile_a = alpha[y0:y1, x0:x1]
        tile_l = luma[y0:y1, x0:x1]
        rec: dict = {"area": round(float(tile_a.sum()), 2)}

        if spec.get("measure_hole"):
            hole_cx = cx + int(round(spec.get("hole_x_offset", 0.0) * PPU))
            hole_half = 6 if spec.get("disconnected_hole") else HOLE_HALF
            box = alpha[cy - hole_half:cy + hole_half, hole_cx - hole_half:hole_cx + hole_half]
            rec["hole_alpha"] = round(float(box.mean()), 4)

        if spec.get("measure_uv"):
            ys = np.linspace(0, tile_a.shape[0], GRID + 1, dtype=int)
            xs = np.linspace(0, tile_a.shape[1], GRID + 1, dtype=int)
            grid = []
            for r in range(GRID):
                row_vals = []
                for c in range(GRID):
                    ca = tile_a[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
                    cl = tile_l[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
                    inside = ca > 0.95
                    row_vals.append(round(float(cl[inside].mean()), 5) if inside.mean() > 0.5 else None)
                grid.append(row_vals)
            rec["checker_grid"] = grid

            # Normalized vertical strip straddling the interior UV seam (16 rows x 5 cols).
            seam_cx = cx + int(round(spec.get("seam_x_offset", 0.0) * PPU))
            sy0, sy1 = cy - 48, cy + 48
            sx0, sx1 = seam_cx - 10, seam_cx + 10
            strip_a = alpha[sy0:sy1, sx0:sx1]
            strip_l = luma[sy0:sy1, sx0:sx1]
            inside_tile = tile_a > 0.95
            tile_mean = float(tile_l[inside_tile].mean()) if inside_tile.any() else 1.0
            norm = max(tile_mean, 1e-6)
            sys_edges = np.linspace(0, strip_a.shape[0], 17, dtype=int)
            sxs_edges = np.linspace(0, strip_a.shape[1], 6, dtype=int)
            strip = []
            for r in range(16):
                row_vals = []
                for c in range(5):
                    ca = strip_a[sys_edges[r]:sys_edges[r + 1], sxs_edges[c]:sxs_edges[c + 1]]
                    cl = strip_l[sys_edges[r]:sys_edges[r + 1], sxs_edges[c]:sxs_edges[c + 1]]
                    inside = ca > 0.95
                    row_vals.append(round(float(cl[inside].mean() / norm), 5) if inside.mean() > 0.5 else None)
                strip.append(row_vals)
            rec["seam_strip"] = strip

        out[spec["name"]] = rec
    return out


def _grid_corr(cy_grid: list, ar_grid: list) -> float:
    cy_vals, ar_vals = [], []
    for cy_row, ar_row in zip(cy_grid, ar_grid):
        for cv, av in zip(cy_row, ar_row):
            if cv is not None and av is not None:
                cy_vals.append(cv)
                ar_vals.append(av)
    a = np.asarray(cy_vals, dtype=np.float64)
    b = np.asarray(ar_vals, dtype=np.float64)
    assert len(a) >= 20 and a.std() > 0 and b.std() > 0, (len(a), a.std(), b.std())
    return float(np.corrcoef(a, b)[0, 1])


def _seam_error(cy_strip: list, ar_strip: list) -> float:
    diffs = []
    for cy_row, ar_row in zip(cy_strip, ar_strip):
        for cv, av in zip(cy_row, ar_row):
            if cv is not None and av is not None:
                diffs.append(abs(cv - av))
    assert len(diffs) >= 10, len(diffs)
    return float(np.mean(diffs))


def verify(root: Path) -> dict:
    from maya import cmds
    from pxr import Usd, UsdGeom

    import cycles_render
    import silica_maya as silica

    if cycles_render.find_install() is None:
        print("SKIP Cycles subdivision rules: silica-cycles-render is not built")
        return {}
    refresh = arnold_reference.refresh_requested()
    if refresh and not Path(KICK).is_file():
        print("SKIP Cycles subdivision rules: no kick")
        return {}
    try:
        cmds.loadPlugin("mtoa", quiet=True)
    except RuntimeError:
        if refresh:
            print("SKIP Cycles subdivision rules: MtoA does not load")
            return {}
    required = tuple(spec["name"] for spec in SPECS)
    reference = {} if refresh else arnold_reference.load(TEST, required_cases=required)
    oiiotool = silica._find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
    assert oiiotool, "oiiotool not found"
    cam = build_scene(cmds, oiiotool, root)
    g = silica.ensure_globals_node()
    for attr, value in (("aovAlbedo", False), ("aovNormal", False), ("aovDepth", False), ("aovCryptomatte", False),
                        ("exportLightGroups", False), ("enableDenoise", False), ("adaptiveSampling", False),
                        ("enableMotionBlur", False)):
        cmds.setAttr(f"{g}.{attr}", value)

    out = root / "cycles" / "shot.exr"
    cycles_render.render_cycles_exr(
        str(out), width=W, height=H, spp=SPP, camera=cam, keep_exr=True,
        export_aovs=False, export_light_groups=False, denoise_png=False,
        image_format="exr", adaptive=False, keep_usd=True,
    )
    state = dict(silica._LAST_RENDER_STATE)
    cy_rgb, cy_alpha = read(oiiotool, out, "R,G,B"), read(oiiotool, out, "A")
    assert np.isfinite(cy_rgb).all() and np.isfinite(cy_alpha).all(), "Non-finite pixels in Cycles render"
    cycles_measured = measure(cy_rgb, cy_alpha)

    if refresh:
        cam_shape = cmds.listRelatives(cam, shapes=True, fullPath=True)[0]
        arnold_dir = root / "arnold"
        arnold_dir.mkdir(parents=True, exist_ok=True)
        arnold_exr = arnold_reference.export_and_render_ass(
            cmds, cam_shape, arnold_dir, width=W, height=H,
            aa=arnold_reference.aa_samples(SPP), kick=KICK,
            diffuse_depth=0, specular_depth=0, transmission_depth=0, total_depth=0,
        )
        reference = measure(read(oiiotool, arnold_exr, "R,G,B"), read(oiiotool, arnold_exr, "A"))
        meta = arnold_reference.refresh_metadata(TEST, KICK, cmds, date.today().isoformat())
        arnold_reference.store(TEST, reference, meta)

    summary = {}
    for spec in SPECS:
        name = spec["name"]
        cy, ar = cycles_measured[name], reference[name]
        ratio = round(cy["area"] / ar["area"], 4) if ar["area"] else float("nan")
        entry: dict = {"area_ratio": ratio, "cycles_area": cy["area"], "arnold_area": ar["area"]}
        parts = [f"{name:28s}  area={cy['area']:8.2f}/{ar['area']:8.2f} (ratio={ratio:.4f})"]
        if spec.get("measure_uv"):
            corr = round(_grid_corr(cy["checker_grid"], ar["checker_grid"]), 4)
            seam = round(_seam_error(cy["seam_strip"], ar["seam_strip"]), 4)
            entry["checker_corr"] = corr
            entry["seam_err"] = seam
            parts.append(f"corr={corr:.4f}  seam_err={seam:.4f}")
        if spec.get("measure_hole"):
            entry["hole_alpha_cycles"] = cy["hole_alpha"]
            entry["hole_alpha_arnold"] = ar["hole_alpha"]
            parts.append(f"hole_alpha={cy['hole_alpha']:.4f}/{ar['hole_alpha']:.4f}")
        summary[name] = entry
        print("  ".join(parts))

    # --- Assertions (initial thresholds; tighten after measuring kick on the target host) ---
    # 1. UV smoothing modes (aiSubdivUvSmoothing on plane & cube, and osdFvarBoundary on smooth preview).
    for spec in SPECS:
        if not spec.get("measure_uv"):
            continue
        name = spec["name"]
        e = summary[name]
        assert abs(e["area_ratio"] - 1.0) <= 0.02, (name, e)
        assert e["checker_corr"] >= 0.95, (name, e)
        assert e["seam_err"] <= 0.15, (name, e)

    # Verify the 4 aiSubdivUvSmoothing modes produce measurably distinct UV patterns in Cycles
    # (linear vs smooth must differ visibly on the bowed seam plane).
    linear_vs_smooth = _seam_error(
        cycles_measured["UVPlane_linear"]["seam_strip"],
        cycles_measured["UVPlane_smooth"]["seam_strip"],
    )
    print(f"Cycles UVPlane linear-vs-smooth seam delta = {linear_vs_smooth:.4f}")
    assert linear_vs_smooth > 0.02, ("UV smoothing rule had no visible effect", linear_vs_smooth)

    # 2. Boundary rules (osdVertBoundary 0/1/2 under smooth preview and aiSubdivType).
    assert abs(summary["Bound_Smooth_edgeAndCorner"]["area_ratio"] - 1.0) <= 0.02, summary["Bound_Smooth_edgeAndCorner"]
    assert abs(summary["Bound_Smooth_edgeOnly"]["area_ratio"] - 1.0) <= 0.02, summary["Bound_Smooth_edgeOnly"]
    assert cycles_measured["Bound_Smooth_edgeOnly"]["area"] < cycles_measured["Bound_Smooth_edgeAndCorner"]["area"] * 0.99, (
        cycles_measured["Bound_Smooth_edgeOnly"]["area"], cycles_measured["Bound_Smooth_edgeAndCorner"]["area"],
    )
    for tag in ("edgeAndCorner", "edgeOnly"):
        name = f"Bound_Arnold_{tag}"
        assert abs(summary[name]["area_ratio"] - 1.0) <= 0.02, (name, summary[name])

    # 3. Holes (polyHole): Cycles keeps every hole open (hole_alpha <= 0.05).
    solid_area = cycles_measured["Bound_Smooth_edgeAndCorner"]["area"]
    for name in ("Hole_Smooth", "Hole_Arnold", "Hole_Arnold_Linear", "Hole_Poly"):
        cy, ar = cycles_measured[name], reference[name]
        assert cy["hole_alpha"] <= 0.05, (name, cy)
        assert cy["area"] < solid_area * 0.95, (name, cy["area"], solid_area)
        # MtoA does not export holes (known Arnold difference: do not copy it).
        if name == "Hole_Smooth":
            if ar["hole_alpha"] > 0.5:
                print(f"Known Arnold difference confirmed: {name} arnold hole_alpha={ar['hole_alpha']:.4f} (filled)")
        elif ar["hole_alpha"] <= 0.05:
            assert abs(summary[name]["area_ratio"] - 1.0) <= 0.02, (name, summary[name])

    for name in ("Hole_All", "Hole_All_Linear"):
        cy = cycles_measured[name]
        assert cy["area"] <= 1.0, (name, cy)
        assert cy["hole_alpha"] <= 0.05, (name, cy)

    for name in ("Hole_Disconnected", "Hole_Disconnected_Linear"):
        cy, ar = cycles_measured[name], reference[name]
        assert cy["hole_alpha"] <= 0.05, (name, cy)
        assert 5500.0 <= cy["area"] <= 7200.0, (name, cy)
        if ar["hole_alpha"] <= 0.05:
            assert abs(summary[name]["area_ratio"] - 1.0) <= 0.02, (name, summary[name])

    # 4. Valence-2 creased open plane: rounded corners under edgeOnly (smooth preview), match kick.
    assert abs(summary["Valence2_Smooth"]["area_ratio"] - 1.0) <= 0.02, summary["Valence2_Smooth"]
    assert cycles_measured["Valence2_Smooth"]["area"] < solid_area * 0.99, (
        cycles_measured["Valence2_Smooth"]["area"], solid_area,
    )
    assert abs(summary["Valence2_Arnold"]["area_ratio"] - 1.0) <= 0.02, summary["Valence2_Arnold"]

    # --- Stage checks ---
    warnings = state["cycles"]["warnings"]
    assert not any("uv smoothing" in str(w).lower() or "holes" in str(w).lower() for w in warnings.values()), warnings

    stage = Usd.Stage.Open(state["cycles"]["usd"])
    for spec in SPECS:
        name = spec["name"]
        prim = stage.GetPrimAtPath(f"/{name}")
        mesh = UsdGeom.Mesh(prim)
        api = UsdGeom.PrimvarsAPI(mesh)
        mode = spec["mode"]
        if mode == "poly":
            assert mesh.GetSubdivisionSchemeAttr().Get() == UsdGeom.Tokens.none, name
        elif mode == "arnold_linear":
            assert mesh.GetSubdivisionSchemeAttr().Get() == UsdGeom.Tokens.bilinear, name
            assert api.GetPrimvar(cycles_render.SUBDIVISION_LEVEL_PRIMVAR).Get() == spec["level"], name
        else:
            assert mesh.GetSubdivisionSchemeAttr().Get() == UsdGeom.Tokens.catmullClark, name
            assert api.GetPrimvar(cycles_render.SUBDIVISION_LEVEL_PRIMVAR).Get() == spec["level"], name
            uniform = api.GetPrimvar(cycles_render.SUBDIVISION_UNIFORM_PRIMVAR)
            if mode == "smooth_preview":
                assert uniform and uniform.Get() == 1, (name, uniform and uniform.Get())
            else:
                assert not uniform or not uniform.HasAuthoredValueOpinion(), (name, uniform and uniform.Get())
            assert str(mesh.GetInterpolateBoundaryAttr().Get()) == spec["expected_boundary"], (
                name, mesh.GetInterpolateBoundaryAttr().Get(), spec["expected_boundary"],
            )
            assert str(mesh.GetFaceVaryingLinearInterpolationAttr().Get()) == spec["expected_fvar"], (
                name, mesh.GetFaceVaryingLinearInterpolationAttr().Get(), spec["expected_fvar"],
            )
        if "expected_holes" in spec:
            got_holes = sorted(int(h) for h in (mesh.GetHoleIndicesAttr().Get() or []))
            assert got_holes == spec["expected_holes"], (name, got_holes, spec["expected_holes"])

    return {
        "summary": summary,
        "reference_mode": "Arnold reference refreshed" if refresh else "Arnold reference stored",
    }


if __name__ == "__main__":
    import maya.standalone

    args = sys.argv[1:]
    keep = Path(args[args.index("--keep") + 1]).resolve() if "--keep" in args else None
    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-cycles-subdiv-rules-") as tmp:
        root = keep or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MAYA_APP_DIR", str(Path(tmp) / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            found = verify(root)
            if found:
                print(f"PASS Cycles subdivision rules ({found['reference_mode']}) " + json.dumps(found["summary"]))
        finally:
            maya.standalone.uninitialize()
