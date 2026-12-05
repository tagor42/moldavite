"""Evaluate Maya Bifrost boards at export time and author plain USD geometry for Cycles.

Bifrost boards (``bifrostGraphShape``) are exported by Autodesk's ``BifrostDagWriter`` as
``ArnoldProceduralCustom`` prims (in ``Arnold Procedural`` mode so the writer does not crash on
graphs without exposed compound ports). Cycles cannot evaluate Arnold procedurals, so this module
evaluates each visible board's ``Object`` / ``array<Object>`` output ports non-destructively via a
temporary ``bifrostBoard``:

- Meshes, points, strands and point instancers: ``USD::IO::objects_to_stage`` +
  ``USD::Stage::export_stage_to_string`` -> plain ``UsdGeom.Mesh``, ``UsdGeom.Points``,
  ``UsdGeom.BasisCurves`` and ``UsdGeom.PointInstancer`` prims under the board's USD Xform.
- Volumes: ``File::Geometry::write_OpenVDB`` -> OpenVDB file on disk + ``UsdVol.Volume`` and
  ``UsdVol.OpenVDBAsset`` fields with ``cycles:volume:object_space = false`` (Arnold convention).

The user's ``bifrostGraphShape`` is never modified; the temporary ``bifrostBoard`` is always
deleted in a ``finally`` block.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

BIFROST_SHAPE_TYPES = ("bifrostGraphShape", "bifrostShape", "bifShape")
_GEOMETRY_PORT_TYPES = frozenset(("Object", "array<Object>"))
# Default point/strand diameter (USD widths = 2 * radius) when Bifrost omits point_size.
# Matches Bifrost's own strand schema (bifrost/resources/bif/schema/strands.json:
# point_size.valueOverrides.default = "0.1f") and Arnold's bifrost_graph procedural
# (bifrost/arnold-7.5.0.0/libarnold_bifrost_impl.dylib: CreateCurves and CreatePointCloud both
# use default Arnold radius 0.05f [0x3d4ccccd] -> USD width 2 * 0.05 = 0.1).
DEFAULT_POINT_WIDTH = 0.1
DEFAULT_STRAND_WIDTH = 0.1
_VDB_GRID_NAME_RE = re.compile(rb"(voxel_[a-zA-Z0-9_]+)")
_BIFROST_PROCEDURAL_ATTRS = (
    "arnold:node_entry",
    "arnold:input_names",
    "arnold:input_interpretations",
    "primvars:dcc_name",
    "primvars:bifrost:input0",
)


def _vnn_add_node(cmds, graph: str, node_type: str) -> str:
    parts = node_type.split("::")
    lib = "::".join(parts[:-1])
    short = parts[-1]
    created = cmds.vnnCompound(graph, "/", addNode=f"BifrostGraph,{lib},{short}")
    return created[-1]


def list_bifrost_shapes(cmds) -> list[str]:
    """All Bifrost shape nodes in the scene (sorted, long paths)."""
    kinds = BIFROST_SHAPE_TYPES
    if hasattr(cmds, "allNodeTypes"):
        registered = set(cmds.allNodeTypes() or [])
        if registered:
            kinds = tuple(k for k in BIFROST_SHAPE_TYPES if k in registered)
    if not kinds:
        return []
    try:
        return sorted({
            shape
            for kind in kinds
            for shape in (cmds.ls(type=kind, long=True) or [])
        })
    except TypeError as exc:
        if "unexpected keyword argument" not in str(exc):
            raise
        return []


def visible_bifrost_shapes(cmds) -> list[str]:
    """Visible Bifrost shapes in the active render layer."""
    import cycles_render

    shapes = list_bifrost_shapes(cmds)
    if not shapes:
        return []
    if getattr(cmds, "__name__", "") == "maya.cmds":
        return cycles_render._visible_scene_paths(shapes)
    visible = []
    for shape in shapes:
        parts = shape.split("|")[1:]
        ancestors = ["|" + "|".join(parts[:i]) for i in range(1, len(parts) + 1)]
        if all(
            bool(cycles_render._scene_attr(cmds, node, "visibility", True))
            and bool(cycles_render._scene_attr(cmds, node, "lodVisibility", True))
            and not bool(cycles_render._scene_attr(cmds, node, "intermediateObject", False))
            for node in ancestors
        ):
            visible.append(shape)
    return visible


def board_geometry_output_ports(cmds, shape: str) -> list[tuple[str, str]]:
    """Return ``[(port_name, port_type), ...]`` for top-level Object/array<Object> outputs."""
    try:
        raw_ports = cmds.vnnCompound(shape, "/", listPorts=True, outputPort=True) or []
    except Exception:
        return []
    ports: list[tuple[str, str]] = []
    for raw in raw_ports:
        name = raw.rsplit(".", 1)[-1]
        try:
            port_type = cmds.vnnCompound(shape, "/", queryPortDataType=name)
        except Exception:
            continue
        if port_type in _GEOMETRY_PORT_TYPES:
            ports.append((name, port_type))
    return ports


def eval_port_to_usda(cmds, shape: str, port_name: str, port_type: str, *,
                      times: tuple[float, ...] = ()) -> dict[float | None, str]:
    """Evaluate a Bifrost output port to USD text using a temporary ``bifrostBoard``.

    Returns ``{time_or_None: usda_string}``. Leaves ``shape`` untouched.
    """
    tmp = cmds.createNode("bifrostBoard", name="silica_tmp_bifrost_usd")
    try:
        cmds.vnnCompound(tmp, "/", addIONode=True)
        cmds.vnnCompound(tmp, "/", addIONode=False)
        cmds.vnnNode(tmp, "/input", createOutputPort=("in_obj", port_type))
        cmds.vnnNode(tmp, "/output", createInputPort=("out_str", "string"))
        o2s = _vnn_add_node(cmds, tmp, "USD::IO::objects_to_stage")
        s2s = _vnn_add_node(cmds, tmp, "USD::Stage::export_stage_to_string")
        cmds.vnnNode(tmp, f"/{o2s}", createInputPort=("objects.p0", port_type))
        cmds.vnnConnect(tmp, ".in_obj", f".{o2s}.objects.p0")
        cmds.vnnConnect(tmp, f".{o2s}.stage", f".{s2s}.stage")
        cmds.vnnConnect(tmp, f".{s2s}.result", ".out_str")
        cmds.connectAttr(f"{shape}.{port_name}", f"{tmp}.in_obj", force=True)

        results: dict[float | None, str] = {}
        if len(times) > 1:
            import cycles_render

            orig_time = float(cmds.currentTime(query=True))
            with cycles_render._MovingTime():
                try:
                    for t in times:
                        cmds.currentTime(t, edit=True)
                        val = cmds.getAttr(f"{tmp}.out_str") or ""
                        results[float(t)] = str(val)
                finally:
                    cmds.currentTime(orig_time, edit=True)
        else:
            val = cmds.getAttr(f"{tmp}.out_str") or ""
            results[None] = str(val)
        return results
    finally:
        if cmds.objExists(tmp):
            cmds.delete(tmp)


def port_has_point_size(cmds, shape: str, port_name: str, port_type: str) -> bool | None:
    """Return whether a Bifrost ``Object`` port authors a ``point_size`` geo property.

    ``USD::IO::objects_to_stage`` fills ``BasisCurves.widths`` (and ``Points.widths``) with a
    synthetic ``1.0`` default when ``point_size`` is absent on the Bifrost object. Querying
    ``Geometry::Properties::get_geo_property_check`` lets us fall back to ``DEFAULT_*_WIDTH``
    without discarding genuinely authored ``point_size`` values. Returns ``None`` when the
    port is an ``array<Object>`` or cannot be queried.
    """
    if port_type != "Object" or not hasattr(cmds, "createNode"):
        return None
    tmp = cmds.createNode("bifrostBoard", name="silica_tmp_bifrost_props")
    try:
        cmds.vnnCompound(tmp, "/", addIONode=True)
        cmds.vnnCompound(tmp, "/", addIONode=False)
        cmds.vnnNode(tmp, "/input", createOutputPort=("in_obj", "Object"))
        cmds.vnnNode(tmp, "/output", createInputPort=("has_ps", "bool"))
        chk = _vnn_add_node(cmds, tmp, "Geometry::Properties::get_geo_property_check")
        cmds.vnnNode(tmp, f"/{chk}", setPortDefaultValues=("property", "point_size"))
        cmds.vnnConnect(tmp, ".in_obj", f".{chk}.geometry")
        cmds.vnnConnect(tmp, f".{chk}.found_property", ".has_ps")
        cmds.connectAttr(f"{shape}.{port_name}", f"{tmp}.in_obj", force=True)
        return bool(cmds.getAttr(f"{tmp}.has_ps"))
    except Exception:
        return None
    finally:
        if cmds.objExists(tmp):
            cmds.delete(tmp)


def _vdb_grid_names_from_file(vdb_path: Path) -> list[str]:
    """Extract Bifrost ``voxel_*`` grid names from an OpenVDB file header."""
    try:
        data = vdb_path.read_bytes()
    except OSError:
        return []
    found: list[str] = []
    for match in _VDB_GRID_NAME_RE.finditer(data):
        name = match.group(1).decode("ascii", errors="ignore")
        if name != "voxel_tile_tree" and name not in found:
            found.append(name)
    return found


def eval_port_to_vdb(cmds, shape: str, port_name: str, port_type: str,
                     vdb_path: Path) -> tuple[bool, list[str]]:
    """Write a Bifrost volume port to an OpenVDB file via a temporary ``bifrostBoard``.

    Returns ``(wrote_vdb, grid_names)``. Leaves ``shape`` untouched.
    """
    vdb_path.parent.mkdir(parents=True, exist_ok=True)
    if vdb_path.exists():
        vdb_path.unlink(missing_ok=True)
    tmp = cmds.createNode("bifrostBoard", name="silica_tmp_bifrost_vdb")
    try:
        cmds.vnnCompound(tmp, "/", addIONode=True)
        cmds.vnnCompound(tmp, "/", addIONode=False)
        cmds.vnnNode(tmp, "/input", createOutputPort=("in_obj", port_type))
        cmds.vnnNode(tmp, "/output", createInputPort=("ok", "bool"))
        wvdb = _vnn_add_node(cmds, tmp, "File::Geometry::write_OpenVDB")
        cmds.vnnNode(tmp, f"/{wvdb}", createInputPort=("volumes.v0", port_type))
        cmds.vnnConnect(tmp, ".in_obj", f".{wvdb}.volumes.v0")
        cmds.vnnNode(tmp, f"/{wvdb}", setPortDefaultValues=("filename", str(vdb_path)))
        cmds.vnnNode(tmp, f"/{wvdb}", setPortDefaultValues=("overwrite", "true"))
        cmds.vnnConnect(tmp, f".{wvdb}.success", ".ok")
        cmds.connectAttr(f"{shape}.{port_name}", f"{tmp}.in_obj", force=True)
        ok = bool(cmds.getAttr(f"{tmp}.ok"))
        if ok and vdb_path.is_file() and vdb_path.stat().st_size > 0:
            return True, _vdb_grid_names_from_file(vdb_path)
        vdb_path.unlink(missing_ok=True)
        return False, []
    finally:
        if cmds.objExists(tmp):
            cmds.delete(tmp)


def _open_usda_string(usda_text: str):
    from pxr import Sdf, Usd

    if not usda_text or not usda_text.strip():
        return None
    layer = Sdf.Layer.CreateAnonymous(".usda")
    if not layer.ImportFromString(usda_text):
        return None
    return Usd.Stage.Open(layer)


def _ensure_surface_material_prim(cmds, stage, materials, material_warnings,
                                  stage_materials: dict, sg: str | None):
    """Return a UsdShade.Material prim for a Bifrost surface shading group."""
    from pxr import UsdGeom, UsdShade

    import cycles_materials

    if not sg:
        return None
    mat_name = cycles_materials.material_name(cmds, sg)
    if mat_name in stage_materials:
        return stage_materials[mat_name]
    if mat_name not in materials:
        sources = cmds.listConnections(f"{sg}.surfaceShader", source=True, destination=False) or []
        if sources:
            mat = cycles_materials.read_material(cmds, sources[0], shading_group=sg)
            if mat is not None:
                materials[mat_name] = mat
                if mat.warnings and material_warnings is not None:
                    material_warnings[sg] = mat.warnings
    if mat_name not in materials:
        return None
    scope = "/SilicaBifrostMaterials"
    if not stage.GetPrimAtPath(scope):
        UsdGeom.Scope.Define(stage, scope)
    mat_prim = UsdShade.Material.Define(stage, f"{scope}/{mat_name}")
    stage_materials[mat_name] = mat_prim
    return mat_prim


def _copy_primvars(src_prim, dst_prim, *, time_samples=None) -> None:
    """Copy all authored ``primvars:*`` attributes from ``src_prim`` to ``dst_prim``."""
    from pxr import Usd, UsdGeom

    src_api = UsdGeom.PrimvarsAPI(src_prim)
    dst_api = UsdGeom.PrimvarsAPI(dst_prim)
    for pv in src_api.GetPrimvars():
        name = pv.GetPrimvarName()
        if not pv.HasAuthoredValue():
            continue
        interp = pv.GetInterpolation()
        dst_pv = dst_api.CreatePrimvar(name, pv.GetTypeName(), interp)
        if time_samples:
            for tc, sample_prim in time_samples:
                spv = UsdGeom.PrimvarsAPI(sample_prim).GetPrimvar(name)
                if spv and spv.HasAuthoredValue():
                    val = spv.Get()
                    if val is not None:
                        dst_pv.Set(val, tc)
        else:
            val = pv.Get()
            if val is not None:
                dst_pv.Set(val)
        if pv.IsIndexed():
            idx = pv.GetIndices()
            if idx is not None:
                dst_pv.SetIndices(idx)


def _compute_extent(points):
    from pxr import Gf, UsdGeom, Vt

    if not points:
        return None
    extent = UsdGeom.PointBased.ComputeExtent(points)
    if extent:
        return extent
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    return Vt.Vec3fArray([Gf.Vec3f(min(xs), min(ys), min(zs)), Gf.Vec3f(max(xs), max(ys), max(zs))])


def _copy_mesh(src_prim, stage, dst_path: str, *, time_samples=None):
    from pxr import UsdGeom

    src = UsdGeom.Mesh(src_prim)
    dst = UsdGeom.Mesh.Define(stage, dst_path)
    dst_prim = dst.GetPrim()

    if time_samples:
        for tc, sp in time_samples:
            sm = UsdGeom.Mesh(sp)
            pts = sm.GetPointsAttr().Get()
            if pts is not None:
                dst.CreatePointsAttr().Set(pts, tc)
                ext = _compute_extent(pts)
                if ext is not None:
                    dst.CreateExtentAttr().Set(ext, tc)
            vels = sm.GetVelocitiesAttr().Get()
            if vels is not None:
                dst.CreateVelocitiesAttr().Set(vels, tc)
            norms = sm.GetNormalsAttr().Get()
            if norms is not None:
                dst.CreateNormalsAttr().Set(norms, tc)
    else:
        pts = src.GetPointsAttr().Get()
        if pts is not None:
            dst.CreatePointsAttr(pts)
            ext = _compute_extent(pts)
            if ext is not None:
                dst.CreateExtentAttr(ext)
        vels = src.GetVelocitiesAttr().Get()
        if vels is not None:
            dst.CreateVelocitiesAttr(vels)
        norms = src.GetNormalsAttr().Get()
        if norms is not None:
            dst.CreateNormalsAttr(norms)
            dst.SetNormalsInterpolation(src.GetNormalsInterpolation())

    counts = src.GetFaceVertexCountsAttr().Get()
    if counts is not None:
        dst.CreateFaceVertexCountsAttr(counts)
    indices = src.GetFaceVertexIndicesAttr().Get()
    if indices is not None:
        dst.CreateFaceVertexIndicesAttr(indices)
    scheme = src.GetSubdivisionSchemeAttr().Get() if src.GetSubdivisionSchemeAttr().HasAuthoredValue() else None
    dst.CreateSubdivisionSchemeAttr(scheme or UsdGeom.Tokens.none)
    dst.CreateDoubleSidedAttr(True)
    _copy_primvars(src_prim, dst_prim, time_samples=time_samples)
    return dst_prim


def _normalize_widths(dst_geom, widths, num_points: int, default_width: float) -> None:
    """Author widths with an interpolation hdCycles accepts (constant[1] or vertex[N])."""
    from pxr import UsdGeom, Vt

    if widths is not None and len(widths) > 0:
        if len(widths) == num_points:
            dst_geom.CreateWidthsAttr(widths)
            dst_geom.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
            return
        if len(widths) == 1:
            dst_geom.CreateWidthsAttr(widths)
            dst_geom.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            return
    dst_geom.CreateWidthsAttr(Vt.FloatArray([float(default_width)]))
    dst_geom.SetWidthsInterpolation(UsdGeom.Tokens.constant)


def _copy_points(src_prim, stage, dst_path: str, *, time_samples=None, has_point_size: bool | None = None):
    from pxr import UsdGeom

    src = UsdGeom.Points(src_prim)
    dst = UsdGeom.Points.Define(stage, dst_path)
    dst_prim = dst.GetPrim()

    pts = src.GetPointsAttr().Get()
    num_pts = len(pts) if pts is not None else 0
    if time_samples:
        for tc, sp in time_samples:
            spt = UsdGeom.Points(sp)
            p_val = spt.GetPointsAttr().Get()
            if p_val is not None:
                dst.CreatePointsAttr().Set(p_val, tc)
                ext = _compute_extent(p_val)
                if ext is not None:
                    dst.CreateExtentAttr().Set(ext, tc)
            v_val = spt.GetVelocitiesAttr().Get()
            if v_val is not None:
                dst.CreateVelocitiesAttr().Set(v_val, tc)
    else:
        if pts is not None:
            dst.CreatePointsAttr(pts)
            ext = _compute_extent(pts)
            if ext is not None:
                dst.CreateExtentAttr(ext)
        vels = src.GetVelocitiesAttr().Get()
        if vels is not None:
            dst.CreateVelocitiesAttr(vels)

    widths = (
        None if has_point_size is False
        else (src.GetWidthsAttr().Get() if src.GetWidthsAttr().HasAuthoredValue() else None)
    )
    _normalize_widths(dst, widths, num_pts, DEFAULT_POINT_WIDTH)
    _copy_primvars(src_prim, dst_prim, time_samples=time_samples)
    return dst_prim


def _copy_basis_curves(src_prim, stage, dst_path: str, *, time_samples=None, has_point_size: bool | None = None):
    from pxr import UsdGeom

    src = UsdGeom.BasisCurves(src_prim)
    dst = UsdGeom.BasisCurves.Define(stage, dst_path)
    dst_prim = dst.GetPrim()

    pts = src.GetPointsAttr().Get()
    num_pts = len(pts) if pts is not None else 0
    if time_samples:
        for tc, sp in time_samples:
            sc = UsdGeom.BasisCurves(sp)
            p_val = sc.GetPointsAttr().Get()
            if p_val is not None:
                dst.CreatePointsAttr().Set(p_val, tc)
                ext = _compute_extent(p_val)
                if ext is not None:
                    dst.CreateExtentAttr().Set(ext, tc)
            v_val = sc.GetVelocitiesAttr().Get()
            if v_val is not None:
                dst.CreateVelocitiesAttr().Set(v_val, tc)
    else:
        if pts is not None:
            dst.CreatePointsAttr(pts)
            ext = _compute_extent(pts)
            if ext is not None:
                dst.CreateExtentAttr(ext)
        vels = src.GetVelocitiesAttr().Get()
        if vels is not None:
            dst.CreateVelocitiesAttr(vels)

    counts = src.GetCurveVertexCountsAttr().Get()
    if counts is not None:
        dst.CreateCurveVertexCountsAttr(counts)
    ctype = src.GetTypeAttr().Get() if src.GetTypeAttr().HasAuthoredValue() else UsdGeom.Tokens.linear
    dst.CreateTypeAttr(ctype or UsdGeom.Tokens.linear)
    if src.GetBasisAttr().HasAuthoredValue():
        dst.CreateBasisAttr(src.GetBasisAttr().Get())
    wrap = src.GetWrapAttr().Get() if src.GetWrapAttr().HasAuthoredValue() else UsdGeom.Tokens.nonperiodic
    dst.CreateWrapAttr(wrap or UsdGeom.Tokens.nonperiodic)
    widths = (
        None if has_point_size is False
        else (src.GetWidthsAttr().Get() if src.GetWidthsAttr().HasAuthoredValue() else None)
    )
    _normalize_widths(dst, widths, num_pts, DEFAULT_STRAND_WIDTH)
    _copy_primvars(src_prim, dst_prim, time_samples=time_samples)
    return dst_prim


def _author_bifrost_volume(cmds, stage, dst_path: str, vdb_path: Path, grid_names: list[str],
                           sg: str | None, *, materials=None, material_warnings=None,
                           stage_materials: dict, clay: bool = False):
    """Author a UsdVol.Volume + UsdVol.OpenVDBAsset prim matching Moldavite's aiVolume path."""
    from pxr import Sdf, UsdGeom, UsdShade, UsdVol

    import cycles_materials
    import cycles_render

    vol_schema = UsdVol.Volume.Define(stage, dst_path)
    prim = vol_schema.GetPrim()

    mat_prim = None
    vol_input = None
    if materials is not None:
        mat_prim, vol_input = cycles_render._ensure_volume_material_prim(
            cmds, stage, materials, material_warnings, stage_materials, sg, clay=clay,
        )

    shader_channels = cycles_materials.volume_shader_channels(vol_input)
    grids = list(grid_names)
    for ch in shader_channels:
        if ch and ch not in grids:
            grids.append(ch)
    if not grids:
        grids = ["voxel_fog_density"]

    fields_scope_path = f"{dst_path}/Fields"
    UsdGeom.Scope.Define(stage, fields_scope_path)
    used: set[str] = set()
    field_map: dict[str, str] = {}
    resolved = str(vdb_path.resolve())

    def _define_field(rel_name: str, vdb_grid: str) -> str:
        safe = cycles_materials.usd_name(rel_name)
        unique = safe
        suffix = 1
        while unique in used:
            unique = f"{safe}_{suffix}"
            suffix += 1
        used.add(unique)
        field = UsdVol.OpenVDBAsset.Define(stage, f"{fields_scope_path}/{unique}")
        field.CreateFilePathAttr(Sdf.AssetPath(resolved))
        field.CreateFieldNameAttr(vdb_grid)
        vol_schema.CreateFieldRelationship(unique, field.GetPrim().GetPath())
        return unique

    for grid in grids:
        field_map[grid] = _define_field(grid, grid)
    if "voxel_velocity" in field_map and "velocity" not in used:
        _define_field("velocity", "voxel_velocity")

    if materials is not None and mat_prim is not None:
        mat_name = mat_prim.GetPrim().GetName()
        mapped_vol = cycles_materials.remap_volume_channels(vol_input, field_map) if vol_input is not None else None
        if mapped_vol is not None and mat_name in materials:
            materials[mat_name].volume = mapped_vol
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_prim)

    UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
        cycles_render.VOLUME_OBJECT_SPACE_PRIMVAR, Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant
    ).Set(False)
    return prim


def _convert_board_prim_to_xform(board_prim) -> None:
    """Turn MayaUSD's ArnoldProceduralCustom prim into a plain Xform keeping its transforms."""
    from pxr import UsdShade

    board_prim.SetTypeName("Xform")
    for attr_name in _BIFROST_PROCEDURAL_ATTRS:
        if board_prim.HasProperty(attr_name):
            board_prim.RemoveProperty(attr_name)
    UsdShade.MaterialBindingAPI(board_prim).UnbindAllBindings()
    if board_prim.HasProperty("material:binding"):
        board_prim.RemoveProperty("material:binding")


def author_bifrost_shapes(cmds, stage, *, usd_path: Path, materials=None,
                          material_warnings=None, clay: bool = False,
                          frame=None, motion_times: tuple[float, ...] = ()) -> list[str]:
    """Evaluate visible Bifrost boards and author USD Mesh, Points, BasisCurves and Volume prims."""
    from pxr import Usd, UsdGeom, UsdShade

    import cycles_materials
    import cycles_render

    shapes = visible_bifrost_shapes(cmds)
    if not shapes:
        return []

    warnings: list[str] = []
    stage_materials: dict = {}
    if materials is not None:
        for prim in stage.Traverse():
            if prim.IsA(UsdShade.Material):
                stage_materials[prim.GetName()] = UsdShade.Material(prim)

    vdb_dir = Path(usd_path).parent
    vdb_prefix = Path(usd_path).stem

    for shape in shapes:
        node_type = cmds.nodeType(shape)
        if node_type != "bifrostGraphShape":
            warnings.append(
                f"{shape}: legacy Bifrost shape ({node_type}) is not converted to Cycles geometry yet; "
                "other scene content will render"
            )
            continue

        board_usd_path = cycles_render._usd_path_of(cmds, shape)
        board_prim = stage.GetPrimAtPath(board_usd_path)
        if not board_prim:
            board_prim = UsdGeom.Xform.Define(stage, board_usd_path).GetPrim()
        else:
            _convert_board_prim_to_xform(board_prim)

        ports = board_geometry_output_ports(cmds, shape)
        if not ports:
            warnings.append(f"{shape}: no Object or array<Object> output ports to render in Cycles")
            continue

        sg = cycles_render._shading_group_for_volume(cmds, shape)
        surface_mat = (
            _ensure_surface_material_prim(cmds, stage, materials, material_warnings, stage_materials, sg)
            if (not clay and materials is not None) else None
        )

        authored_any = False
        safe_board = cycles_materials.usd_name(shape.rsplit("|", 1)[-1])

        for port_name, port_type in ports:
            safe_port = cycles_materials.usd_name(port_name)
            try:
                usda_by_time = eval_port_to_usda(cmds, shape, port_name, port_type, times=motion_times)
            except Exception as exc:
                warnings.append(f"{shape}.{port_name}: Bifrost USD evaluation failed ({exc})")
                usda_by_time = {}

            stages_by_time = []
            for t, text in usda_by_time.items():
                st = _open_usda_string(text)
                if st is not None:
                    stages_by_time.append((t, st))

            geom_prims = []
            if stages_by_time:
                base_stage = stages_by_time[0][1]
                for p in base_stage.Traverse():
                    if p.GetTypeName() in ("Mesh", "Points", "BasisCurves"):
                        geom_prims.append(p)

            has_point_size = (
                port_has_point_size(cmds, shape, port_name, port_type)
                if any(p.GetTypeName() in ("Points", "BasisCurves") for p in geom_prims)
                else None
            )
            for idx, src_prim in enumerate(geom_prims):
                src_path = src_prim.GetPath()
                dst_name = f"{safe_port}_{idx}" if len(geom_prims) > 1 else safe_port
                dst_path = f"{board_usd_path}/{dst_name}"
                time_samples = None
                if len(stages_by_time) > 1:
                    samples = []
                    for t, st in stages_by_time:
                        sp = st.GetPrimAtPath(src_path)
                        if sp and sp.GetTypeName() == src_prim.GetTypeName():
                            samples.append((Usd.TimeCode(t), sp))
                    if len(samples) > 1:
                        time_samples = samples

                kind = src_prim.GetTypeName()
                if kind == "Mesh":
                    dst_prim = _copy_mesh(src_prim, stage, dst_path, time_samples=time_samples)
                elif kind == "Points":
                    dst_prim = _copy_points(src_prim, stage, dst_path, time_samples=time_samples,
                                            has_point_size=has_point_size)
                elif kind == "BasisCurves":
                    dst_prim = _copy_basis_curves(src_prim, stage, dst_path, time_samples=time_samples,
                                                  has_point_size=has_point_size)
                else:
                    continue
                if surface_mat is not None:
                    UsdShade.MaterialBindingAPI.Apply(dst_prim).Bind(surface_mat)
                authored_any = True

            # Volumes are not emitted by USD::IO::objects_to_stage; write OpenVDB when no surface
            # prims were produced (or for array<Object> ports that may mix volumes and surfaces).
            if not geom_prims or port_type == "array<Object>":
                vdb_file = vdb_dir / f"{vdb_prefix}_bifrost_{safe_board}_{safe_port}.vdb"
                try:
                    wrote_vdb, grid_names = eval_port_to_vdb(cmds, shape, port_name, port_type, vdb_file)
                except Exception as exc:
                    warnings.append(f"{shape}.{port_name}: Bifrost OpenVDB evaluation failed ({exc})")
                    wrote_vdb, grid_names = False, []
                if wrote_vdb:
                    vol_dst = f"{board_usd_path}/{safe_port}_volume" if geom_prims else f"{board_usd_path}/{safe_port}"
                    _author_bifrost_volume(
                        cmds, stage, vol_dst, vdb_file, grid_names, sg,
                        materials=materials, material_warnings=material_warnings,
                        stage_materials=stage_materials, clay=clay,
                    )
                    authored_any = True

        if not authored_any:
            warnings.append(f"{shape}: Bifrost graph produced no renderable meshes, points, curves or volumes")

    return warnings
