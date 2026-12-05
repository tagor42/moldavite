"""Maya Fluids (fluidShape) -> OpenVDB -> UsdVol.Volume + Cycles Principled Volume.

Extracts 2D/3D Maya fluid grids (density, temperature, fuel, velocity, color) at the active
frame, writes them through ``maya_fluid_vdb.write_vdb`` (backed by ``silica-vdb-write``),
authors a ``UsdVol.Volume`` + ``UsdVol.OpenVDBAsset`` fields on the Cycles USD stage, and
translates Maya fluid shading attributes (transparency, opacity/color/incandescence ramps,
input biases, color grid, phase function, step size) into a native Cycles Principled Volume
shader network.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import cycles_graph as graph
import cycles_graph_utility as util
import cycles_materials
import maya_fluid_vdb

# Maya fluidShape shading-input enum values (colorInput, opacityInput, incandescenceInput).
SHADING_INPUTS: dict[int, str] = {
    0: "Constant",
    1: "X Gradient",
    2: "Y Gradient",
    3: "Z Gradient",
    4: "Center Gradient",
    5: "Density",
    6: "Temperature",
    7: "Fuel",
    8: "Pressure",
    9: "Speed",
    10: "Density And Fuel",
}

_GRID_INPUT_MAP: dict[str, str] = {
    "Density": "density",
    "Temperature": "temperature",
    "Fuel": "fuel",
}

# Maya fluidShape grid method enum: 0=Off/Zero, 1=Static Grid, 2=Dynamic Grid, 3=Gradient.
_ACTIVE_GRID_METHODS = (1, 2, 3)
_COLOR_GRID_METHODS = (1, 2)


def _attr(cmds, node: str, attr: str, default=None):
    try:
        if cmds.attributeQuery(attr, node=node, exists=True):
            val = cmds.getAttr(f"{node}.{attr}")
            if isinstance(val, list) and len(val) == 1 and isinstance(val[0], tuple):
                return val[0]
            return val
    except Exception:
        pass
    return default


def _shading_input_name(cmds, shape: str, attr: str, default_code: int) -> str:
    raw = _attr(cmds, shape, attr, default_code)
    if isinstance(raw, str):
        return raw.strip() or SHADING_INPUTS.get(default_code, "Constant")
    try:
        return SHADING_INPUTS.get(int(raw), SHADING_INPUTS.get(default_code, "Constant"))
    except (TypeError, ValueError):
        return SHADING_INPUTS.get(default_code, "Constant")


def _get_indexed_attr(cmds, plug: str, default=None):
    try:
        val = cmds.getAttr(plug)
        if isinstance(val, list) and len(val) == 1 and isinstance(val[0], tuple):
            return val[0]
        return val
    except Exception:
        return default


def _read_fluid_ramp(cmds, shape: str, attr: str, kind: str) -> list[tuple[float, object, int]]:
    """Read a Maya fluidShape MRampAttribute (opacity, color, or incandescence)."""
    val_leaf = f"{attr}_FloatValue" if kind == "float" else f"{attr}_Color"
    pos_leaf = f"{attr}_Position"
    interp_leaf = f"{attr}_Interp"
    try:
        indices = cmds.getAttr(f"{shape}.{attr}", multiIndices=True) or []
    except Exception:
        indices = []
    entries: list[tuple[float, object, int]] = []
    for idx in sorted(indices):
        pos = _get_indexed_attr(cmds, f"{shape}.{attr}[{idx}].{pos_leaf}", None)
        val = _get_indexed_attr(cmds, f"{shape}.{attr}[{idx}].{val_leaf}", None)
        interp = _get_indexed_attr(cmds, f"{shape}.{attr}[{idx}].{interp_leaf}", 1)
        if pos is None or val is None:
            continue
        if kind == "float":
            val_clean = float(val)
        else:
            val_clean = tuple(float(c) for c in val[:3])
        entries.append((float(pos), val_clean, int(interp if interp is not None else 1)))
    if not entries:
        if kind == "float":
            return [(0.0, 0.0, 1), (1.0, 1.0, 1)]
        return [(0.0, (1.0, 1.0, 1.0), 1)]
    entries.sort(key=lambda item: item[0])
    return entries


def _ramp_signal(prefix: str, field_name: str, bias: float, entries: list[tuple[float, object, int]],
                 kind: str) -> graph.Output:
    """Build a Cycles shader-graph ramp driven by a VDB volume attribute + optional bias."""
    t: graph.Output | float = graph.Output(
        graph.node(f"{prefix}Attr", "attribute", attribute=field_name), "fac", "float",
    )
    if abs(bias) > 1e-6:
        t = graph.math_node(f"{prefix}Bias", "add", t, float(bias))
    result = util.ramp_value(prefix, t, entries)
    if isinstance(result, graph.Output):
        return result
    if kind == "float":
        return graph.Output(graph.node(f"{prefix}Const", "value", value=float(result)), "value", "float")
    return graph.Output(graph.node(f"{prefix}Const", "color", value=tuple(float(c) for c in result)),
                        "color", "color")


def _constant_ramp_value(entries: list[tuple[float, object, int]], kind: str):
    """Evaluate a Maya fluid ramp at constant input (first stop value)."""
    if entries:
        return entries[0][1]
    return 1.0 if kind == "float" else (1.0, 1.0, 1.0)


def _is_black_ramp(entries: list[tuple[float, object, int]]) -> bool:
    for _, val, _ in entries:
        if isinstance(val, (tuple, list)):
            if any(abs(float(c)) > 1e-6 for c in val):
                return False
        elif abs(float(val)) > 1e-6:
            return False
    return True


def _resolve_shading_grid(
    shape: str,
    attr: str,
    input_name: str,
    available_grids: set[str],
    warnings: list[str],
    *,
    fallback_grid: str | None = None,
) -> str | None:
    """Map a Maya fluid shading-input name to an exported VDB grid, warning on unsupported modes."""
    if input_name == "Constant":
        return None
    grid = _GRID_INPUT_MAP.get(input_name)
    if grid is not None:
        if grid in available_grids:
            return grid
        return None
    fallback_desc = f"falling back to {fallback_grid}" if (fallback_grid and fallback_grid in available_grids) else "falling back to Constant"
    warnings.append(
        f"{shape}.{attr}: Maya fluid shading input {input_name!r} is not supported in Cycles ({fallback_desc})"
    )
    if fallback_grid and fallback_grid in available_grids:
        return fallback_grid
    return None


def fluid_volume_input(
    cmds,
    shape: str,
    available_grids: set[str] | tuple[str, ...] | list[str] = ("density",),
    warnings: list[str] | None = None,
) -> cycles_materials.VolumeInput:
    """Translate Maya ``fluidShape`` shading attributes into a Cycles ``VolumeInput``.

    Maps:
    - ``transparency`` -> ``(1 - mean(transparency))`` extinction scale (Arnold ``MayaFluid`` semantics)
    - ``opacity[]`` ramp + ``opacityInput`` + ``opacityInputBias`` -> ``principled_volume.density``
    - ``colorMethod`` (Static/Dynamic Grid) -> ``color_attribute="color"``, else ``color[]`` ramp +
      ``colorInput`` + ``colorInputBias`` -> ``principled_volume.color``
    - ``incandescence[]`` ramp + ``incandescenceInput`` + ``incandescenceInputBias`` ->
      ``principled_volume.emission_color`` + ``emission_strength``
    - ``aiPhaseFunc`` -> ``principled_volume.anisotropy``
    - ``glowIntensity`` -> warning (Cycles has no post-process glow filter)
    """
    avail = set(available_grids)
    warn_list = warnings if warnings is not None else []
    tag = cycles_materials.usd_name(shape)

    # 1. Transparency -> MtoA MayaFluid extinction scale: (1 - T) / T (measured on kick:
    # T=0.10 -> tau=9.000 over unit slab; T=0.25 -> scale=3.000; T=0.15 -> scale=5.667).
    raw_trans = _attr(cmds, shape, "transparency", (0.25, 0.25, 0.25))
    if isinstance(raw_trans, (tuple, list)) and len(raw_trans) >= 3:
        trans = tuple(max(0.0, min(1.0, float(c))) for c in raw_trans[:3])
    else:
        t = max(0.0, min(1.0, float(raw_trans or 0.0)))
        trans = (t, t, t)
    mean_trans = sum(trans) / 3.0
    opacity_scale = 0.0 if mean_trans >= 0.9999 else (1.0 - mean_trans) / max(mean_trans, 1e-3)
    raw_shadow_op = _attr(cmds, shape, "shadowOpacity", 0.5)
    shadow_opacity = max(0.0, float(0.5 if raw_shadow_op is None else raw_shadow_op))

    # 2. Opacity ramp -> density socket.
    opacity_input = _shading_input_name(cmds, shape, "opacityInput", 5)  # 5 = Density
    opacity_bias = float(_attr(cmds, shape, "opacityInputBias", 0.0) or 0.0)
    opacity_entries = _read_fluid_ramp(cmds, shape, "opacity", "float")
    opacity_grid = _resolve_shading_grid(
        shape, "opacityInput", opacity_input, avail, warn_list, fallback_grid="density",
    )

    textures: dict[str, cycles_materials.TextureInput] = {}
    density_attr = ""
    density_const = 0.0
    extinction_sig: graph.Output | None = None
    if opacity_scale <= 1e-6:
        density_const = 0.0
    elif opacity_grid is not None:
        # Maya/Arnold opacity ramps clamp the grid input to [0, 1] before evaluating. Even for an
        # identity ramp [(0, 0), (1, 1)], densities > 1.0 (e.g. 1.2 or 1.4) must be clamped to 1.0.
        is_identity = (
            abs(opacity_bias) <= 1e-6
            and len(opacity_entries) == 2
            and abs(opacity_entries[0][0]) <= 1e-6 and abs(float(opacity_entries[0][1])) <= 1e-6
            and abs(opacity_entries[1][0] - 1.0) <= 1e-6 and abs(float(opacity_entries[1][1]) - 1.0) <= 1e-6
            and opacity_entries[0][2] == 1
        )
        if is_identity:
            raw_op = graph.Output(
                graph.node(f"{tag}_OpAttr", "attribute", attribute=opacity_grid), "fac", "float",
            )
            op_sig = graph.math_node(
                f"{tag}_OpClampHi", "minimum",
                graph.math_node(f"{tag}_OpClampLo", "maximum", raw_op, 0.0),
                1.0,
            )
        else:
            op_sig = _ramp_signal(f"{tag}_Op", opacity_grid, opacity_bias, opacity_entries, "float")
        if abs(opacity_scale - 1.0) > 1e-6:
            op_sig = graph.math_node(f"{tag}_OpScale", "multiply", op_sig, opacity_scale)
        extinction_sig = op_sig
        density_sig = op_sig
        if abs(shadow_opacity - 1.0) > 1e-6:
            is_shadow = graph.Output(
                graph.node(f"{tag}_ShadowLP", "light_path"), "is_shadow_ray", "float",
            )
            sh_delta = graph.math_node(f"{tag}_ShadowDelta", "multiply", is_shadow, shadow_opacity - 1.0)
            sh_factor = graph.math_node(f"{tag}_ShadowFactor", "add", sh_delta, 1.0)
            density_sig = graph.math_node(f"{tag}_ShadowDensity", "multiply", op_sig, sh_factor)
        textures["density"] = cycles_materials.TextureInput(path="", colorspace=graph.DATA, signal=density_sig)
        density_const = 1.0
    else:
        base_op = max(0.0, min(1.0, float(_constant_ramp_value(opacity_entries, "float"))))
        if "density" in avail:
            density_attr = "density"
            density_const = max(0.0, base_op * opacity_scale)
        else:
            density_const = max(0.0, base_op * opacity_scale)

    # 3. Color grid or color ramp -> color socket.
    color_method = int(_attr(cmds, shape, "colorMethod", 0) or 0)
    color_attr = ""
    color_const = (1.0, 1.0, 1.0)
    if color_method in _COLOR_GRID_METHODS and "color" in avail:
        color_attr = "color"
        color_const = (1.0, 1.0, 1.0)
    else:
        color_input = _shading_input_name(cmds, shape, "colorInput", 0)  # 0 = Constant
        color_bias = float(_attr(cmds, shape, "colorInputBias", 0.0) or 0.0)
        color_entries = _read_fluid_ramp(cmds, shape, "color", "color")
        color_grid = _resolve_shading_grid(shape, "colorInput", color_input, avail, warn_list)
        if color_grid is not None:
            col_sig = _ramp_signal(f"{tag}_Col", color_grid, color_bias, color_entries, "color")
            textures["color"] = cycles_materials.TextureInput(path="", colorspace=graph.LINEAR, signal=col_sig)
        else:
            color_const = tuple(max(0.0, float(c)) for c in _constant_ramp_value(color_entries, "color"))

    # 4. Incandescence ramp -> emission_color + emission_strength.
    # In Arnold MayaFluid, volumetric emission is weighted by extinction * (1 - transparency)
    # so optically thick regions saturate at (1 - T) * incandescence and empty voxels emit nothing.
    incand_input = _shading_input_name(cmds, shape, "incandescenceInput", 6)  # 6 = Temperature
    incand_bias = float(_attr(cmds, shape, "incandescenceInputBias", 0.0) or 0.0)
    incand_entries = _read_fluid_ramp(cmds, shape, "incandescence", "color")
    incand_grid = _resolve_shading_grid(shape, "incandescenceInput", incand_input, avail, warn_list)

    incand_trans_scale = max(0.0, 1.0 - mean_trans)
    incand_ext_sig = extinction_sig
    if incand_ext_sig is not None and abs(incand_trans_scale - 1.0) > 1e-6:
        incand_ext_sig = graph.math_node(f"{tag}_IncTrans", "multiply", incand_ext_sig, incand_trans_scale)

    emission_strength = 0.0
    emission_color = (0.0, 0.0, 0.0)
    if not _is_black_ramp(incand_entries):
        if incand_grid is not None:
            inc_sig = _ramp_signal(f"{tag}_Inc", incand_grid, incand_bias, incand_entries, "color")
            textures["emission_color"] = cycles_materials.TextureInput(
                path="", colorspace=graph.LINEAR, signal=inc_sig,
            )
            if incand_ext_sig is not None:
                textures["emission_strength"] = cycles_materials.TextureInput(
                    path="", colorspace=graph.DATA, signal=incand_ext_sig,
                )
                emission_strength = 1.0
            else:
                emission_strength = density_const * incand_trans_scale
            emission_color = (1.0, 1.0, 1.0)
        elif incand_input == "Constant":
            c = tuple(max(0.0, float(v)) for v in _constant_ramp_value(incand_entries, "color"))
            if any(v > 1e-6 for v in c):
                emission_color = c
                if incand_ext_sig is not None:
                    textures["emission_strength"] = cycles_materials.TextureInput(
                        path="", colorspace=graph.DATA, signal=incand_ext_sig,
                    )
                    emission_strength = 1.0
                else:
                    emission_strength = density_const * incand_trans_scale

    glow = float(_attr(cmds, shape, "glowIntensity", 0.0) or 0.0)
    if glow > 1e-6:
        warn_list.append(
            f"{shape}.glowIntensity: Maya post-process glow ({glow:g}) is not reproduced in Cycles"
        )

    # 5. Phase function (anisotropy) and interpolation.
    anisotropy = max(-0.99, min(0.99, float(_attr(cmds, shape, "aiPhaseFunc", 0.0) or 0.0)))
    interp_code = int(_attr(cmds, shape, "renderInterpolator", 1) or 1)
    interpolation = "cubic" if interp_code == 3 else "linear"

    params = {
        "density_attribute": density_attr,
        "color_attribute": color_attr,
        "temperature_attribute": "",
        "color": color_const,
        "density": density_const,
        "anisotropy": anisotropy,
        "absorption_color": (0.0, 0.0, 0.0),
        "emission_strength": emission_strength,
        "emission_color": emission_color,
        "blackbody_intensity": 0.0,
        "blackbody_tint": (1.0, 1.0, 1.0),
        "temperature": 1000.0,
    }
    return cycles_materials.VolumeInput(
        params=params,
        textures=textures,
        emission_mode="none",
        emission_channel="",
        density_channel=density_attr or "density",
        temperature_channel="temperature" if "temperature" in avail else "",
        interpolation=interpolation,
    )


def _read_fluid_attr(cmds, shape: str, attr: str, expected_len: int) -> list[float] | None:
    try:
        vals = cmds.getFluidAttr(shape, at=attr)
    except Exception:
        return None
    if not vals or len(vals) != expected_len:
        return None
    return [float(v) for v in vals]


def read_fluid_grids(cmds, shape: str, *, frame=None) -> tuple[tuple[int, int, int], tuple[float, float, float], list[tuple[str, str, list[float]]]]:
    """Read resolution, dimensions, and active grids from a Maya ``fluidShape``.

    Returns ``((nx, ny, nz), (dx, dy, dz), [(grid_name, 'float'|'vec3s', values), ...])``.
    Values are flat X-fastest, Y, Z lists matching ``maya_fluid_vdb.encode_grids``.
    """
    raw_res = _attr(cmds, shape, "resolution", (10, 10, 10))
    raw_dims = _attr(cmds, shape, "dimensions", (10.0, 10.0, 10.0))
    is_2d = bool(_attr(cmds, shape, "is2d", False))

    if isinstance(raw_res, (tuple, list)) and len(raw_res) >= 3:
        nx, ny, nz = int(raw_res[0]), int(raw_res[1]), int(raw_res[2])
    elif isinstance(raw_res, (tuple, list)) and len(raw_res) == 2:
        nx, ny, nz = int(raw_res[0]), int(raw_res[1]), 1
    else:
        nx, ny, nz = 10, 10, 1 if is_2d else 10
    if is_2d:
        nz = max(1, nz)

    if isinstance(raw_dims, (tuple, list)) and len(raw_dims) >= 3:
        dx, dy, dz = float(raw_dims[0]), float(raw_dims[1]), float(raw_dims[2])
    elif isinstance(raw_dims, (tuple, list)) and len(raw_dims) == 2:
        dx, dy, dz = float(raw_dims[0]), float(raw_dims[1]), 1.0
    else:
        dx, dy, dz = 10.0, 10.0, 1.0 if is_2d else 10.0
    if dz <= 0.0:
        dz = 1.0

    count = nx * ny * nz
    grids: list[tuple[str, str, list[float]]] = []

    if int(_attr(cmds, shape, "densityMethod", 0) or 0) in _ACTIVE_GRID_METHODS:
        vals = _read_fluid_attr(cmds, shape, "density", count)
        if vals is not None:
            grids.append(("density", "float", vals))

    if int(_attr(cmds, shape, "temperatureMethod", 0) or 0) in _ACTIVE_GRID_METHODS:
        vals = _read_fluid_attr(cmds, shape, "temperature", count)
        if vals is not None:
            grids.append(("temperature", "float", vals))

    if int(_attr(cmds, shape, "fuelMethod", 0) or 0) in _ACTIVE_GRID_METHODS:
        vals = _read_fluid_attr(cmds, shape, "fuel", count)
        if vals is not None:
            grids.append(("fuel", "float", vals))

    if int(_attr(cmds, shape, "velocityMethod", 0) or 0) in _ACTIVE_GRID_METHODS:
        vals = _read_fluid_attr(cmds, shape, "velocity", count * 3)
        if vals is not None:
            grids.append(("vel", "vec3s", vals))

    if int(_attr(cmds, shape, "colorMethod", 0) or 0) in _COLOR_GRID_METHODS:
        vals = _read_fluid_attr(cmds, shape, "color", count * 3)
        if vals is not None:
            grids.append(("color", "vec3s", vals))

    return (nx, ny, nz), (dx, dy, dz), grids


def _visible_fluid_shapes(cmds) -> list[str]:
    if not hasattr(cmds, "allNodeTypes"):
        return []
    registered = set(cmds.allNodeTypes() or [])
    if "fluidShape" not in registered:
        return []
    shapes = cmds.ls(type="fluidShape", long=True, allPaths=True, noIntermediate=True) or []
    if not shapes:
        return []
    if getattr(cmds, "__name__", "") == "maya.cmds":
        import cycles_render as cr

        return cr._visible_scene_paths(shapes)
    return sorted(set(shapes))


# Replicate a 2D fluid's single Z slice into thin slices across the same dz so OpenVDB's trilinear
# filter approximates Arnold's Z-clamped constant slab instead of a 0.75x triangular Z tent.
_FLUID_2D_Z_SLICES = 32


def expand_2d_z_slices(
    resolution: tuple[int, int, int],
    grids: list[tuple[str, str, list[float]]],
    slices: int = _FLUID_2D_Z_SLICES,
) -> tuple[tuple[int, int, int], list[tuple[str, str, list[float]]]]:
    nx, ny, nz = resolution
    if nz != 1 or slices <= 1:
        return resolution, grids
    return (nx, ny, slices), [(name, kind, vals * slices) for name, kind, vals in grids]


def _default_cache_root() -> Path | None:
    env_cache = os.environ.get("SILICA_FLUID_CACHE_DIR") or os.environ.get("XDG_CACHE_HOME")
    if env_cache:
        return Path(env_cache).expanduser() / "Moldavite"
    return None


def author_fluid_shapes(
    cmds,
    stage,
    *,
    materials=None,
    material_warnings=None,
    clay: bool = False,
    frame=None,
    cache_root=None,
    helper=None,
) -> list[str]:
    """Export visible Maya ``fluidShape`` nodes to OpenVDB and author ``UsdVol.Volume`` prims."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, UsdVol

    import cycles_render as cr

    shapes = _visible_fluid_shapes(cmds)
    if not shapes:
        return []

    warnings: list[str] = []
    stage_materials = {}
    if materials is not None:
        for prim in stage.Traverse():
            if prim.IsA(UsdShade.Material):
                stage_materials[prim.GetName()] = UsdShade.Material(prim)

    root_cache = cache_root if cache_root is not None else _default_cache_root()

    for shape in shapes:
        try:
            resolution, dimensions, grids = read_fluid_grids(cmds, shape, frame=frame)
        except Exception as exc:
            warnings.append(f"{shape}: could not read Maya fluid grids ({exc})")
            continue
        if not grids:
            warnings.append(f"{shape}: Maya fluidShape has no active density/temperature/fuel grids to export")
            continue

        vdb_resolution, vdb_grids = expand_2d_z_slices(resolution, grids)
        try:
            vdb_path = maya_fluid_vdb.write_vdb(
                vdb_resolution, dimensions, vdb_grids, cache_root=root_cache, helper=helper,
            )
        except Exception as exc:
            warnings.append(f"{shape}: failed to write OpenVDB cache for Maya fluid ({exc})")
            continue

        usd_path = cr._usd_path_of(cmds, shape)
        parts = [p for p in usd_path.split("/") if p]
        prefix = ""
        for part in parts[:-1]:
            prefix = f"{prefix}/{part}"
            if not stage.GetPrimAtPath(prefix):
                UsdGeom.Xform.Define(stage, prefix)

        vol_schema = UsdVol.Volume.Define(stage, usd_path)
        prim = vol_schema.GetPrim()

        # Author world transform explicitly so fluids render at the right position/orientation/scale
        # even when MayaUSD does not export fluidShape transforms.
        transform = shape.rsplit("|", 1)[0] if "|" in shape else shape
        try:
            m = cmds.getAttr(f"{transform}.worldMatrix[0]")
            if isinstance(m, (list, tuple)) and len(m) == 16:
                xform = UsdGeom.Xformable(prim)
                xform.SetResetXformStack(True)
                op = xform.MakeMatrixXform()
                op.GetAttr().Clear()
                op.Set(Gf.Matrix4d(*[list(m[i:i + 4]) for i in range(0, 16, 4)]))
        except Exception:
            pass

        fields_scope_path = f"{usd_path}/Fields"
        UsdGeom.Scope.Define(stage, fields_scope_path)
        grid_names = [name for name, _, _ in grids]
        for grid_name in grid_names:
            rel_name = cycles_materials.usd_name(grid_name)
            field = UsdVol.OpenVDBAsset.Define(stage, f"{fields_scope_path}/{rel_name}")
            field.CreateFilePathAttr(Sdf.AssetPath(str(vdb_path)))
            field.CreateFieldNameAttr(grid_name)
            vol_schema.CreateFieldRelationship(rel_name, field.GetPrim().GetPath())

        if materials is not None:
            if clay:
                mat_name = "silica_volume_clay"
                if mat_name not in materials:
                    materials[mat_name] = cycles_materials.CyclesMaterial(
                        params={}, volume=cycles_materials.clay_volume_input(), has_surface=False,
                    )
                mat_prim = cr._define_volume_material_prim(stage, stage_materials, mat_name)
            else:
                sg = cr._shading_group_for_volume(cmds, shape)
                sg_mat_name = cycles_materials.material_name(cmds, sg) if sg else None
                existing_sg_prim = stage_materials.get(sg_mat_name) if sg_mat_name else None
                reuse_sg = (
                    sg_mat_name is not None
                    and (sg_mat_name not in materials or not materials[sg_mat_name].has_surface)
                )
                mat_name = sg_mat_name if reuse_sg else f"silica_fluid_{cycles_materials.usd_name(shape)}"
                fluid_warns: list[str] = []
                vol_input = fluid_volume_input(cmds, shape, available_grids=grid_names, warnings=fluid_warns)
                materials[mat_name] = cycles_materials.CyclesMaterial(
                    params={}, volume=vol_input, warnings=fluid_warns, has_surface=False,
                )
                if fluid_warns:
                    if material_warnings is not None:
                        material_warnings.setdefault(sg or shape, []).extend(fluid_warns)
                    else:
                        warnings.extend(fluid_warns)
                if reuse_sg and existing_sg_prim is not None:
                    mat_prim = existing_sg_prim
                else:
                    mat_prim = cr._define_volume_material_prim(stage, stage_materials, mat_name)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_prim)

        api = UsdGeom.PrimvarsAPI(prim)
        step_size = max(0.0, float(_attr(cmds, shape, "aiStepSize", 0.0) or 0.0))
        if step_size > 0.0:
            api.CreatePrimvar(cr.VOLUME_STEP_SIZE_PRIMVAR, Sdf.ValueTypeNames.Float,
                              UsdGeom.Tokens.constant).Set(step_size)
        api.CreatePrimvar(cr.VOLUME_OBJECT_SPACE_PRIMVAR, Sdf.ValueTypeNames.Bool,
                          UsdGeom.Tokens.constant).Set(False)
        # selfShadowing is a Maya software renderer setting. MtoA writes self_shadows off on the
        # container box, but kick still shadows the fluid onto itself (measured: static sphere,
        # distant light, left/right brightness 0.74 in kick), so the volume keeps shadow visibility.

    return warnings
