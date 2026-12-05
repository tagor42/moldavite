"""Moldavite's values for the Cycles viewport's lights, materials, cameras and objects, and its own
curves and mesh light emitters (viewport V2, phases 1-5).

MayaHydra translates Maya lights itself and misses Moldavite's rules: Moldavite's own exposure
attribute, Arnold's colour temperature switch, spot cones, area light size, normalized sphere
lights (see the project notes, Cycles viewport V1). The Hydra scene index in hydra/silica_scene_index.cpp
(silicaSceneIndex.dylib, next to hdCycles) lays values over MayaHydra's light prims; this module
computes them with the final-frame export's own code (maya_usd_lights.usdlux_for_maya_light) and
hands them over through the library's C functions:
  silica_hd_set_light(path, json)   {"params": {...}, "primvars": {...}, "strip_scale": bool,
                                    "lightLink": token, "shadowLink": token}
  silica_hd_remove(path), silica_hd_clear(), silica_hd_count(0|1), silica_hd_api_version()

Prim paths: MayaHydra puts a light at /MayaHydraViewportRenderer/sprims/<DAG path>, one prim per
DAG instance (hydra_light_path). Transforms stay MayaHydra's (live); for point, spot and disk
lights the library takes their scale out, as the export does. A disk's radius includes the mean
world X/Y scale (maya_usd_lights.disk_world_radius). Light attribute changes and lights added or
removed sync again (deferred, once per idle).

Domes: the first visible dome in final-frame export order (Moldavite HDRIs and Arnold skydomes)
is authored as a UsdLux DomeLight at /SilicaViewport/dome. The scene index prunes MayaHydra's
native dome sprims while these overrides run. The USD dome follows light and file attributes,
visibility through the DAG and each instance's world matrix.

Materials: MayaHydra puts a shading group's material at /MayaHydraViewportRenderer/materials/<SG>
(hydra_material_path) as a UsdPreviewSurface network. Moldavite authors the final frame's Cycles
network for it (cycles_materials.read_material / author_networks, render context "cycles") at the
same path on an in-memory stage shared through the UsdUtils stage cache:
  silica_hd_set_material_stage(id), silica_hd_update_materials(all paths json, changed paths json)
Only shading groups whose material or UDIM tiles changed are authored again.
Attribute changes on a shading network's nodes resync that shading group; connection changes
(assignments, new networks) resync all.

Cameras: MayaHydra puts a camera at /MayaHydraViewportRenderer/sprims/<DAG path> with its focal
length and film apertures in millimetres, where hdCycles reads scene units (centimetres): depth of
field came out ten times too strong. With MtoA loaded it also gives Arnold's aiFocusDistance, and
it leaves out Maya's overscan, 2D pan/zoom and camera scale. camera_override gives every
perspective camera Maya's viewing window at the film's own aspect (MFnCamera.getViewingFrustum
with overscan, lens squeeze, pan/zoom and camera scale), so hdCycles, which conforms it to the panel
with the window policy MayaHydra derives from Film Fit (hdcycles-viewport.patch), frames like Maya's
viewport; and the final frame's depth of field rule (MayaUSD writes fStop only with the camera's
depth of field on; Render Settings "enableDof" off sets it to 0; Maya's focusDistance):
  silica_hd_set_camera(path, json)   {"params": {"focalLength": ..., "fStop": ..., ...}}
Scaled perspective cameras bake camera-local Z's world length into their lens and clipping values
and use a rigid transform, as in the final frame. Orthographic panels use MayaHydra's free camera
from the panel's view and projection matrices. The film back's translate under a vertical fit uses
the panel's width: a panel switching camera or, while a camera has a film translate, a resized
panel resyncs the cameras (two Cycles panels on one camera share its prim: the last one counts).

Curves: MayaHydra gives hdCycles Maya's NURBS curves as prims without a type or data, so the
viewport drew none, while the final frame draws every rendered curve as a strand. Moldavite authors
the final frame's strand (cycles_render.curve_strand: the curve's exact cubic Bezier form sampled,
silicaCurveRadius / Tip / Taper widths) as a BasisCurves prim per DAG instance under
/SilicaViewport/curves on the same stage, with the instance's world matrix; the scene index adds
that subtree to the scene (silica_hd_apply_stage). Hidden, templated and LOD-hidden curves and
curves outside the active render layer are left out, as in the final frame (maya_scene.is_dag_visible).
A curve's shape (its CVs, history, radius attributes) recomputes that curve; a moved curve only
gets its new matrix.

Objects: the final frame's per-object flags (cycles_render.object_primvars: render stats as ray
visibility, the Render Settings shadow switch, holdout, shadow catcher) go to MayaHydra's render
items of each mesh shape as constant primvars, which the patched hdCycles applies as the
final-frame driver does (hdcycles-viewport.patch, geometry.inl):
  silica_hd_set_object(shape path, json)   {"primvars": {...}, "material": path or "",
                                          "categories": [...], "collections": {...}}
Mesh lights (cycles_render.mesh_light_specs, the final frame's): a silicaMeshLight mesh's items are
bound to its emission material, an aiMeshLight's emitter is a new mesh prim, both on Moldavite's
stage under /SilicaViewport/meshLights, with the final frame's zero-intensity light (stock
hdCycles' grey fallback sky off; the patched one has no such sky).

Linking: the final frame's Maya illumination and shadow closures supply the lightLink and
shadowLink tokens on analytic lights and included categories on their targets. Mesh emitters
use Hydra collection expressions keyed by lightLink or shadowLink. Link-only changes reuse
the existing light and object overrides and push only changed JSON.

Displaced meshes (the user's choice, 23 November 2026, after measuring bump, true displacement on
MayaHydra's triangles and this; the project notes): the final frame displaces a mesh with a displacement
shader after subdividing it (cycles_render.mesh_subdivision: MtoA's settings, or level 2 at least),
which MayaHydra's triangles cannot show, and MayaHydra gives a mesh UVs only when its Viewport 2.0
shader is textured. So Moldavite authors a copy of each displaced mesh instance under
/SilicaViewport/displaced/meshes as the final frame renders it (geometry, UVs, subdivision, world
matrix, per-face materials, flags, MtoA's per-mesh displacement values), bound to a displaced
variant of its material under /SilicaViewport/displaced/materials (MayaHydra's material stays
without displacement), and hides MayaHydra's items of that instance from every ray. A shape's
geometry plugs re-author its copies, a move only their matrix, a shading network edit only the
variant (in place); SILICA_VIEWPORT_DISPLACEMENT=0 turns this off.

Updates: attribute callbacks on lights, cameras, Moldavite's Render Settings node and shading network
nodes; lights and cameras added or removed; renamed or reparented DAG nodes and renamed shading
groups (MayaHydra's paths are names); the time slider (keyed lights and cameras, animated shading
networks; Maya runs no attribute callback for an evaluated animation). Linker connections, linked
set membership and MtoA link modes also resync linking. All deferred, once per idle.

Redraw: MayaHydra redraws an unconverged viewport from a 0.1 s timer, so a new Cycles image waited
up to 0.1 s for the screen. The library redraws on each new image instead (the patched hdCycles
calls it back; one refresh is queued on Maya's main thread, none while no image arrives), on its
own, without this module; redraw_stats() reports it, SILICA_VIEWPORT_EVENT_REDRAW=0 turns it off.
"""

from __future__ import annotations

import ctypes
import json
import os
import time
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from hashlib import sha256
from pathlib import Path

HYDRA_ROOT = "/MayaHydraViewportRenderer"
LIBRARY = "silicaSceneIndex.dylib"
API_VERSION = 9
MM = 0.1  # MayaHydra lens values are in millimetres, the scene (and Hydra) in centimetres
_SOURCE_CHECK_INTERVAL = 1.0

_STATE: dict = {"lib": None, "lib_error": None, "pushed": {}, "callbacks": [], "light_callbacks": {},
                "pending": False, "active": False, "dirty": set(),
                "stage": None, "stage_id": None, "materials": {}, "material_callbacks": {},
                "source_revisions": {}, "last_source_check": float("-inf"),
                "material_assets": {}, "texture_lease": None, "updating_textures": False,
                "pushed_cameras": {}, "camera_callbacks": {}, "animated_materials": set(),
                "curves": {}, "curve_materials": {}, "curve_callbacks": {}, "animated_curves": set(),
                "pushed_objects": {}, "object_callbacks": {}, "mesh_lights": None, "curve_shadows": True,
                "panel_callbacks": {}, "panel_sizes": {},
                "displaced": {}, "displaced_materials": {}, "displaced_callbacks": {}, "displaced_hidden": set(),
                "animated_displaced": {}, "displaced_scene": None,
                "dome": None, "extra_domes": [], "dome_callbacks": {},
                "light_overrides": {}, "object_overrides": {}, "link_callbacks": {},
                "light_links": {}, "object_links": {}, "link_receivers": {},
                "mesh_emitters": {}, "emissive_meshes": set(), "rendered_lights": {}, "light_parents": set(),
                "ocio_config": None}
KINDS = ("lights", "materials", "cameras", "curves", "objects", "displaced", "links")

# Mesh and transform attributes the objects' flags and mesh lights read (maya_scene.render_stats,
# is_holdout, _is_mesh_light, mesh_light_values, light groups).
OBJECT_ATTRIBUTES = frozenset((
    "primaryVisibility", "castsShadows", "visibleInReflections", "visibleInRefractions", "aiMatte",
    "silicaHoldout", "silicaMeshLight", "silicaLightColor", "silicaLightIntensity", "silicaLightExposure",
    "silicaLightNormalize", "silicaLightVisibleInCamera", "silicaLightGroup", "visibility", "lodVisibility",
    "template", "intermediateObject"))
# The attributes object_overrides reads (the flags; a silicaMeshLight mesh gets no flags).
FLAG_ATTRIBUTES = frozenset(("primaryVisibility", "castsShadows", "visibleInReflections", "visibleInRefractions",
                             "aiMatte", "silicaHoldout", "silicaMeshLight"))
# A mesh light's parents: what hides it or takes it out of the render layer.
MESH_LIGHT_PARENT_ATTRIBUTES = frozenset(("visibility", "lodVisibility", "template", "renderLayerInfo"))
# Moldavite's Render Settings attributes the objects and curves follow.
OBJECT_GLOBALS = frozenset(("enableShadows", "shadingMode", "fallbackIgnoresMeshLights"))
SILICA_ROOT = "/SilicaViewport"  # Moldavite's own prims (hydra/silica_scene_index.cpp)
DOME_PATH = f"{SILICA_ROOT}/dome"
DOME_KINDS = ("ambientLight", "aiSkyDomeLight")
DOME_ATTRIBUTES = MESH_LIGHT_PARENT_ATTRIBUTES | frozenset((
    "intermediateObject", "intensity", "exposure", "aiExposure", "cameraVisibility", "camera",
    "aiCastShadows", "aiUseColorTemperature", "aiColorTemperature",
    "color", "colorR", "colorG", "colorB", "silicaHdriTexture", "fileTextureName", "colorSpace"))

# Curve shape plugs a new strand comes from (not worldSpace: a moved curve only needs its matrix),
# and node attributes that decide whether and how wide a curve or hair system renders.
HAIR_CURVE_TYPES = ("nurbsCurve", "xgmSplineDescription", "pfxHair")
CURVE_SHAPE_PLUGS = frozenset(("create", "controlPoints", "local", "degree", "spans", "form",
                               "outSplineData", "renderHairs", "outputRenderHairs"))
CURVE_VISIBILITY_ATTRIBUTES = frozenset(("visibility", "lodVisibility", "template", "intermediateObject"))
CURVE_RADIUS_ATTRIBUTES = frozenset(("silicaCurveRadius", "silicaCurveTipRadius", "silicaCurveTaper",
                                     "aiRenderCurve", "aiCurveWidth", "aiSampleRate", "aiOverrideShader",
                                     "aiOverrideHair", "widthScale", "hairWidth", "hairWidthScale",
                                     "subSegments", "hairsPerClump", "displayPercent"))

# Camera shape plugs that affect the override. World transform changes are watched separately.
CAMERA_ATTRIBUTES = frozenset((
    "focalLength", "fStop", "focusDistance", "depthOfField", "horizontalFilmAperture", "verticalFilmAperture",
    "horizontalFilmOffset", "verticalFilmOffset", "filmFit", "filmFitOffset", "overscan", "lensSqueezeRatio",
    "panZoomEnabled", "horizontalPan", "verticalPan", "zoom", "cameraScale", "preScale", "postScale",
    "filmTranslateH", "filmTranslateV", "shakeEnabled", "horizontalShake", "verticalShake", "orthographic",
    "nearClipPlane", "farClipPlane"))


# --------------------------------------------------------------------------- pure

def _sdf_name(name: str) -> str:
    """A DAG node name as a USD prim name (MayaHydra: characters USD does not allow become "_")."""
    clean = "".join(c if c.isalnum() or c == "_" else "_" for c in name)
    return clean if clean and not clean[0].isdigit() else f"_{clean}"


def hydra_material_path(shading_group: str) -> str:
    """MayaHydra's material prim path of a shading group ("rig:SkinSG" ->
    "/MayaHydraViewportRenderer/materials/rig_SkinSG")."""
    return f"{HYDRA_ROOT}/materials/" + _sdf_name(shading_group.split("|")[-1])


def material_signature(material) -> str:
    """Hash material values and serialize each reachable shader node once."""
    from cycles_graph import Output
    import cycles_materials

    nodes = []
    indices = {}

    def snapshot(value):
        if isinstance(value, Output):
            key = id(value.node)
            if key not in indices:
                indices[key] = len(nodes)
                nodes.append(value.node)
            return ("Output", indices[key], value.socket, value.kind, value.animated)
        if is_dataclass(value):
            return type(value).__name__, tuple((field.name, snapshot(getattr(value, field.name)))
                                              for field in fields(value))
        if isinstance(value, dict):
            return {key: snapshot(item) for key, item in value.items()}
        if isinstance(value, list):
            return [snapshot(item) for item in value]
        if isinstance(value, tuple):
            return tuple(snapshot(item) for item in value)
        return value

    material_values = snapshot(material)
    # A node's inputs can append more nodes. Connections use traversal indices, which
    # preserve sharing and stay stable when the same graph is rebuilt in new objects.
    node_values = [(node.name, node.id, snapshot(node.inputs), node.filtered_source) for node in nodes]
    values = material_values, node_values, cycles_materials.legacy_udim_tiles(material)
    return sha256(repr(values).encode()).hexdigest()


def _watch_material_sources(group, material, *, displaced=False):
    from cycles_materials import material_graph_nodes

    watches = _STATE["source_revisions"]
    key = (group, displaced)
    nodes = tuple(material_graph_nodes(material)) if material else ()
    sources = {node.filtered_source for node in nodes if node.filtered_source is not None}
    if sources:
        watches[key] = sources
    else:
        watches.pop(key, None)
    assets = _STATE["material_assets"]
    if sources:
        assets[key] = {value for node in nodes if node.id == "cycles:image_texture"
                       for name, value in node.inputs if name == "filename"}
    else:
        assets.pop(key, None)


@contextmanager
def _viewport_texture_update():
    from cycles_texture_cache import TextureLease

    if _STATE["updating_textures"]:
        yield
        return
    with TextureLease() as pending, pending.collect():
        _STATE["updating_textures"] = True
        try:
            yield
        finally:
            _STATE["updating_textures"] = False
            current = _STATE["texture_lease"]
            if current is None and pending.fds():
                current = _STATE["texture_lease"] = TextureLease()
            if current is not None and (pending.fds() or current.fds()):
                paths = {path for assets in _STATE["material_assets"].values() for path in assets}
                current.update_assets(paths, pending)


def _check_material_sources(*_args):
    if not _STATE["active"] or not _STATE["source_revisions"]:
        return
    now = time.monotonic()
    if now - _STATE["last_source_check"] < _SOURCE_CHECK_INTERVAL:
        return
    from cycles_graph import texture_revisions, udim_tiles

    _STATE["last_source_check"] = now
    current = {}
    for (group, _), sources in _STATE["source_revisions"].items():
        for source in sources:
            if source.path not in current:
                current[source.path] = texture_revisions(source.path, udim_tiles(source.path))
            if current[source.path] != source.revisions:
                _schedule(f"material:{group}")
                break


def hydra_sprim_path(shape: str) -> str:
    """MayaHydra's prim path of a light or camera shape's DAG path ("|areaLight1|Key" ->
    "/MayaHydraViewportRenderer/sprims/areaLight1/Key")."""
    parts = [p for p in shape.split("|") if p]
    return f"{HYDRA_ROOT}/sprims/" + "/".join(_sdf_name(p) for p in parts)


hydra_light_path = hydra_sprim_path


def hydra_rprim_path(shape: str) -> str:
    """MayaHydra's path of a shape's render items' parent ("|Ball|BallShape" ->
    "/MayaHydraViewportRenderer/rprims/Ball/BallShape"; the items are StandardShadedItem_<n>)."""
    parts = [p for p in shape.split("|") if p]
    return f"{HYDRA_ROOT}/rprims/" + "/".join(_sdf_name(p) for p in parts)


def curve_prim_path(dag_path: str) -> str:
    """Moldavite's prim for a curve's DAG instance: one level under /SilicaViewport/curves, so its
    transform is the instance's world matrix; the shape's name and a digest of the full path keep
    instances and same-named curves apart ("|grp|Strand0|curveShape1" ->
    "/SilicaViewport/curves/curveShape1_<12 hex digits>")."""
    import hashlib

    digest = hashlib.sha1(dag_path.encode()).hexdigest()[:12]
    return f"{SILICA_ROOT}/curves/{_sdf_name(dag_path.split('|')[-1])}_{digest}"


def curve_material_path(name: str) -> str:
    """Self-contained viewport material prim path for curves and hair shapes."""
    return f"{SILICA_ROOT}/curves/materials/" + _sdf_name(name.split("|")[-1])


def camera_override(focal_mm: float, window, fstop: float, focus_distance: float, depth_of_field: bool) -> dict:
    """The scene index's values for a perspective camera. window: Maya's viewing window
    (left, right, bottom, top) at unit distance, at the film's aspect; focus_distance in cm;
    depth_of_field: the camera's and Render Settings' switches together. Lens values in scene
    units (cm): hdCycles' aperture is focalLength / (2 fStop), as in the final frame (whose USD
    camera MayaUSD writes in tenths of a centimetre)."""
    left, right, bottom, top = (float(v) for v in window)
    focal = float(focal_mm) * MM
    return {"params": {
        "focalLength": focal,
        "horizontalAperture": (right - left) * focal,
        "verticalAperture": (top - bottom) * focal,
        "horizontalApertureOffset": (left + right) / 2 * focal,
        "verticalApertureOffset": (bottom + top) / 2 * focal,
        "fStop": float(fstop) if depth_of_field and fstop > 0 else 0.0,
        "focusDistance": float(focus_distance),
    }}


def _json_value(value):
    if isinstance(value, tuple):
        return [float(v) for v in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    return str(value)


def light_override(kind: str, attrs: dict, matrix: list[float] | None = None) -> dict | None:
    """Final-frame values for the lights we overlay on MayaHydra sprims. ``matrix`` is the light's
    world matrix (16 floats). Disk lights bake its X/Y scale into the radius and strip it."""
    import maya_usd_lights

    if kind in DOME_KINDS or kind not in maya_usd_lights.SUPPORTED:
        return None
    light = maya_usd_lights.usdlux_for_maya_light(kind, attrs, viewport=True)
    if light is None:
        return None
    params = {key: _json_value(value) for key, value in light.inputs.items()}
    # These MayaHydra light adapters keep their camera behavior (see the scene notes).
    params.update({key: _json_value(value) for key, value in light.attrs.items()
                   if key != maya_usd_lights.CAMERA_VISIBILITY_ATTR})
    strip_scale = bool(light.strip_scale)
    if light.usd_type == "DiskLight":
        strip_scale = True
        if matrix is not None:
            params["radius"] = maya_usd_lights.disk_world_radius(params["radius"], matrix)
    return {"params": params, "primvars": {key: _json_value(value) for key, value in light.primvars.items()},
            "strip_scale": strip_scale}


def overrides_for(lights: list[dict]) -> dict[str, dict]:
    """{prim path: override} for maya_usd_lights.maya_lights() entries Moldavite renders."""
    out = {}
    for entry in lights:
        attrs = entry.get("attrs")
        if attrs is None:
            continue
        override = light_override(entry["kind"], attrs, entry.get("matrix"))
        if override is not None:
            out[hydra_light_path(entry["shape"])] = override
    return out


def camera_lens(shape: str, enable_dof: bool = True, panel_aspect: float | None = None) -> dict | None:
    """camera_override for a Maya camera shape (DAG path), or None for an orthographic one.
    panel_aspect: the aspect of a Cycles panel looking through it, for the film back's translate,
    which Maya's viewport scales by the window fitted to the panel (only a vertical fit makes it
    differ from the film's; _watch_panels resyncs a resized panel)."""
    import maya.api.OpenMaya as om

    import cycles_render

    selection = om.MSelectionList()
    selection.add(shape)
    dag = selection.getDagPath(0)
    fn = om.MFnCamera(dag)
    if fn.isOrtho():
        return None
    # Maya's viewport leaves the lens squeeze out and applies the film back (as the final frame).
    film_aspect = fn.horizontalFilmAperture / fn.verticalFilmAperture
    near = fn.nearClippingPlane
    window = [v / near for v in fn.getViewingFrustum(film_aspect, True, False, True)]
    node = om.MFnDependencyNode(fn.object())
    translate = [node.findPlug(name, False).asDouble() for name in ("filmTranslateH", "filmTranslateV")]
    half_width = None
    if panel_aspect and any(translate):
        left, right, _bottom, _top = fn.getViewingFrustum(float(panel_aspect), True, False, True)
        half_width = (right - left) / 2 / near
    window = cycles_render.apply_film_back(window, fn.preScale, fn.postScale, *translate, translate_half_width=half_width)
    matrix = dag.inclusiveMatrix()
    axes = [tuple(matrix.getElement(i, j) for j in range(3)) for i in range(3)]
    scale, strip_scale, warning = cycles_render.camera_transform_scale(axes)
    override = camera_override(fn.focalLength * scale, window, fn.fStop, fn.focusDistance * scale,
                               bool(fn.isDepthOfField) and bool(enable_dof))
    if strip_scale:
        override["params"]["clippingRange"] = [near * scale, fn.farClippingPlane * scale]
        override["strip_scale"] = True
    if warning:
        cycles_render.print_warnings({f"viewport camera {shape}": [warning]}, once=True)
    return override


def _panel_aspects(cmds) -> dict[str, float]:
    """{camera shape (long DAG path): width / height} of the Cycles panels looking through it."""
    aspects = {}
    try:
        import maya.api.OpenMayaUI as omui

        import silica_viewport
    except ImportError:
        return aspects
    for panel in silica_viewport.silica_panels():
        try:
            camera = cmds.modelPanel(panel, query=True, camera=True)
            shapes = ([camera] if cmds.objectType(camera, isAType="camera")
                      else cmds.listRelatives(camera, shapes=True, type="camera", fullPath=True) or [])
            view = omui.M3dView.getM3dViewFromModelPanel(panel)
            if shapes and view.portHeight() > 0:
                aspects[cmds.ls(shapes[0], long=True)[0]] = view.portWidth() / view.portHeight()
        except RuntimeError:
            continue
    return aspects


def camera_overrides(cmds) -> dict[str, dict]:
    """{prim path: override} for every perspective camera (each DAG instance)."""
    import silica_maya

    enable_dof = True
    if cmds.objExists(silica_maya.GLOBALS_NODE) and cmds.attributeQuery("enableDof", node=silica_maya.GLOBALS_NODE,
                                                                       exists=True):
        enable_dof = bool(cmds.getAttr(f"{silica_maya.GLOBALS_NODE}.enableDof"))
    out = {}
    aspects = _panel_aspects(cmds)
    for shape in cmds.ls(type="camera", long=True, allPaths=True) or []:
        try:
            override = camera_lens(shape, enable_dof, aspects.get(shape))
        except (RuntimeError, ZeroDivisionError) as exc:  # a broken camera keeps MayaHydra's values
            print(f"[Moldavite] viewport: {shape} keeps MayaHydra's camera values ({exc})")
            continue
        if override is not None:
            out[hydra_sprim_path(shape)] = override
    return out


# --------------------------------------------------------------------------- library

def _library_path() -> Path | None:
    import cycles_render

    install = cycles_render.find_install()
    if install is None:
        return None
    path = install.hydra_plugins / LIBRARY
    return path if path.is_file() else None


def library():
    """The scene index library (loaded once; MayaHydra has normally loaded it already), or None."""
    if _STATE["lib"] is not None or _STATE["lib_error"]:
        return _STATE["lib"]
    path = _library_path()
    if path is None:
        _STATE["lib_error"] = f"{LIBRARY} is not built (hydra/build-silica-hydra.zsh)"
        return None
    try:
        lib = ctypes.CDLL(str(path))
        if lib.silica_hd_api_version() != API_VERSION:
            raise OSError(f"{LIBRARY} API {lib.silica_hd_api_version()}, Moldavite expects {API_VERSION}")
        lib.silica_hd_set_light.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.silica_hd_set_light.restype = ctypes.c_int
        lib.silica_hd_set_camera.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.silica_hd_set_camera.restype = ctypes.c_int
        lib.silica_hd_describe.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.silica_hd_describe.restype = ctypes.c_int
        lib.silica_hd_apply_stage.restype = ctypes.c_int
        lib.silica_hd_prune_native_domes.argtypes = [ctypes.c_int]
        lib.silica_hd_prune_native_domes.restype = None
        lib.silica_hd_set_object.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.silica_hd_set_object.restype = ctypes.c_int
        lib.silica_hd_remove.argtypes = [ctypes.c_char_p]
        lib.silica_hd_count.argtypes = [ctypes.c_int]
        lib.silica_hd_count.restype = ctypes.c_int
        lib.silica_hd_set_material_stage.argtypes = [ctypes.c_long]
        lib.silica_hd_set_material_stage.restype = ctypes.c_int
        lib.silica_hd_update_materials.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.silica_hd_update_materials.restype = ctypes.c_int
        lib.silica_hd_set_redraw.argtypes = [ctypes.c_int]
        lib.silica_hd_set_redraw.restype = ctypes.c_int
        lib.silica_hd_redraw_stats.argtypes = [ctypes.c_int]
        lib.silica_hd_redraw_stats.restype = ctypes.c_longlong
        lib.silica_hd_redraw_now.restype = ctypes.c_int
    except (OSError, AttributeError) as exc:
        _STATE["lib_error"] = str(exc)
        return None
    _STATE["lib"] = lib
    return lib


def available() -> bool:
    return library() is not None


def push(overrides: dict[str, dict], kind: str = "light") -> dict:
    """Hand overrides to the library: set the changed ones, remove the ones no longer there.
    kind: "light", "camera" or "object" (each kind's overrides are pushed as a whole). Returns
    {"set": [...], "removed": [...]}."""
    lib = library()
    if lib is None:
        return {"set": [], "removed": []}
    pushed = _STATE[{"camera": "pushed_cameras", "object": "pushed_objects"}.get(kind, "pushed")]
    setter = {"camera": lib.silica_hd_set_camera, "object": lib.silica_hd_set_object}.get(kind, lib.silica_hd_set_light)
    changed = []
    for path, override in overrides.items():
        try:
            text = json.dumps(override, sort_keys=True, allow_nan=False)
        except ValueError:  # NaN / infinity in an attribute: MayaHydra's own values stay
            print(f"[Moldavite] viewport: {path} has a value that is not a number; Moldavite's {kind} values skip it")
            continue
        if pushed.get(path) != text:
            if setter(path.encode(), text.encode()) != 0:
                print(f"[Moldavite] viewport: the scene index refused {path}")
                continue
            pushed[path] = text
            changed.append(path)
    removed = [path for path in pushed if path not in overrides]
    for path in removed:
        lib.silica_hd_remove(path.encode())
        del pushed[path]
    return {"set": changed, "removed": removed}


def clear() -> None:
    lib = library()
    if lib is not None:
        lib.silica_hd_clear()
    _STATE["pushed"] = {}
    _STATE["pushed_cameras"] = {}
    _STATE["pushed_objects"] = {}
    for key in ("light_overrides", "object_overrides", "light_links", "object_links", "link_receivers",
                "mesh_emitters", "rendered_lights"):
        _STATE[key] = {}
    _STATE["emissive_meshes"], _STATE["light_parents"] = set(), set()
    _STATE["mesh_lights"] = None
    _STATE["dome"], _STATE["extra_domes"] = None, []
    stage = _STATE.get("stage")
    if stage is not None and stage.GetPrimAtPath(SILICA_ROOT):
        stage.RemovePrim(SILICA_ROOT)
        if lib is not None:
            lib.silica_hd_apply_stage()
    _STATE["curves"] = {}
    _STATE["curve_materials"] = {}
    _STATE["displaced"], _STATE["displaced_materials"], _STATE["displaced_hidden"] = {}, {}, set()
    _STATE["animated_displaced"], _STATE["displaced_scene"] = {}, None
    _STATE["mesh_light_materials"] = {}
    _STATE["mesh_light_count"] = 0
    _STATE["object_flags"] = None
    _STATE["animated_curves"] = set()
    for path in list(_STATE.get("materials", {})):
        if stage is not None:
            stage.RemovePrim(path)
    _STATE["materials"] = {}
    _STATE["source_revisions"] = {}
    _STATE["last_source_check"] = float("-inf")
    _STATE["material_assets"] = {}
    texture_lease, _STATE["texture_lease"] = _STATE["texture_lease"], None
    if texture_lease is not None:
        texture_lease.close()


# --------------------------------------------------------------------------- materials

def _material_stage():
    """The in-memory stage Moldavite's material networks are on, in the UsdUtils stage cache; the
    library is told its id once."""
    if _STATE["stage"] is None:
        from pxr import Usd, UsdGeom, UsdUtils

        stage = Usd.Stage.CreateInMemory("silicaViewportMaterials.usda")
        UsdGeom.Scope.Define(stage, HYDRA_ROOT)
        UsdGeom.Scope.Define(stage, f"{HYDRA_ROOT}/materials")
        _STATE["stage"] = stage
        _STATE["stage_id"] = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
        _STATE["stage_told"] = False
    lib = library()
    if lib is not None and not _STATE.get("stage_told"):
        if lib.silica_hd_set_material_stage(_STATE["stage_id"]) != 0:
            raise RuntimeError("the scene index library does not find Moldavite's material stage")
        _STATE["stage_told"] = True
    return _STATE["stage"]


def animated_networks(cmds, networks: dict) -> set[str]:
    """The shading groups whose network has an animation curve, expression or time node (they follow the
    time slider)."""
    animated = set()
    for sg, (_shader, nodes) in networks.items():
        if any(cmds.objectType(n, isAType="animCurve") or cmds.objectType(n) in ("expression", "time")
               for n in nodes if cmds.objExists(n)):
            animated.add(sg)
    return animated


def shading_networks(cmds, shading_groups=None) -> dict[str, tuple[str, list[str]]]:
    """{shading group: (surface shader, nodes of its network)} for shading groups with a surface
    shader (all, or the given ones). The displacement shader's network is in it too (the viewport's
    displaced meshes follow it)."""
    out = {}
    for sg in (shading_groups if shading_groups is not None else cmds.ls(type="shadingEngine") or []):
        if not cmds.objExists(sg):
            continue
        shaders = cmds.listConnections(f"{sg}.surfaceShader", source=True, destination=False) or []
        if not shaders:
            continue
        nodes = [sg, shaders[0], *(cmds.listHistory(shaders[0]) or [])]
        for disp in cmds.listConnections(f"{sg}.displacementShader", source=True, destination=False) or []:
            nodes += [disp, *(cmds.listHistory(disp) or [])]
        out[sg] = (shaders[0], list(dict.fromkeys(nodes)))
    return out


def _network_layout(prim) -> tuple:
    """A material network's structure: each shader's id and its inputs' types and connections, the
    material's outputs and their sources. Tile lists also require a new image handle."""
    from pxr import UsdShade

    def sources(attr):
        return tuple(sorted(f"{s.source.GetPath().name}.{s.sourceName}" for s in attr.GetConnectedSources()[0]))

    shaders = []
    for child in prim.GetChildren():
        shader = UsdShade.Shader(child)
        if not shader:
            continue
        shader_id = shader.GetIdAttr().Get()
        inputs = tuple(sorted((i.GetBaseName(), str(i.GetTypeName()), sources(i),
                               tuple(i.Get() or ()) if shader_id == "cycles:image_texture" and
                               i.GetBaseName() == "tiles" else ())
                              for i in shader.GetInputs()))
        shaders.append((child.GetName(), shader_id, inputs))
    outputs = tuple(sorted((o.GetBaseName(), sources(o)) for o in UsdShade.Material(prim).GetOutputs()))
    return tuple(sorted(shaders)), outputs


def update_material_in_place(stage, path: str, material) -> bool:
    """Give the material prim at path the new network's values without re-creating it, when only
    values changed (the same nodes, inputs and connections): a re-created material makes Hydra
    bind the meshes again, and the displaced ones were diced again for a colour change. False
    (nothing changed) when the network's structure differs: the caller authors it again."""
    from pxr import Usd, UsdShade

    import cycles_materials

    current = stage.GetPrimAtPath(path)
    if not current:
        return False
    scratch = Usd.Stage.CreateInMemory()
    prim = UsdShade.Material.Define(scratch, path).GetPrim()
    cycles_materials.author_networks(scratch, {prim.GetName(): material}, prims=[prim])
    if _network_layout(prim) != _network_layout(current):
        return False
    for child in prim.GetChildren():
        target = UsdShade.Shader(current.GetChild(child.GetName()))
        for new in UsdShade.Shader(child).GetInputs():
            if new.HasConnectedSource():
                continue
            value, old = new.Get(), target.GetInput(new.GetBaseName())
            if old.Get() != value:
                old.Set(value)
    return True


def push_materials(materials: dict[str, object], full: bool) -> dict:
    """Author changed Cycles networks on the shared stage and tell the library. materials:
    {MayaHydra material path: CyclesMaterial or None (MayaHydra's own network stays)}; full: the
    scene's whole set (paths missing from it stop being overridden), else only these changed."""
    from pxr import UsdShade

    import cycles_materials

    lib = library()
    if lib is None:
        return {"set": [], "removed": []}
    stage = _material_stage()
    known = _STATE["materials"]
    changed, removed = [], []
    for path, material in materials.items():
        signature = material_signature(material) if material is not None else None
        if known.get(path) == signature:
            continue
        try:
            in_place = material is not None and path in known and update_material_in_place(stage, path, material)
        except Exception as exc:  # authored again below (its own error is reported there)
            print(f"[Moldavite] viewport: {path} is authored again ({exc})")
            in_place = False
        if in_place:
            known[path] = signature
            changed.append(path)
            continue
        stage.RemovePrim(path)
        if material is None:
            if known.pop(path, None) is not None:
                removed.append(path)
            continue
        try:
            prim = UsdShade.Material.Define(stage, path).GetPrim()
            cycles_materials.author_networks(stage, {prim.GetName(): material}, prims=[prim])
        except Exception as exc:  # this one keeps MayaHydra's material; the others still go
            print(f"[Moldavite] viewport: {path} keeps MayaHydra's material ({exc})")
            stage.RemovePrim(path)
            if known.pop(path, None) is not None:
                removed.append(path)
            continue
        known[path] = signature
        changed.append(path)
    if full:
        for path in [p for p in known if p not in materials]:
            stage.RemovePrim(path)
            del known[path]
            removed.append(path)
    if changed or removed:
        if lib.silica_hd_update_materials(json.dumps(sorted(known)).encode(),
                                          json.dumps(sorted(changed + removed)).encode()) != 0:
            raise RuntimeError("silica_hd_update_materials refused the material paths")
    return {"set": changed, "removed": removed}


def resync_materials_for_deform_aov() -> int:
    """Dirty every overridden material so hdCycles rebuilds its ShaderGraph (adding or dropping
    the MetalFX silica_dP AOV chain) and re-pulls bound mesh primvars."""
    if not _STATE["active"]:
        return 0
    lib = library()
    if lib is None:
        return 0
    known = sorted(_STATE["materials"])
    if known:
        payload = json.dumps(known).encode()
        if lib.silica_hd_update_materials(payload, payload) != 0:
            raise RuntimeError("silica_hd_update_materials refused the material paths")
    had_extra = False
    if _STATE["displaced_materials"]:
        _STATE["displaced_materials"] = {}
        _schedule("displaced")
        had_extra = True
    if _STATE["curve_materials"]:
        _STATE["curve_materials"] = {}
        _schedule("curves")
        had_extra = True
    if known or had_extra:
        _refresh_viewports()
    return len(known)


def sync_materials(shading_groups=None, *, translator=None) -> dict:
    """Moldavite's Cycles networks for the scene's shading groups (all, or the given ones)."""
    with _viewport_texture_update():
        return _sync_materials(shading_groups, translator=translator)


def _sync_materials(shading_groups, *, translator) -> dict:
    from maya import cmds

    import cycles_materials

    networks = {sg: network for sg, network in shading_networks(cmds, shading_groups).items()
                if cmds.sets(sg, query=True)}
    translator = translator or cycles_materials.material_translator(cmds)
    materials = {}
    for sg, (shader, _nodes) in networks.items():
        try:
            materials[hydra_material_path(sg)] = cycles_materials.read_material(cmds, shader, translator=translator)
        except Exception as exc:  # one material must not stop the others: MayaHydra's stays
            print(f"[Moldavite] viewport: {sg} keeps MayaHydra's material ({exc})")
            materials[hydra_material_path(sg)] = None
    if shading_groups is not None:  # gone shading groups
        for sg in shading_groups:
            if sg not in networks:
                materials[hydra_material_path(sg)] = None
    result = push_materials(materials, full=shading_groups is None)
    known = _STATE["materials"]
    groups = (set(networks) | {g for (g, displaced) in _STATE["source_revisions"] if not displaced}
              if shading_groups is None else shading_groups)
    assigned = []
    for sg in groups:
        path = hydra_material_path(sg)
        material = materials.get(path) if path in known and sg in networks else None
        _watch_material_sources(sg, material)
        if material is not None:
            assigned.append(material)
    _warn_material_color_space(assigned)
    _watch_materials(networks, full=shading_groups is None)
    animated = animated_networks(cmds, networks)
    if shading_groups is None:
        _STATE["animated_materials"] = animated
    else:
        _STATE["animated_materials"] = (_STATE["animated_materials"] - set(shading_groups)) | animated
    return result


def _warn_material_color_space(materials):
    import cycles_materials
    import cycles_render

    if warning := cycles_materials.color_management_warning(materials):
        cycles_render.print_warnings({"color management": [warning]}, once=True)


def _warn_displaced_color_space(stage, materials):
    import cycles_render

    paths = {displaced_material_path(sg): material for sg, material in materials.items()}
    if warning := cycles_render.assigned_color_management_warning(stage, paths):
        cycles_render.print_warnings({"color management": [warning]}, once=True)


def _watch_materials(networks: dict, full: bool) -> None:
    """Attribute callbacks on the nodes of the shading networks: a change resyncs the shading
    groups that node is in. Keyed by node (MObjectHandle), with the shading groups it feeds."""
    import maya.api.OpenMaya as om

    watched = _STATE["material_callbacks"]
    users: dict[int, set] = {} if full else {k: set(v[2]) for k, v in watched.items()}
    nodes: dict[int, object] = {}
    for sg, (_shader, members) in networks.items():
        for name in members:
            selection = om.MSelectionList()
            try:
                selection.add(name)
            except RuntimeError:
                continue
            node = selection.getDependNode(0)
            key = om.MObjectHandle(node).hashCode()
            users.setdefault(key, set()).add(sg)
            nodes[key] = node
    for key in list(watched):
        callback, handle, _sgs = watched[key]
        if (full and key not in users) or not handle.isValid():
            try:
                om.MMessage.removeCallback(callback)
            except RuntimeError:
                pass
            del watched[key]
    for key, sgs in users.items():
        if key in watched:
            watched[key] = (watched[key][0], watched[key][1], sgs)
        elif key in nodes:
            callback = om.MNodeMessage.addAttributeChangedCallback(nodes[key], _on_material_attribute, key)
            watched[key] = (callback, om.MObjectHandle(nodes[key]), sgs)


def _on_material_attribute(_message, plug, _other, key) -> None:
    entry = _STATE["material_callbacks"].get(key)
    if entry is not None:
        for sg in entry[2]:
            _schedule(f"material:{sg}")
    if plug.partialName(useLongNames=True) == "silicaShadowCatcher":  # an object flag (catchers)
        _schedule("objects")


def _on_connection(source, destination, _made, _client) -> None:
    """Sync the groups affected by a network rewire or a material assignment."""
    import maya.api.OpenMaya as om

    if source.node().hasFn(om.MFn.kLightLink) or destination.node().hasFn(om.MFn.kLightLink):
        _schedule("links")
        return
    names = (source.partialName(useLongNames=True), destination.partialName(useLongNames=True))
    if names[1].startswith("dagSetMembers") or names[0].startswith("instObjGroups"):
        if destination.node().hasFn(om.MFn.kShadingEngine):
            _schedule(f"material:{om.MFnDependencyNode(destination.node()).name()}")
        _schedule("objects")  # an assignment: which shaders (shadow catchers) an object's faces have
        _schedule("displaced")  # and which meshes are displaced
        return
    for plug in (source, destination):  # a shading group's own plugs first (its shaders connected or not)
        node = plug.node()
        if node.hasFn(om.MFn.kShadingEngine):
            _schedule(f"material:{om.MFnDependencyNode(node).name()}")
            _schedule("objects")  # another shader: a shadow catcher or not
            _schedule("displaced")  # another displacement shader, or none
            return
    for plug in (source, destination):
        node = plug.node()
        entry = _STATE["material_callbacks"].get(om.MObjectHandle(node).hashCode())
        if entry is not None:
            for sg in entry[2]:
                _schedule(f"material:{sg}")
            return


# --------------------------------------------------------------------------- curves

def _registered_hair_curve_types(cmds) -> list[str]:
    registered = set(cmds.allNodeTypes() or [])
    return [kind for kind in HAIR_CURVE_TYPES if kind in registered]


def _all_hair_curve_shapes(cmds, *, no_intermediate: bool = False) -> list[str]:
    kinds = _registered_hair_curve_types(cmds)
    if not kinds:
        return []
    return cmds.ls(type=kinds, long=True, allPaths=True, noIntermediate=no_intermediate) or []


def render_curves(cmds) -> list[str]:
    """The NURBS curves, XGen interactive grooms (``xgmSplineDescription``), and nHair
    (``pfxHair``) instances the final frame renders: visible, not templated or LOD-hidden, in the
    active render layer, excluding follicle guide curves and output curves superseded by pfxHair."""
    import maya.api.OpenMaya as om

    import cycles_hair
    import maya_scene

    members = maya_scene.get_active_render_layer_members()
    out = []
    for shape in _all_hair_curve_shapes(cmds, no_intermediate=True):
        selection = om.MSelectionList()
        selection.add(shape)
        if not maya_scene.is_dag_visible(selection.getDagPath(0), members):
            continue
        if cmds.nodeType(shape) == "nurbsCurve":
            info = cycles_hair.nurbs_curve_follicle_info(cmds, shape)
            attrs = cycles_hair.nurbs_curve_attrs(cmds, shape)
            if not cycles_hair.nurbs_curve_should_render(attrs, role=info["role"],
                                                         has_visible_pfx=info["has_visible_pfx"]):
                continue
        out.append(shape)
    return out


def _world_matrix(path: str) -> list[float]:
    import maya.api.OpenMaya as om

    selection = om.MSelectionList()
    selection.add(path)
    return list(selection.getDagPath(0).inclusiveMatrix())


def _author_curve(stage, path: str, strand, matrix) -> None:
    from pxr import UsdGeom

    import cycles_render

    prim = stage.DefinePrim(curve_prim_path(path), "BasisCurves")
    cycles_render.author_basis_curves(prim, *strand)
    UsdGeom.Xformable(prim).MakeMatrixXform().Set(_gf_matrix(matrix))


def _author_hair_curve(stage, path: str, data, matrix=None) -> None:
    from pxr import UsdGeom

    import cycles_hair

    prim = stage.DefinePrim(curve_prim_path(path), "BasisCurves")
    cycles_hair.author_hair_prim(prim, data)
    xform = UsdGeom.Xformable(prim)
    if matrix is not None:
        xform.MakeMatrixXform().Set(_gf_matrix(matrix))
    else:
        xform.ClearXformOpOrder()


def _author_curve_material(stage, key: str, material):
    from pxr import UsdGeom, UsdShade

    import cycles_materials

    mat_path = curve_material_path(key)
    if not stage.GetPrimAtPath(f"{SILICA_ROOT}/curves/materials"):
        UsdGeom.Scope.Define(stage, f"{SILICA_ROOT}/curves/materials")
    sig = material_signature(material)
    known = _STATE["curve_materials"]
    if known.get(key) == sig and stage.GetPrimAtPath(mat_path):
        return UsdShade.Material(stage.GetPrimAtPath(mat_path))
    if key in known and update_material_in_place(stage, mat_path, material):
        known[key] = sig
        return UsdShade.Material(stage.GetPrimAtPath(mat_path))
    stage.RemovePrim(mat_path)
    prim = UsdShade.Material.Define(stage, mat_path).GetPrim()
    cycles_materials.author_networks(stage, {prim.GetName(): material}, prims=[prim])
    known[key] = sig
    return UsdShade.Material(prim)


def _curve_material_for_shape(cmds, stage, path: str, data, *, kind: str, translator=None):
    """Resolve and author the Cycles material for a viewport curve or hair shape."""
    import cycles_hair
    import cycles_materials

    sg, override_shader = cycles_hair.hair_shader_for_shape(cmds, path)
    if override_shader:
        mat = cycles_materials.read_material(cmds, override_shader, translator=translator)
        if mat is not None:
            return _author_curve_material(stage, f"override_{override_shader}", mat)
    if kind == "pfxHair" and sg in (None, "initialShadingGroup") and data is not None and data.colors:
        mat = cycles_materials.CyclesMaterial(params=cycles_hair.display_color_hair_params(), hair=True)
        return _author_curve_material(stage, "pfx_display_color", mat)
    allow_default = kind == "xgmSplineDescription"
    if sg and (allow_default or sg != "initialShadingGroup"):
        shaders = cmds.listConnections(f"{sg}.surfaceShader", source=True, destination=False) or []
        if shaders:
            mat = cycles_materials.read_material(cmds, shaders[0], shading_group=sg, translator=translator)
            if mat is not None:
                return _author_curve_material(stage, sg, mat)
    return _default_surface(stage)


def sync_curve_materials(groups, *, translator=None) -> dict:
    """Update self-contained viewport curve/hair materials when their shading groups change."""
    from maya import cmds

    import cycles_materials

    lib = library()
    known = _STATE["curve_materials"]
    if lib is None or not known:
        return {"set": [], "removed": []}
    stage = _material_stage()
    translator = translator or cycles_materials.material_translator(cmds)
    changed = []
    for sg in groups or ():
        if sg not in known:
            continue
        try:
            shaders = cmds.listConnections(f"{sg}.surfaceShader", source=True, destination=False) or []
            mat = (cycles_materials.read_material(cmds, shaders[0], shading_group=sg, translator=translator)
                   if shaders else None)
            if mat is None:
                _schedule("curves")
                continue
            prev = known.get(sg)
            _author_curve_material(stage, sg, mat)
            if known.get(sg) != prev:
                changed.append(curve_material_path(sg))
        except Exception as exc:
            print(f"[Moldavite] viewport: {sg}'s curve material is not updated ({exc})")
            _schedule("curves")
    if changed and lib.silica_hd_apply_stage() != 0:
        raise RuntimeError("the scene index library has no stage for Moldavite's curves")
    return {"set": changed, "removed": []}


def _default_surface(stage):
    """The material Moldavite's curves are bound to: Cycles' own default surface (a Principled BSDF
    with its defaults), which the final frame's curves get. hdCycles' viewport session replaces
    that default with a diffuse one coloured by the object colour (the strands were ~3 % brighter)."""
    from pxr import Sdf, UsdShade

    import cycles_materials

    path = f"{SILICA_ROOT}/materials/DefaultSurface"
    prim = stage.GetPrimAtPath(path)
    if prim:
        return UsdShade.Material(prim)
    material = UsdShade.Material.Define(stage, path)
    net = cycles_materials._Network(stage, material.GetPrim())
    bsdf = net.node("Principled", "cycles:principled_bsdf")
    material.CreateSurfaceOutput("cycles").ConnectToSource(bsdf.CreateOutput("BSDF", Sdf.ValueTypeNames.Token))
    return material


# Node types upstream of which a value follows the time slider (besides animation curves, deformers
# and constraints): expressions, the time node itself (utility chains it drives), caches and
# simulations.
TIME_NODES = frozenset(("expression", "time", "AlembicNode", "cacheFile", "historySwitch", "hairSystem", "nucleus",
                        "follicle", "rigidBody", "rigidSolver"))


def _time_dependent(cmds, node: str, seen: dict) -> bool:
    """Whether something upstream of node changes with the time slider: an animation curve (keys,
    driven keys), expression, deformer, constraint, cache or simulation, or the time node through
    utility nodes."""
    if node not in seen:
        nodes = set(cmds.listHistory(node, pruneDagObjects=True) or [])
        # What drives the node's own attributes (a transform's keys, constraints, expressions):
        # listHistory gives a transform its shape's history, not that (checked in Maya, 23 Nov 2026).
        for source in cmds.listConnections(node, source=True, destination=False, skipConversionNodes=True) or []:
            source = source.split(".")[0]
            if source != node and cmds.objExists(source):
                nodes.add(source)
                nodes.update(cmds.listHistory(source, pruneDagObjects=True) or [])
        seen[node] = any(cmds.objectType(n, isAType="animCurve") or cmds.objectType(n, isAType="geometryFilter")
                         or cmds.objectType(n, isAType="constraint") or cmds.objectType(n) in TIME_NODES
                         for n in nodes if n != node and cmds.objExists(n))
    return seen[node]


def _chain(path: str) -> list[str]:
    """Each ancestor of a DAG path, then the node itself."""
    parts = path.split("|")
    return ["|".join(parts[:i]) for i in range(2, len(parts) + 1)]


def animated_curves(cmds, paths) -> set[str]:
    """The curve shapes (names) whose strand, matrix or visibility can change with the time slider:
    something time-dependent upstream of the shape or any of its parents (the evaluation manager
    runs no dirty or attribute callback while it plays those)."""
    animated, seen = set(), {}
    for path in paths:
        if any(_time_dependent(cmds, n, seen) for n in _chain(path)):
            animated.add(path.split("|")[-1])
    return animated


def sync_curves(shapes=None, moved=None, full=True) -> dict:
    """Moldavite's strands for the scene's rendered curves and hair (nurbsCurve, xgmSplineDescription,
    pfxHair). full: check which curves render (new ones computed, gone or hidden ones removed) and
    watch them all. shapes: shape nodes (names or paths) whose strands changed, computed again for
    all their instances; moved: instance paths that only moved (their matrix). Without full only
    those are looked at (a CV drag or a move does not scan the scene). Returns {"set": [...],
    "removed": [...]} (instance paths)."""
    from pxr import UsdGeom, UsdShade

    from maya import cmds

    import cycles_hair
    import cycles_materials
    import cycles_render
    import maya.api.OpenMaya as om

    import maya_scene

    lib = library()
    if lib is None:
        return {"set": [], "removed": []}
    stage = _material_stage()
    known = _STATE["curves"]  # instance path -> world matrix (None for world-space hair)
    redo = set()
    shadows = _render_setting(cmds, "enableShadows", True)
    if shadows != _STATE["curve_shadows"]:  # the shadow switch: every strand again
        _STATE["curve_shadows"] = shadows
        redo.update(known)
    for name in shapes or ():
        redo.update(cmds.ls(name, long=True, allPaths=True) or [])
    if full:
        current = render_curves(cmds)
        look_at = current
    else:  # only the named shapes' instances and the moved ones, still by the final frame's rule
        members = maya_scene.get_active_render_layer_members()
        look_at = sorted(redo | set(moved or ()))
        current = []
        for path in look_at:
            selection = om.MSelectionList()
            try:
                selection.add(path)
            except RuntimeError:  # gone: removed below
                continue
            if not maya_scene.is_dag_visible(selection.getDagPath(0), members):
                continue
            if cmds.nodeType(path) == "nurbsCurve":
                info = cycles_hair.nurbs_curve_follicle_info(cmds, path)
                attrs = cycles_hair.nurbs_curve_attrs(cmds, path)
                if not cycles_hair.nurbs_curve_should_render(attrs, role=info["role"],
                                                             has_visible_pfx=info["has_visible_pfx"]):
                    continue
            current.append(path)
    changed, removed = [], []
    if not stage.GetPrimAtPath(f"{SILICA_ROOT}/curves") and current:
        UsdGeom.Scope.Define(stage, SILICA_ROOT)
        UsdGeom.Scope.Define(stage, f"{SILICA_ROOT}/curves")
    translator = cycles_materials.material_translator(cmds) if current else None
    for path in current:
        kind = cmds.nodeType(path)
        if path in known and path not in redo:
            if moved and path in moved:
                if kind == "nurbsCurve":
                    matrix = _world_matrix(path)
                    if matrix != known[path]:
                        UsdGeom.Xformable(stage.GetPrimAtPath(curve_prim_path(path))).MakeMatrixXform().Set(
                            _gf_matrix(matrix))
                        known[path] = matrix
                        changed.append(path)
                else:
                    redo.add(path)  # world-space hair (XGen / pfxHair): re-extract on transform move
            if path not in redo:
                continue
        data = None
        strand = None
        matrix = None
        try:
            if kind == "nurbsCurve":
                info = cycles_hair.nurbs_curve_follicle_info(cmds, path)
                attrs = cycles_hair.nurbs_curve_attrs(cmds, path)
                matrix = _world_matrix(path)
                if info["role"] == "standalone" and not attrs.get("aiRenderCurve"):
                    strand = cycles_render.curve_strand(path)
                else:
                    data = cycles_hair.nurbs_curve_hair_data(cmds, path, info=info)
            elif kind == "xgmSplineDescription":
                data, _w = cycles_hair.extract_xgm_spline(cmds, path)
            elif kind == "pfxHair":
                data, _w = cycles_hair.extract_pfx_hair(cmds, path)
        except Exception as exc:  # one curve/groom must not stop the others
            print(f"[Moldavite] viewport: {path} is not drawn ({exc})")
            strand, data = None, None
        if strand is None and (data is None or not data.counts):  # no span to draw
            if known.pop(path, None) is not None:
                stage.RemovePrim(curve_prim_path(path))
                removed.append(path)
            continue
        if strand is not None:
            _author_curve(stage, path, strand, matrix)
        else:
            _author_hair_curve(stage, path, data, matrix=matrix)
        prim = stage.GetPrimAtPath(curve_prim_path(path))
        material = _curve_material_for_shape(cmds, stage, path, data, kind=kind, translator=translator)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
        shadow = cycles_render.VISIBILITY_PRIMVAR.format("shadow")
        if not shadows:  # the final frame's rule (cycles_render._author_object_flags)
            cycles_render._set_primvars(prim, {shadow: False})
        else:
            UsdGeom.PrimvarsAPI(prim).RemovePrimvar(shadow)
        known[path] = matrix
        changed.append(path)
    gone = [p for p in look_at if p not in set(current)] + ([p for p in known if p not in set(current)] if full else [])
    for path in dict.fromkeys(gone):
        if known.pop(path, None) is not None:
            stage.RemovePrim(curve_prim_path(path))
            removed.append(path)
    if changed or removed:
        if lib.silica_hd_apply_stage() != 0:
            raise RuntimeError("the scene index library has no stage for Moldavite's curves")
    if full:
        # Every curve/hair shape's visibility is watched, a hidden or intermediate one's too.
        _watch_curves(_all_hair_curve_shapes(cmds), set(current))
        # Every curve/hair shape, a hidden one's too: one keyed visible later appears while scrubbing.
        _STATE["animated_curves"] = animated_curves(cmds, _all_hair_curve_shapes(cmds, no_intermediate=True))
    return {"set": changed, "removed": removed}


def _gf_matrix(matrix):
    from pxr import Gf

    return Gf.Matrix4d(*[matrix[i * 4:i * 4 + 4] for i in range(4)])


def _watch_curves(paths: list[str], rendered: set) -> None:
    """Callbacks for the scene's curves: their shape's plugs (a new strand), the shape's and its
    ancestors' visibility and radius attributes, and each rendered instance's world matrix (a
    move). Keyed by node; the matrix ones by node and path (a renamed or reparented instance gets
    a callback with its new path)."""
    import maya.api.OpenMaya as om

    watched = _STATE["curve_callbacks"]
    wanted: dict = {}
    for path in paths:
        selection = om.MSelectionList()
        try:
            selection.add(path)
        except RuntimeError:
            continue
        dag = selection.getDagPath(0)
        node = dag.node()
        key = om.MObjectHandle(node).hashCode()
        if path in rendered:
            wanted[f"matrix:{key}:{path}"] = ("matrix", om.MDagPath(dag), path, node)
        wanted.setdefault(key, ("shape", node, None, node))
        parent = om.MDagPath(dag)
        parent.pop()
        while parent.length() > 0:
            pnode = parent.node()
            wanted.setdefault(om.MObjectHandle(pnode).hashCode(), ("ancestor", pnode, None, pnode))
            parent.pop()
    for key in list(watched):
        callbacks, handle = watched[key]
        if key not in wanted or not handle.isValid():
            for callback in callbacks:
                try:
                    om.MMessage.removeCallback(callback)
                except RuntimeError:
                    pass
            del watched[key]
    for key, (kind, obj, path, node) in wanted.items():
        if key in watched:
            continue
        if kind == "matrix":
            callbacks = [om.MDagMessage.addWorldMatrixModifiedCallback(obj, _on_curve_moved, path)]
        elif kind == "shape":
            callbacks = [om.MNodeMessage.addNodeDirtyPlugCallback(obj, _on_curve_dirty),
                         om.MNodeMessage.addAttributeChangedCallback(obj, _on_curve_attribute)]
        else:
            callbacks = [om.MNodeMessage.addAttributeChangedCallback(obj, _on_curve_attribute)]
        watched[key] = (callbacks, om.MObjectHandle(node))


def _on_curve_moved(_transform_node, _modified, path) -> None:
    _schedule(f"curvexform:{path}")


def _on_curve_dirty(node, plug, _client) -> None:
    import maya.api.OpenMaya as om

    if plug.partialName(useLongNames=True).split("[")[0] in CURVE_SHAPE_PLUGS:
        _schedule(f"curve:{om.MFnDependencyNode(node).name()}")


def _on_curve_attribute(message, plug, _other, _client) -> None:
    import maya.api.OpenMaya as om

    name = plug.partialName(useLongNames=True).split("[")[0]
    if message & (om.MNodeMessage.kConnectionMade | om.MNodeMessage.kConnectionBroken):
        _schedule("curves")  # keyed, driven or released: which curves follow the time slider
    elif name in CURVE_VISIBILITY_ATTRIBUTES:
        _schedule("curves")
    elif name in CURVE_RADIUS_ATTRIBUTES:
        node = plug.node()
        if node.hasFn(om.MFn.kNurbsCurve) or node.hasFn(om.MFn.kPluginShape) or node.hasFn(om.MFn.kPfxHair):
            _schedule(f"curve:{om.MFnDependencyNode(node).name()}")
        else:  # on a transform or hairSystem: curves under it, or full curve resync
            from maya import cmds

            if node.hasFn(om.MFn.kDagNode):
                for shape in cmds.listRelatives(om.MFnDagNode(node).fullPathName(), allDescendents=True,
                                                type=_registered_hair_curve_types(cmds), fullPath=True) or []:
                    _schedule(f"curve:{shape.rsplit('|', 1)[-1]}")
            else:
                _schedule("curves")


# --------------------------------------------------------------------------- displaced meshes

DISPLACED_ROOT = f"{SILICA_ROOT}/displaced"
# Mesh shape plugs a displaced copy's geometry comes from, and attributes that decide its subdivision,
# displacement settings (MtoA's, as the final frame reads them) or whether it renders.
DISPLACED_SHAPE_PLUGS = frozenset(("inMesh", "outMesh", "pnts", "uvPivot", "uvSet", "currentUVSet", "cachedInMesh"))
DISPLACED_ATTRIBUTES = frozenset((
    "displaySmoothMesh", "smoothLevel", "aiSubdivType", "aiSubdivIterations", "aiSubdivPixelError",
    "aiSubdivUvSmoothing", "aiDispHeight", "aiDispZeroValue", "aiDispAutobump", "visibility", "lodVisibility",
    "template", "intermediateObject"))


def displaced_material_path(shading_group: str) -> str:
    """The viewport's displaced variant of a shading group's material (its Cycles network with the
    displacement): only Moldavite's copies of the displaced meshes are bound to it, so MayaHydra's own,
    hidden ones are not displaced too."""
    return f"{DISPLACED_ROOT}/materials/" + _sdf_name(shading_group.split("|")[-1])


def displaced_prim_path(dag_path: str) -> str:
    """Moldavite's copy of a displaced mesh's DAG instance (as curve_prim_path)."""
    import hashlib

    digest = hashlib.sha1(dag_path.encode()).hexdigest()[:12]
    return f"{DISPLACED_ROOT}/meshes/{_sdf_name(dag_path.split('|')[-1])}_{digest}"


def _hidden_primvars() -> dict:
    import cycles_render

    return {cycles_render.VISIBILITY_PRIMVAR.format(ray): False for ray in cycles_render.RAY_STATS}


def flag_primvars(cmds, shape: str, enable_shadows: bool, clay: bool) -> dict:
    """A mesh instance's flags by the final frame's rule (object_overrides; {} for the defaults)."""
    import cycles_render
    import maya_scene

    transform = shape.rsplit("|", 1)[0]
    catchers = [maya_scene.is_shadow_catcher_shader(s) for s in cycles_render._face_shaders(shape)]
    primvars, _warning = cycles_render.object_primvars(
        maya_scene.render_stats(shape), enable_shadows=enable_shadows, catchers=catchers,
        holdout=maya_scene.is_holdout(shape, transform), clay=clay)
    return dict(primvars)


def displaced_scene(cmds, *, translator=None) -> tuple[dict, dict, dict, list]:
    """What the viewport mirrors, by the final frame's rules: ({shading group: its Cycles material
    with the displacement, MtoA's shape settings folded or per mesh}, {rendered instance path:
    shape}, {shape: (height, zero)} for materials whose meshes differ, every instance path of the
    meshes in a displaced shading group, hidden ones too: watched, so one shown again or put in the
    render layer gets its copy). Nothing under Clay Override (it replaces the materials and their
    displacement); mesh lights are left out."""
    import maya.api.OpenMaya as om

    import cycles_materials
    import cycles_render
    import maya_scene

    if _render_setting(cmds, "shadingMode", 0) == _clay_mode():
        return {}, {}, {}, []
    translator = translator or cycles_materials.material_translator(cmds)
    materials = {}
    for sg in cmds.ls(type="shadingEngine") or []:
        if not cmds.listConnections(f"{sg}.displacementShader", source=True, destination=False):
            continue
        shaders = cmds.listConnections(f"{sg}.surfaceShader", source=True, destination=False) or []
        material = (cycles_materials.read_material(cmds, shaders[0], shading_group=sg, translator=translator)
                    if shaders else None)
        if material is None:
            continue  # MayaHydra's UsdPreviewSurface stays (the final frame warns)
        if material.displacement is not None:
            materials[sg] = material
    if not materials:
        return {}, {}, {}, []
    by_name = {cycles_materials.material_name(cmds, sg): m for sg, m in materials.items()}
    per_mesh, _warnings = cycles_render.apply_arnold_shape_displacement(cmds, by_name)
    members = maya_scene.get_active_render_layer_members()
    instances, candidates = {}, []
    for sg in materials:
        for shape in cycles_render._sg_mesh_shapes(cmds, sg):
            for path in cmds.ls(shape, long=True, allPaths=True) or []:
                if path in instances or path in candidates or maya_scene.is_mesh_light(path, path.rsplit("|", 1)[0]):
                    continue
                if sg not in _face_assignment(path)[0]:  # this instance has an assignment of its own
                    continue
                candidates.append(path)
                selection = om.MSelectionList()
                selection.add(path)
                if maya_scene.is_dag_visible(selection.getDagPath(0), members):
                    instances[path] = shape
    return materials, instances, {shape: (h, z) for shape, h, z in per_mesh}, candidates


def _face_assignment(path: str) -> tuple[list[str], list[int]]:
    """(the instance's shading groups, each face's index into them, -1 for none)."""
    import maya.api.OpenMaya as om

    selection = om.MSelectionList()
    selection.add(path)
    dag = selection.getDagPath(0)
    shaders, faces = om.MFnMesh(dag).getConnectedShaders(dag.instanceNumber())
    return [om.MFnDependencyNode(o).name() for o in shaders], list(faces)


def _binding_key(groups: list[str], faces: list[int], displaced: dict) -> tuple:
    """What decides a copy's material bindings: its faces' shading groups and which are displaced."""
    import hashlib

    import numpy as np

    digest = hashlib.sha1(np.asarray(faces, dtype=np.int32).tobytes()).hexdigest()
    return tuple((g, g in displaced) for g in groups), digest


def _mesh_data(path: str) -> dict:
    """A mesh instance's geometry for its copy: object-space points, faces, UVs (current set),
    face-varying normals, the world matrix and each face's shading group."""
    import maya.api.OpenMaya as om
    import numpy as np

    selection = om.MSelectionList()
    selection.add(path)
    dag = selection.getDagPath(0)
    fn = om.MFnMesh(dag)
    points = np.array(fn.getFloatPoints(), dtype=np.float32)[:, :3]
    counts, indices = fn.getVertices()
    us, vs = fn.getUVs()
    _uv_counts, uv_ids = fn.getAssignedUVs()
    normals = np.array([(n.x, n.y, n.z) for n in fn.getNormals()], dtype=np.float32).reshape(-1, 3)
    _normal_counts, normal_ids = fn.getNormalIds()
    groups, faces = _face_assignment(path)
    return {"points": points, "counts": list(counts), "indices": list(indices),
            "uvs": np.stack([np.array(us, dtype=np.float32), np.array(vs, dtype=np.float32)], axis=1) if len(us) else None,
            "uv_ids": list(uv_ids), "normals": normals[np.array(list(normal_ids), dtype=np.int64)] if len(normals) else None,
            "matrix": list(dag.inclusiveMatrix()), "face_groups": groups, "faces": faces}


def _bind_faces(stage, mesh, groups: list[str], faces: list[int], displaced: dict) -> None:
    """Bind the copy to its materials: a displaced shading group's faces to its displaced variant,
    the others to the shading group's viewport material (MayaHydra's path), faces with none to the
    default surface; one GeomSubset per material when the faces differ."""
    from pxr import UsdGeom, UsdShade, Vt

    def target(index):
        if index < 0 or index >= len(groups):
            return str(_default_surface(stage).GetPath())
        sg = groups[index]
        return displaced_material_path(sg) if sg in displaced else hydra_material_path(sg)

    def bind(prim, path):
        material = UsdShade.Material(stage.GetPrimAtPath(path)) if stage.GetPrimAtPath(path) else None
        api = UsdShade.MaterialBindingAPI.Apply(prim)
        if material:
            api.Bind(material)
        else:  # MayaHydra's own material (Moldavite authored none): bound by path
            api.GetDirectBindingRel().SetTargets([path])

    for child in list(mesh.GetPrim().GetChildren()):
        stage.RemovePrim(child.GetPath())
    by_target: dict[str, list[int]] = {}
    for face, index in enumerate(faces):
        by_target.setdefault(target(int(index)), []).append(face)
    if len(by_target) <= 1:
        bind(mesh.GetPrim(), next(iter(by_target)) if by_target else str(_default_surface(stage).GetPath()))
        return
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).GetDirectBindingRel().ClearTargets(True)
    for i, (path, members) in enumerate(sorted(by_target.items())):
        subset = UsdGeom.Subset.Define(stage, mesh.GetPath().AppendChild(f"faces{i}"))
        subset.CreateElementTypeAttr(UsdGeom.Tokens.face)
        subset.CreateFamilyNameAttr("materialBind")
        subset.CreateIndicesAttr(Vt.IntArray(members))
        bind(subset.GetPrim(), path)


def _author_displaced_mesh(stage, path: str, data: dict, subdivision: tuple, displaced: dict, primvars: dict,
                           creases=None) -> None:
    """Moldavite's copy of a displaced mesh instance, as the final frame renders it: the shape's
    geometry and UVs, its subdivision and creases (mesh_subdivision; level 0 keeps Maya's normals), the
    instance's world matrix, per-face materials and the flags and per-mesh displacement values."""
    from pxr import Sdf, UsdGeom, Vt

    import cycles_render

    mesh = UsdGeom.Mesh.Define(stage, displaced_prim_path(path))
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(data["points"]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(data["counts"]))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(data["indices"]))
    api = UsdGeom.PrimvarsAPI(mesh)
    if data["uvs"] is not None and len(data["uv_ids"]) == len(data["indices"]):
        st = api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        st.Set(Vt.Vec2fArray.FromNumpy(data["uvs"]))
        st.SetIndices(Vt.IntArray(data["uv_ids"]))
    else:
        api.RemovePrimvar("st")
    scheme, level, _source = subdivision
    if level:
        mesh.CreateSubdivisionSchemeAttr(getattr(UsdGeom.Tokens, scheme))
        mesh.GetNormalsAttr().Clear()
        api.CreatePrimvar(cycles_render.SUBDIVISION_LEVEL_PRIMVAR, Sdf.ValueTypeNames.Int,
                          UsdGeom.Tokens.constant).Set(int(level))
        cycles_render.author_creases(
            mesh, creases if (scheme == "catmullClark" and creases is not None) else ([], [], [], [], []),
            clear_empty=True, level=int(level))
    else:  # a polygon mesh with Maya's normals (hard edges stay hard), as MayaUSD writes it
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        api.RemovePrimvar(cycles_render.SUBDIVISION_LEVEL_PRIMVAR)
        cycles_render.author_creases(mesh, ([], [], [], [], []), clear_empty=True)
        if data["normals"] is not None:
            mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(data["normals"]))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    UsdGeom.Xformable(mesh).MakeMatrixXform().Set(_gf_matrix(data["matrix"]))
    _bind_faces(stage, mesh, data["face_groups"], data["faces"], displaced)
    _set_copy_primvars(mesh.GetPrim(), primvars)


def _set_copy_primvars(prim, primvars: dict) -> None:
    """The copy's flags (bool) and per-mesh displacement values (one-element float arrays: hdCycles
    drops a constant primvar holding a single value); the ones no longer wanted are removed."""
    from pxr import Sdf, UsdGeom, Vt

    import cycles_render

    api = UsdGeom.PrimvarsAPI(prim)
    managed = {cycles_render.VISIBILITY_PRIMVAR.format(r) for r in cycles_render.RAY_STATS}
    managed |= {cycles_render.SHADOW_CATCHER_PRIMVAR, cycles_render.HOLDOUT_PRIMVAR,
                cycles_render.DISP_HEIGHT_PRIMVAR, cycles_render.DISP_ZERO_PRIMVAR}
    for name in managed - set(primvars):
        api.RemovePrimvar(name)
    for name, value in primvars.items():
        if isinstance(value, bool):
            api.CreatePrimvar(name, Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant).Set(value)
        else:
            api.CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.constant).Set(
                Vt.FloatArray([float(value)]))


def _author_variant(stage, sg: str, material) -> None:
    """A shading group's displaced variant: in place when only values changed, else authored again."""
    from pxr import UsdShade

    import cycles_materials

    path = displaced_material_path(sg)
    if sg in _STATE["displaced_materials"] and update_material_in_place(stage, path, material):
        return
    stage.RemovePrim(path)
    prim = UsdShade.Material.Define(stage, path).GetPrim()
    cycles_materials.author_networks(stage, {prim.GetName(): material}, prims=[prim])


def sync_displaced_materials(groups, *, translator=None) -> dict:
    """The displaced variants of these shading groups' materials only (a shading network edited),
    in place when only values changed, applied to Hydra. Changes that also move which meshes are
    displaced or their per-mesh values come through sync_displaced (scheduled here or by their
    attributes)."""
    import cycles_materials
    import cycles_render

    from maya import cmds

    translator = translator or cycles_materials.material_translator(cmds)
    scene = _STATE.get("displaced_scene") or ({}, {}, {}, [])
    known = _STATE["displaced_materials"]
    changed = []
    lib = library()
    stage = _material_stage() if lib is not None else None
    if any(g not in known and cmds.objExists(g) and cmds.listConnections(f"{g}.displacementShader", source=True,
                                                                          destination=False) for g in groups):
        _schedule("displaced")  # a shading group that is displaced now: which meshes get copies
    for sg in [g for g in groups if g in known]:
        try:
            shaders = cmds.listConnections(f"{sg}.surfaceShader", source=True, destination=False) or []
            material = (cycles_materials.read_material(cmds, shaders[0], shading_group=sg, translator=translator)
                        if shaders else None)
            if material is None or material.displacement is None:
                _schedule("displaced")  # no longer a displaced Cycles material: the full check
                continue
            cycles_render.apply_arnold_shape_displacement(cmds, {cycles_materials.material_name(cmds, sg): material})
            previous = scene[0].get(sg)
            if previous is not None and material.displacement.per_shape != previous.displacement.per_shape:
                _schedule("displaced")  # its meshes' values now differ (or agree): the copies' primvars
            signature = material_signature(material)
            if known.get(sg) == signature:
                _watch_material_sources(sg, material, displaced=True)
                continue
            if not update_material_in_place(stage, displaced_material_path(sg), material):
                _schedule("displaced")  # the network's structure changed: authored again with the meshes
                continue
            known[sg] = signature
            scene[0][sg] = material
            _watch_material_sources(sg, material, displaced=True)
            changed.append(displaced_material_path(sg))
        except Exception as exc:  # one shading group must not stop the others
            print(f"[Moldavite] viewport: {sg}'s displaced material is not updated ({exc})")
            _schedule("displaced")
    if changed and lib.silica_hd_apply_stage() != 0:
        raise RuntimeError("the scene index library has no stage for Moldavite's displaced meshes")
    _warn_displaced_color_space(stage, {sg: scene[0][sg] for sg in groups if sg in scene[0] and sg in known})
    return {"set": changed, "removed": []}


def sync_displaced(shapes=None, moved=None, full=True, *, translator=None) -> dict:
    """Moldavite's copies of the displaced meshes (the user's choice, 23 November 2026: the final
    frame's subdivision in the viewport). full: which meshes are displaced and how (materials,
    MtoA settings, flags, assignments, visibility) checked again; shapes: shape nodes whose geometry
    changed (all their instances authored again); moved: instance paths that only moved. MayaHydra's
    items of a mirrored instance are hidden from every ray (sync_objects). Whatever was written is
    applied to Hydra, also when one mesh fails (it keeps MayaHydra's item). Returns {"set", "removed"}."""
    import os

    import maya.api.OpenMaya as om
    from pxr import UsdGeom

    from maya import cmds

    import cycles_render
    import maya_scene

    lib = library()
    if lib is None:
        return {"set": [], "removed": []}
    stage = _material_stage()
    state = _STATE["displaced"]  # instance path -> {"shape", "matrix", "key"}
    off = os.environ.get("SILICA_VIEWPORT_DISPLACEMENT", "1") == "0"
    if off:
        full, shapes, moved = True, None, None  # every copy and variant goes, MayaHydra's items show
    changed, removed = [], []
    try:
        if full:
            scene = ({}, {}, {}, []) if off else displaced_scene(cmds, translator=translator)
            _STATE["displaced_scene"] = scene
            materials = scene[0]
            known = _STATE["displaced_materials"]
            if materials and not stage.GetPrimAtPath(f"{DISPLACED_ROOT}/materials"):
                UsdGeom.Scope.Define(stage, SILICA_ROOT)
                UsdGeom.Scope.Define(stage, DISPLACED_ROOT)
                UsdGeom.Scope.Define(stage, f"{DISPLACED_ROOT}/materials")
            for sg, material in materials.items():
                signature = material_signature(material)
                if known.get(sg) == signature:
                    _watch_material_sources(sg, material, displaced=True)
                    continue
                try:
                    _author_variant(stage, sg, material)
                except Exception as exc:  # its meshes keep MayaHydra's items (no variant to bind)
                    print(f"[Moldavite] viewport: {sg} is not displaced ({exc})")
                    stage.RemovePrim(displaced_material_path(sg))
                    known.pop(sg, None)
                    _watch_material_sources(sg, None, displaced=True)
                    continue
                known[sg] = signature
                _watch_material_sources(sg, material, displaced=True)
                changed.append(displaced_material_path(sg))
            for sg in [g for g in known if g not in materials]:
                stage.RemovePrim(displaced_material_path(sg))
                del known[sg]
                _watch_material_sources(sg, None, displaced=True)
                removed.append(displaced_material_path(sg))
        materials, instances, per_mesh, candidates = _STATE.get("displaced_scene") or ({}, {}, {}, [])
        materials = {sg: m for sg, m in materials.items() if sg in _STATE["displaced_materials"]}
        redo = set()
        for name in shapes or ():
            redo.update(cmds.ls(name, long=True, allPaths=True) or [])
        enable_shadows = _render_setting(cmds, "enableShadows", True)
        clay = _render_setting(cmds, "shadingMode", 0) == _clay_mode()
        if instances and not stage.GetPrimAtPath(f"{DISPLACED_ROOT}/meshes"):
            UsdGeom.Scope.Define(stage, SILICA_ROOT)
            UsdGeom.Scope.Define(stage, DISPLACED_ROOT)
            UsdGeom.Scope.Define(stage, f"{DISPLACED_ROOT}/meshes")
        if full:
            look_at = dict(instances)
        else:  # only the named shapes' instances and the moved ones, still by the final frame's rule
            members = maya_scene.get_active_render_layer_members()
            look_at = {}
            for path in redo | set(moved or ()):
                if path not in instances:
                    continue
                selection = om.MSelectionList()
                try:
                    selection.add(path)
                except RuntimeError:  # gone: removed below
                    look_at[path] = None
                    continue
                look_at[path] = instances[path] if maya_scene.is_dag_visible(selection.getDagPath(0), members) else None
        for path, shape in look_at.items():
            prim_path = displaced_prim_path(path)
            if shape is None:  # hidden (keyed visibility) or gone since the last full check
                if state.pop(path, None) is not None:
                    stage.RemovePrim(prim_path)
                    removed.append(path)
                continue
            try:
                entry = state.get(path)
                primvars = flag_primvars(cmds, path, enable_shadows, clay)
                if shape in per_mesh and materials:
                    primvars[cycles_render.DISP_HEIGHT_PRIMVAR], primvars[cycles_render.DISP_ZERO_PRIMVAR] = per_mesh[shape]
                subdivision = cycles_render.mesh_subdivision(cmds, path, True)
                creases = (cycles_render.mesh_creases(path) if subdivision[1] and subdivision[0] == "catmullClark"
                           else ([], [], [], [], []))
                groups, faces = _face_assignment(path)
                key = (repr(sorted(primvars.items())), subdivision, _binding_key(groups, faces, materials), creases)
                prim = stage.GetPrimAtPath(prim_path)
                if entry is not None and prim and path not in redo:
                    if moved and path in moved:
                        matrix = _world_matrix(path)
                        if matrix != entry["matrix"]:
                            UsdGeom.Xformable(prim).MakeMatrixXform().Set(_gf_matrix(matrix))
                            entry["matrix"] = matrix
                            changed.append(path)
                    if key == entry["key"]:
                        continue
                    if key[1] == entry["key"][1] and key[3] == entry["key"][3]:  # flags, per-mesh values or materials: no new geometry
                        _set_copy_primvars(prim, primvars)
                        if key[2] != entry["key"][2]:
                            _bind_faces(stage, UsdGeom.Mesh(prim), groups, faces, materials)
                        entry["key"] = key
                        changed.append(path)
                        continue
                data = _mesh_data(path)
                _author_displaced_mesh(stage, path, data, subdivision, materials, primvars, creases)
                state[path] = {"shape": shape, "matrix": data["matrix"], "key": key}
                changed.append(path)
            except Exception as exc:  # one mesh must not stop the others; MayaHydra's item shows again
                print(f"[Moldavite] viewport: {path} is not displaced ({exc})")
                if state.pop(path, None) is not None or stage.GetPrimAtPath(prim_path):
                    stage.RemovePrim(prim_path)
                    removed.append(path)
        if full:
            for path in [p for p in state if p not in instances]:
                stage.RemovePrim(displaced_prim_path(path))
                del state[path]
                removed.append(path)
    finally:
        if changed or removed:
            if lib.silica_hd_apply_stage() != 0:
                raise RuntimeError("the scene index library has no stage for Moldavite's displaced meshes")
        hidden = set(state)
        if hidden != _STATE["displaced_hidden"]:
            _STATE["displaced_hidden"] = hidden
            sync_objects(full=False)  # MayaHydra's items of the mirrored instances hidden, the others shown
    if full:
        candidates = _STATE["displaced_scene"][3]
        _watch_displaced(cmds, candidates, set(instances))
        _STATE["animated_displaced"] = animated_displaced(cmds, candidates)
        _warn_displaced_color_space(stage, materials)
    return {"set": changed, "removed": removed}


def _time_node(cmds, node: str) -> bool:
    return (cmds.objectType(node, isAType="animCurve") or cmds.objectType(node, isAType="geometryFilter")
            or cmds.objectType(node, isAType="constraint") or cmds.objectType(node) in TIME_NODES)


def animated_displaced(cmds, candidates) -> dict:
    """What follows the time slider for the mirrored meshes (Maya runs no callback for an evaluated
    animation): {"geometry": shape names whose geometry is time-dependent (deformers, caches, keyed
    construction history: authored again), "xform": instance paths whose transforms are (only
    their matrix), "full": whether anything drives an attribute that decides visibility, flags or
    MtoA's settings (a full check each frame)}."""
    moving: dict = {}

    def drives_itself(node):
        """Whether what drives the transform's own attributes is time-dependent (its keys,
        constraints, expressions; not its shape's history, which listHistory gives a transform)."""
        if node not in moving:
            upstream = set()
            for source in cmds.listConnections(node, source=True, destination=False, skipConversionNodes=True) or []:
                source = source.split(".")[0]
                if source != node and cmds.objExists(source):
                    upstream.add(source)
                    upstream.update(cmds.listHistory(source, pruneDagObjects=True) or [])
            moving[node] = any(cmds.objExists(n) and _time_node(cmds, n) for n in upstream)
        return moving[node]

    geometry, xform, full = set(), set(), False
    driven = DISPLACED_ATTRIBUTES | OBJECT_ATTRIBUTES
    for path in candidates:
        chain = _chain(path)
        for node in chain:
            pairs = cmds.listConnections(node, source=True, destination=False, connections=True, plugs=True) or []
            if any(plug.rsplit(".", 1)[-1].split("[")[0] in driven for plug in pairs[0::2]):
                full = True
        history = cmds.listHistory(path, pruneDagObjects=True) or []
        if any(n != path and cmds.objExists(n) and _time_node(cmds, n) for n in history):
            geometry.add(path.split("|")[-1])
        if any(drives_itself(n) for n in chain[:-1]):
            xform.add(path)
    return {"geometry": geometry, "xform": xform, "full": full}


def _watch_displaced(cmds, candidates, rendered: set) -> None:
    """Callbacks for the meshes in displaced shading groups, hidden ones too (shown again they get
    their copy): each shape's geometry plugs and attributes, its ancestors' attributes (visibility),
    each rendered instance's world matrix (as _watch_curves)."""
    import maya.api.OpenMaya as om

    watched = _STATE["displaced_callbacks"]
    wanted: dict = {}
    for path in candidates:
        selection = om.MSelectionList()
        try:
            selection.add(path)
        except RuntimeError:
            continue
        dag = selection.getDagPath(0)
        node = dag.node()
        key = om.MObjectHandle(node).hashCode()
        if path in rendered:
            wanted[f"matrix:{key}:{path}"] = ("matrix", om.MDagPath(dag), path, node)
        wanted.setdefault(key, ("shape", node, None, node))
        parent = om.MDagPath(dag)
        parent.pop()
        while parent.length() > 0:
            pnode = parent.node()
            wanted.setdefault(om.MObjectHandle(pnode).hashCode(), ("ancestor", pnode, None, pnode))
            parent.pop()
    for key in list(watched):
        callbacks, handle = watched[key]
        if key not in wanted or not handle.isValid():
            for callback in callbacks:
                try:
                    om.MMessage.removeCallback(callback)
                except RuntimeError:
                    pass
            del watched[key]
    for key, (kind, obj, path, node) in wanted.items():
        if key in watched:
            continue
        if kind == "matrix":
            callbacks = [om.MDagMessage.addWorldMatrixModifiedCallback(obj, _on_displaced_moved, path)]
        elif kind == "shape":
            callbacks = [om.MNodeMessage.addNodeDirtyPlugCallback(obj, _on_displaced_dirty),
                         om.MNodeMessage.addAttributeChangedCallback(obj, _on_displaced_attribute)]
        else:
            callbacks = [om.MNodeMessage.addAttributeChangedCallback(obj, _on_displaced_attribute)]
        watched[key] = (callbacks, om.MObjectHandle(node))


def _on_displaced_moved(_transform_node, _modified, path) -> None:
    _schedule(f"displacedxform:{path}")


def _on_displaced_dirty(node, plug, _client) -> None:
    import maya.api.OpenMaya as om

    if plug.partialName(useLongNames=True).split("[")[0] in DISPLACED_SHAPE_PLUGS:
        _schedule(f"displaced:{om.MFnDependencyNode(node).name()}")


def _on_displaced_attribute(message, plug, _other, _client) -> None:
    import maya.api.OpenMaya as om

    if message & (om.MNodeMessage.kConnectionMade | om.MNodeMessage.kConnectionBroken) or \
            plug.partialName(useLongNames=True).split("[")[0] in DISPLACED_ATTRIBUTES:
        _schedule("displaced")


# --------------------------------------------------------------------------- objects

def _render_setting(cmds, name: str, default):
    import silica_maya

    node = silica_maya.GLOBALS_NODE
    if cmds.objExists(node) and cmds.attributeQuery(name, node=node, exists=True):
        return type(default)(cmds.getAttr(f"{node}.{name}"))
    return default


def object_overrides(cmds) -> dict[str, dict]:
    """{MayaHydra shape path: {"primvars": {...}}} for every mesh shape (DAG instance) with
    non-default flags, by the final frame's rule (cycles_render._author_object_flags). Mesh lights
    are left to sync_objects (their emission material decides how rays see them)."""
    import cycles_render
    import maya_scene

    enable_shadows = _render_setting(cmds, "enableShadows", True)
    clay = _render_setting(cmds, "shadingMode", 0) == _clay_mode()
    out = {}
    for shape in cmds.ls(type="mesh", long=True, allPaths=True, noIntermediate=True) or []:
        transform = shape.rsplit("|", 1)[0]
        if maya_scene.is_mesh_light(shape, transform):
            continue
        catchers = [maya_scene.is_shadow_catcher_shader(s) for s in cycles_render._face_shaders(shape)]
        primvars, _warning = cycles_render.object_primvars(
            maya_scene.render_stats(shape), enable_shadows=enable_shadows, catchers=catchers,
            holdout=maya_scene.is_holdout(shape, transform), clay=clay)
        if primvars:
            out[hydra_rprim_path(shape)] = {"primvars": dict(primvars), "material": ""}
    return out


def _clay_mode() -> int:
    """The Render Settings shading mode index of Clay Override (-1 when unknown)."""
    try:
        import silica_maya

        return next(i for i, name in silica_maya._SHADING_MODE_BY_IDX.items() if name == "clay_override")
    except (AttributeError, StopIteration, ImportError):
        return -1


def _spec_signature(spec: dict) -> str:
    import maya_scene

    key = [spec["kind"], spec["shape"], spec["name"], spec["color"], round(float(spec["strength"]), 9),
           bool(spec["visible_in_camera"])]
    if spec["kind"] == "emitter":
        record = spec["record"]
        key += [list(record["xform0"]), record["counts"], record["indices"], maya_scene.emitter_points(record)]
    return repr(key)


def animated_objects(cmds) -> bool:
    """Whether a mesh shape or transform has a flag attribute with anything connected into it: keys,
    driven keys, expressions, utility nodes or constraints (they follow the time slider; Maya runs
    no attribute callback for an evaluated animation)."""
    shapes = cmds.ls(type="mesh", long=True, noIntermediate=True) or []
    for node in set(shapes) | {s.rsplit("|", 1)[0] for s in shapes}:
        pairs = cmds.listConnections(node, source=True, destination=False, connections=True, plugs=True) or []
        if any(plug.rsplit(".", 1)[-1].split("[")[0] in FLAG_ATTRIBUTES for plug in pairs[0::2]):
            return True
    return False


def animated_mesh_lights(cmds, specs) -> bool:
    """Whether a mesh light can change with the time slider: something time-dependent upstream of
    its node, its mesh or any of their parents (intensity, colour, visibility, matrix, deformation)."""
    seen = {}
    for spec in specs:
        paths = [spec["shape"], *([spec["record"]["dag"].fullPathName(), spec["record"]["xform_dag"].fullPathName()]
                                  if spec["kind"] == "emitter" else [])]
        if any(_time_dependent(cmds, n, seen) for path in paths for n in _chain(path)):
            return True
    return False


def sync_objects(full: bool = True, flags: bool = False) -> None:
    """The objects' flags (full or flags: computed again, else the last ones; full also watches the
    scene again and says what follows the time slider) and the mesh lights (the final frame's
    cycles_render.mesh_light_specs):
    a silicaMeshLight mesh's items bound to its emission material, an aiMeshLight's emitter mesh,
    the final frame's zero-intensity light (NoFallbackSky); all under /SilicaViewport/meshLights
    on Moldavite's stage, authored again only when a light's values changed."""
    from pxr import UsdGeom, UsdLux

    from maya import cmds

    import cycles_render

    lib = library()
    if lib is None:
        return
    if full or flags or _STATE.get("object_flags") is None:
        _STATE["object_flags"] = object_overrides(cmds)
    if full:  # what follows the time slider: only on structural changes, not each frame
        _STATE["animated_objects"] = animated_objects(cmds)
    overrides = {path: dict(value) for path, value in _STATE["object_flags"].items()}
    specs, _warnings, counts = cycles_render.mesh_light_specs(cmds, _render_setting(cmds, "fallbackIgnoresMeshLights", False))
    root = f"{SILICA_ROOT}/meshLights"
    signature = repr([_spec_signature(spec) for spec in specs] + [counts])
    stage = _material_stage()
    materials, emitters = {}, {}
    if signature != _STATE["mesh_lights"]:
        stage.RemovePrim(root)
        if specs:
            UsdGeom.Scope.Define(stage, SILICA_ROOT)
            UsdGeom.Scope.Define(stage, root)
        names = set()

        def unique(name: str) -> str:
            while name in names:
                name += "_"
            names.add(name)
            return f"{root}/{name}"

        for spec in specs:
            if spec["kind"] == "mesh":
                material = cycles_render._emission_material(stage, unique(spec["name"]), spec["color"], spec["strength"],
                                                             spec["visible_in_camera"])
                materials[hydra_rprim_path(spec["shape"])] = str(material.GetPath())
            else:
                prim = cycles_render._emitter_mesh(stage, unique(spec["name"]), spec["record"])
                emitters[spec["shape"]] = str(prim.GetPath())
                material = cycles_render._emission_material(stage, unique(f"{spec['name']}_Emission"), spec["color"],
                                                            spec["strength"], spec["visible_in_camera"])
                cycles_render._bind_emission(stage, prim, material, spec["group"])
        if counts:
            UsdLux.DistantLight.Define(stage, f"{root}/NoFallbackSky").CreateIntensityAttr(0.0)
        if lib.silica_hd_apply_stage() != 0:
            raise RuntimeError("the scene index library has no stage for Moldavite's mesh lights")
        _STATE["mesh_lights"] = signature
        _STATE["mesh_light_materials"] = materials
        _STATE["mesh_light_count"] = len(specs)
        _STATE["mesh_emitters"] = emitters
        _STATE["emissive_meshes"] = {spec["shape"] for spec in specs if spec["kind"] == "mesh"}
    for path, material in _STATE.get("mesh_light_materials", {}).items():
        overrides.setdefault(path, {"primvars": {}, "material": ""})["material"] = material
    hidden = _hidden_primvars()
    for path in _STATE["displaced_hidden"]:  # Moldavite's displaced copy renders instead
        overrides[hydra_rprim_path(path)] = {"primvars": dict(hidden), "material": ""}
    _STATE["object_overrides"] = overrides
    if full:
        _watch_objects(specs)
        _STATE["animated_mesh_lights"] = animated_mesh_lights(cmds, specs)


def _watch_objects(specs) -> None:
    """Attribute callbacks on every mesh shape and its transform (flags, mesh light attributes),
    on mesh light sources (their shape changes their area) and on aiMeshLight nodes; each mesh
    light instance's world matrix (its area)."""
    import maya.api.OpenMaya as om
    from maya import cmds

    import arnold_lights
    import cycles_render

    watched = _STATE["object_callbacks"]
    wanted: dict = {}

    def node_of(name):
        selection = om.MSelectionList()
        try:
            selection.add(name)
        except RuntimeError:
            return None
        return selection

    import maya_scene

    registered = set(cmds.allNodeTypes() or [])
    kinds = [k for k in arnold_lights.MESH_LIGHTS if k in registered]
    meshes = cmds.ls(type="mesh", long=True, allPaths=True, noIntermediate=True) or []  # each instance
    names = set(meshes) | {n.rsplit("|", 1)[0] for n in meshes}
    ai_lights = set(cmds.ls(type=kinds, long=True, allPaths=True) or []) if kinds else set()
    names |= ai_lights
    for name in names:
        selection = node_of(name)
        if selection is None:
            continue
        node = selection.getDependNode(0)
        wanted.setdefault(om.MObjectHandle(node).hashCode(), ("attribute", node))
    other_kinds = sorted(registered.intersection(cycles_render._MAYA_LINKABLE_SHAPES) - {"mesh"})
    other_shapes = (cmds.ls(type=other_kinds, long=True, allPaths=True) or []) if other_kinds else []
    for shape in other_shapes:
        selection = node_of(shape)
        if selection is not None:
            node = selection.getDependNode(0)
            wanted.setdefault(om.MObjectHandle(node).hashCode(), ("link_shape", node))
    # Every mesh light's parents, a hidden one's too (shown again or put in the render layer, it
    # lights again): silicaMeshLight meshes and aiMeshLight nodes with their source meshes.
    lights = [m for m in meshes if maya_scene.is_mesh_light(m, m.rsplit("|", 1)[0])] + sorted(ai_lights)
    for light in lights:
        sources = cmds.listConnections(f"{light}.inMesh", source=True, destination=False,
                                       shapes=True) if light in ai_lights else None
        for path in [light, *(cmds.ls(sources, long=True, allPaths=True) if sources else [])]:
            for parent in _chain(path)[:-1]:
                selection = node_of(parent)
                if selection is not None:
                    node = selection.getDependNode(0)
                    wanted.setdefault(f"parent:{om.MObjectHandle(node).hashCode()}", ("parent", node))
    for parent in {parent for shape in [*meshes, *other_shapes] for parent in _chain(shape)[:-1]}:
        selection = node_of(parent)
        if selection is not None:
            node = selection.getDependNode(0)
            handle = om.MObjectHandle(node).hashCode()
            if f"parent:{handle}" not in wanted:
                wanted[f"visibility:{handle}"] = ("visibility", node)
    for spec in specs:
        # The emitting mesh's shape changes the area; its world matrix (a silicaMeshLight) or the
        # light's (an aiMeshLight places its emitter) the area and the emitter.
        if spec["kind"] == "mesh":
            selection = node_of(spec["shape"])
            if selection is None:
                continue
            mesh = placed = selection.getDagPath(0)
        else:
            mesh, placed = spec["record"]["dag"], spec["record"]["xform_dag"]
        for dag in {mesh.fullPathName(): mesh, placed.fullPathName(): placed}.values():
            node = dag.node()
            wanted[f"matrix:{om.MObjectHandle(node).hashCode()}:{dag.fullPathName()}"] = ("matrix", om.MDagPath(dag), node)
        node = mesh.node()
        wanted[f"dirty:{om.MObjectHandle(node).hashCode()}"] = ("dirty", node)
    for key in list(watched):
        callbacks, handle = watched[key]
        if key not in wanted or not handle.isValid():
            for callback in callbacks:
                try:
                    om.MMessage.removeCallback(callback)
                except RuntimeError:
                    pass
            del watched[key]
    for key, item in wanted.items():
        if key in watched:
            continue
        kind = item[0]
        if kind == "matrix":
            callbacks = [om.MDagMessage.addWorldMatrixModifiedCallback(item[1], _schedule_mesh_lights)]
            node = item[2]
        elif kind == "dirty":
            callbacks = [om.MNodeMessage.addNodeDirtyPlugCallback(item[1], _on_mesh_light_dirty)]
            node = item[1]
        elif kind == "parent":
            callbacks = [om.MNodeMessage.addAttributeChangedCallback(item[1], _on_mesh_light_parent)]
            node = item[1]
        elif kind == "visibility":
            callbacks = [om.MNodeMessage.addAttributeChangedCallback(item[1], _on_link_visibility)]
            node = item[1]
        elif kind == "link_shape":
            callbacks = [om.MNodeMessage.addAttributeChangedCallback(item[1], _on_link_shape)]
            node = item[1]
        else:
            callbacks = [om.MNodeMessage.addAttributeChangedCallback(item[1], _on_object_attribute)]
            node = item[1]
        watched[key] = (callbacks, om.MObjectHandle(node))


def _schedule_objects(*_args) -> None:
    _schedule("objects")
    _schedule("displaced")


def _on_object_attribute(message, plug, _other, _client) -> None:
    import maya.api.OpenMaya as om

    name = plug.partialName(useLongNames=True).split("[")[0]
    node = plug.node()
    if name in OBJECT_ATTRIBUTES or message & om.MNodeMessage.kAttributeAdded or (
            not node.hasFn(om.MFn.kMesh) and not node.hasFn(om.MFn.kTransform)):  # an aiMeshLight's attributes
        _schedule("objects")
        if _STATE["displaced"] or _STATE["displaced_materials"]:
            _schedule("displaced")  # the copies carry the flags; a shown or hidden mesh gains or loses one
    elif name == "renderLayerInfo":  # in or out of the render layer: which mesh lights render
        _schedule("meshlights")


def _on_mesh_light_parent(message, plug, _other, _client) -> None:
    import maya.api.OpenMaya as om

    if plug.partialName(useLongNames=True).split("[")[0] in MESH_LIGHT_PARENT_ATTRIBUTES or message & (
            om.MNodeMessage.kConnectionMade | om.MNodeMessage.kConnectionBroken):
        _schedule("meshlights")
        # The same group can hold link receivers: showing it must give them their categories too (such a
        # group gets only this callback, not the visibility one).
        _schedule("links")


def _on_mesh_light_dirty(_node, plug, _client) -> None:
    if plug.partialName(useLongNames=True).split("[")[0] in ("inMesh", "outMesh", "pnts", "worldMesh"):
        _schedule("meshlights")


def _schedule_mesh_lights(*_args) -> None:
    _schedule("meshlights")


# --------------------------------------------------------------------------- linking

def link_overrides(illumination, shadows, receiver_paths, blockers, light_paths, mesh_emitters=()):
    """Translate Maya closures into sparse Hydra light and object overrides.

    Inputs are keyed by full Maya DAG path. receiver_paths gives each shape's Hydra render-item
    parent or exact Moldavite stage prim. mesh_emitters identifies the lights represented by meshes.
    The third result records the restricted memberships and blocker universe for overflow notes.
    """
    lights, objects, ranking = {}, {}, {}
    for name, closure, targets in (("lightLink", illumination, receiver_paths.keys()),
                                   ("shadowLink", shadows, blockers)):
        by_light = {}
        for light, path in sorted(light_paths.items()):
            included = closure.get(light, targets) & targets
            if included == targets:
                continue
            by_light[path] = {receiver_paths[shape] for shape in included}
            if light in mesh_emitters:
                # Shadow rows exclude known blockers. Other geometry keeps casting shadows.
                selected = (targets - included) if name == "shadowLink" else included
                patterns = []
                for shape in sorted(selected):
                    receiver = receiver_paths[shape]
                    patterns.append(receiver)
                    if not receiver.startswith(SILICA_ROOT + "/"):
                        patterns.append(f"{receiver}/*")  # all MayaHydra render items of the shape
                expression = " + ".join(patterns)
                if name == "shadowLink":
                    expression = f"~({expression})"
                objects.setdefault(path, {}).setdefault("collections", {})[name] = expression
                continue
            token = f"silica_{name}_{light.encode('utf-8').hex()}"
            lights.setdefault(path, {})[name] = token
            for shape in included:
                objects.setdefault(receiver_paths[shape], {}).setdefault("categories", []).append(token)
        if by_light:
            ranking[name] = (by_light, {receiver_paths[shape] for shape in targets})
    return lights, objects, ranking


def _overflow_notes(ranking, render_items=None) -> list[str]:
    """Use the final export's ranking on the viewport's receiver/blocker paths."""
    import cycles_render

    def expand(paths):
        return {item for path in paths for item in render_items(path)} if render_items else paths

    notes = []
    for name, (by_light, blockers) in ranking.items():
        if render_items:
            by_light = {light: expand(paths) for light, paths in by_light.items()}
        limit = cycles_render._LIGHT_LINK_RECEIVER_LIMIT
        if name == "lightLink":
            warning = cycles_render.light_link_overflow_warning(by_light, expand(blockers))  # all receivers
            if warning:
                notes.append(warning)
        else:
            overflow = cycles_render._light_link_overflow(by_light, blockers=expand(blockers))
            if overflow:
                notes.append(f"Cycles shadow linking exceeds {limit} blocker sets. "
                             f"Blockers cast shadows from all lights: {', '.join(overflow)}")
    return notes


def light_link_notes() -> list[str]:
    ranking = _STATE["link_receivers"]
    notes = _overflow_notes(ranking)
    if not notes:
        return notes

    items = {}

    def render_items(path):
        if path not in items:
            # hdCycles ranks actual geometry prims. A native shape may have several render items
            # (and may not have any yet when the viewport first opens).
            items[path] = [prim for prim, _, kind in (line.partition(" ") for line in describe(path, 2).splitlines())
                           if kind in ("mesh", "basisCurves", "points", "volume")] or [path]
        return items[path]

    return _overflow_notes(ranking, render_items)


def sync_links() -> None:
    """Resolve the same visible Maya shapes, emitted lights and mesh emitters as final export."""
    from maya import cmds

    import cycles_render

    light_paths = _STATE["rendered_lights"] | _STATE["mesh_emitters"]
    emissive_meshes = _STATE["emissive_meshes"]
    indices = []
    receivers, blockers, illumination, shadows = {}, set(), {}, {}
    if light_paths:
        visible, _locators, _registered = cycles_render._visible_maya_scene_paths(cmds)
        for shape in visible:
            if shape in _STATE["curves"]:
                receivers[shape] = curve_prim_path(shape)
            elif shape in _STATE["displaced_hidden"]:
                receivers[shape] = displaced_prim_path(shape)
            elif cmds.nodeType(shape) in cycles_render._MAYA_LINKABLE_SHAPES:
                receivers[shape] = hydra_rprim_path(shape)
        shapes = set(receivers)
        lights = light_paths.keys() | emissive_meshes
        index = cycles_render._DagIndex(cmds)
        indices.append(index)
        illumination = cycles_render.link_closure(cmds, lights, shapes, emissive_meshes=emissive_meshes, index=index)
        if _render_setting(cmds, "enableShadows", True):
            blockers = cycles_render._shadow_blockers(cmds, shapes)
            # _DagIndex caches descendant lookups by candidate set identity. The two
            # closures construct their own temporary candidate sets.
            shadow_index = cycles_render._DagIndex(cmds)
            indices.append(shadow_index)
            shadows = cycles_render.shadow_link_closure(cmds, lights, shapes, emissive_meshes=emissive_meshes,
                                                        index=shadow_index)
    _STATE["light_links"], _STATE["object_links"], _STATE["link_receivers"] = link_overrides(
        illumination, shadows, receivers, blockers, light_paths, _STATE["mesh_emitters"])
    _watch_link_inputs(cmds, {name for index in indices for name, members in index._sets.items()
                            if members is not None})


def _schedule_links(*_args) -> None:
    _schedule("links")


def _link_attribute_changed(message) -> bool:
    import maya.api.OpenMaya as om

    return bool(message & (om.MNodeMessage.kAttributeSet | om.MNodeMessage.kConnectionMade
                           | om.MNodeMessage.kConnectionBroken))


def _on_link_shape(message, plug, _other, _client) -> None:
    if _link_attribute_changed(message) and plug.partialName(useLongNames=True).split("[")[0] in (
            MESH_LIGHT_PARENT_ATTRIBUTES | {"castsShadows", "intermediateObject"}):
        _schedule("links")


def _on_link_visibility(message, plug, _other, kind) -> None:
    if (_link_attribute_changed(message)
            and plug.partialName(useLongNames=True).split("[")[0] in MESH_LIGHT_PARENT_ATTRIBUTES):
        _schedule(kind or "links")


def _on_link_option(message, plug, _other, _client) -> None:
    if _link_attribute_changed(message) and plug.partialName(useLongNames=True) in ("lightLinking", "shadowLinking"):
        _schedule("links")


def _watch_link_inputs(cmds, sets) -> None:
    """Watch the sets traversed by the export (including nested sets), the MtoA options and
    the ancestors whose visibility determines which analytic lights render."""
    import maya.api.OpenMaya as om

    watched = _STATE["link_callbacks"]
    wanted = {}
    for name in sets | {"defaultLightSet", "defaultArnoldRenderOptions"} | _STATE["light_parents"]:
        if not cmds.objExists(name):
            continue
        selection = om.MSelectionList()
        selection.add(name)
        node = selection.getDependNode(0)
        handle = om.MObjectHandle(node)
        wanted[handle.hashCode()] = (name, node, handle)
    for key, (callback, handle) in list(watched.items()):
        if key not in wanted or not handle.isValid():
            try:
                om.MMessage.removeCallback(callback)
            except RuntimeError:
                pass
            del watched[key]
    for key, (name, node, handle) in wanted.items():
        if key in watched:
            continue
        if name == "defaultArnoldRenderOptions":
            callback = om.MNodeMessage.addAttributeChangedCallback(node, _on_link_option)
        elif name in _STATE["light_parents"]:
            callback = om.MNodeMessage.addAttributeChangedCallback(node, _on_link_visibility, "lights")
        else:
            callback = om.MObjectSetMessage.addSetMembersModifiedCallback(node, _schedule_links)
        watched[key] = (callback, handle)


# --------------------------------------------------------------------------- Maya

def _refresh_viewports() -> None:
    """Hydra reads the new values only when the viewport draws again; a change made from a deferred
    callback does not make Maya draw by itself."""
    try:
        import maya.api.OpenMayaUI as omui

        omui.M3dView.scheduleRefreshAllViews()
    except (ImportError, AttributeError, RuntimeError):
        from maya import cmds

        if not cmds.about(batch=True):
            cmds.refresh()


def sync_dome(domes, lib) -> dict:
    """Publish the export's chosen dome and report the other active ones."""
    import maya_usd_lights

    winner = None
    extras = []
    for entry, light, reason in maya_usd_lights.translated_lights(domes):
        if light is not None:
            winner = (entry, light)
        elif entry.get("visible", True) and (entry["kind"] == "aiSkyDomeLight"
                                            or maya_usd_lights.is_silica_dome(entry["kind"], entry["attrs"])):
            extras.append(f"{entry['shape']} ({reason})")
    _STATE["extra_domes"] = extras
    previous = _STATE["dome"]
    result = {"set": [], "removed": []}
    if winner is None:
        if previous is not None:
            _material_stage().RemovePrim(DOME_PATH)
            result["removed"].append(DOME_PATH)
        current = None
    else:
        from pxr import Sdf, UsdGeom

        entry, light = winner
        matrix = maya_usd_lights._light_transform(light, entry["kind"], entry["matrix"])
        current = (entry["shape"], light.inputs, light.attrs, light.primvars, matrix)
        if current != previous:
            stage = _material_stage()
            prim = maya_usd_lights.author_light_prim(stage, DOME_PATH, light, matrix)
            if previous is not None:
                for key in previous[1].keys() - light.inputs.keys():
                    prim.RemoveProperty(f"inputs:{key}")
                for key in previous[3].keys() - light.primvars.keys():
                    UsdGeom.PrimvarsAPI(prim).RemovePrimvar(key)
            # UsdImaging exposes primvars and standard light inputs. The final driver reads
            # the custom attribute directly from USD, so also publish its value as a primvar.
            camera = maya_usd_lights.CAMERA_VISIBILITY_ATTR
            UsdGeom.PrimvarsAPI(prim).CreatePrimvar(camera, Sdf.ValueTypeNames.Bool,
                                                   UsdGeom.Tokens.constant).Set(light.attrs[camera])
            result["set"].append(DOME_PATH)
    if result["set"] or result["removed"]:
        if lib.silica_hd_apply_stage() != 0:
            raise RuntimeError("the scene index library could not update the dome")
        _STATE["dome"] = current
    lib.silica_hd_prune_native_domes(1)
    return result


def sync_lights() -> dict:
    """Refresh MayaHydra's light overrides and Moldavite's own dome."""
    from maya import cmds

    import cycles_render
    import maya_usd_lights

    lib = library()
    lights = maya_usd_lights.maya_lights(cmds)
    _STATE["light_overrides"] = overrides_for(lights)
    _watch_lights(lights)
    rendered = cycles_render._rendered_lights(cmds, lights)
    viewport_filter_warnings = {}
    for entry in rendered:
        if not entry.get("visible", True):
            continue
        attrs = entry.get("attrs") or {}
        if attrs.get("light_filters") or attrs.get("aiFilters"):
            _primvars, warnings = maya_usd_lights._evaluate_light_filters(attrs, viewport=True)
            if warnings:
                viewport_filter_warnings[f"viewport light {entry['shape']}"] = warnings
    if viewport_filter_warnings:
        cycles_render.print_warnings(viewport_filter_warnings, once=True)
    domes = [entry for entry in rendered if entry["kind"] in DOME_KINDS]
    _watch_domes(domes)
    _STATE["light_parents"] = {parent for entry in lights for parent in _chain(entry["shape"])[:-1]}
    _STATE["rendered_lights"] = {
        entry["shape"]: DOME_PATH if light.usd_type == "DomeLight" else hydra_light_path(entry["shape"])
        for entry, light, _reason in maya_usd_lights.translated_lights(rendered)
        if light is not None and light.usd_type in cycles_render._HDCYCLES_LIGHT_TYPES
    }
    return sync_dome(domes, lib) if lib is not None else {"set": [], "removed": []}


def sync_cameras() -> dict:
    """Compute and hand over the overrides for every perspective camera."""
    from maya import cmds

    result = push(camera_overrides(cmds), kind="camera")
    _watch_cameras()
    translate = any(abs(cmds.getAttr(f"{c}.filmTranslateH")) + abs(cmds.getAttr(f"{c}.filmTranslateV")) > 0
                    for c in cmds.ls(type="camera") or [])
    _watch_panels(translate)
    return result


def _watch_panels(translate: bool) -> None:
    """The Cycles panels: a panel looking through another camera resyncs the cameras; while a camera
    has a film translate (which a vertical fit scales by the panel's width, camera_lens) each draw
    also checks the panel's size, so a resized panel resyncs. (Two Cycles panels on one camera share
    its prim: the last panel's width counts.)"""
    import maya.api.OpenMaya as om
    import maya.api.OpenMayaUI as omui

    import silica_viewport

    watched = _STATE["panel_callbacks"]  # panel -> [camera-changed callback, draw callback, view]
    panels = set(silica_viewport.silica_panels())

    def view_of(panel):
        try:
            return int(omui.M3dView.getM3dViewFromModelPanel(panel).widget())
        except (RuntimeError, TypeError, ValueError):
            return None

    def drop(ids):
        for callback in ids:
            if callback is not None:
                try:
                    om.MMessage.removeCallback(callback)
                except RuntimeError:
                    pass

    for panel in list(watched):
        if panel not in panels or watched[panel][2] != view_of(panel):  # gone, or a new panel by its name
            drop(watched[panel][:2])
            del watched[panel]
            _STATE["panel_sizes"].pop(panel, None)
        elif not translate and watched[panel][1] is not None:
            drop(watched[panel][1:2])
            watched[panel][1] = None
            _STATE["panel_sizes"].pop(panel, None)
    for panel in panels:
        entry = watched.setdefault(panel, [None, None, view_of(panel)])
        try:
            if entry[0] is None:
                entry[0] = omui.MUiMessage.addCameraChangedCallback(panel, _schedule_cameras)
            if translate and entry[1] is None:
                entry[1] = omui.MUiMessage.add3dViewPostRenderMsgCallback(panel, _on_panel_drawn)
        except RuntimeError:  # the panel went away meanwhile
            continue


def _on_panel_drawn(panel, *_args) -> None:
    import maya.api.OpenMayaUI as omui

    try:
        view = omui.M3dView.getM3dViewFromModelPanel(panel)
    except RuntimeError:
        return
    size = (view.portWidth(), view.portHeight())
    if _STATE["panel_sizes"].get(panel) != size:
        known = panel in _STATE["panel_sizes"]
        _STATE["panel_sizes"][panel] = size
        if known:  # resized (the first draw only records the size)
            _schedule("cameras")


def describe(path: str, which: int = 0) -> str:
    """Debugging: a prim as hdCycles sees it (which 0), as MayaHydra gives it (1), or the prims under
    path (2) ("" without the library or a live Cycles viewport)."""
    lib = library()
    if lib is None:
        return ""
    size = lib.silica_hd_describe(path.encode(), int(which), None, 0)
    if size < 0:
        return ""
    buffer = ctypes.create_string_buffer(size + 1)
    lib.silica_hd_describe(path.encode(), int(which), buffer, size + 1)
    return buffer.value.decode(errors="replace")


def _material_translator():
    from maya import cmds

    import cycles_materials

    return cycles_materials.material_translator(cmds)


def sync(kinds=KINDS) -> dict:
    """Bring the library up to date and redraw when anything changed.

    Prepare light and object overrides before merging their link fields so each changed payload
    goes to Hydra once. Each kind goes even when another fails; raise the errors together.
    """
    if any(kind in ("materials", "displaced") or kind.startswith("material:") for kind in kinds):
        with _viewport_texture_update():
            return _sync(kinds)
    return _sync(kinds)


def _check_ocio_config() -> None:
    """Warn if Maya's effective OCIO config changed while a Cycles viewport is active."""
    if not _STATE["active"] or _STATE["ocio_config"] is None:
        return
    from maya import cmds

    import cycles_render
    import silica_viewport

    ocio_path, _warning = cycles_render.resolve_maya_ocio_config(cmds)
    current = ocio_path or ""
    if current != _STATE["ocio_config"]:
        print("[Moldavite] viewport: Maya colour management changed; "
              "restart the Cycles viewport to apply the new OCIO config.")
        _STATE["ocio_config"] = current
        silica_viewport.follow_settings()


def _sync(kinds) -> dict:
    _check_ocio_config()
    result, errors = {}, []
    translator = None
    rendered_lights = _STATE["rendered_lights"]
    mesh_emitters, emissive_meshes = _STATE["mesh_emitters"], _STATE["emissive_meshes"]
    displaced, curves = _STATE["displaced_hidden"], set(_STATE["curves"])
    object_update = any(kind in kinds for kind in ("objects", "meshlights", "flags"))
    if "lights" in kinds:
        try:
            result["lights"] = sync_lights()
        except Exception as exc:  # the materials still go
            errors.append(f"lights: {exc}")
    if "cameras" in kinds:
        try:
            result["cameras"] = sync_cameras()
        except Exception as exc:
            errors.append(f"cameras: {exc}")
    if object_update:
        try:
            sync_objects(full="objects" in kinds, flags="flags" in kinds)
        except Exception as exc:
            errors.append(f"objects: {exc}")
    displaced_shapes = [k.split(":", 1)[1] for k in kinds if k.startswith("displaced:")]
    displaced_moved = {k.split(":", 1)[1] for k in kinds if k.startswith("displacedxform:")}
    if "displaced" in kinds or displaced_shapes or displaced_moved:
        try:
            if "displaced" in kinds:
                translator = _material_translator()
            result["displaced"] = sync_displaced(displaced_shapes or None, displaced_moved or None,
                                                 full="displaced" in kinds, translator=translator)
        except Exception as exc:
            errors.append(f"displaced meshes: {exc}")
    curve_shapes = [k.split(":", 1)[1] for k in kinds if k.startswith("curve:")]
    moved = {k.split(":", 1)[1] for k in kinds if k.startswith("curvexform:")}
    if "curves" in kinds or curve_shapes or moved:
        try:
            result["curves"] = sync_curves(curve_shapes or None, moved or None, full="curves" in kinds)
        except Exception as exc:
            errors.append(f"curves: {exc}")
    displaced_changed = displaced != _STATE["displaced_hidden"]
    link_update = (any(kind in kinds for kind in ("links", "objects", "flags"))
                   or rendered_lights != _STATE["rendered_lights"] or mesh_emitters != _STATE["mesh_emitters"]
                   or emissive_meshes != _STATE["emissive_meshes"] or displaced_changed
                   or curves != _STATE["curves"].keys())
    if link_update:
        try:
            sync_links()
        except Exception as exc:
            errors.append(f"links: {exc}")
    for kind, changed in (("light", "lights" in kinds or link_update),
                          ("object", object_update or displaced_changed or link_update)):
        if not changed:
            continue
        key = f"{kind}s"
        base = _STATE[f"{kind}_overrides"]
        links = _STATE[f"{kind}_links"]
        overrides = {path: base.get(path, {}) | links.get(path, {}) for path in base.keys() | links.keys()}
        try:
            updates = push(overrides, kind)
            entry = result.setdefault(key, {"set": [], "removed": []})
            for name, paths in updates.items():
                entry[name].extend(paths)
        except Exception as exc:
            errors.append(f"{key}: {exc}")
    try:
        if "materials" in kinds:
            result["materials"] = sync_materials(translator=translator)
        else:
            groups = [k.split(":", 1)[1] for k in kinds if k.startswith("material:")]
            if groups:
                translator = translator or _material_translator()
                result["materials"] = sync_materials(groups, translator=translator)
                if "displaced" not in kinds:
                    result["displaced_materials"] = sync_displaced_materials(groups, translator=translator)
                if "curves" not in kinds and _STATE["curve_materials"]:
                    result["curve_materials"] = sync_curve_materials(groups, translator=translator)
    except Exception as exc:
        errors.append(f"materials: {exc}")
    if any(r["set"] or r["removed"] for r in result.values()):
        _refresh_viewports()
    if errors:
        raise RuntimeError("; ".join(errors))
    return result


def _flush() -> None:
    kinds, _STATE["dirty"] = _STATE["dirty"], set()
    _STATE["pending"] = False
    if not _STATE["active"]:
        return
    try:
        import silica_viewport

        if not any(silica_viewport.panel_override(p) == silica_viewport.CYCLES_OVERRIDE
                   for p in silica_viewport.silica_panels()):
            stop()  # the panel left Cycles another way (Maya's Renderer menu, closed, MtoA's reset)
            return
        sync(kinds or KINDS)
    except Exception as exc:  # a callback must not raise into Maya
        print(f"[Moldavite] viewport light / material / camera update failed: {exc}")


def _schedule(kind="lights", *_args) -> None:
    """Sync at the next idle. kind: "lights", "materials", "cameras" or "material:<shading group>"
    (Maya callbacks pass their own arguments: anything else means lights)."""
    if not isinstance(kind, str) or not (kind in KINDS or kind in ("meshlights", "flags")
                                         or kind.startswith(("material:", "curve:", "curvexform:", "displaced:",
                                                             "displacedxform:"))):
        kind = "lights"
    _STATE["dirty"].add(kind)
    if not _STATE["pending"]:
        import maya.utils

        _STATE["pending"] = True
        maya.utils.executeDeferred(_flush)


def _schedule_all(*_args) -> None:
    for kind in KINDS:
        _schedule(kind)


def _on_time_changed(*_args) -> None:
    """Keyed light and camera values, and animated shading networks, follow the time slider (Maya
    calls no attribute-changed callback for an evaluated animation). Not while an export moves the time to
    read a USD proxy's time rate and back (cycles_render.probing_time)."""
    import cycles_render

    if cycles_render.probing_time():
        return
    _schedule("lights")
    _schedule("cameras")
    for sg in _STATE["animated_materials"]:
        _schedule(f"material:{sg}")
    for shape in _STATE["animated_curves"]:  # their strand, matrix and visibility, no scene scan
        _schedule(f"curve:{shape}")
    animated = _STATE["animated_displaced"] or {}
    if animated.get("full"):  # keyed visibility, flags or MtoA settings: the full check
        _schedule("displaced")
    for shape in animated.get("geometry", ()):  # deforming: the copies authored again
        _schedule(f"displaced:{shape}")
    for path in animated.get("xform", ()):  # moving: only the matrix
        _schedule(f"displacedxform:{path}")
    if _STATE.get("animated_objects"):
        _schedule("flags")  # keyed or driven flags (and the mesh lights), no scene scan
    elif _STATE.get("animated_mesh_lights"):
        _schedule("meshlights")  # animated mesh lights (the specs are compared, unchanged ones stay)


def _on_rename(node, _previous, _client) -> None:
    """MayaHydra's prim paths are made from names: a renamed DAG node (a light, a camera or one of
    their parents) or shading group moves its prim, so the overrides move with it."""
    import maya.api.OpenMaya as om

    if node.hasFn(om.MFn.kShadingEngine):
        _schedule("materials")
        _schedule("links")
    elif node.hasFn(om.MFn.kDagNode):
        _schedule("lights")
        _schedule("cameras")
        _schedule("curves")
        _schedule("objects")
        _schedule("displaced")
    elif node.hasFn(om.MFn.kSet):
        _schedule("links")


def _on_dag_change(*_args) -> None:
    """Reparented or instanced DAG nodes: new MayaHydra paths for the lights and cameras under them,
    new instance paths for curves."""
    _schedule("lights")
    _schedule("cameras")
    _schedule("curves")
    _schedule("objects")
    _schedule("displaced")


def _on_camera_attribute(_message, plug, _other, _client) -> None:
    if plug.partialName(useLongNames=True).split("[")[0] in CAMERA_ATTRIBUTES:
        _schedule("cameras")


def _on_globals_attribute(_message, plug, _other, _client) -> None:
    name = plug.partialName(useLongNames=True)
    if name == "enableDof":
        _schedule("cameras")
    elif name == "lightsVisibleInCamera":
        _schedule("lights")
    elif name in OBJECT_GLOBALS:
        _schedule("objects")
        _schedule("curves")
        _schedule("displaced")


def _watch_lights(lights) -> None:
    """Watch each overlaid light shape by handle so File > New can reuse its name."""
    import maya.api.OpenMaya as om
    import arnold_lights

    current = {}
    for shape in {entry["shape"] for entry in lights
                  if entry["kind"] in arnold_lights.SUPPORTED and entry["kind"] not in DOME_KINDS}:
        selection = om.MSelectionList()
        selection.add(shape)
        node = selection.getDependNode(0)
        current[om.MObjectHandle(node).hashCode()] = node
    watched = _STATE["light_callbacks"]
    for key in list(watched):
        callback, handle = watched[key]
        if key not in current or not handle.isValid():
            try:
                om.MMessage.removeCallback(callback)
            except RuntimeError:
                pass
            del watched[key]
    for key, node in current.items():
        if key not in watched:
            callback = om.MNodeMessage.addAttributeChangedCallback(node, _on_light_attribute)
            watched[key] = (callback, om.MObjectHandle(node))


def _on_light_attribute(message, plug, _other, _client) -> None:
    _schedule("lights")
    if _link_attribute_changed(message) and plug.partialName(useLongNames=True) == "aiCastShadows":
        _schedule("links")


def _on_dome_dirty(_node, plug, _client) -> None:
    name = plug.partialName(useLongNames=True).split("[")[0]
    if name in DOME_ATTRIBUTES:
        _schedule("lights")
    if name == "aiCastShadows":
        _schedule("links")


def _on_dome_attribute(message, plug, _other, _client) -> None:
    import maya.api.OpenMaya as om

    if message & (om.MNodeMessage.kAttributeSet | om.MNodeMessage.kAttributeAdded
                  | om.MNodeMessage.kAttributeRemoved | om.MNodeMessage.kConnectionMade
                  | om.MNodeMessage.kConnectionBroken):
        _on_dome_dirty(None, plug, None)


def _watch_domes(domes) -> None:
    """Watch dome and texture values, ancestor visibility and each instance's world transform."""
    import maya.api.OpenMaya as om

    names = set()
    transforms = set()
    for entry in domes:  # including hidden and untextured lights that may become eligible
        names.update(_chain(entry["shape"]))
        if entry["attrs"].get("texture_node"):
            names.add(entry["attrs"]["texture_node"])
        transforms.add(entry["transform"])
    wanted = {}
    for name in names | transforms:
        selection = om.MSelectionList()
        selection.add(name)
        node = selection.getDependNode(0)
        handle = om.MObjectHandle(node)
        wanted[handle.hashCode()] = (node, handle)
        if name in transforms:
            wanted[(handle.hashCode(), name)] = (selection.getDagPath(0), handle)
    watched = _STATE["dome_callbacks"]
    for key, (callbacks, handle) in list(watched.items()):
        if key not in wanted or not handle.isValid():
            for callback in callbacks:
                try:
                    om.MMessage.removeCallback(callback)
                except RuntimeError:
                    pass
            del watched[key]
    for key, (node, handle) in wanted.items():
        if key not in watched:
            if isinstance(key, tuple):
                callbacks = [om.MDagMessage.addWorldMatrixModifiedCallback(node, _schedule)]
            else:
                callbacks = [om.MNodeMessage.addAttributeChangedCallback(node, _on_dome_attribute),
                             om.MNodeMessage.addNodeDirtyPlugCallback(node, _on_dome_dirty)]
            watched[key] = (callbacks, handle)


def _schedule_cameras(*_args) -> None:
    _schedule("cameras")


def _schedule_globals(*_args) -> None:
    _schedule("cameras")
    _schedule("lights")


# The world-matrix flags that change a camera override (its scale is baked into lens and clipping;
# kAll includes these bits, a re-parent is handled by the DAG callback). Tumbling (rotation,
# translation) does not change it: resyncing on every orbit step doubled the viewport's CPU and
# images (24 Nov 2026).
_CAMERA_SCALE_FLAGS = ("kScale", "kShear")


def _on_camera_world_matrix(_node, modified, *_args) -> None:
    import maya.api.OpenMaya as om

    mask = 0
    for name in _CAMERA_SCALE_FLAGS:
        mask |= int(getattr(om.MDagMessage, name, 0))
    if int(modified) & mask:
        _schedule_cameras()


def _schedule_curves(*_args) -> None:
    _schedule("curves")


def _watch_cameras() -> None:
    """Watch camera shapes, world matrices for every camera DAG path, and the global DOF switch."""
    import maya.api.OpenMaya as om
    from maya import cmds

    import silica_maya

    current = {}
    names = list(cmds.ls(type="camera", long=True, allPaths=True) or [])
    if cmds.objExists(silica_maya.GLOBALS_NODE):
        names.append(silica_maya.GLOBALS_NODE)
    for name in names:
        selection = om.MSelectionList()
        selection.add(name)
        node = selection.getDependNode(0)
        is_globals = name == silica_maya.GLOBALS_NODE
        handle = om.MObjectHandle(node)
        current[handle.hashCode()] = (node, handle, _on_globals_attribute if is_globals else _on_camera_attribute)
        if not is_globals:
            current[(handle.hashCode(), name)] = (selection.getDagPath(0), handle, _on_camera_world_matrix)
    watched = _STATE["camera_callbacks"]
    for key in list(watched):
        callback, handle = watched[key]
        if key not in current or not handle.isValid():
            try:
                om.MMessage.removeCallback(callback)
            except RuntimeError:
                pass
            del watched[key]
    for key, (obj, handle, callback) in current.items():
        if key not in watched:
            add_callback = (om.MDagMessage.addWorldMatrixModifiedCallback if callback is _on_camera_world_matrix
                            else om.MNodeMessage.addAttributeChangedCallback)
            watched[key] = (add_callback(obj, callback), handle)


def redraw_stats() -> dict:
    """The viewport redraw on each new Cycles image (hydra/silica_scene_index.cpp, "viewport
    redraw"; SILICA_VIEWPORT_EVENT_REDRAW=0 turns it off): images hdCycles handed to Hydra and
    refreshes run on the main thread since the library loaded, the hook state (0 hooked, -1 hdCycles
    without the hook or not loaded yet, -2 Maya's refresh not found) and whether it is on. Empty
    without the library."""
    lib = library()
    if lib is None:
        return {}
    return {name: int(lib.silica_hd_redraw_stats(which))
            for which, name in enumerate(("images", "refreshes", "state", "enabled"))}


def start() -> bool:
    """Lay Moldavite's light, material and camera values over the Cycles viewport and keep them
    current. False (and V1 behaviour) when the library is missing."""
    import maya.api.OpenMaya as om

    if not available():
        return False
    from maya import cmds

    import arnold_lights
    import cycles_render

    _STATE["active"] = True
    ocio_path, _warning = cycles_render.resolve_maya_ocio_config(cmds)
    _STATE["ocio_config"] = ocio_path or ""
    if not _STATE["callbacks"]:
        registered = set(cmds.allNodeTypes() or [])
        for kind in (k for k in arnold_lights.SUPPORTED + ("ambientLight",) if k in registered):
            _STATE["callbacks"].append(om.MDGMessage.addNodeAddedCallback(_schedule, kind))
            _STATE["callbacks"].append(om.MDGMessage.addNodeRemovedCallback(_schedule, kind))
        for kind in sorted(registered.intersection((*cycles_render._MAYA_LINKABLE_SHAPES, *arnold_lights.MESH_LIGHTS))):
            _STATE["callbacks"].append(om.MDGMessage.addNodeAddedCallback(_schedule_objects, kind))
            _STATE["callbacks"].append(om.MDGMessage.addNodeRemovedCallback(_schedule_objects, kind))
        for kind in (k for k in (*HAIR_CURVE_TYPES, "hairSystem") if k in registered):
            _STATE["callbacks"].append(om.MDGMessage.addNodeAddedCallback(_schedule_curves, kind))
            _STATE["callbacks"].append(om.MDGMessage.addNodeRemovedCallback(_schedule_curves, kind))
        for kind in ("lightLinker", "aiOptions"):
            if kind in registered:
                _STATE["callbacks"].append(om.MDGMessage.addNodeAddedCallback(_schedule_links, kind))
                _STATE["callbacks"].append(om.MDGMessage.addNodeRemovedCallback(_schedule_links, kind))
        _STATE["callbacks"].append(om.MEventMessage.addEventCallback("renderLayerChange", _schedule_all))
        for kind, callback in (("camera", _schedule_cameras), ("script", _schedule_globals)):
            _STATE["callbacks"].append(om.MDGMessage.addNodeAddedCallback(callback, kind))
            _STATE["callbacks"].append(om.MDGMessage.addNodeRemovedCallback(callback, kind))
        for message in (om.MSceneMessage.kAfterOpen, om.MSceneMessage.kAfterNew, om.MSceneMessage.kAfterImport):
            _STATE["callbacks"].append(om.MSceneMessage.addCallback(message, _schedule_all))
        _STATE["callbacks"].append(om.MEventMessage.addEventCallback("timeChanged", _on_time_changed))
        # A low-rate timer, not Maya's "idle" event: an idle callback keeps idle events pending, so
        # evalDeferred(lowestPriority=True) work (the viewport restore after File > Open) never ran
        # (GUI open step, open_heavy_restored, 4ed5b3b), and it keeps the idle loop busy.
        _STATE["callbacks"].append(om.MTimerMessage.addTimerCallback(_SOURCE_CHECK_INTERVAL, _check_material_sources))
        _STATE["callbacks"].append(om.MNodeMessage.addNameChangedCallback(om.MObject.kNullObj, _on_rename))
        _STATE["callbacks"].append(om.MDagMessage.addAllDagChangesCallback(_on_dag_change))
        _STATE["callbacks"].append(om.MDGMessage.addConnectionCallback(_on_connection))
    sync()
    return True


def stop() -> None:
    """No Cycles viewport left: drop the callbacks and the overrides."""
    import maya.api.OpenMaya as om

    _STATE["active"] = False
    for callback in [*_STATE["callbacks"], *(c for c, _handle in _STATE["light_callbacks"].values()),
                     *(c for c, _handle in _STATE["camera_callbacks"].values()),
                     *(c for c, _handle in _STATE["link_callbacks"].values()),
                     *(c for callbacks, _handle in _STATE["dome_callbacks"].values() for c in callbacks),
                     *(c for callbacks, _handle in _STATE["curve_callbacks"].values() for c in callbacks),
                     *(c for callbacks, _handle in _STATE["object_callbacks"].values() for c in callbacks),
                     *(c for callbacks, _handle in _STATE["displaced_callbacks"].values() for c in callbacks),
                     *(c for ids in _STATE["panel_callbacks"].values() for c in ids[:2] if c is not None),
                     *(c for c, _handle, _sgs in _STATE["material_callbacks"].values())]:
        try:
            om.MMessage.removeCallback(callback)
        except RuntimeError:
            pass
    _STATE["callbacks"], _STATE["light_callbacks"], _STATE["material_callbacks"] = [], {}, {}
    _STATE["camera_callbacks"] = {}
    _STATE["link_callbacks"] = {}
    _STATE["dome_callbacks"] = {}
    _STATE["curve_callbacks"] = {}
    _STATE["object_callbacks"] = {}
    _STATE["displaced_callbacks"] = {}
    _STATE["panel_callbacks"] = {}
    _STATE["panel_sizes"] = {}
    _STATE["ocio_config"] = None
    clear()
