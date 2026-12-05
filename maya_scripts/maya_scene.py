"""Maya scene readers shared by final-frame exporters and the live viewport."""

from __future__ import annotations

import math

from maya import cmds
from maya.api import OpenMaya as om2

import arnold_lights
import nurbs_curves


def get_active_render_layer_members() -> set[str] | None:
    """Aktif Render Setup veya Legacy Render Layer defaultRenderLayer degilse yalnizca o katmana ait tam DAG yollarini dondurur."""
    if cmds.mayaHasRenderSetup():
        from maya.app.renderSetup.model import renderSetup as rs_mod

        rs = rs_mod.instance()
        layer = rs.getVisibleRenderLayer()
        if layer is None or layer == rs.getDefaultRenderLayer():
            return None
        return set(layer.getMembers())

    layer = cmds.editRenderLayerGlobals(q=True, currentRenderLayer=True)
    if not layer or layer == "defaultRenderLayer":
        return None
    names = cmds.editRenderLayerMembers(layer, q=True, fullNames=True) or []
    return {full for name in names for full in cmds.ls(name, long=True) or [name]}


def is_dag_visible(dag: om2.MDagPath, layer_members: set[str] | None = None) -> bool:
    cur = om2.MDagPath(dag)
    in_layer = layer_members is None
    while cur.length() > 0:
        if not in_layer and cur.fullPathName() in layer_members:
            in_layer = True
        node = cur.node()
        fn = om2.MFnDagNode(node)
        if fn.isIntermediateObject:
            return False
        if not fn.findPlug("visibility", False).asBool():
            return False
        if fn.hasAttribute("lodVisibility") and not fn.findPlug("lodVisibility", False).asBool():
            return False
        if fn.hasAttribute("template") and fn.findPlug("template", False).asBool():
            return False
        if hidden_by_draw_override(fn):
            return False
        cur.pop()
    return in_layer


def hidden_by_draw_override(fn) -> bool:
    """A node a hidden display layer (or its own drawing override) hides. MtoA exports none of them,
    meshes, curves and lights alike (measured 30 Nov 2026; a character scene's hidden floor_GEO lit the scene)."""
    return (fn.hasAttribute("overrideEnabled") and fn.findPlug("overrideEnabled", False).asBool()
            and fn.hasAttribute("overrideVisibility") and not fn.findPlug("overrideVisibility", False).asBool())


def light_layer_members_for(layer_members: set[str] | None) -> set[str] | None:
    """Layer membership that decides which lights render. Render Setup membership already holds
    Maya's Include All Lights choice; a legacy render layer without any light uses all lights.
    Shared with the Cycles export."""
    if layer_members is None or cmds.mayaHasRenderSetup():
        return layer_members
    all_scene_lights: set[str] = set()
    for lt_t in _supported_light_types():
        for ls_p in cmds.ls(type=lt_t, long=True) or []:
            all_scene_lights.add(ls_p)
            tr_p = (cmds.listRelatives(ls_p, parent=True, fullPath=True) or [""])[0]
            if tr_p:
                all_scene_lights.add(tr_p)
    return layer_members if layer_members & all_scene_lights else None


def sg_to_shader(sg_obj: om2.MObject) -> str:
    sg_name = om2.MFnDependencyNode(sg_obj).name()
    mats = cmds.listConnections(f"{sg_name}.surfaceShader", source=True, destination=False) or []
    return mats[0] if mats else "lambert1"


def get_color_attr(shader: str, attr: str, default=(0.5, 0.5, 0.5)) -> tuple[float, float, float]:
    plug = f"{shader}.{attr}"
    if cmds.objExists(plug):
        val = cmds.getAttr(plug)
        if isinstance(val, list) and val and isinstance(val[0], tuple):
            return (float(val[0][0]), float(val[0][1]), float(val[0][2]))
    return default


def get_float_attr(shader: str, attr: str, default: float = 0.0) -> float:
    plug = f"{shader}.{attr}"
    if cmds.objExists(plug):
        try:
            return float(cmds.getAttr(plug))
        except Exception:
            pass
    return default


# Maya's render stats the mesh export follows (vis_lines), with their default.
RENDER_STATS = ("primaryVisibility", "castsShadows", "visibleInReflections", "visibleInRefractions")


def render_stats(shape: str) -> dict[str, float]:
    """A mesh shape's render stats as the mesh export reads them (missing attributes count as on)."""
    return {attr: get_float_attr(shape, attr, 1.0) for attr in RENDER_STATS}


def is_holdout(shape: str, parent: str) -> bool:
    """Holdout / Matte: aiMatte or silicaHoldout on the shape, or silicaHoldout on its transform."""
    return (
        get_float_attr(shape, "aiMatte", 0.0) > 0.5
        or get_float_attr(shape, "silicaHoldout", 0.0) > 0.5
        or (bool(parent) and get_float_attr(parent, "silicaHoldout", 0.0) > 0.5)
    )


def is_holdout_shader(shader: str) -> bool:
    """A plain opaque aiMatte shader (no passthrough, opaque untextured opacity)."""
    if not shader or not cmds.objExists(shader):
        return False
    if cmds.nodeType(shader) != "aiMatte":
        return False
    if cmds.attributeQuery("passthrough", node=shader, exists=True):
        if cmds.listConnections(f"{shader}.passthrough", source=True, destination=False):
            return False
    if cmds.attributeQuery("opacity", node=shader, exists=True):
        if cmds.listConnections(f"{shader}.opacity", source=True, destination=False):
            return False
        opacity = get_color_attr(shader, "opacity", (1.0, 1.0, 1.0))
        if sum(opacity) / 3.0 < 1.0 - 1e-6:
            return False
    return True


def is_shadow_catcher_shader(shader: str) -> bool:
    """An aiShadowMatte, or a shader with silicaShadowCatcher on (create_shadow_catcher)."""
    if not shader or not cmds.objExists(shader):
        return False
    return cmds.nodeType(shader) == "aiShadowMatte" or (
        cmds.attributeQuery("silicaShadowCatcher", node=shader, exists=True)
        and bool(cmds.getAttr(f"{shader}.silicaShadowCatcher"))
    )


def is_mesh_light(shape: str, parent: str) -> bool:
    return get_float_attr(shape, "silicaMeshLight", 0.0) > 0.5 or (
        bool(parent) and get_float_attr(parent, "silicaMeshLight", 0.0) > 0.5
    )


def mesh_light_node(shape: str, parent: str) -> str:
    """The node a mesh light reads its silicaLight* attributes from: the transform when it carries
    silicaMeshLight, otherwise the shape (shared by both exporters and the light units migration)."""
    return parent if parent and cmds.attributeQuery("silicaMeshLight", node=parent, exists=True) else shape


def mesh_light_values(node: str) -> dict:
    """A mesh light's settings, with the meaning of Arnold's aiMeshLight (arnold_lights.py):
    colour, intensity, exposure, normalize (by the world surface area) and camera visibility."""
    return {
        "color": get_color_attr(node, "silicaLightColor", (1.0, 1.0, 1.0)),
        "intensity": max(0.001, get_float_attr(node, "silicaLightIntensity", 2.0)),
        "exposure": get_float_attr(node, "silicaLightExposure", 0.0),
        "normalize": get_float_attr(node, "silicaLightNormalize", 1.0) > 0.5,
        "visible_in_camera": get_float_attr(node, "silicaLightVisibleInCamera", 1.0) > 0.5,
    }


def ai_mesh_light_source(lshape: str) -> str | None:
    """The mesh an aiMeshLight emits from: the mesh shape connected to its inMesh (MtoA's
    createMeshLight connects the mesh's outMesh), or None."""
    sources = cmds.listConnections(f"{lshape}.inMesh", source=True, destination=False, shapes=True) or []
    for node in sources:
        long_name = (cmds.ls(node, long=True) or [node])[0]
        if cmds.nodeType(long_name) == "mesh":
            return long_name
    return None


EMITTER_OFFSET = 1.0e-4  # of the source mesh's size, see ai_mesh_light_geometry


def ai_mesh_light_geometry(lshape: str, layer_members: set[str] | None = None) -> dict | None:
    """An aiMeshLight's emitter as Arnold places it: the source mesh's object-space points with
    the light shape's world matrix (the light transform sits under the mesh's transform and can be
    moved on its own). Hidden source meshes count: showOriginalMesh only drives the mesh's
    visibility. A record like the mesh export's ("shape" is the light, "dag" the source mesh,
    "xform_dag" the light), or None without a source mesh.

    When the source mesh renders too (showOriginalMesh on; layer_members as for the mesh export),
    it lies exactly on the emitter. Arnold ignores it for the light (measured: the lit floor does
    not change), but in Cycles the coincident mesh blocks part of the light and hides from the camera. "offsets"
    then moves the emitter off the mesh to the front, along the vertex normals, by EMITTER_OFFSET
    of the mesh's size (``emitter_points``); the one-sided emitter no longer reaches the mesh."""
    source = ai_mesh_light_source(lshape)
    if not source:
        return None
    sel = om2.MSelectionList()
    sel.add(source)
    sel.add(lshape)
    mesh_dag, light_dag = sel.getDagPath(0), sel.getDagPath(1)
    mfn = om2.MFnMesh(mesh_dag)
    points = mfn.getPoints(om2.MSpace.kObject)
    counts, indices = mfn.getVertices()
    if not len(points) or not len(counts):
        return None
    offsets = None
    if is_dag_visible(mesh_dag, layer_members):
        box = mfn.boundingBox
        size = math.sqrt(box.width ** 2 + box.height ** 2 + box.depth ** 2)
        normals = mfn.getVertexNormals(False, om2.MSpace.kObject)
        offsets = [(n.x * size * EMITTER_OFFSET, n.y * size * EMITTER_OFFSET, n.z * size * EMITTER_OFFSET)
                   for n in normals]
    return {
        "shape": lshape,
        "source": source,
        "dag": mesh_dag,
        "xform_dag": light_dag,
        "xform0": light_dag.inclusiveMatrix(),
        "xform1": None,
        "pts0": [(p.x, p.y, p.z) for p in points],
        "pts1": None,
        "counts": [int(c) for c in counts],
        "indices": [int(i) for i in indices],
        "offsets": offsets,
    }


def emitter_points(record: dict, key: str = "pts0") -> list | None:
    """An ai_mesh_light_geometry record's points (pts0 or pts1) with its emitter offset applied."""
    points, offsets = record[key], record.get("offsets")
    if points is None or not offsets:
        return points
    return [(p[0] + o[0], p[1] + o[1], p[2] + o[2]) for p, o in zip(points, offsets)]


def ai_mesh_light_attrs(lshape: str) -> dict:
    """arnold_lights.read_light_attrs plus what drives the colour (a texture is not translated)."""
    attrs = arnold_lights.read_light_attrs(cmds, lshape)
    drivers = cmds.listConnections(f"{lshape}.color", source=True, destination=False) or []
    if drivers:
        attrs["color_driver"] = cmds.nodeType(drivers[0])
    return attrs


def curve_radii_at(cshape: str, ctr: str, fractions) -> list[float]:
    """Strand radius of a Maya curve at each fraction along it (0 root, 1 tip): silicaCurveRadius
    (default 0.04) at the root, tapering linearly to silicaCurveTipRadius or
    radius * silicaCurveTaper (default 0.3)."""
    rad = max(0.002, get_float_attr(cshape, "silicaCurveRadius", get_float_attr(ctr, "silicaCurveRadius", 0.04) if ctr else 0.04))
    if cmds.attributeQuery("silicaCurveTipRadius", node=cshape, exists=True):
        tip_rad = max(0.001, get_float_attr(cshape, "silicaCurveTipRadius", rad * 0.3))
    elif ctr and cmds.attributeQuery("silicaCurveTipRadius", node=ctr, exists=True):
        tip_rad = max(0.001, get_float_attr(ctr, "silicaCurveTipRadius", rad * 0.3))
    else:
        taper = max(0.05, min(1.0, get_float_attr(cshape, "silicaCurveTaper", get_float_attr(ctr, "silicaCurveTaper", 0.3) if ctr else 0.3)))
        tip_rad = max(0.001, rad * taper)
    return [rad + (tip_rad - rad) * f for f in fractions]


def curve_bezier_cvs(cfn: om2.MFnNurbsCurve, space) -> tuple[list[tuple[float, float, float]], list[float]]:
    """A Maya curve as cubic Bezier control points (3k+1 per curve) in
    the given space, with each point's fraction along the curve; see nurbs_curves.to_cubic_bezier."""
    cvs = cfn.cvPositions(space)
    return nurbs_curves.to_cubic_bezier([(p.x, p.y, p.z) for p in cvs], list(cfn.knots()), cfn.degree, [p.w for p in cvs])


def _light_group_label(lshape: str) -> str:
    """Isik dugumundeki (veya parent transform'undaki) silicaLightGroup etiketini, yoksa Arnold'un
    aiAov isik AOV'sini okur (arnold_lights.light_group_name)."""
    tr = (cmds.listRelatives(lshape, parent=True, fullPath=True) or [""])[0]
    return arnold_lights.light_group_name(cmds, lshape, tr)


def _supported_light_types() -> list[str]:
    types = ["directionalLight", "pointLight", "spotLight", "areaLight", "ambientLight"]
    registered = set(cmds.allNodeTypes())
    types.extend(name for name in ("aiSkyDomeLight", "aiAreaLight", *arnold_lights.MESH_LIGHTS) if name in registered)
    return types


def collect_light_groups() -> list[str]:
    """Sahnedeki tum aktif silicaLightGroup etiketlerini toplar."""
    groups: list[str] = []
    for lt in (*_supported_light_types(), "mesh"):
        for n in cmds.ls(type=lt, long=True) or []:
            if lt == "mesh":
                parent = (cmds.listRelatives(n, parent=True, fullPath=True) or [""])[0]
                if not is_mesh_light(n, parent):
                    continue
            lbl = _light_group_label(n)
            if lbl and lbl not in groups:
                groups.append(lbl)
    return groups
