"""Scene support inventory, Scene Check report, and aggregated export warnings for Moldavite.

Classifies every renderable Maya DAG shape and every shading node reachable from active
shading groups as ``rendered``, ``rendered with limits``, or ``not rendered`` using the
same rules and code paths as ``cycles_render.export_stage`` and ``cycles_materials``.

Public entry points:
- ``scene_support_inventory(cmds, ...)`` -> structured dict with ``items``, ``summary``,
  ``warnings`` (one aggregated string per unsupported kind, up to 5 example paths), and
  ``report`` (multi-line text report for a future ``Moldavite > Scene Check`` window).
- ``scene_check(cmds, ...)`` -> convenience alias for UI / Script Editor callers.
- ``aggregated_warnings(items)`` -> format aggregated warning strings from inventory items.
- ``format_scene_support_report(inventory)`` -> format the plain-text Scene Check report.
"""

from __future__ import annotations

from collections import deque
import glob
import os
from pathlib import Path
import struct
import time

import cycles_graph
import cycles_hair
import cycles_materials
import maya_usd_lights

RENDERED = "rendered"
RENDERED_WITH_LIMITS = "rendered with limits"
NOT_RENDERED = "not rendered"

MAX_WARNING_EXAMPLES = 5
_HISTORY_MAX_DEPTH = 16
_SHADING_MAX_NODES = 2048

# Maya particle / nParticle particleRenderType enum values.
PARTICLE_RENDER_TYPES: dict[int, str] = {
    0: "MultiPoint",
    1: "MultiStreak",
    2: "Numeric",
    3: "Points",
    4: "Spheres",
    5: "Sprites",
    6: "Streak",
    7: "Blobby Surface",
    8: "Cloud",
    9: "Tube",
}

# Non-renderable Maya DAG shape / helper node types excluded from the generic
# "unknown shape -> not rendered" rule.
_NON_RENDERABLE_SHAPES = frozenset((
    "transform",
    # Cameras & viewport guides
    "camera", "stereoRigCamera", "stereoRigFrustum", "cameraView",
    "locator", "imagePlane", "sketchPlane", "place3dTexture", "greasePencilSequence",
    # Rigging, deformers, measurements & annotations
    "annotationShape", "distanceDimShape", "arcLengthDimension", "paramDimension",
    "clusterHandle", "softModHandle", "deformFunc", "deformBend", "deformFlare",
    "deformSine", "deformSquash", "deformTwist", "deformWave",
    "lattice", "baseLattice", "sculpt", "flexorShape", "wire", "wrap",
    "joint", "ikHandle", "ikEffector", "hikEffector", "hikFKJoint",
    # Dynamics / hair infrastructure (not rendered themselves; drive meshes/curves/pfxHair)
    "follicle", "hairSystem", "nucleus", "nCloth", "nRigid", "nComponent",
    "dynamicConstraint", "rigidBody", "rigidConstraint", "spring", "geoConnector",
    "airField", "dragField", "gravityField", "newtonField", "radialField",
    "turbulenceField", "uniformField", "volumeAxisField", "vortexField", "field",
    # XGen viewport guides (not rendered in Arnold either)
    "xgmSplineGuide", "xgmArchiveGuide", "xgmCardGuide", "xgmSphereGuide",
    "xgmModifierGuide", "xgmMakeGuide", "xgmPreview",
    # Arnold light filter helpers (handled by maya_usd_lights, not geometry)
    "aiBarndoor", "aiGobo", "aiLightDecay", "aiLightBlocker",
    # Implicit viewport helpers
    "implicitSphere", "implicitBox", "implicitCone",
    "renderBox", "renderSphere", "renderCone",
))

# Light types handled separately by maya_usd_lights.
_KNOWN_LIGHT_TYPES = frozenset((
    *maya_usd_lights.USD_LIGHT_TYPES,
    *maya_usd_lights.IGNORED,
    *maya_usd_lights.NOT_YET,
    *maya_usd_lights.MESH_LIGHTS,
    "aiSky",
    "VRayLightRectShape", "VRayLightDomeShape", "VRayLightSphereShape", "VRayLightIESShape",
    "RedshiftPhysicalLight", "RedshiftDomeLight", "RedshiftPortalLight", "RedshiftIESLight",
))

# Legacy XGen / Paint Effects shapes with no USD export path in Moldavite.
_LEGACY_XGEN_TYPES = frozenset(("xgmDescription", "xgmSubdPatch", "xgmPalette"))
_PAINT_EFFECTS_TYPES = frozenset(("pfxToon", "stroke"))
_LEGACY_BIFROST_TYPES = frozenset(("bifrostShape", "bifrostLiquidContainer", "bifrostAeroContainer"))

# Maya procedural textures that cycles_textures._bake_procedural_plug can sample via colorAtPoint.
_MAYA_BAKED_2D_TEXTURES = frozenset((
    "noise", "fractal", "bulge", "cloth", "mountain", "ocean", "water",
    "stencil", "movie", "psdFileTex",
))
_MAYA_BAKED_3D_TEXTURES = frozenset((
    "brownian", "cloud", "crater", "granite", "leather", "marble", "rock",
    "snow", "solidFractal", "stucco", "volumeNoise", "wood", "projection",
    "envBall", "envChrome", "envCube", "envSky", "envSphere",
))

# Non-shading Maya infrastructure / driver nodes that commonly appear upstream of shaders
# (e.g., defaultColorMgtGlobals -> file.colorSpace, time1 -> file.frameExtension).
_SHADING_INFRASTRUCTURE = frozenset((
    "colorManagementGlobals", "defaultColorMgtGlobals", "colorProfile",
    "materialInfo", "shadingEngine", "nodeGraphEditorInfo",
    "defaultShaderList", "defaultTextureList", "defaultRenderUtilityList",
    "groupId", "groupParts",
    "hyperLayout", "hyperView", "renderLayer", "displayLayer",
    "objectSet", "lightLinker", "partition", "reference",
    "time", "expression", "script", "character", "dagPose",
    "transform", "place3dTexture", "camera", "mesh", "nurbsSurface", "nurbsCurve",
    "joint", "ikHandle", "ikEffector", "locator", "follicle", "hairSystem",
))

# Specific guidance for commonly encountered unsupported Arnold / Maya shading nodes.
# Every reason starts with "not translated: <type>" and explains what Cycles uses instead.
_UNSUPPORTED_SHADER_INFO: dict[str, tuple[str, str]] = {
    "aiImage": (
        "not translated: aiImage (Cycles ignores the image texture and uses the evaluated Maya constant or default value instead).",
        "Replace aiImage with a Maya file texture node (with place2dTexture).",
    ),
    "aiRampRgb": (
        "not translated: aiRampRgb (Cycles ignores it and uses the evaluated Maya constant or default value instead).",
        "Replace aiRampRgb with a Maya ramp node (natively translated to Cycles color_ramp).",
    ),
    "aiRampFloat": (
        "not translated: aiRampFloat (Cycles ignores it and uses the evaluated Maya constant or default value instead).",
        "Replace aiRampFloat with a Maya ramp or remapValue node (natively translated to Cycles).",
    ),
    "aiTriplanar": (
        "not translated: aiTriplanar (Cycles ignores it and uses the evaluated Maya constant or default value instead).",
        "Unwrap UVs and use a Maya file texture node, or bake the triplanar result to a UV texture.",
    ),
    "aiLayerShader": (
        "not translated: aiLayerShader (Cycles falls back to a default grey Principled BSDF, roughness 0.35).",
        "Replace with aiMixShader (2 layers) or layeredShader, or combine textures with aiLayerRgba / layeredTexture on aiStandardSurface.",
    ),
    "aiCarPaint": (
        "not translated: aiCarPaint (Cycles falls back to a default grey Principled BSDF, roughness 0.35).",
        "Rebuild with aiStandardSurface or openPBRSurface (using Coat, Metalness, and a flake normal map).",
    ),
    "aiTwoSided": (
        "not translated: aiTwoSided (Cycles falls back to a default grey Principled BSDF, roughness 0.35).",
        "Split front and back faces into separate meshes/shaders or assign a single aiStandardSurface shader.",
    ),
    "aiFacingRatio": (
        "not translated: aiFacingRatio (Cycles ignores it and uses the evaluated Maya constant or default value instead).",
        "Use aiStandardSurface / openPBRSurface built-in Sheen, Coat, or Fresnel IOR controls instead.",
    ),
    "aiAmbientOcclusion": (
        "not translated: aiAmbientOcclusion (Cycles uses the evaluated Maya constant or default grey Principled BSDF instead).",
        "Bake an ambient occlusion map to a file texture, or rely on Cycles path-traced GI.",
    ),
    "aiCurvature": (
        "not translated: aiCurvature (Cycles ignores it and uses the evaluated Maya constant or default value instead).",
        "Bake a curvature mask map to a file texture.",
    ),
    "aiRoundCorners": (
        "not translated: aiRoundCorners (Cycles ignores rounded-corner normal perturbation and uses the unmodified surface normal).",
        "Bevel the mesh edges in Maya or bake a tangent-space normal map.",
    ),
    "aiToon": (
        "not translated: aiToon (Cycles falls back to a default grey Principled BSDF, roughness 0.35; cel shading and contours are lost).",
        "Approximate stylized shading with surfaceShader or aiFlat and a ramp, or composite contours in post.",
    ),
    "aiWireframe": (
        "not translated: aiWireframe (Cycles falls back to a default grey Principled BSDF as a surface shader, or a constant value as a texture input).",
        "Bake a UV wireframe overlay to a file texture.",
    ),
}

_STATUS_ORDER = {NOT_RENDERED: 0, RENDERED_WITH_LIMITS: 1, RENDERED: 2}


def _safe_node_type(cmds, node: str) -> str:
    try:
        kind = cmds.nodeType(node)
        return kind if isinstance(kind, str) else ""
    except Exception:
        return ""


def _safe_attr(cmds, node: str, attr: str, default=None):
    try:
        if cmds.attributeQuery(attr, node=node, exists=True):
            return cmds.getAttr(f"{node}.{attr}")
    except Exception:
        pass
    return default


def _safe_list_connections(cmds, target: str, **kwargs) -> list[str]:
    try:
        res = cmds.listConnections(target, **kwargs)
    except Exception:
        return []
    if not isinstance(res, (list, tuple)):
        return []
    return [item for item in res if isinstance(item, str) and item]


def _plug_sources(cmds, plug: str) -> list[str]:
    """Return upstream source plugs for ``plug``, tolerating both listConnections and connectionInfo mocks."""
    sources = _safe_list_connections(cmds, plug, source=True, destination=False, plugs=True)
    if sources:
        return sources
    try:
        src = cmds.connectionInfo(plug, sourceFromDestination=True)
        if isinstance(src, str) and src:
            return [src]
    except Exception:
        pass
    return []


def _light_types(cmds) -> set[str]:
    types = set(_KNOWN_LIGHT_TYPES)
    list_node_types = getattr(cmds, "listNodeTypes", None)
    if callable(list_node_types):
        try:
            listed = list_node_types("light")
            if isinstance(listed, (list, tuple)):
                types.update(t for t in listed if isinstance(t, str))
        except Exception:
            pass
    return types


def _trace_upstream_types(cmds, start_plug: str, wanted_types: set[str],
                          *, max_depth: int = _HISTORY_MAX_DEPTH) -> dict[str, list[str]]:
    """Bounded upstream BFS from a plug (e.g. ``mesh.inMesh``) finding nodes of ``wanted_types``."""
    found: dict[str, list[str]] = {}
    if not wanted_types:
        return found
    initial = _safe_list_connections(cmds, start_plug, source=True, destination=False)
    if not initial:
        return found
    queue = deque((node, 1) for node in initial)
    visited = set()
    while queue:
        node, depth = queue.popleft()
        if node in visited:
            continue
        visited.add(node)
        kind = _safe_node_type(cmds, node)
        if kind in wanted_types:
            found.setdefault(kind, []).append(node)
        if depth >= max_depth:
            continue
        for src in _safe_list_connections(cmds, node, source=True, destination=False):
            if src not in visited:
                queue.append((src, depth + 1))
    return found


def _format_examples(examples: list[str], total: int, max_examples: int, details: dict[str, str] | None = None) -> str:
    shown = []
    for path in examples[:max_examples]:
        extra = details.get(path) if details else None
        shown.append(f"{path} ({extra})" if extra else path)
    text = ", ".join(shown)
    extra_count = total - len(shown)
    if extra_count > 0:
        text = f"{text} (+{extra_count} more)" if text else f"(+{extra_count} more)"
    return text


def aggregated_warnings(items: list[dict], *, max_examples: int = MAX_WARNING_EXAMPLES) -> list[str]:
    """Build one aggregated warning string per unsupported/warned kind, with counts and up to 5 examples."""
    warnings: list[str] = []
    for item in items:
        if not item.get("warn") or not item.get("count"):
            continue
        count = int(item["count"])
        noun = "shader" if item["category"] == "shader" else "shape"
        if count != 1:
            noun += "s"
        reason = item["reason"].rstrip(".")
        workaround = (item.get("workaround") or "").strip().rstrip(".")
        examples = _format_examples(item["examples"], count, max_examples, item.get("details"))
        parts = [f"{item['kind']} ({count} {noun}, {item['status']}): {reason}."]
        if workaround:
            parts.append(f"Workaround: {workaround}.")
        if examples:
            parts.append(f"Examples: {examples}")
        warnings.append(" ".join(parts))
    return sorted(warnings)


def format_scene_support_report(inventory: dict) -> str:
    """Format a plain-text Scene Check report suitable for UI display or Script Editor output."""
    summary = inventory["summary"]
    lines = [
        "Moldavite Scene Check",
        f"Summary: {summary['total']} classified "
        f"({summary[RENDERED]} rendered, "
        f"{summary[RENDERED_WITH_LIMITS]} rendered with limits, "
        f"{summary[NOT_RENDERED]} not rendered)",
    ]
    items = inventory["items"]
    if not items:
        lines.append("No renderable shapes or active shaders found.")
        return "\n".join(lines)

    headings = (
        (NOT_RENDERED, "NOT RENDERED"),
        (RENDERED_WITH_LIMITS, "RENDERED WITH LIMITS"),
        (RENDERED, "RENDERED"),
    )
    for status, heading in headings:
        group = [item for item in items if item["status"] == status]
        if not group:
            continue
        lines.append("")
        lines.append(f"[{heading}]")
        for item in group:
            noun = "shader" if item["category"] == "shader" else "shape"
            if item["count"] != 1:
                noun += "s"
            lines.append(f"- {item['kind']} ({item['count']} {noun}): {item['reason']}")
            if item.get("workaround"):
                lines.append(f"  Workaround: {item['workaround']}")
            examples = _format_examples(
                item["examples"], item["count"], MAX_WARNING_EXAMPLES, item.get("details"),
            )
            if examples:
                lines.append(f"  Examples: {examples}")
    return "\n".join(lines)


def _classify_particle(node_type: str, render_type: int | None) -> tuple[str, str, str, str, bool]:
    """Return ``(kind_label, status, reason, workaround, warn)`` for a particle/nParticle shape."""
    if render_type is None or render_type not in PARTICLE_RENDER_TYPES:
        rt_name = "Points" if render_type is None else f"type {render_type}"
        rt_code = 3 if render_type is None else render_type
    else:
        rt_name = PARTICLE_RENDER_TYPES[render_type]
        rt_code = render_type
    label = f"{node_type} ({rt_name})"
    if rt_code == 2:  # Numeric: viewport diagnostic only in Maya and Arnold
        return (
            label,
            NOT_RENDERED,
            f"Maya {node_type} with render type Numeric is a viewport diagnostic display only (not rendered in Maya or Cycles).",
            "Change particleRenderType or instance geometry with a Maya instancer if renderable particles are needed.",
            False,
        )
    if rt_code in (0, 3, 4):  # MultiPoint, Points, Spheres
        workaround = (
            "Instance geometry onto the particles with a Maya instancer (particleInstancer), "
            "or convert nParticles to polygons (Modify > Convert > nParticle to Polygons)."
        )
    elif rt_code in (1, 5, 6):  # MultiStreak, Sprites, Streak
        workaround = "Use a Maya instancer with oriented cards/geometry, or convert streaks to curves or polygons."
    else:  # 7=Blobby Surface, 8=Cloud, 9=Tube
        workaround = (
            "Convert Blobby Surface nParticles to polygons (Modify > Convert > nParticle to Polygons), "
            "or cache volumetric clouds to OpenVDB (.vdb) and load with aiVolume."
        )
    return (
        label,
        NOT_RENDERED,
        f"Maya {node_type} (render type {rt_name}) is not exported to USD by MayaUSD or Moldavite; Cycles omits it.",
        workaround,
        True,
    )


def _classify_shader_node(node_type: str, role: str, *, is_shadow_catcher: bool = False) -> tuple[str, str, str, bool]:
    """Classify one shading node type.

    ``role`` is one of ``"surface"``, ``"volume_on_ai_volume"``, ``"displacement"``,
    ``"hair"``, or ``"utility"``.
    Returns ``(status, reason, workaround, warn)``.
    """
    if is_shadow_catcher or node_type == "aiShadowMatte":
        return (
            RENDERED_WITH_LIMITS,
            "Translated as a Cycles shadow catcher via cycles:is_shadow_catcher on assigned meshes; "
            "Arnold-specific aiShadowMatte background/indirect/AOV parameters are not translated.",
            "Use Moldavite's shadow catcher workflow or compose shadow passes with AOVs for custom backgrounds.",
            False,
        )

    # Root volume shader on aiVolume
    if role == "volume_on_ai_volume":
        if node_type in cycles_materials._VOLUME_SHADERS:
            return (
                RENDERED,
                "Translated natively to cycles:principled_volume on aiVolume shapes.",
                "",
                False,
            )
        return (
            NOT_RENDERED,
            f"not translated: {node_type} (Cycles ignores this volume shader on aiVolume and uses a default uniform volume shader).",
            "Replace with aiStandardVolume.",
            True,
        )

    # Root displacement shader
    if role == "displacement":
        if node_type == "displacementShader":
            return (
                RENDERED,
                "Translated natively to cycles:displacement / cycles:vector_displacement.",
                "",
                False,
            )
        return (
            NOT_RENDERED,
            f"not translated: {node_type} (Cycles omits displacement from this node).",
            "Connect displacement through a Maya displacementShader node.",
            True,
        )

    # Root surface / hair shaders
    if role in ("surface", "hair"):
        if node_type in ("openPBRSurface", "standardSurface", "aiStandardSurface"):
            return (RENDERED, f"Translated natively to cycles:principled_bsdf ({node_type}).", "", False)
        if node_type in cycles_materials._LEGACY_TYPES:
            return (RENDERED, f"Translated to cycles:principled_bsdf via Moldavite's legacy Maya shader mapping ({node_type}).", "", False)
        if node_type in cycles_materials._UNLIT_SHADERS:
            return (RENDERED, f"Translated natively to cycles:emission ({node_type}).", "", False)
        if node_type in cycles_materials._HAIR_SHADERS:
            return (RENDERED, "Translated natively to cycles:principled_hair_bsdf.", "", False)
        if node_type in cycles_materials._SKIPPED_SHADERS:
            return (
                RENDERED,
                "Kept as MayaUSD UsdPreviewSurface and rendered natively by hdCycles.",
                "",
                False,
            )
        if node_type in cycles_materials._LAYER_TYPES:
            return (
                RENDERED_WITH_LIMITS,
                f"Translated via Moldavite's layered/mix PBR reduction ({node_type}); non-PBR child shaders or complex blend modes are approximated.",
                "Use aiStandardSurface / openPBRSurface with layeredTexture or aiLayerRgba for exact multi-layer textures.",
                False,
            )
        # MtoA utility and closure shaders translated by cycles_materials (exact or approximate).
        utilities = (set(getattr(cycles_materials, "_DIRECT_UTILITY_COLOR_SHADERS", ()))
                     | set(getattr(cycles_materials, "_DIRECT_UTILITY_FLOAT_SHADERS", ())))
        if node_type in utilities or node_type in ("aiTwoSided", "aiLayerShader"):
            return (RENDERED, f"Translated to a Cycles network ({node_type}).", "", False)
        if (node_type in getattr(cycles_materials, "_CLOSURE_SHADERS", ())
                or node_type in getattr(cycles_materials, "_SPECIAL_SURFACE_SHADERS", ())):
            return (RENDERED_WITH_LIMITS, f"Translated approximately ({node_type}); the material's warnings say what differs.",
                    "", False)
        if node_type in _UNSUPPORTED_SHADER_INFO:
            reason, workaround = _UNSUPPORTED_SHADER_INFO[node_type]
            return (NOT_RENDERED, reason, workaround, True)
        if node_type.startswith("aiUserData"):
            return (
                NOT_RENDERED,
                f"not translated: {node_type} (Cycles ignores per-object/per-vertex user data and falls back to a default grey Principled BSDF).",
                "Bake the user attribute into a texture or assign distinct shaders per object.",
                True,
            )
        return (
            NOT_RENDERED,
            f"not translated: {node_type} (Cycles falls back to a reduced Principled BSDF reading only Maya color/incandescence/transparency/normalCamera, or default 0.5 grey).",
            "Replace with aiStandardSurface, openPBRSurface, standardSurface, or a supported Maya shader.",
            True,
        )

    # Upstream texture / utility shading nodes
    if node_type in cycles_graph.HANDLERS:
        return (RENDERED, f"Translated natively into a Cycles shader graph node ({node_type}).", "", False)
    if node_type in _MAYA_BAKED_2D_TEXTURES:
        return (
            RENDERED_WITH_LIMITS,
            f"Not natively translated ({node_type}); Moldavite bakes it via Maya colorAtPoint to a 512px 8-bit UV PNG (HDR > 1.0 and procedural sharpness are lost).",
            "Replace with a Cycles-native node (file, ramp, checker, grid) or bake a higher-resolution EXR texture.",
            False,
        )
    if node_type in _MAYA_BAKED_3D_TEXTURES:
        return (
            RENDERED_WITH_LIMITS,
            f"Not natively translated ({node_type}); Moldavite approximates 3D/environment textures via a 512px 2D UV bake (3D world-space projection is lost).",
            "Bake the 3D procedural to a UV file texture or replace with Cycles-native nodes.",
            False,
        )
    if node_type == "uvChooser":
        return (
            RENDERED_WITH_LIMITS,
            "not translated: uvChooser (Cycles ignores multi-UV uvChooser links and samples the default st UV map).",
            "Place textures on the primary UV set (map1 / st) or split geometry by UV set.",
            True,
        )
    if node_type in _UNSUPPORTED_SHADER_INFO:
        reason, workaround = _UNSUPPORTED_SHADER_INFO[node_type]
        return (NOT_RENDERED, reason, workaround, True)
    if node_type.startswith("aiUserData"):
        return (
            NOT_RENDERED,
            f"not translated: {node_type} (Cycles ignores per-object/per-vertex user data and uses the evaluated Maya constant or default value instead).",
            "Bake the user attribute into a texture or assign distinct shaders per object.",
            True,
        )
    return (
        NOT_RENDERED,
        f"not translated: {node_type} (Cycles ignores this shading node and falls back to the evaluated Maya constant, default value, or unmodified surface normal).",
        "Replace with a Cycles-supported Maya/Arnold texture or utility node, or bake to a file texture.",
        True,
    )


def _is_shading_infrastructure(cmds, node_type: str) -> bool:
    if not node_type or node_type in _SHADING_INFRASTRUCTURE:
        return True
    if node_type.startswith("animCurve"):
        return True
    if node_type in _NON_RENDERABLE_SHAPES or node_type in _KNOWN_LIGHT_TYPES:
        return True
    if node_type in cycles_graph._ANIMATION_UTILITIES and node_type not in cycles_graph.HANDLERS:
        # Pure Maya animation/rigging utility (unitConversion, addDoubleLinear, etc.), not a shading node.
        classify = getattr(cmds, "getClassification", None)
        if callable(classify):
            try:
                classes = classify(node_type) or []
                if any(part in ("texture", "shader", "surface", "volume", "displacement")
                       for c in classes if isinstance(c, str) for part in c.replace("/", ":").split(":")):
                    return False
            except Exception:
                pass
        return True
    return False


class _GroupAccumulator:
    """Collect nodes by classification key, preserving sorted paths and optional per-path detail."""

    def __init__(self):
        self._groups: dict[str, dict] = {}

    def add(self, *, key: str, category: str, kind: str, node_type: str, status: str,
            reason: str, workaround: str, path: str, warn: bool, detail: str | None = None) -> None:
        entry = self._groups.get(key)
        if entry is None:
            entry = {
                "key": key,
                "category": category,
                "kind": kind,
                "node_type": node_type,
                "status": status,
                "reason": reason,
                "workaround": workaround,
                "paths": set(),
                "warn": warn,
                "details": {},
            }
            self._groups[key] = entry
        entry["paths"].add(path)
        entry["warn"] = entry["warn"] or warn
        if detail:
            entry["details"][path] = detail

    def build(self) -> list[dict]:
        items = []
        for entry in self._groups.values():
            paths = sorted(entry["paths"])
            items.append({
                "key": entry["key"],
                "category": entry["category"],
                "kind": entry["kind"],
                "node_type": entry["node_type"],
                "status": entry["status"],
                "reason": entry["reason"],
                "workaround": entry["workaround"],
                "paths": paths,
                "count": len(paths),
                "examples": paths[:MAX_WARNING_EXAMPLES],
                "warn": bool(entry["warn"]),
                "details": entry["details"],
            })
        items.sort(key=lambda item: (_STATUS_ORDER.get(item["status"], 9), item["category"], item["kind"], item["key"]))
        return items


def _proxy_unsaved_set(cmds, proxy_paths: list[str], cr) -> tuple[set[str], set[str]]:
    """Return ``(anonymous_only, dirty_saved)`` subsets of visible ``mayaUsdProxyShape`` paths."""
    if not proxy_paths:
        return set(), set()
    unsaved = set(cr._proxies_with_unsaved_edits(cmds))
    anonymous_only, dirty_saved = set(), set()
    for proxy in proxy_paths:
        file_path = str(_safe_attr(cmds, proxy, "filePath", "") or "").strip()
        if proxy in unsaved:
            if not file_path:
                anonymous_only.add(proxy)
            else:
                dirty_saved.add(proxy)
        elif not file_path:
            # No filePath set: check whether MayaUSD stage is anonymous (if mayaUsd is loaded).
            anonymous_only.add(proxy)
    return anonymous_only, dirty_saved


def _resolve_sg_members_to_shapes(sg_members: list[str], visible_shapes: set[str], index=None) -> set[str]:
    """Intersect shadingEngine members (shapes, transforms, or component strings) with ``visible_shapes``."""
    if not sg_members or not visible_shapes:
        return set()
    if index is not None:
        try:
            resolved = index.members_of(sg_members, visible_shapes)
            if resolved:
                return resolved
        except Exception:
            pass
    matched = set()
    for member in sg_members:
        if not isinstance(member, str) or not member:
            continue
        base = member.split(".", 1)[0]
        if base in visible_shapes:
            matched.add(base)
            continue
        if base.startswith("|"):
            prefix = base + "|"
            for shape in visible_shapes:
                if shape.startswith(prefix):
                    matched.add(shape)
        else:
            suffix = "|" + base
            for shape in visible_shapes:
                if shape.endswith(suffix) or (suffix + "|") in shape:
                    matched.add(shape)
    return matched


def _walk_shading_network(cmds, root_shader: str, root_role: str, acc: _GroupAccumulator,
                          *, seen_nodes: set[tuple[str, str]]) -> None:
    """Classify a root shader and every upstream shading node reachable from it."""
    if not root_shader:
        return
    root_type = _safe_node_type(cmds, root_shader)
    if not root_type:
        return

    is_catcher = False
    if root_role == "surface":
        is_catcher = root_type == "aiShadowMatte" or bool(_safe_attr(cmds, root_shader, "silicaShadowCatcher", False))

    root_key_id = (root_shader, root_role)
    if root_key_id not in seen_nodes:
        seen_nodes.add(root_key_id)
        status, reason, workaround, warn = _classify_shader_node(
            root_type, root_role, is_shadow_catcher=is_catcher,
        )
        key = f"shader:{root_role}:{root_type}"
        kind = root_type
        acc.add(
            key=key, category="shader", kind=kind, node_type=root_type,
            status=status, reason=reason, workaround=workaround,
            path=root_shader, warn=warn,
        )

    # Walk upstream connections from the root shader (bounded BFS), tracking parent node type
    # so child surface shaders nested inside layer/closure shaders (e.g. aiTwoSided, aiLayerShader,
    # aiMatte, aiMixShader, layeredShader) are classified as surface shaders rather than utilities.
    _closure_parents = (
        set(cycles_materials._LAYER_TYPES)
        | set(getattr(cycles_materials, "_CLOSURE_SHADERS", ()))
    )
    _surface_children = (
        (set(cycles_materials._NATIVE_SHADERS)
         - set(getattr(cycles_materials, "_DIRECT_UTILITY_COLOR_SHADERS", ()))
         - set(getattr(cycles_materials, "_DIRECT_UTILITY_FLOAT_SHADERS", ())))
        | set(cycles_materials._SKIPPED_SHADERS)
        | {"aiLayerShader", "aiCarPaint", "aiTwoSided", "aiToon", "aiShadowMatte", "aiMatte", "aiClipGeo"}
    )
    queue = deque((src, root_type) for src in _safe_list_connections(cmds, root_shader, source=True, destination=False))
    visited = {root_shader}
    while queue and len(visited) < _SHADING_MAX_NODES:
        node, parent_type = queue.popleft()
        if node in visited:
            continue
        visited.add(node)
        kind = _safe_node_type(cmds, node)
        if not kind or _is_shading_infrastructure(cmds, kind):
            continue
        child_role = (
            "surface"
            if (parent_type in _closure_parents and kind in _surface_children)
            else "utility"
        )
        node_key_id = (node, child_role)
        if node_key_id not in seen_nodes:
            seen_nodes.add(node_key_id)
            is_child_catcher = kind == "aiShadowMatte"
            status, reason, workaround, warn = _classify_shader_node(
                kind, child_role, is_shadow_catcher=is_child_catcher,
            )
            acc.add(
                key=f"shader:{child_role}:{kind}",
                category="shader",
                kind=kind,
                node_type=kind,
                status=status,
                reason=reason,
                workaround=workaround,
                path=node,
                warn=warn,
            )
        for src in _safe_list_connections(cmds, node, source=True, destination=False):
            if src not in visited:
                queue.append((src, kind))


def _nurbs_curve_follicle_info(cmds, shape: str, visible_shape_set: set[str]) -> dict:
    """Inspect whether ``nurbsCurve`` belongs to an nHair follicle/hairSystem using ``visible_shape_set``."""
    info = {"role": "standalone", "follicle": None, "hair_system": None, "has_visible_pfx": False}
    follicles = _safe_list_connections(
        cmds, f"{shape}.create", source=True, destination=False, shapes=True, type="follicle",
    )
    if follicles:
        follicle = follicles[0]
        hs_list = _safe_list_connections(
            cmds, f"{follicle}.outHair", source=False, destination=True, shapes=True, type="hairSystem",
        )
        if not hs_list:
            hs_list = _safe_list_connections(
                cmds, f"{follicle}.currentPosition", source=True, destination=False, shapes=True, type="hairSystem",
            )
        hair_system = hs_list[0] if hs_list else None
        has_visible_pfx = False
        if hair_system:
            pfx_nodes = _safe_list_connections(
                cmds, f"{hair_system}.outputRenderHairs", source=False, destination=True, shapes=True, type="pfxHair",
            )
            for pfx in pfx_nodes:
                if pfx in visible_shape_set or any(
                    s == pfx or s.endswith(f"|{pfx}") for s in visible_shape_set
                ):
                    has_visible_pfx = True
                    break
        info.update(role="output", follicle=follicle, hair_system=hair_system, has_visible_pfx=has_visible_pfx)
        return info
    dests = _safe_list_connections(
        cmds, shape, source=False, destination=True, plugs=True, shapes=True, type="follicle",
    )
    for dst in dests:
        leaf = dst.split(".", 1)[1].split("[")[0] if "." in dst else ""
        if leaf in ("startPosition", "restPosition"):
            follicle = dst.split(".", 1)[0]
            hs_list = _safe_list_connections(
                cmds, f"{follicle}.outHair", source=False, destination=True, shapes=True, type="hairSystem",
            )
            info.update(role="guide", follicle=follicle, hair_system=hs_list[0] if hs_list else None)
            return info
    return info


def scene_support_inventory(
    cmds,
    *,
    stage=None,
    frame=None,
    all_shapes: list[str] | None = None,
    visible_shapes: list[str] | None = None,
    visible_locators: set[str] | None = None,
    shading_groups: list[str] | None = None,
    index=None,
    registered: set[str] | None = None,
) -> dict:
    """Inspect a Maya scene and classify every renderable shape and reachable shader.

    Uses the same visibility, stage-prim, curve-rule, volume, and material rules as
    ``cycles_render.export_stage`` so Scene Check and export warnings always agree.
    """
    import cycles_render as cr

    if registered is None:
        try:
            registered = set(cmds.allNodeTypes() or ())
        except Exception:
            registered = set()

    if all_shapes is None and visible_shapes is None:
        if index is not None:
            index._load()
            all_shapes = list(index.shapes)
        else:
            raw_shapes = cmds.ls(dag=True, shapes=True, long=True, allPaths=True) or []
            all_shapes = [p for p in raw_shapes if isinstance(p, str) and p.startswith("|")]

    if visible_shapes is not None and visible_locators is not None:
        visible_shapes = sorted(visible_shapes)
    elif visible_locators is None:
        vdb_locators = {
            path: cmds.listRelatives(path, shapes=True, type="locator", fullPath=True) or [path]
            for path in cr._scene_paths_with(cmds, "silicaVdbFile") if path.startswith("|")
        }
        shape_list = list(all_shapes or ())
        vis_input = [*shape_list, *(child for children in vdb_locators.values() for child in children)]
        visible_set = set(cr._visible_scene_paths(vis_input))
        visible_locators = {path for path, children in vdb_locators.items() if visible_set.intersection(children)}
        visible_shapes = sorted(visible_set.intersection(shape_list))
    else:
        shape_list = list(all_shapes or ())
        visible_set = set(cr._visible_scene_paths(shape_list))
        visible_shapes = sorted(visible_set.intersection(shape_list))

    visible_shape_set = set(visible_shapes)
    light_types = _light_types(cmds)

    acc = _GroupAccumulator()
    rendered_non_volume_shapes: set[str] = set()
    visible_ai_volumes: set[str] = set()
    visible_proxies: list[str] = []
    linked_mash_waiters: set[str] = set()
    mesh_upstream_targets = registered.intersection({"AlembicNode", "MASH_Repro", "MASH_Waiter"})
    instancer_upstream_targets = registered.intersection({"MASH_Waiter", "MASH_Instancer"})
    hair_override_shapes: list[str] = []

    # 1. Moldavite VDB locators (*.silicaVdbFile)
    for loc_path in sorted(visible_locators):
        filename = str(_safe_attr(cmds, loc_path, "silicaVdbFile", "") or "").strip()
        if not filename:
            continue
        prim = cr._stage_shape_prim(cmds, stage, loc_path)
        if cr._has_stage_volume(prim, frame):
            acc.add(
                key="shape:silicaVdbFile:rendered", category="shape", kind="silicaVdbFile",
                node_type="transform", status=RENDERED,
                reason="USD OpenVDB volume authored on stage.", workaround="",
                path=loc_path, warn=False,
            )
        else:
            acc.add(
                key="shape:silicaVdbFile", category="shape", kind="silicaVdbFile",
                node_type="transform", status=NOT_RENDERED,
                reason="Moldavite OpenVDB locator (silicaVdbFile) has no USD OpenVDB volume on stage; Cycles omits it.",
                workaround="Load the OpenVDB (.vdb) file with an Arnold aiVolume node instead.",
                path=loc_path, warn=True, detail=filename,
            )

    # 2. Classify every visible renderable DAG shape
    for path in visible_shapes:
        kind = _safe_node_type(cmds, path)
        if not kind or kind in _NON_RENDERABLE_SHAPES or kind in light_types:
            continue
        prim = cr._stage_shape_prim(cmds, stage, path)

        if kind == "mesh":
            rendered_non_volume_shapes.add(path)
            upstream = (_trace_upstream_types(cmds, f"{path}.inMesh", mesh_upstream_targets)
                        if mesh_upstream_targets else {})
            if "MASH_Repro" in upstream:
                linked_mash_waiters.update(upstream.get("MASH_Waiter", ()))
                acc.add(
                    key="shape:mesh:MASH_Repro", category="shape", kind="MASH_Repro (mesh)",
                    node_type="mesh", status=RENDERED_WITH_LIMITS,
                    reason="MASH Repro outputs a Maya mesh that Cycles renders, but per-instance MASH color/ID attributes (aiUserData*) are not translated and changing instance counts disable motion blur.",
                    workaround="Bake vertex colors or assign standard materials; keep instance count constant across the shutter for motion blur.",
                    path=path, warn=False,
                )
            elif "AlembicNode" in upstream:
                acc.add(
                    key="shape:mesh:AlembicNode", category="shape", kind="AlembicNode (mesh)",
                    node_type="mesh", status=RENDERED_WITH_LIMITS,
                    reason="Evaluated by Maya into a USD Mesh per frame; varying topology cannot motion-blur cleanly and custom Alembic attributes are not read by Cycles shaders.",
                    workaround="Keep constant topology across the shutter for motion blur, or convert the cache to USD and load it with mayaUsdProxyShape.",
                    path=path, warn=False,
                )
            else:
                acc.add(
                    key="shape:mesh", category="shape", kind="mesh",
                    node_type="mesh", status=RENDERED,
                    reason="Exported to USD Mesh with UVs, normals, per-face materials, subdivision, displacement, render stats, and light linking.",
                    workaround="",
                    path=path, warn=False,
                )

        elif kind == "nurbsSurface":
            if stage is not None and prim is None:
                acc.add(
                    key="shape:nurbsSurface:missing", category="shape", kind="nurbsSurface",
                    node_type="nurbsSurface", status=NOT_RENDERED,
                    reason="Maya nurbsSurface was not exported to the USD stage; Cycles omits it.",
                    workaround="Convert to polygons (Modify > Convert > NURBS to Polygons).",
                    path=path, warn=True,
                )
            else:
                rendered_non_volume_shapes.add(path)
                acc.add(
                    key="shape:nurbsSurface", category="shape", kind="nurbsSurface",
                    node_type="nurbsSurface", status=RENDERED_WITH_LIMITS,
                    reason="Tessellated via Hydra HdsiNurbsApproximatingSceneIndex without Maya tessellation settings, trim curves, per-object render stats, or light/shadow linking.",
                    workaround="Convert to polygons (Modify > Convert > NURBS to Polygons) for exact tessellation, trims, render stats, and light linking.",
                    path=path, warn=True,
                )

        elif kind == "subdiv":
            if cr._has_stage_procedural(prim):
                rendered_non_volume_shapes.add(path)
                acc.add(
                    key="shape:subdiv:rendered", category="shape", kind="subdiv",
                    node_type="subdiv", status=RENDERED,
                    reason="Exported as USD geometry on stage.", workaround="",
                    path=path, warn=False,
                )
            else:
                acc.add(
                    key="shape:subdiv", category="shape", kind="subdiv",
                    node_type="subdiv", status=NOT_RENDERED,
                    reason="Legacy Maya subdiv shapes are not exported to USD by MayaUSD; Cycles omits them (polygon smooth-mesh preview and aiSubdivType on meshes are supported).",
                    workaround="Convert to a polygon mesh (Modify > Convert > Subdiv to Polygons) and enable Smooth Mesh Preview or aiSubdivType.",
                    path=path, warn=True,
                )

        elif kind == "nurbsCurve":
            try:
                info = _nurbs_curve_follicle_info(cmds, path, visible_shape_set)
                attrs = cycles_hair.nurbs_curve_attrs(cmds, path)
                should_render = cycles_hair.nurbs_curve_should_render(
                    attrs, role=info["role"], has_visible_pfx=info["has_visible_pfx"],
                )
            except Exception:
                info = {"role": "standalone", "has_visible_pfx": False}
                should_render = False
            if should_render:
                hair_override_shapes.append(path)
                if stage is not None and not (prim and prim.GetTypeName() == "BasisCurves"):
                    acc.add(
                        key="shape:nurbsCurve:missing", category="shape", kind="nurbsCurve",
                        node_type="nurbsCurve", status=NOT_RENDERED,
                        reason="Renderable nurbsCurve did not export as USD BasisCurves; Cycles omits it.",
                        workaround="Check curve geometry (at least 4 CVs) and curve export warnings.",
                        path=path, warn=True,
                    )
                else:
                    rendered_non_volume_shapes.add(path)
                    acc.add(
                        key="shape:nurbsCurve:rendered", category="shape", kind="nurbsCurve",
                        node_type="nurbsCurve", status=RENDERED,
                        reason="Exported as USD BasisCurves via Moldavite's curve rule (aiRenderCurve / silicaRenderCurve or nHair output curve without visible pfxHair).",
                        workaround="",
                        path=path, warn=False,
                    )
            else:
                role = info.get("role", "standalone")
                if role == "guide":
                    reason = "nHair guide nurbsCurve (not rendered unless aiRenderCurve or silicaRenderCurve is enabled, matching Arnold)."
                elif role == "output":
                    reason = "nHair output nurbsCurve superseded by visible pfxHair (matching Arnold)."
                else:
                    reason = "Standalone nurbsCurve (not rendered unless aiRenderCurve or silicaRenderCurve is enabled, matching Arnold)."
                acc.add(
                    key=f"shape:nurbsCurve:skipped:{role}", category="shape", kind=f"nurbsCurve ({role})",
                    node_type="nurbsCurve", status=NOT_RENDERED,
                    reason=reason,
                    workaround="Enable aiRenderCurve or silicaRenderCurve on the curve shape if you want Cycles to render it.",
                    path=path, warn=False,
                )

        elif kind == "bezierCurve":
            acc.add(
                key="shape:bezierCurve", category="shape", kind="bezierCurve",
                node_type="bezierCurve", status=NOT_RENDERED,
                reason="Maya bezierCurve is not exported by Moldavite's curve exporter; Cycles omits it.",
                workaround="Convert to a NURBS curve (Modify > Convert > Bezier Curve to NURBS) and enable aiRenderCurve or silicaRenderCurve.",
                path=path, warn=True,
            )

        elif kind == "xgmSplineDescription":
            hair_override_shapes.append(path)
            if stage is not None and not (prim and prim.GetTypeName() == "BasisCurves"):
                acc.add(
                    key="shape:xgmSplineDescription:missing", category="shape", kind="xgmSplineDescription",
                    node_type="xgmSplineDescription", status=NOT_RENDERED,
                    reason="XGen Interactive Groom xgmSplineDescription did not export as USD BasisCurves; Cycles omits it.",
                    workaround="Verify xgenToolkit is loaded and the groom has active splines.",
                    path=path, warn=True,
                )
            else:
                rendered_non_volume_shapes.add(path)
                acc.add(
                    key="shape:xgmSplineDescription", category="shape", kind="xgmSplineDescription",
                    node_type="xgmSplineDescription", status=RENDERED,
                    reason="Exported via xgmSplineCache to USD BasisCurves with widths, root UVs, colors, and hair shader binding.",
                    workaround="",
                    path=path, warn=False,
                )

        elif kind in _LEGACY_XGEN_TYPES:
            acc.add(
                key=f"shape:{kind}", category="shape", kind=kind,
                node_type=kind, status=NOT_RENDERED,
                reason=f"Legacy XGen node ({kind}) is not exported by MayaUSD or Moldavite; Cycles omits it (only XGen Interactive Groom xgmSplineDescription is supported).",
                workaround="Convert legacy XGen to Interactive Groom Splines (Generate > Convert to Interactive Groom) or export splines to a USD/Alembic curves cache.",
                path=path, warn=True,
            )

        elif kind == "pfxHair":
            hair_override_shapes.append(path)
            if stage is not None and not (prim and prim.GetTypeName() == "BasisCurves"):
                acc.add(
                    key="shape:pfxHair:missing", category="shape", kind="pfxHair",
                    node_type="pfxHair", status=NOT_RENDERED,
                    reason="nHair pfxHair shape did not export as USD BasisCurves; Cycles omits it.",
                    workaround="Verify the connected hairSystem produces render hairs.",
                    path=path, warn=True,
                )
            else:
                rendered_non_volume_shapes.add(path)
                acc.add(
                    key="shape:pfxHair", category="shape", kind="pfxHair",
                    node_type="pfxHair", status=RENDERED,
                    reason="Extracted via MFnPfxGeometry to USD BasisCurves with widths, vertex colors, root UVs, and hair shader binding.",
                    workaround="",
                    path=path, warn=False,
                )

        elif kind in _PAINT_EFFECTS_TYPES:
            acc.add(
                key=f"shape:{kind}", category="shape", kind=kind,
                node_type=kind, status=NOT_RENDERED,
                reason=f"Maya Paint Effects / Toon shape ({kind}) is not exported to USD by MayaUSD or Moldavite; Cycles omits it.",
                workaround="Convert strokes to polygons (Modify > Convert > Paint Effects to Polygons) or NURBS curves.",
                path=path, warn=True,
            )

        elif kind in ("particle", "nParticle"):
            if stage is not None and prim and prim.GetTypeName() in ("Points", "Mesh"):
                rendered_non_volume_shapes.add(path)
                acc.add(
                    key=f"shape:{kind}:exported", category="shape", kind=kind,
                    node_type=kind, status=RENDERED_WITH_LIMITS,
                    reason=f"Exported on USD stage as {prim.GetTypeName()}; Maya particle render type shading is limited.",
                    workaround="Use a Maya instancer or convert nParticles to polygons for full shader support.",
                    path=path, warn=False,
                )
            else:
                raw_rt = _safe_attr(cmds, path, "particleRenderType", None)
                try:
                    rt_int = int(raw_rt) if raw_rt is not None else None
                except (TypeError, ValueError):
                    rt_int = None
                label, status, reason, workaround, warn = _classify_particle(kind, rt_int)
                acc.add(
                    key=f"shape:{kind}:{label}", category="shape", kind=label,
                    node_type=kind, status=status, reason=reason, workaround=workaround,
                    path=path, warn=warn,
                )

        elif kind == "instancer":
            upstream = (_trace_upstream_types(cmds, f"{path}.inputPoints", instancer_upstream_targets)
                        if instancer_upstream_targets else {})
            is_mash = bool(upstream.get("MASH_Waiter") or upstream.get("MASH_Instancer"))
            linked_mash_waiters.update(upstream.get("MASH_Waiter", ()))
            label = "instancer (MASH)" if is_mash else "instancer"
            if stage is not None and not (prim and (prim.GetTypeName() == "PointInstancer"
                                                    or prim.GetTypeName() in cr._USD_GEOMETRY)):
                acc.add(
                    key=f"shape:{label}:missing", category="shape", kind=label,
                    node_type="instancer", status=NOT_RENDERED,
                    reason=f"Maya {label} did not export as a USD PointInstancer; Cycles omits it.",
                    workaround="Verify inputHierarchy / inputPoints connections, or switch MASH to Repro mesh mode.",
                    path=path, warn=True,
                )
            else:
                acc.add(
                    key=f"shape:{label}", category="shape", kind=label,
                    node_type="instancer", status=RENDERED_WITH_LIMITS,
                    reason="Final frame exports Maya instancer to USD PointInstancer with prototype materials and light linking, but MayaHydra viewport omits it, varying instance counts disable motion blur, and per-instance aiUserData* overrides are not translated.",
                    workaround="Switch MASH to Repro mesh mode if viewport display is needed, or export as a USD PointInstancer via mayaUsdProxyShape.",
                    path=path, warn=False,
                )

        elif kind == "fluidShape":
            if cr._has_stage_volume(prim, frame):
                acc.add(
                    key="shape:fluidShape:rendered", category="shape", kind="fluidShape",
                    node_type="fluidShape", status=RENDERED,
                    reason="Exported as USD OpenVDB volume on stage.", workaround="",
                    path=path, warn=False,
                )
            else:
                acc.add(
                    key="shape:fluidShape", category="shape", kind="fluidShape",
                    node_type="fluidShape", status=NOT_RENDERED,
                    reason="Maya fluidShape volumetric container is not exported to USD OpenVDB; Cycles omits the fluid volume (any separate polygon output mesh still renders).",
                    workaround="Cache the fluid to OpenVDB (.vdb) and load it with aiVolume, or convert it to polygons (Modify > Convert > Fluid to Polygons).",
                    path=path, warn=True,
                )

        elif kind == "bifrostGraphShape":
            if cr._has_stage_procedural(prim) or cr._has_stage_volume(prim, frame):
                acc.add(
                    key="shape:bifrostGraphShape:rendered", category="shape", kind="bifrostGraphShape",
                    node_type="bifrostGraphShape", status=RENDERED,
                    reason="Exported as USD geometry or volume on stage.", workaround="",
                    path=path, warn=False,
                )
            else:
                acc.add(
                    key="shape:bifrostGraphShape", category="shape", kind="bifrostGraphShape",
                    node_type="bifrostGraphShape", status=NOT_RENDERED,
                    reason="Bifrost graph shape (bifrostGraphShape) is not exported by MayaUSD or Moldavite; Cycles omits its geometry and volumes.",
                    workaround="Cache volumes to OpenVDB (.vdb) and load with aiVolume; convert meshes with bifrostGeoToMaya or export to USD and load with mayaUsdProxyShape.",
                    path=path, warn=True,
                )

        elif kind in _LEGACY_BIFROST_TYPES:
            if cr._has_stage_procedural(prim) or cr._has_stage_volume(prim, frame):
                acc.add(
                    key=f"shape:{kind}:rendered", category="shape", kind=kind,
                    node_type=kind, status=RENDERED,
                    reason="Exported as USD geometry or volume on stage.", workaround="",
                    path=path, warn=False,
                )
            else:
                acc.add(
                    key=f"shape:{kind}", category="shape", kind=kind,
                    node_type=kind, status=NOT_RENDERED,
                    reason=f"Legacy Bifrost shape ({kind}) is not exported by MayaUSD or Moldavite; Cycles omits it.",
                    workaround="Cache the Bifrost volume to OpenVDB (.vdb) and load it with aiVolume, or convert liquid meshes to Maya polygon geometry.",
                    path=path, warn=True,
                )

        elif kind == "aiVolume":
            filename = str(_safe_attr(cmds, path, "filename", "") or "").strip()
            has_vol = (cr._has_stage_volume(prim, frame) if stage is not None
                       else bool(filename) and cr.resolve_ai_volume_path(cmds, path, frame=frame)[1] is not None)
            if has_vol:
                visible_ai_volumes.add(path)
                acc.add(
                    key="shape:aiVolume:rendered", category="shape", kind="aiVolume",
                    node_type="aiVolume", status=RENDERED,
                    reason="Exported to USD OpenVDB Volume (UsdVol.Volume) with grids, velocity, and aiStandardVolume shader.",
                    workaround="",
                    path=path, warn=False,
                )
            elif not filename:
                acc.add(
                    key="shape:aiVolume:empty", category="shape", kind="aiVolume (empty path)",
                    node_type="aiVolume", status=NOT_RENDERED,
                    reason="aiVolume has an empty filename attribute; nothing to render.",
                    workaround="Set aiVolume.filename to an existing OpenVDB (.vdb) file.",
                    path=path, warn=False,
                )
            else:
                acc.add(
                    key="shape:aiVolume", category="shape", kind="aiVolume",
                    node_type="aiVolume", status=NOT_RENDERED,
                    reason="aiVolume has no resolved USD OpenVDB volume; Cycles omits it.",
                    workaround="Fix aiVolume.filename (and frame token/offset) so it points to an existing .vdb file.",
                    path=path, warn=True, detail=filename,
                )

        elif kind in cr._PROCEDURAL_TYPES:
            if cr._has_stage_procedural(prim):
                rendered_non_volume_shapes.add(path)
                acc.add(
                    key=f"shape:{kind}:rendered", category="shape", kind=kind,
                    node_type=kind, status=RENDERED,
                    reason=f"{kind} exported as renderable USD geometry on stage.", workaround="",
                    path=path, warn=False,
                )
            else:
                required = cr._PROCEDURAL_TYPES[kind]
                populated = all(str(_safe_attr(cmds, path, attr, "") or "").strip() for attr in required)
                if kind == "aiStandIn":
                    reason = "Arnold aiStandIn procedural has no renderable USD representation in MayaUSD or Moldavite; Cycles omits it."
                    workaround = "Convert .ass / .abc assets to USD and load them with mayaUsdProxyShape, or import geometry into Maya."
                elif kind == "gpuCache":
                    reason = "Maya gpuCache procedural has no renderable USD representation in MayaUSD or Moldavite; Cycles omits it."
                    workaround = "Import the Alembic cache as Maya meshes (Cache > Alembic Cache > Import Alembic) or convert to USD and load with mayaUsdProxyShape."
                else:
                    reason = f"{kind} procedural has no renderable USD representation in MayaUSD or Moldavite; Cycles omits it."
                    workaround = "Export to USD and load with mayaUsdProxyShape, or convert to Maya polygon meshes / curves."
                if populated:
                    detail = None
                    if required:
                        detail = str(_safe_attr(cmds, path, required[0], "") or "").strip() or None
                    acc.add(
                        key=f"shape:{kind}", category="shape", kind=kind,
                        node_type=kind, status=NOT_RENDERED,
                        reason=reason, workaround=workaround,
                        path=path, warn=True, detail=detail,
                    )
                else:
                    acc.add(
                        key=f"shape:{kind}:empty", category="shape", kind=f"{kind} (empty path)",
                        node_type=kind, status=NOT_RENDERED,
                        reason=f"{kind} has an empty source path; nothing to render.",
                        workaround=workaround,
                        path=path, warn=False,
                    )

        elif kind == "mayaUsdProxyShape":
            visible_proxies.append(path)

        else:
            # Generic rule: any third-party or unknown DAG shape type not known to Moldavite -> not rendered.
            if cr._has_stage_procedural(prim) or cr._has_stage_volume(prim, frame):
                rendered_non_volume_shapes.add(path)
                acc.add(
                    key=f"shape:{kind}:rendered", category="shape", kind=kind,
                    node_type=kind, status=RENDERED,
                    reason=f"Shape type {kind} exported as USD geometry/volume on stage.",
                    workaround="",
                    path=path, warn=False,
                )
            else:
                acc.add(
                    key=f"shape:{kind}", category="shape", kind=kind,
                    node_type=kind, status=NOT_RENDERED,
                    reason=f"Shape type {kind} is not supported by MayaUSD or Moldavite; Cycles omits it.",
                    workaround="Convert to Maya polygon meshes, NURBS curves, aiVolume (.vdb), or USD loaded with mayaUsdProxyShape.",
                    path=path, warn=True,
                )

    # 3. mayaUsdProxyShape state (clean saved file vs unsaved edits vs anonymous stage)
    if visible_proxies:
        anonymous_only, dirty_saved = _proxy_unsaved_set(cmds, visible_proxies, cr)
        for proxy in visible_proxies:
            if proxy in anonymous_only:
                acc.add(
                    key="shape:mayaUsdProxyShape:anonymous", category="shape", kind="mayaUsdProxyShape (anonymous)",
                    node_type="mayaUsdProxyShape", status=NOT_RENDERED,
                    reason="USD proxy uses an anonymous in-memory stage with no saved files on disk; Cycles omits it.",
                    workaround="Save the USD stage to disk and point mayaUsdProxyShape.filePath at the saved file.",
                    path=proxy, warn=True,
                )
            elif proxy in dirty_saved:
                acc.add(
                    key="shape:mayaUsdProxyShape:unsaved", category="shape", kind="mayaUsdProxyShape (unsaved edits)",
                    node_type="mayaUsdProxyShape", status=RENDERED_WITH_LIMITS,
                    reason="USD proxy has unsaved layer edits in Maya; Cycles renders only the saved files on disk.",
                    workaround="Save the modified USD layer(s) to disk before rendering.",
                    path=proxy, warn=True,
                )
            else:
                acc.add(
                    key="shape:mayaUsdProxyShape", category="shape", kind="mayaUsdProxyShape",
                    node_type="mayaUsdProxyShape", status=RENDERED,
                    reason="Referenced from its saved USD file with frame retiming (Maya shader/light-linking overrides do not rebind proxy prims).",
                    workaround="",
                    path=proxy, warn=False,
                )

    # 4. Orphan MASH_Waiter nodes (only queried when MASH is registered)
    if "MASH_Waiter" in registered:
        waiters = cmds.ls(type="MASH_Waiter") or []
        for waiter in sorted(w for w in waiters if isinstance(w, str)):
            if waiter in linked_mash_waiters:
                continue
            # Also check direct downstream connections in case waiter drives a Repro mesh or instancer
            # through a node graph deeper than _HISTORY_MAX_DEPTH or without inMesh link in mock.
            downstream = _safe_list_connections(cmds, waiter, source=False, destination=True)
            has_visible_output = False
            for dst in downstream:
                dkind = _safe_node_type(cmds, dst)
                if dkind == "instancer":
                    if any(s == dst or s.endswith(f"|{dst}") for s in visible_shape_set):
                        has_visible_output = True
                        break
                elif dkind == "MASH_Repro":
                    for m in _safe_list_connections(cmds, dst, source=False, destination=True):
                        if _safe_node_type(cmds, m) == "mesh" and any(
                            s == m or s.endswith(f"|{m}") for s in visible_shape_set
                        ):
                            has_visible_output = True
                            break
            if not has_visible_output:
                acc.add(
                    key="shape:MASH_Waiter:orphan", category="shape", kind="MASH_Waiter",
                    node_type="MASH_Waiter", status=NOT_RENDERED,
                    reason="MASH_Waiter has no visible MASH_Repro mesh or instancer output; Cycles omits it.",
                    workaround="Connect MASH_Waiter to a visible MASH_Repro mesh or Maya instancer.",
                    path=waiter, warn=True,
                )

    # 5. Shaders & shading networks reachable from active shading groups + hair overrides
    if shading_groups is None:
        shading_groups = cmds.ls(type="shadingEngine") or []

    all_active_shapes = rendered_non_volume_shapes | visible_ai_volumes
    seen_shader_nodes: set[tuple[str, str]] = set()
    active_sgs: set[str] = set()

    for group in shading_groups:
        if not isinstance(group, str):
            continue
        try:
            raw_members = cmds.sets(group, query=True) or []
        except Exception:
            raw_members = []
        if not raw_members:
            continue
        assigned_non_vol = (
            set(index.members(group, rendered_non_volume_shapes))
            if index is not None and rendered_non_volume_shapes
            else _resolve_sg_members_to_shapes(raw_members, rendered_non_volume_shapes)
        )
        assigned_vol = (
            set(index.members(group, visible_ai_volumes))
            if index is not None and visible_ai_volumes
            else _resolve_sg_members_to_shapes(raw_members, visible_ai_volumes)
        )
        if not assigned_non_vol and not assigned_vol:
            continue
        active_sgs.add(group)

        # Surface shader (cycles_materials reads surfaceShader only; aiSurfaceShader override is ignored)
        if assigned_non_vol:
            surf_srcs = _plug_sources(cmds, f"{group}.surfaceShader")
            if surf_srcs:
                _walk_shading_network(
                    cmds, surf_srcs[0].split(".", 1)[0], "surface", acc, seen_nodes=seen_shader_nodes,
                )
            ai_surf_srcs = _plug_sources(cmds, f"{group}.aiSurfaceShader")
            if ai_surf_srcs:
                ai_surf_node = ai_surf_srcs[0].split(".", 1)[0]
                acc.add(
                    key="shader:aiSurfaceShader", category="shader", kind="aiSurfaceShader",
                    node_type=_safe_node_type(cmds, ai_surf_node) or "shader", status=NOT_RENDERED,
                    reason="Arnold shadingEngine.aiSurfaceShader override is not read by Cycles; Cycles uses shadingEngine.surfaceShader instead.",
                    workaround="Connect the shader to shadingEngine.surfaceShader instead of aiSurfaceShader.",
                    path=f"{group}.aiSurfaceShader", warn=True, detail=ai_surf_srcs[0],
                )

        # Displacement shader
        disp_srcs = _plug_sources(cmds, f"{group}.displacementShader")
        if disp_srcs:
            _walk_shading_network(
                cmds, disp_srcs[0].split(".", 1)[0], "displacement", acc, seen_nodes=seen_shader_nodes,
            )

        # Volume shader on non-volume rendered shapes -> ignored by Cycles on surfaces
        vol_srcs = _plug_sources(cmds, f"{group}.volumeShader")
        ai_vol_srcs = _plug_sources(cmds, f"{group}.aiVolumeShader")
        if vol_srcs and assigned_non_vol:
            vol_src = vol_srcs[0]
            for shape in sorted(assigned_non_vol):
                if not cr._has_stage_volume_shader(cr._stage_shape_prim(cmds, stage, shape), group, cmds):
                    acc.add(
                        key="shader:volumeShader:on_surface", category="shape", kind="volumeShader",
                        node_type="volumeShader", status=NOT_RENDERED,
                        reason="Maya shadingEngine.volumeShader is connected on rendered non-volume geometry; Cycles renders the exported surface without the volume shader.",
                        workaround="Assign aiStandardVolume to an aiVolume shape for volumetric rendering.",
                        path=shape, warn=True, detail=f"{group}.volumeShader -> {vol_src}",
                    )
        # Volume shader on aiVolume shapes -> only aiStandardVolume is translated
        if assigned_vol:
            chosen = ai_vol_srcs[0] if ai_vol_srcs else (vol_srcs[0] if vol_srcs else None)
            if chosen:
                _walk_shading_network(
                    cmds, chosen.split(".", 1)[0], "volume_on_ai_volume", acc, seen_nodes=seen_shader_nodes,
                )

    # Hair / curve override shaders (aiCurveShader, aiHairShader on visible hair/curve shapes)
    for hshape in hair_override_shapes:
        for attr in ("aiCurveShader", "aiHairShader"):
            srcs = _plug_sources(cmds, f"{hshape}.{attr}")
            if srcs:
                _walk_shading_network(
                    cmds, srcs[0].split(".", 1)[0], "hair", acc, seen_nodes=seen_shader_nodes,
                )

    # MaterialX file bindings (*.silicaMtlxFile) on shaders feeding active shading groups
    for node in cr._scene_paths_with(cmds, "silicaMtlxFile"):
        mtlx_path = str(_safe_attr(cmds, node, "silicaMtlxFile", "") or "").strip()
        if not mtlx_path:
            continue
        groups = _safe_list_connections(cmds, node, type="shadingEngine", source=False, destination=True)
        has_members = False
        for g in set(groups):
            if g in active_sgs:
                has_members = True
                break
            try:
                if cmds.sets(g, query=True):
                    has_members = True
                    break
            except Exception:
                continue
        if has_members:
            acc.add(
                key="shader:silicaMtlxFile", category="shader", kind="silicaMtlxFile",
                node_type=_safe_node_type(cmds, node) or "shader", status=NOT_RENDERED,
                reason="MaterialX file binding (silicaMtlxFile) is not loaded by Cycles; Cycles falls back to the assigned Maya shader.",
                workaround="Rebuild the look with supported Maya/Arnold shaders or bake textures.",
                path=node, warn=True, detail=mtlx_path,
            )

    items = acc.build()
    warnings = aggregated_warnings(items)
    summary = {
        RENDERED: sum(item["count"] for item in items if item["status"] == RENDERED),
        RENDERED_WITH_LIMITS: sum(item["count"] for item in items if item["status"] == RENDERED_WITH_LIMITS),
        NOT_RENDERED: sum(item["count"] for item in items if item["status"] == NOT_RENDERED),
        "total": sum(item["count"] for item in items),
        "warning_kinds": sum(1 for item in items if item["warn"] and item["count"]),
    }
    result = {
        "items": items,
        "summary": summary,
        "warnings": warnings,
        "report": "",
    }
    result["report"] = format_scene_support_report(result)
    return result


def scene_check(cmds, *, stage=None, frame=None) -> dict:
    """Public Scene Check entry point returning the support inventory, warnings, and text report."""
    return scene_support_inventory(cmds, stage=stage, frame=frame)


# ---------------------------------------------------------------------------
# P1.2 Pre-render Scene Check Gate (block / warn / info + safe quick fixes)
# ---------------------------------------------------------------------------

LEVEL_BLOCK = "block"
LEVEL_WARN = "warn"
LEVEL_INFO = "info"
DEFAULT_GPU_TEXTURE_BUDGET_MB = 4096.0


class SceneCheckBlockedError(RuntimeError):
    """Raised when pre-render Scene Check finds one or more blocking issues."""

    def __init__(self, report: dict):
        self.report = report
        blocks = report.get("blocks") or []
        summary = "; ".join(f"{b.get('node', 'scene')}: {b.get('message', '')}" for b in blocks)
        super().__init__(f"Moldavite Scene Check blocked render: {summary}")


def _resolve_texture_candidates(cmds, raw_path: str) -> list[Path]:
    """Resolve a Maya fileTextureName (with env vars, workspace rules, or <UDIM>) to existing Paths."""
    text = os.path.expandvars((raw_path or "").strip())
    if not text:
        return []
    p = Path(text).expanduser()
    if "<UDIM>" in text:
        pattern = glob.escape(str(p)).replace("<UDIM>", "[0-9][0-9][0-9][0-9]")
        matches = [Path(m) for m in sorted(glob.glob(pattern)) if Path(m).is_file()]
        if matches:
            return matches
    elif p.is_file():
        return [p]
    if not p.is_absolute():
        ws = getattr(cmds, "workspace", None)
        if callable(ws):
            try:
                expanded = ws(expandName=text)
                if expanded:
                    ep = Path(expanded)
                    if "<UDIM>" in expanded:
                        pat = glob.escape(expanded).replace("<UDIM>", "[0-9][0-9][0-9][0-9]")
                        matches = [Path(m) for m in sorted(glob.glob(pat)) if Path(m).is_file()]
                        if matches:
                            return matches
                    elif ep.is_file():
                        return [ep]
            except Exception:
                pass
            try:
                root = ws(q=True, rootDirectory=True)
                if root:
                    rp = Path(root) / text
                    if "<UDIM>" in str(rp):
                        pat = glob.escape(str(rp)).replace("<UDIM>", "[0-9][0-9][0-9][0-9]")
                        matches = [Path(m) for m in sorted(glob.glob(pat)) if Path(m).is_file()]
                        if matches:
                            return matches
                    elif rp.is_file():
                        return [rp]
            except Exception:
                pass
    return []


def _image_dimensions_fast(path: Path) -> tuple[int, int] | None:
    """Read (width, height) from PNG or JPEG headers in microseconds without decoding pixels."""
    try:
        with path.open("rb") as f:
            head = f.read(32)
            if len(head) >= 24 and head[:8] == b"\x89PNG\r\n\x1a\n":
                w, h = struct.unpack(">II", head[16:24])
                return (w, h) if w > 0 and h > 0 else None
            if len(head) >= 2 and head[:2] == b"\xff\xd8":
                f.seek(2)
                while True:
                    marker_prefix = f.read(1)
                    if not marker_prefix:
                        break
                    if marker_prefix != b"\xff":
                        continue
                    marker = f.read(1)
                    while marker == b"\xff":
                        marker = f.read(1)
                    if not marker or marker in (b"\xd9", b"\xda"):
                        break
                    seg_len_b = f.read(2)
                    if len(seg_len_b) < 2:
                        break
                    seg_len = struct.unpack(">H", seg_len_b)[0]
                    if marker[0] in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                        data = f.read(5)
                        if len(data) == 5:
                            _, h, w = struct.unpack(">BHH", data)
                            return (w, h) if w > 0 and h > 0 else None
                        break
                    f.seek(max(0, seg_len - 2), os.SEEK_CUR)
    except OSError:
        return None
    return None


def estimate_texture_gpu_bytes(path: Path) -> int:
    """Fast upper-bound estimate of GPU memory (including mipmaps) for one texture file."""
    try:
        size = path.stat().st_size
    except OSError:
        return 0
    ext = path.suffix.lower()
    dims = _image_dimensions_fast(path)
    if dims is not None:
        w, h = dims
        bpp = 16 if ext in (".exr", ".hdr") else 4
        return int(w * h * bpp * 1.33)
    if ext in (".exr", ".hdr"):
        return int(size * 4)
    if ext in (".tx", ".tif", ".tiff"):
        return int(size * 1.5)
    return int(size * 6)


def _check_output_writable(output_path: str | Path | None) -> tuple[bool, str]:
    if not output_path:
        return True, ""
    p = Path(os.path.expandvars(str(output_path))).expanduser()
    target_dir = p if (p.is_dir() or not p.suffix) else p.parent
    if target_dir.exists() and not target_dir.is_dir():
        return False, f"Output path parent '{target_dir}' exists as a file, not a directory."
    probe = target_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    if not probe.exists():
        return False, f"Output directory ancestor '{probe}' does not exist."
    if not os.access(probe, os.W_OK | os.X_OK):
        return False, f"Output directory '{target_dir}' is not writable (permission denied on '{probe}')."
    return True, ""


def _finding(level: str, code: str, node: str, message: str, instead: str, fix: dict | None = None) -> dict:
    return {
        "level": level,
        "code": code,
        "node": node,
        "message": message,
        "instead": instead,
        "fix": fix,
    }


def pre_render_scene_check(
    cmds,
    *,
    camera: str | None = None,
    output_path: str | Path | None = None,
    mode: str = "final",
    gpu_texture_budget_mb: float = DEFAULT_GPU_TEXTURE_BUDGET_MB,
    include_inventory: bool = True,
) -> dict:
    """Fast (<2s on S3) pre-render Scene Check returning block/warn/info findings and quick-fix descriptors."""
    t0 = time.monotonic()
    blocks: list[dict] = []
    warns: list[dict] = []
    infos: list[dict] = []

    # 1. BLOCK: missing render camera
    obj_exists = getattr(cmds, "objExists", None)
    if camera:
        exists = True
        if callable(obj_exists):
            try:
                exists = bool(obj_exists(camera))
            except Exception:
                exists = True
        if not exists:
            blocks.append(_finding(
                LEVEL_BLOCK,
                "missing_camera",
                str(camera),
                f"Render camera '{camera}' does not exist in the scene.",
                "Render cannot start until an existing render camera is selected.",
                fix={"action": "pick_render_camera", "label": "Pick Render Camera...", "node": str(camera)},
            ))
    else:
        ls_fn = getattr(cmds, "ls", None)
        if callable(ls_fn):
            try:
                cams = ls_fn(type="camera")
            except Exception:
                cams = None
            if isinstance(cams, (list, tuple)) and len(cams) == 0:
                blocks.append(_finding(
                    LEVEL_BLOCK,
                    "missing_camera",
                    "scene",
                    "No camera exists in the scene.",
                    "Render cannot start without a camera.",
                    fix={"action": "pick_render_camera", "label": "Pick Render Camera...", "node": "scene"},
                ))

    # 2. BLOCK: unwritable output
    ok_out, out_err = _check_output_writable(output_path)
    if not ok_out:
        blocks.append(_finding(
            LEVEL_BLOCK,
            "unwritable_output",
            str(output_path),
            out_err,
            "Render cannot write output files to this location.",
        ))

    # 3. WARN: missing textures & GPU texture budget
    ls_fn = getattr(cmds, "ls", None)
    file_nodes: list[str] = []
    if callable(ls_fn):
        try:
            raw_files = ls_fn(type="file") or []
            if isinstance(raw_files, (list, tuple)):
                file_nodes = [f for f in raw_files if isinstance(f, str)]
        except Exception:
            file_nodes = []

    seen_tex_paths: dict[Path, list[str]] = {}
    for fnode in file_nodes:
        raw = str(_safe_attr(cmds, fnode, "fileTextureName", "") or "").strip()
        if not raw:
            continue
        resolved = _resolve_texture_candidates(cmds, raw)
        if not resolved:
            warns.append(_finding(
                LEVEL_WARN,
                "missing_texture",
                fnode,
                f"Texture node '{fnode}' points to missing file '{raw}'.",
                "Cycles will render a magenta fallback texture on surfaces using this file node.",
                fix={
                    "action": "retarget_texture",
                    "label": "Retarget Texture...",
                    "node": fnode,
                    "current_path": raw,
                },
            ))
        else:
            for path in resolved:
                seen_tex_paths.setdefault(path, []).append(fnode)

    if seen_tex_paths and gpu_texture_budget_mb > 0:
        sizes = [(estimate_texture_gpu_bytes(p), p, nodes) for p, nodes in seen_tex_paths.items()]
        total_bytes = sum(s for s, _, _ in sizes)
        total_mb = total_bytes / (1024.0 * 1024.0)
        if total_mb > float(gpu_texture_budget_mb):
            sizes.sort(key=lambda item: item[0], reverse=True)
            top_nodes = ", ".join(f"{nodes[0]} ({sz / (1024.0 * 1024.0):.0f} MB)" for sz, _, nodes in sizes[:4])
            warns.append(_finding(
                LEVEL_WARN,
                "texture_gpu_budget",
                sizes[0][2][0],
                f"Estimated texture memory is {total_mb:.0f} MB across {len(seen_tex_paths)} file(s), "
                f"exceeding the {gpu_texture_budget_mb:.0f} MB GPU budget (largest: {top_nodes}).",
                "Cycles will still render, but GPU memory pressure may cause slowdowns or paging; "
                "consider resizing large maps or lowering texture resolution.",
            ))

    # 4. WARN: MtoA not loaded
    plugin_info = getattr(cmds, "pluginInfo", None)
    if callable(plugin_info):
        try:
            mtoa_loaded = plugin_info("mtoa", q=True, loaded=True)
            if isinstance(mtoa_loaded, bool) and not mtoa_loaded:
                warns.append(_finding(
                    LEVEL_WARN,
                    "mtoa_not_loaded",
                    "mtoa",
                    "MtoA plugin ('mtoa') is not loaded.",
                    "Arnold nodes (aiStandardSurface, aiAreaLight, aiSkyDomeLight, aiVolume) cannot be "
                    "read as Arnold types and may fall back to default shaders or be omitted.",
                ))
        except Exception:
            pass

    # 5. WARN: unit or up-axis surprises
    current_unit = getattr(cmds, "currentUnit", None)
    if callable(current_unit):
        try:
            linear_unit = current_unit(q=True, linear=True)
            if isinstance(linear_unit, str) and linear_unit and linear_unit.lower() not in ("cm", "centimeter"):
                warns.append(_finding(
                    LEVEL_WARN,
                    "unit_surprise",
                    "scene.linearUnit",
                    f"Scene linear unit is '{linear_unit}' instead of 'cm'.",
                    "Moldavite exports geometry and lights in Maya's internal cm unit; physical light "
                    "intensity, depth of field, and volume density scale follow cm units.",
                ))
        except Exception:
            pass

    up_axis_fn = getattr(cmds, "upAxis", None)
    if callable(up_axis_fn):
        try:
            up_axis = up_axis_fn(q=True, axis=True)
            if isinstance(up_axis, str) and up_axis and up_axis.lower() != "y":
                warns.append(_finding(
                    LEVEL_WARN,
                    "up_axis_surprise",
                    "scene.upAxis",
                    f"Scene up-axis is '{up_axis}' instead of 'y'.",
                    "Moldavite's Physical Sky dome and default camera assumptions expect Y-up; "
                    "the scene renders as authored, but sky domes may need rotation.",
                ))
        except Exception:
            pass

    # 6. WARN: unsupported nodes & dropped objects (Bifrost, fluids, particles, unknown ai*, proxies, stand-ins)
    inventory = None
    if include_inventory:
        try:
            inventory = scene_support_inventory(cmds)
        except Exception:
            inventory = None
    if inventory is not None:
        for item in inventory.get("items", ()):
            if not item.get("warn") or not item.get("count"):
                continue
            examples = item.get("examples") or []
            node_label = ", ".join(examples[:3]) if examples else item["kind"]
            if int(item["count"]) > 3:
                node_label += f" (+{int(item['count']) - 3} more)"
            warns.append(_finding(
                LEVEL_WARN,
                f"unsupported_{item['category']}",
                node_label,
                f"{item['kind']} ({item['count']}): {item['reason']}",
                item.get("workaround") or item["reason"],
            ))
        summary = inventory["summary"]
        infos.append(_finding(
            LEVEL_INFO,
            "scene_inventory",
            "scene",
            f"Classified {summary['total']} item(s): {summary[RENDERED]} rendered, "
            f"{summary[RENDERED_WITH_LIMITS]} rendered with limits, {summary[NOT_RENDERED]} not rendered.",
            "Proceeding with supported nodes.",
        ))

    infos.append(_finding(
        LEVEL_INFO,
        "render_target",
        str(camera or "default"),
        f"Mode: {mode} | Camera: {camera or 'auto'} | Output: {output_path or 'default'}",
        "Ready to render." if not blocks else "Blocked until blocking issues are resolved.",
    ))

    elapsed = round(time.monotonic() - t0, 4)
    result = {
        "ok": not blocks,
        "mode": mode,
        "elapsed_sec": elapsed,
        "blocks": blocks,
        "warns": warns,
        "infos": infos,
        "findings": [*blocks, *warns, *infos],
        "inventory": inventory,
        "report": "",
    }
    result["report"] = format_pre_render_report(result)
    return result


def format_pre_render_report(result: dict) -> str:
    """Format a readable multi-line summary of pre_render_scene_check() results."""
    lines = [
        f"Moldavite Scene Check ({result.get('mode', 'final')}, {result.get('elapsed_sec', 0.0):.3f}s): "
        f"{len(result.get('blocks', ()))} block, {len(result.get('warns', ()))} warn, "
        f"{len(result.get('infos', ()))} info",
    ]
    for label, key in (("BLOCK", "blocks"), ("WARN", "warns"), ("INFO", "infos")):
        entries = result.get(key) or []
        for entry in entries:
            lines.append(f"[{label}] {entry['node']}: {entry['message']}")
            if entry.get("instead") and label != "INFO":
                lines.append(f"        Instead: {entry['instead']}")
    return "\n".join(lines)


def should_run_gate(cmds, explicit: bool | None = None) -> bool:
    """Run automatically in real Maya (maya.cmds); in unit-test mocks only when explicitly requested."""
    if explicit is not None:
        return bool(explicit)
    return getattr(cmds, "__name__", "") == "maya.cmds"


def _is_batch_or_headless(cmds) -> bool:
    """Return True in Maya batch mode, mayapy standalone, or background queue workers."""
    if os.environ.get("SILICA_QUEUE_LOCK_FD"):
        return True
    about = getattr(cmds, "about", None)
    if callable(about):
        try:
            return bool(about(batch=True))
        except Exception:
            pass
    return False


def gate_before_render(
    cmds,
    *,
    camera: str | None = None,
    output_path: str | Path | None = None,
    mode: str = "final",
    raise_on_block: bool = True,
    print_warnings: bool = True,
    gpu_texture_budget_mb: float = DEFAULT_GPU_TEXTURE_BUDGET_MB,
) -> dict:
    """Run pre-render Scene Check automatically before final, batch, or playblast renders.

    In batch, mayapy, or queue contexts this logs the report and never raises so
    automated / headless renders are never aborted unexpectedly.
    """
    result = pre_render_scene_check(
        cmds,
        camera=camera,
        output_path=output_path,
        mode=mode,
        gpu_texture_budget_mb=gpu_texture_budget_mb,
    )
    if print_warnings and (result["blocks"] or result["warns"]):
        for entry in result["blocks"]:
            print(f"[Moldavite] Scene Check [BLOCK] {entry['node']}: {entry['message']} ({entry['instead']})")
        for entry in result["warns"]:
            print(f"[Moldavite] Scene Check [WARN] {entry['node']}: {entry['message']} ({entry['instead']})")
    non_interactive = mode in ("batch", "queue") or _is_batch_or_headless(cmds)
    if non_interactive:
        if print_warnings and not result["ok"]:
            print("[Moldavite] Scene Check: batch/headless/queue mode — logged report only, not raising.")
        return result
    if raise_on_block and not result["ok"]:
        raise SceneCheckBlockedError(result)
    return result


def quick_fix_pick_camera(cmds, new_camera: str) -> dict:
    """Safe, reversible quick-fix: make new_camera the sole renderable camera and return previous state."""
    if not cmds.objExists(new_camera):
        raise ValueError(f"Camera '{new_camera}' does not exist.")
    target_shape = new_camera
    if _safe_node_type(cmds, new_camera) != "camera":
        shapes = cmds.listRelatives(new_camera, shapes=True, type="camera", fullPath=True) or []
        if not shapes:
            raise ValueError(f"'{new_camera}' is not a camera.")
        target_shape = shapes[0]
    else:
        target_shape = (cmds.ls(new_camera, long=True) or [new_camera])[0]
    previous: dict[str, bool] = {}
    for cam_shape in cmds.ls(type="camera", long=True) or []:
        prev = bool(_safe_attr(cmds, cam_shape, "renderable", False))
        previous[cam_shape] = prev
        cmds.setAttr(f"{cam_shape}.renderable", cam_shape == target_shape)
    return {"camera": target_shape, "previous_renderable": previous}


def quick_fix_retarget_texture(cmds, file_node: str, new_path: str) -> dict:
    """Safe, reversible quick-fix: retarget a Maya file node's fileTextureName and return previous path."""
    if not cmds.objExists(file_node):
        raise ValueError(f"File texture node '{file_node}' does not exist.")
    previous = str(_safe_attr(cmds, file_node, "fileTextureName", "") or "")
    cmds.setAttr(f"{file_node}.fileTextureName", str(new_path), type="string")
    return {"node": file_node, "previous_path": previous, "new_path": str(new_path)}
