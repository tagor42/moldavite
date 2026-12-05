"""Static usage matrix: compare Arnold ASS scene usage against Moldavite's translators and kick tests.

Streams one or more MtoA ``.ass`` files, counts every Arnold node type and non-default parameter
(skipping geometry payloads, names, matrices and Maya bookkeeping), extracts Moldavite's translation
coverage directly from ``maya_scripts/``, scans ``tests/verify_*.py`` and ``tests/calibrate_*.py``
for kick-verified attributes, and writes ranked ``usage_matrix.md`` and ``usage_matrix.json``:

  (a) Arnold node types with no Moldavite translator
  (b) parameters Moldavite ignores (labelled ``warned`` or ``silent``)
  (c) parameters Moldavite translates that no kick-comparison test covers

CLI:
  python3 tests/usage_matrix.py OUT_DIR file1.ass file2.ass ...
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys
from typing import Iterable

PROJECT = Path(__file__).resolve().parents[1]
MAYA_SCRIPTS_DIR = PROJECT / "maya_scripts"
TESTS_DIR = PROJECT / "tests"
for _dir in (str(MAYA_SCRIPTS_DIR), str(TESTS_DIR)):
    if _dir not in sys.path:
        sys.path.insert(0, _dir)

from production_scene_check import _strip_ass_comment, atomic_text, write_json

# ---------------------------------------------------------------------------
# ASS parsing & skipped payload / bookkeeping parameters
# ---------------------------------------------------------------------------

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_BLOCK_OPEN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\{(.*)$")
_ARRAY_DECL_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_.\[\]]*\s+(\d+)\s+\d+\s+"
    r"(b85[A-Z0-9]+|BYTE|INT|UINT|BOOL|FLOAT|VECTOR|VECTOR2|RGB|RGBA|MATRIX|POINT|POINT2|STRING|NODE)\b"
)
_CHANNEL_SUFFIX_RE = re.compile(r"(?:\.[rgbaxyzw]|\[\d+\])+$")
_BOOL_TOKENS = frozenset(("on", "off", "true", "false", "0", "1"))

# Parameters excluded globally: identity, transform matrices, geometry payload arrays, and Maya
# bookkeeping (user-declared params via ``declare`` and their ``<name>idxs`` arrays are also
# skipped automatically per node block).
SKIPPED_PARAMS = frozenset((
    # Identity and transforms
    "name",
    "matrix",
    "id",
    # Geometry payload arrays (polymesh, curves, points, nurbs)
    "nsides",
    "vidxs",
    "vlist",
    "nidxs",
    "nlist",
    "uvidxs",
    "uvlist",
    "shidxs",
    "num_points",
    "points",
    "orientations",
    "knots_u",
    "knots_v",
    "cvs",
    # Maya / MtoA bookkeeping
    "maya_full_name",
    "dcc_name",
    "render_layer",
    "original_filepath_pattern",
))

# Geometry payload arrays whose names collide with real parameters on other node types (e.g.
# ``point_light.radius`` is a real light parameter; ``curves.radius`` is a per-vertex array).
SKIPPED_NODE_PARAMS = frozenset((
    ("curves", "radius"),
    ("curves", "uvs"),
    ("points", "radius"),
))


@dataclass
class AssUsage:
    """Aggregated Arnold node and parameter usage from a single ASS stream."""

    source: str
    node_counts: Counter = field(default_factory=Counter)
    param_counts: Counter = field(default_factory=Counter)  # (node_type, param) -> node count


def _normalize_param_name(token: str, declared: set[str]) -> str | None:
    """Return canonical Arnold parameter name, or None if declared bookkeeping/user data."""
    if token in declared:
        return None
    if token.endswith("idxs") and token[:-4] in declared:
        return None
    base = _CHANNEL_SUFFIX_RE.sub("", token)
    if base in declared:
        return None
    if not _IDENT_RE.match(base):
        return None
    return base


def _is_skipped_param(node_type: str, param: str) -> bool:
    return param in SKIPPED_PARAMS or (node_type, param) in SKIPPED_NODE_PARAMS


def _record_block_params(
    usage: AssUsage, node_type: str, raw_tokens: set[str], declared: set[str]
) -> None:
    params: set[str] = set()
    for token in raw_tokens:
        param = _normalize_param_name(token, declared)
        if param is None or _is_skipped_param(node_type, param):
            continue
        params.add(param)
    for param in params:
        usage.param_counts[(node_type, param)] += 1


_NUMBER_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_INLINE_TOKEN_RE = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\S+')


def _parse_inline_block_params(text: str, declared: set[str], block_tokens: set[str]) -> None:
    """Parse one or more ``param value`` assignments from a single-line ``node { ... }`` block."""
    tokens = _INLINE_TOKEN_RE.findall(text)
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok == "declare" and i + 3 < n:
            declared.add(tokens[i + 1])
            i += 4
            continue
        if tok.startswith(('"', "'")) or _NUMBER_RE.match(tok):
            i += 1
            continue
        block_tokens.add(tok)
        i += 1
        if i >= n:
            break
        # Consume the parameter's primary value token, plus any trailing numeric vector elements.
        i += 1
        while i < n and _NUMBER_RE.match(tokens[i]):
            i += 1


def parse_ass_usage_lines(lines: Iterable[str], source: str = "<stream>") -> AssUsage:
    """Stream Arnold ASS lines and count nodes and per-node parameter usage.

    Reuses ``production_scene_check._strip_ass_comment`` and handles multi-line numeric, base-85,
    matrix, boolean and NODE arrays in O(block) memory so 100+ MB files stream quickly.
    """
    usage = AssUsage(source=source)
    pending_kind: str | None = None
    in_block = False
    kind: str | None = None
    declared: set[str] = set()
    block_tokens: set[str] = set()
    pending_array: str | None = None  # None | "BOOL" | "NODE" | "B85"

    def _open_block(node_kind: str) -> None:
        nonlocal in_block, kind, declared, block_tokens, pending_array, pending_kind
        in_block = True
        kind = node_kind
        pending_kind = None
        declared = set()
        block_tokens = set()
        pending_array = None
        usage.node_counts[node_kind] += 1

    def _close_block() -> None:
        nonlocal in_block, kind, pending_array
        if kind is not None:
            _record_block_params(usage, kind, block_tokens, declared)
        in_block = False
        kind = None
        pending_array = None

    def _handle_body_line(text: str) -> None:
        nonlocal pending_array
        if not text:
            return
        first = text[0]
        if first in "0123456789-+.\"'":
            return
        if text.startswith("b85"):
            return
        parts = text.split(None, 2)
        if not parts:
            return
        tok = parts[0]
        if pending_array == "BOOL" and all(p in _BOOL_TOKENS for p in text.split()):
            return
        if pending_array == "NODE" and len(parts) == 1:
            return
        if tok == "declare" and len(parts) >= 2:
            pending_array = None
            declared.add(parts[1])
            return
        if tok == "matrix":
            pending_array = None
            block_tokens.add("matrix")
            return
        if len(parts) < 2:
            return
        pending_array = None
        m = _ARRAY_DECL_RE.match(text)
        if m:
            count = int(m.group(1))
            atype = m.group(2)
            if count > 0:
                if atype.startswith("b85"):
                    pending_array = "B85"
                elif atype == "BOOL":
                    pending_array = "BOOL"
                elif atype == "NODE":
                    pending_array = "NODE"
        block_tokens.add(tok)

    for raw in lines:
        line = _strip_ass_comment(raw).strip()
        if not line:
            continue
        if not in_block:
            if line == "{" and pending_kind is not None:
                _open_block(pending_kind)
                continue
            m = _BLOCK_OPEN_RE.match(line)
            if m:
                node_kind, rest = m.group(1), m.group(2).strip()
                _open_block(node_kind)
                if rest:
                    if "}" in rest:
                        before = rest.split("}", 1)[0].strip()
                        if before:
                            _parse_inline_block_params(before, declared, block_tokens)
                        _close_block()
                    else:
                        _handle_body_line(rest)
                continue
            if _IDENT_RE.match(line):
                pending_kind = line
            else:
                pending_kind = None
            continue

        # Inside a node block
        if line == "}":
            _close_block()
            continue
        if "}" in line and not line.startswith(('"', "'")):
            # Handle inline closing brace on the last parameter line
            before = line.split("}", 1)[0].strip()
            if before:
                _handle_body_line(before)
            _close_block()
            continue
        _handle_body_line(line)

    if in_block:
        _close_block()
    return usage


def parse_ass_usage_file(path: str | Path) -> AssUsage:
    p = Path(path)
    with p.open("r", encoding="utf-8", errors="replace") as fh:
        return parse_ass_usage_lines(fh, source=p.name)


# ---------------------------------------------------------------------------
# Maya <-> Arnold node & parameter name correspondences
# ---------------------------------------------------------------------------

# Maya node types -> Arnold node type(s) MtoA exports them as.
MAYA_TO_ARNOLD_NODES: dict[str, tuple[str, ...]] = {
    # Surface / volume / hair shaders
    "openPBRSurface": ("openpbr_surface",),
    "aiStandardSurface": ("standard_surface",),
    "standardSurface": ("standard_surface",),
    "aiStandard": ("standard",),
    "anisotropic": ("standard",),
    "aiRaySwitch": ("ray_switch_shader",),
    "blinn": ("standard_surface",),
    "phong": ("standard_surface",),
    "phongE": ("standard_surface",),
    "lambert": ("lambert",),
    "aiFlat": ("flat",),
    "surfaceShader": ("flat",),
    "aiStandardHair": ("standard_hair",),
    "aiStandardVolume": ("standard_volume",),
    "aiMixShader": ("mix_shader",),
    "layeredShader": ("mix_shader",),
    "aiShadowMatte": ("shadow_matte",),
    # Textures, procedurals and utility nodes
    "file": ("image",),
    "aiImage": ("image",),
    "place2dTexture": ("uv_transform", "image"),
    "bump2d": ("bump2d", "normal_map"),
    "aiBump2d": ("bump2d",),
    "aiNormalMap": ("normal_map",),
    "ramp": ("ramp_rgb", "ramp_float"),
    "checker": ("checkerboard",),
    "grid": ("MayaGrid",),
    "colorCorrect": ("color_correct",),
    "aiColorCorrect": ("color_correct",),
    "aiLayerRgba": ("layer_rgba",),
    "layeredTexture": ("layer_rgba",),
    "aiAdd": ("add",),
    "aiSubtract": ("subtract",),
    "aiMultiply": ("multiply",),
    "aiDivide": ("divide",),
    "aiComplement": ("complement",),
    "reverse": ("complement",),
    "aiClamp": ("clamp",),
    "clamp": ("clamp",),
    "aiRange": ("range",),
    "setRange": ("range",),
    "remapValue": ("range", "ramp_float"),
    "remapColor": ("color_correct",),
    "remapHsv": ("color_correct",),
    "gammaCorrect": ("color_correct",),
    "contrast": ("color_correct",),
    "blendColors": ("mix_rgba",),
    "rgbToHsv": ("color_convert",),
    "hsvToRgb": ("color_convert",),
    "luminance": ("rgb_to_float",),
    "multiplyDivide": ("multiply", "divide", "pow"),
    "plusMinusAverage": ("add", "subtract"),
    "condition": ("compare",),
    "aiStateFloat": ("state_float",),
    "aiNoise": ("noise",),
    "aiTrigo": ("trigo",),
    # Lights, sky and light filters
    "areaLight": ("quad_light",),
    "aiAreaLight": ("quad_light", "disk_light", "cylinder_light"),
    "pointLight": ("point_light",),
    "spotLight": ("spot_light",),
    "directionalLight": ("distant_light",),
    "aiSkyDomeLight": ("skydome_light",),
    "aiMeshLight": ("mesh_light",),
    "aiPhotometricLight": ("photometric_light",),
    "aiPhysicalSky": ("physical_sky",),
    "aiLightDecay": ("light_decay",),
    "aiBarndoor": ("barndoor",),
    "aiGobo": ("gobo",),
    # Geometry, camera and scene globals
    "mesh": ("polymesh",),
    "displacementShader": ("polymesh",),
    "nurbsCurve": ("curves",),
    "xgmSplineDescription": ("curves",),
    "pfxHair": ("curves",),
    "aiVolume": ("volume",),
    "camera": ("persp_camera", "ortho_camera"),
    "defaultArnoldRenderOptions": ("options",),
    "colorManagementPrefs": ("color_manager_ocio",),
}

# Irregular Maya attribute -> Arnold parameter names (where camelCase -> snake_case does not apply).
IRREGULAR_ATTR_MAP: dict[tuple[str, str], str | tuple[str, ...]] = {
    ("openpbr_surface", "normalCamera"): "geometry_normal",
    ("openpbr_surface", "geometryCoatNormal"): "geometry_coat_normal",
    ("standard_surface", "normalCamera"): "normal",
    ("standard_surface", "coatNormalCamera"): "coat_normal",
    ("lambert", "diffuse"): "Kd",
    ("lambert", "color"): "Kd_color",
    ("lambert", "transparency"): "opacity",
    ("lambert", "normalCamera"): "normal",
    ("flat", "outColor"): "color",
    ("image", "fileTextureName"): "filename",
    ("image", "colorGain"): "multiply",
    ("image", "colorOffset"): "offset",
    ("image", "defaultColor"): "missing_texture_color",
    ("image", "wrapU"): "swrap",
    ("image", "wrapV"): "twrap",
    ("image", "repeatUV"): ("sscale", "tscale"),
    ("image", "repeatU"): "sscale",
    ("image", "repeatV"): "tscale",
    ("image", "offset"): ("soffset", "toffset"),
    ("image", "offsetU"): "soffset",
    ("image", "offsetV"): "toffset",
    ("image", "filterType"): "filter",
    ("uv_transform", "repeatUV"): "repeat",
    ("uv_transform", "rotateUV"): "rotate",
    ("uv_transform", "defaultColor"): "wrap_frame_color",
    ("uv_transform", "noiseUV"): "noise",
    ("bump2d", "bumpValue"): "bump_map",
    ("bump2d", "bumpDepth"): "bump_height",
    ("bump2d", "normalCamera"): "normal",
    ("normal_map", "bumpValue"): "input",
    ("normal_map", "aiFlipR"): "invert_x",
    ("normal_map", "aiFlipG"): "invert_y",
    ("normal_map", "aiSwapTangents"): "swap_tangents",
    ("color_correct", "inColor"): "input",
    ("color_correct", "colGain"): "multiply",
    ("color_correct", "colOffset"): "add",
    ("color_correct", "colGamma"): "gamma",
    ("color_correct", "satGain"): "saturation",
    ("color_correct", "alphaGain"): "alpha_multiply",
    ("color_correct", "alphaOffset"): "alpha_add",
    ("spot_light", "dropoff"): "cosine_power",
    ("spot_light", "dropOff"): "cosine_power",
    ("mesh_light", "lightVisible"): "camera",
    ("photometric_light", "aiFilename"): "filename",
    ("polymesh", "aiSubdivPixelError"): "subdiv_adaptive_error",
    ("polymesh", "aiMatte"): "matte",
    ("polymesh", "aiOpaque"): "opaque",
    ("polymesh", "aiDisplacementZeroValue"): "disp_zero_value",
    ("polymesh", "aiDisplacementAutoBump"): "disp_autobump",
    ("polymesh", "aiScale"): "disp_height",
    ("polymesh", "displacement"): "disp_map",
    ("polymesh", "vectorDisplacement"): "disp_map",
    ("curves", "aiCurveWidth"): "radius",
    ("curves", "aiMode"): "mode",
    ("curves", "aiMinPixelWidth"): "min_pixel_width",
    ("physical_sky", "X"): "x_axis",
    ("physical_sky", "Y"): "y_axis",
    ("physical_sky", "Z"): "z_axis",
    ("gobo", "aiSlidemap"): "slidemap",
}

# Pipeline output/filter nodes that are Arnold render-driver plumbing rather than scene shaders.
NOT_APPLICABLE_NODES = frozenset((
    "driver_exr",
    "driver_png",
    "driver_jpeg",
    "driver_tiff",
    "driver_deepexr",
    "gaussian_filter",
    "box_filter",
    "blackman_harris_filter",
    "closest_filter",
    "render_output",
))


def is_not_applicable_node(node_type: str) -> bool:
    return (node_type in NOT_APPLICABLE_NODES
            or node_type.startswith("driver_")
            or node_type.endswith("_filter"))


# Parameters intentionally ignored because they only affect Monte Carlo noise / convergence.
NOISE_ONLY_LIGHT_PARAMS = frozenset(("samples", "volume_samples", "sampling_mode"))


def is_noise_only_param(node_type: str, param_lower: str) -> bool:
    return node_type in _LIGHT_NODES and param_lower in NOISE_ONLY_LIGHT_PARAMS


# Coarse node category for clearer reporting (pipeline nodes vs scene shaders/lights/shapes).
_PIPELINE_NODES = frozenset(("options", "color_manager_ocio")) | NOT_APPLICABLE_NODES
_LIGHT_NODES = frozenset((
    "quad_light",
    "disk_light",
    "cylinder_light",
    "point_light",
    "spot_light",
    "distant_light",
    "skydome_light",
    "mesh_light",
    "photometric_light",
    "light_decay",
    "barndoor",
    "gobo",
    "light_blocker",
    "physical_sky",
))
_SHAPE_NODES = frozenset((
    "polymesh",
    "curves",
    "points",
    "volume",
    "procedural",
    "alembic",
    "usd",
    "sphere",
    "box",
    "plane",
    "cylinder",
    "disk",
    "ginstance",
    "nurbs",
    "implicit",
))
_CAMERA_NODES = frozenset((
    "persp_camera",
    "ortho_camera",
    "cyl_camera",
    "fisheye_camera",
    "spherical_camera",
    "vr_camera",
))


def node_category(node_type: str) -> str:
    if node_type in _PIPELINE_NODES:
        return "pipeline"
    if node_type in _LIGHT_NODES:
        return "light"
    if node_type in _SHAPE_NODES:
        return "shape"
    if node_type in _CAMERA_NODES:
        return "camera"
    return "shader"


def camel_to_snake(name: str, *, strip_ai: bool = True) -> str:
    """Convert Maya camelCase (optionally ``ai``-prefixed) to Arnold snake_case (lowercase)."""
    s = name
    if strip_ai and len(s) > 2 and s.startswith("ai") and s[2].isupper():
        s = s[2:]
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s)
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    return s.lower()


def maya_attr_to_arnold_params(arnold_node: str, maya_attr: str) -> tuple[str, ...]:
    """Map one Maya attribute name on an Arnold node type to canonical lowercase Arnold param(s)."""
    mapped = IRREGULAR_ATTR_MAP.get((arnold_node, maya_attr))
    if mapped is not None:
        if isinstance(mapped, tuple):
            return tuple(p.lower() for p in mapped)
        return (mapped.lower(),)
    return (camel_to_snake(maya_attr),)


# ---------------------------------------------------------------------------
# Automatic extraction of Moldavite's translation table
# ---------------------------------------------------------------------------

@dataclass
class NodeTranslation:
    """What Moldavite translates and what it explicitly warns about for one Arnold node type."""

    arnold_node: str
    maya_nodes: set[str] = field(default_factory=set)
    # arnold_param (lowercase) -> set of source descriptions ("module:symbol")
    translated: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    # arnold_param (lowercase) -> set of Maya attribute names that map to it
    maya_attrs: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    # arnold_param (lowercase) -> set of warning source descriptions
    warned_ignored: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))

    def add_translated(
        self, arnold_param: str, source: str, *, maya_attr: str | None = None
    ) -> None:
        key = arnold_param.lower()
        self.translated[key].add(source)
        if maya_attr:
            self.maya_attrs[key].add(maya_attr)

    def add_warned(
        self, arnold_param: str, source: str, *, maya_attr: str | None = None
    ) -> None:
        key = arnold_param.lower()
        if key not in self.translated:
            self.warned_ignored[key].add(source)
        if maya_attr:
            self.maya_attrs[key].add(maya_attr)


# Dynamic code paths that cannot be extracted purely from static dicts or simple AST calls.
# Every entry carries a direct pointer to the implementing function in ``maya_scripts/``.
DYNAMIC_TRANSLATOR_SUPPLEMENTS: dict[str, list[tuple[str, str, tuple[str, ...]]]] = {
    "openpbr_surface": [
        ("geometry_normal", "cycles_materials.py:_normal_info", ("normalCamera",)),
    ],
    "standard_surface": [
        ("normal", "cycles_materials.py:_normal_info", ("normalCamera",)),
    ],
    "standard": [
        ("normal", "cycles_materials.py:_normal_info", ("normalCamera",)),
    ],
    "lambert": [
        ("normal", "cycles_materials.py:_legacy_pbr", ("normalCamera",)),
    ],
    "image": [
        # cycles_graph.py:_missing_image / file handler always substitutes defaultColor + alpha 0.
        ("ignore_missing_textures", "cycles_graph.py:_missing_image", ("defaultColor",)),
    ],
    "uv_transform": [
        # MtoA places uv_transform downstream with passthrough; Maya wires place2dTexture upstream.
        ("passthrough", "cycles_graph.py:place2d_texture", ("outUV",)),
        ("wrap_frame_color", "cycles_graph.py:_file_uv_frame", ("defaultColor",)),
    ],
    "ramp_rgb": [
        # cycles_graph_procedural.py:ramp reads colorEntryList + place2dTexture wrap.
        ("position", "cycles_graph_procedural.py:ramp", ("colorEntryList",)),
        ("color", "cycles_graph_procedural.py:ramp", ("colorEntryList",)),
        ("wrap_uvs", "cycles_graph_procedural.py:ramp", ("wrapU", "wrapV")),
    ],
    "ramp_float": [
        ("position", "cycles_graph_procedural.py:ramp", ("colorEntryList",)),
        ("value", "cycles_graph_procedural.py:ramp", ("colorEntryList",)),
        ("wrap_uvs", "cycles_graph_procedural.py:ramp", ("wrapU", "wrapV")),
    ],
    "shadow_matte": [
        # maya_scene.py:is_shadow_catcher_shader flags the object as a Cycles shadow catcher.
    ],
    "polymesh": [
        ("shader", "cycles_render.py:export_stage", ("surfaceShader",)),
        ("visibility", "maya_scene.py:render_stats", ("primaryVisibility", "castsShadows")),
        ("matte", "maya_scene.py:is_holdout", ("aiMatte",)),
        ("opaque", "cycles_materials.py:read_material", ("aiOpaque",)),
        ("disp_map", "cycles_materials.py:read_displacement", ("displacement", "vectorDisplacement")),
        ("use_light_group", "cycles_render.py:_apply_light_linking", ("lightLinking",)),
        ("light_group", "cycles_render.py:_apply_light_linking", ("lightLinking",)),
        ("use_shadow_group", "cycles_render.py:_apply_light_linking", ("shadowLinking",)),
        ("shadow_group", "cycles_render.py:_apply_light_linking", ("shadowLinking",)),
        ("crease_idxs", "cycles_render.py:export_stage", ("polyCrease",)),
        ("crease_sharpness", "cycles_render.py:export_stage", ("polyCrease",)),
    ],
    "curves": [
        ("shader", "cycles_hair.py:export_hair_curves", ("aiOverrideShader",)),
    ],
    "volume": [
        ("filename", "cycles_render.py:export_stage", ("filename",)),
        ("grids", "cycles_render.py:export_stage", ("grids",)),
    ],
    "persp_camera": [
        ("fov", "cycles_render.py:export_stage", ("focalLength", "horizontalFilmAperture")),
        ("near_clip", "cycles_render.py:export_stage", ("nearClipPlane",)),
        ("far_clip", "cycles_render.py:export_stage", ("farClipPlane",)),
        ("screen_window_min", "cycles_render.py:export_stage", ("filmFit",)),
        ("screen_window_max", "cycles_render.py:export_stage", ("filmFit",)),
        ("shutter_start", "cycles_render.py:export_stage", ("motionBlurShutter",)),
        ("shutter_end", "cycles_render.py:export_stage", ("motionBlurShutter",)),
        ("motion_start", "cycles_render.py:export_stage", ("motionBlurShutter",)),
        ("motion_end", "cycles_render.py:export_stage", ("motionBlurShutter",)),
        ("aperture_size", "cycles_render.py:export_stage", ("fStop", "depthOfField")),
        ("focus_distance", "cycles_render.py:export_stage", ("focusDistance",)),
    ],
    "ortho_camera": [
        ("near_clip", "cycles_render.py:export_stage", ("nearClipPlane",)),
        ("far_clip", "cycles_render.py:export_stage", ("farClipPlane",)),
        ("screen_window_min", "cycles_render.py:export_stage", ("orthographicWidth", "filmFit")),
        ("screen_window_max", "cycles_render.py:export_stage", ("orthographicWidth", "filmFit")),
        ("shutter_start", "cycles_render.py:export_stage", ("motionBlurShutter",)),
        ("shutter_end", "cycles_render.py:export_stage", ("motionBlurShutter",)),
    ],
    "options": [
        ("camera", "cycles_render.py:export_stage", ("camera",)),
        ("xres", "cycles_render.py:export_stage", ("width",)),
        ("yres", "cycles_render.py:export_stage", ("height",)),
        ("frame", "cycles_render.py:export_stage", ("currentTime",)),
        ("fps", "cycles_render.py:export_stage", ("currentUnit",)),
        ("meters_per_unit", "cycles_render.py:export_stage", ("linearUnit",)),
        ("color_manager", "cycles_render.py:color_management_prefs", ("colorManagementPrefs",)),
        ("texture_searchpath", "cycles_render.py:_search_dirs", ("texture_searchpath",)),
        ("procedural_searchpath", "cycles_render.py:_search_dirs", ("procedural_searchpath",)),
    ],
    "color_manager_ocio": [
        ("config", "cycles_render.py:color_management_prefs", ("configFilePath",)),
        ("color_space_linear", "cycles_render.py:color_management_prefs", ("renderingSpaceName",)),
    ],
    "mix_shader": [
        ("mix", "cycles_textures.py:_blend_layered_or_mix_pbr", ("mix",)),
        ("shader1", "cycles_textures.py:_blend_layered_or_mix_pbr", ("shader1",)),
        ("shader2", "cycles_textures.py:_blend_layered_or_mix_pbr", ("shader2",)),
    ],
    "flat": [
        ("color", "cycles_materials.py:_read_unlit_material", ("color", "outColor")),
    ],
    "photometric_light": [
        ("filename", "maya_usd_lights.py:_author_photometric_light", ("aiFilename",)),
        ("color", "maya_usd_lights.py:_author_photometric_light", ("color",)),
        ("intensity", "maya_usd_lights.py:_author_photometric_light", ("intensity",)),
        ("exposure", "maya_usd_lights.py:_author_photometric_light", ("aiExposure", "exposure")),
        ("normalize", "maya_usd_lights.py:_author_photometric_light", ("aiNormalize",)),
        ("radius", "maya_usd_lights.py:_author_photometric_light", ("aiRadius",)),
        ("cast_shadows", "maya_usd_lights.py:_author_photometric_light", ("aiCastShadows",)),
        ("camera", "maya_usd_lights.py:camera_visibility", ("aiCamera",)),
        ("aov", "arnold_lights.py:light_group_name", ("aiAov",)),
    ],
    "light_decay": [
        ("use_near_atten", "maya_usd_lights.py:_evaluate_light_filters", ("useNearAtten",)),
        ("near_start", "maya_usd_lights.py:_evaluate_light_filters", ("nearStart",)),
        ("near_end", "maya_usd_lights.py:_evaluate_light_filters", ("nearEnd",)),
        ("use_far_atten", "maya_usd_lights.py:_evaluate_light_filters", ("useFarAtten",)),
        ("far_start", "maya_usd_lights.py:_evaluate_light_filters", ("farStart",)),
        ("far_end", "maya_usd_lights.py:_evaluate_light_filters", ("farEnd",)),
    ],
    "gobo": [
        ("slidemap", "maya_usd_lights.py:_evaluate_light_filters", ("slidemap",)),
        ("scale_s", "maya_usd_lights.py:_evaluate_light_filters", ("scaleS",)),
        ("scale_t", "maya_usd_lights.py:_evaluate_light_filters", ("scaleT",)),
        ("offset", "maya_usd_lights.py:_evaluate_light_filters", ("offset",)),
        ("rotate", "maya_usd_lights.py:_evaluate_light_filters", ("rotate",)),
        ("s_wrap", "maya_usd_lights.py:_evaluate_light_filters", ("sWrap",)),
        ("t_wrap", "maya_usd_lights.py:_evaluate_light_filters", ("tWrap",)),
        ("filter_mode", "maya_usd_lights.py:_evaluate_light_filters", ("filterMode",)),
    ],
}

# Dynamic warnings that live inside function bodies rather than top-level constants.
DYNAMIC_WARNING_SUPPLEMENTS: dict[str, list[tuple[str, str, tuple[str, ...]]]] = {
    "gobo": [
        ("density", "maya_usd_lights.py:_evaluate_light_filters", ("density",)),
    ],
    "normal_map": [
        ("order", "cycles_graph_procedural.py:_ai_normal_map", ("order",)),
        ("normal", "cycles_graph_procedural.py:_ai_normal_map", ("normal",)),
        ("tangent", "cycles_graph_procedural.py:_ai_normal_map", ("tangent",)),
    ],
}


def _ast_extract_utility_handlers(path: Path) -> dict[str, set[str]]:
    """AST-inspect ``cycles_graph_utility.py`` to extract Maya types and attributes read by each handler."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    func_defs: dict[str, ast.FunctionDef] = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    reader_methods = frozenset(("scalar", "color", "setting", "enum_name", "ramp", "pick", "exists"))

    def _attrs_in_func(fn: ast.FunctionDef, seen: set[str]) -> set[str]:
        if fn.name in seen:
            return set()
        seen.add(fn.name)
        attrs: set[str] = set()
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Call):
                # r.scalar("attr", ...), r.pick("a", "b"), etc.
                if (
                    isinstance(sub.func, ast.Attribute)
                    and sub.func.attr in reader_methods
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == "r"
                ):
                    for arg in sub.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            attrs.add(arg.value)
                        elif isinstance(arg, ast.JoinedStr):
                            # Expand numbered layer attributes like f"enable{i}" -> enable1..8
                            prefix = "".join(
                                v.value for v in arg.values if isinstance(v, ast.Constant) and isinstance(v.value, str)
                            )
                            if prefix in ("enable", "mix", "operation", "input"):
                                for idx in range(1, 9):
                                    attrs.add(f"{prefix}{idx}")
                # Follow local helper calls passing ``r`` (e.g. _remap_input(r, ...), _layered(r))
                elif isinstance(sub.func, ast.Name) and sub.func.id in func_defs:
                    if any(isinstance(a, ast.Name) and a.id == "r" for a in sub.args):
                        attrs.update(_attrs_in_func(func_defs[sub.func.id], seen))
        return attrs

    out: dict[str, set[str]] = defaultdict(set)
    for fn in func_defs.values():
        for dec in fn.decorator_list:
            if (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Name)
                and dec.func.id == "handler"
            ):
                maya_types = [
                    a.value for a in dec.args if isinstance(a, ast.Constant) and isinstance(a.value, str)
                ]
                attrs = _attrs_in_func(fn, set())
                for mtype in maya_types:
                    out[mtype].update(attrs)

    # Also catch factory registrations like handler("aiAdd", ...)(_ai_binary("add"))
    for stmt in tree.body:
        for call in ast.walk(stmt):
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Call)
                and isinstance(call.func.func, ast.Name)
                and call.func.func.id == "handler"
                and call.args
                and isinstance(call.args[0], ast.Call)
                and isinstance(call.args[0].func, ast.Name)
                and call.args[0].func.id in func_defs
            ):
                maya_types = [
                    a.value
                    for a in call.func.args
                    if isinstance(a, ast.Constant) and isinstance(a.value, str)
                ]
                attrs = _attrs_in_func(func_defs[call.args[0].func.id], set())
                for mtype in maya_types:
                    out[mtype].update(attrs)
    return dict(out)


def _ast_extract_function_string_calls(path: Path, func_name: str, arg_index: int = 0) -> set[str]:
    """Extract string literal arguments from simple calls inside a named function."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and len(sub.args) > arg_index:
                    arg = sub.args[arg_index]
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        found.add(arg.value)
    return found


def _ast_extract_hdcycles_light_warnings(path: Path) -> set[str]:
    """Extract Arnold light parameter keys checked in ``maya_usd_lights._hdcycles_warnings``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_hdcycles_warnings":
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "get"
                    and sub.args
                    and isinstance(sub.args[0], ast.Constant)
                    and isinstance(sub.args[0].value, str)
                ):
                    found.add(sub.args[0].value)
    return found


def _ast_extract_bump_attrs(path: Path) -> dict[str, set[str]]:
    """Extract height/depth/normal attribute names passed to ``_height_bump`` in ``cycles_graph_procedural.py``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: dict[str, set[str]] = defaultdict(set)
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        maya_types: list[str] = []
        for dec in node.decorator_list:
            if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name) and dec.func.id == "register":
                maya_types.extend(
                    a.value for a in dec.args if isinstance(a, ast.Constant) and isinstance(a.value, str)
                )
        if not maya_types:
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "_height_bump":
                for kw in sub.keywords:
                    if kw.arg in ("height_attr", "depth_attr", "normal_attr"):
                        if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            for mt in maya_types:
                                out[mt].add(kw.value.value)
    return dict(out)


def extract_silica_table() -> dict[str, NodeTranslation]:
    """Build the machine-readable table of Arnold nodes/params translated or warned by Moldavite.

    Extracts directly from Moldavite's Python modules (``cycles_materials``, ``cycles_hair``,
    ``legacy_shaders``, ``cycles_graph``, ``cycles_graph_procedural``, ``cycles_graph_utility``,
    ``arnold_lights``, ``maya_usd_lights``, ``cycles_render``) and augments only the small set
    of dynamic paths recorded in ``DYNAMIC_TRANSLATOR_SUPPLEMENTS``.
    """
    import arnold_lights
    import cycles_graph
    import cycles_graph_procedural
    import cycles_graph_utility  # noqa: F401 - ensures all utility handlers register
    import cycles_hair
    import cycles_materials
    import cycles_render
    import legacy_shaders
    import maya_usd_lights

    table: dict[str, NodeTranslation] = {}

    def _node(arnold_node: str, *maya_nodes: str) -> NodeTranslation:
        entry = table.get(arnold_node)
        if entry is None:
            entry = NodeTranslation(arnold_node=arnold_node)
            table[arnold_node] = entry
        entry.maya_nodes.update(maya_nodes)
        return entry

    def _add_maya_attrs(
        arnold_node: str,
        attrs: Iterable[str],
        source: str,
        *,
        warned: bool = False,
        maya_nodes: Iterable[str] = (),
    ) -> None:
        entry = _node(arnold_node, *maya_nodes)
        for attr in attrs:
            for aparam in maya_attr_to_arnold_params(arnold_node, attr):
                if warned:
                    entry.add_warned(aparam, source, maya_attr=attr)
                else:
                    entry.add_translated(aparam, source, maya_attr=attr)

    # 1. Surface shaders from cycles_materials.py
    _add_maya_attrs(
        "openpbr_surface",
        cycles_materials.DIRECT.keys(),
        "cycles_materials.DIRECT",
        maya_nodes=("openPBRSurface",),
    )
    _add_maya_attrs(
        "openpbr_surface",
        cycles_materials.COLORS.keys(),
        "cycles_materials.COLORS",
        maya_nodes=("openPBRSurface",),
    )
    _add_maya_attrs(
        "openpbr_surface",
        cycles_materials.OPENPBR_TEXTURED.keys(),
        "cycles_materials.OPENPBR_TEXTURED",
        maya_nodes=("openPBRSurface",),
    )
    _add_maya_attrs(
        "openpbr_surface",
        cycles_materials._OPENPBR_CONSTANTS,
        "cycles_materials._OPENPBR_CONSTANTS",
        maya_nodes=("openPBRSurface",),
    )

    std_maya = ("aiStandardSurface", "standardSurface", "blinn", "phong", "phongE")
    _add_maya_attrs(
        "standard_surface",
        cycles_materials.STANDARD_DIRECT.keys(),
        "cycles_materials.STANDARD_DIRECT",
        maya_nodes=std_maya,
    )
    _add_maya_attrs(
        "standard_surface",
        cycles_materials.STANDARD_COLORS.keys(),
        "cycles_materials.STANDARD_COLORS",
        maya_nodes=std_maya,
    )
    _add_maya_attrs(
        "standard_surface",
        cycles_materials.STANDARD_TEXTURED.keys(),
        "cycles_materials.STANDARD_TEXTURED",
        maya_nodes=std_maya,
    )
    _add_maya_attrs(
        "standard_surface",
        cycles_materials._STANDARD_CONSTANTS,
        "cycles_materials._STANDARD_CONSTANTS",
        maya_nodes=std_maya,
    )

    for coat_attr in cycles_materials._COAT_NORMALS:
        if coat_attr.startswith("geometry"):
            _add_maya_attrs(
                "openpbr_surface",
                (coat_attr,),
                "cycles_materials._COAT_NORMALS",
                warned=True,
                maya_nodes=("openPBRSurface",),
            )
        else:
            _add_maya_attrs(
                "standard_surface",
                (coat_attr,),
                "cycles_materials._COAT_NORMALS",
                warned=True,
                maya_nodes=std_maya,
            )
    _add_maya_attrs(
        "openpbr_surface",
        cycles_materials._OPENPBR_UNSUPPORTED_WARNINGS.keys(),
        "cycles_materials._OPENPBR_UNSUPPORTED_WARNINGS",
        warned=True,
        maya_nodes=("openPBRSurface",),
    )
    _add_maya_attrs(
        "standard_surface",
        cycles_materials._STANDARD_UNSUPPORTED_WARNINGS.keys(),
        "cycles_materials._STANDARD_UNSUPPORTED_WARNINGS",
        warned=True,
        maya_nodes=std_maya,
    )
    _add_maya_attrs(
        "standard",
        set(cycles_materials.AI_STANDARD_DEFAULTS.keys()) | set(cycles_materials.AI_STANDARD_TEXTURED.keys()),
        "cycles_materials.AI_STANDARD_DEFAULTS",
        maya_nodes=("aiStandard", "anisotropic"),
    )
    _add_maya_attrs(
        "ray_switch_shader",
        cycles_materials.RAY_SWITCH_SLOTS,
        "cycles_materials.RAY_SWITCH_SLOTS",
        maya_nodes=("aiRaySwitch",),
    )

    # 2. Legacy lambert from legacy_shaders.py (keys returned by legacy_to_standard("lambert", {}))
    lambert_mapped = legacy_shaders.legacy_to_standard("lambert", {})
    lambert_entry = _node("lambert", "lambert")
    for key in lambert_mapped:
        maya_name = {"Kd": "diffuse", "Kd_color": "color", "opacity": "transparency"}.get(key, key)
        lambert_entry.add_translated(key, "legacy_shaders.legacy_to_standard", maya_attr=maya_name)

    # 3. Volume shader from cycles_materials.py
    vol_warned = set(cycles_materials._VOLUME_UNSUPPORTED_WARNINGS.keys())
    vol_translated = set(cycles_materials.AI_STANDARD_VOLUME_DEFAULTS.keys()) - vol_warned
    _add_maya_attrs(
        "standard_volume",
        vol_translated,
        "cycles_materials.AI_STANDARD_VOLUME_DEFAULTS",
        maya_nodes=cycles_materials._VOLUME_SHADERS,
    )
    _add_maya_attrs(
        "standard_volume",
        vol_warned,
        "cycles_materials._VOLUME_UNSUPPORTED_WARNINGS",
        warned=True,
        maya_nodes=cycles_materials._VOLUME_SHADERS,
    )

    # 4. Hair shader and curves from cycles_hair.py
    hair_warned_const = {
        a
        for a in _ast_extract_function_string_calls(
            MAYA_SCRIPTS_DIR / "cycles_hair.py", "standard_hair_to_cycles", arg_index=0
        )
        if a in ("indirectDiffuse", "indirectSpecular", "extraDepth", "extraSamples")
    }
    hair_warned = (
        set(cycles_hair.STANDARD_HAIR_LOBE_TINTS)
        | set(cycles_hair.STANDARD_HAIR_LOBE_WEIGHTS)
        | hair_warned_const
    )
    hair_translated = (
        set(cycles_hair.STANDARD_HAIR_DEFAULTS.keys()) | set(cycles_hair.STANDARD_HAIR_TEXTURED.keys())
    ) - hair_warned
    _add_maya_attrs(
        "standard_hair",
        hair_translated,
        "cycles_hair.STANDARD_HAIR_DEFAULTS",
        maya_nodes=cycles_materials._HAIR_SHADERS,
    )
    _add_maya_attrs(
        "standard_hair",
        hair_warned,
        "cycles_hair.STANDARD_HAIR_LOBE_TINTS/WEIGHTS",
        warned=True,
        maya_nodes=cycles_materials._HAIR_SHADERS,
    )
    curve_attrs = _ast_extract_function_string_calls(
        MAYA_SCRIPTS_DIR / "cycles_hair.py", "nurbs_curve_arnold_attrs", arg_index=1
    )
    _add_maya_attrs(
        "curves",
        [a for a in curve_attrs if a in ("aiCurveWidth", "aiMode", "aiMinPixelWidth")],
        "cycles_hair.py:nurbs_curve_arnold_attrs",
        maya_nodes=("nurbsCurve", "xgmSplineDescription", "pfxHair"),
    )

    # 5. Native Cycles graph handlers: file, place2dTexture, procedurals, utilities
    _add_maya_attrs(
        "image",
        cycles_graph._FILE_DEFAULTS.keys(),
        "cycles_graph._FILE_DEFAULTS",
        maya_nodes=("file", "aiImage"),
    )
    _add_maya_attrs(
        "image",
        cycles_graph._PLACEMENT_DEFAULTS.keys(),
        "cycles_graph._PLACEMENT_DEFAULTS",
        maya_nodes=("place2dTexture",),
    )
    _add_maya_attrs(
        "image",
        cycles_materials._NATIVE_FILE_OPTIONS.keys(),
        "cycles_materials._NATIVE_FILE_OPTIONS",
        warned=True,
        maya_nodes=("file",),
    )
    _add_maya_attrs(
        "uv_transform",
        cycles_graph._PLACEMENT_DEFAULTS.keys(),
        "cycles_graph._PLACEMENT_DEFAULTS",
        maya_nodes=("place2dTexture",),
    )
    _add_maya_attrs(
        "uv_transform",
        cycles_materials._PLACEMENT_OPTIONS.keys(),
        "cycles_materials._PLACEMENT_OPTIONS",
        warned=True,
        maya_nodes=("place2dTexture",),
    )

    # Procedurals from cycles_graph_procedural.py
    ramp_noise = set(cycles_graph_procedural._RAMP_NOISE)
    ramp_translated = set(cycles_graph_procedural._RAMP_DEFAULTS.keys()) - ramp_noise
    for rnode in ("ramp_rgb", "ramp_float"):
        _add_maya_attrs(
            rnode,
            ramp_translated,
            "cycles_graph_procedural._RAMP_DEFAULTS",
            maya_nodes=("ramp",),
        )
        _add_maya_attrs(
            rnode,
            ramp_noise,
            "cycles_graph_procedural._RAMP_NOISE",
            warned=True,
            maya_nodes=("ramp",),
        )
        _add_maya_attrs(
            rnode,
            cycles_graph_procedural._RAMP_UNSUPPORTED_OPTIONS.keys(),
            "cycles_graph_procedural._RAMP_UNSUPPORTED_OPTIONS",
            warned=True,
            maya_nodes=("ramp",),
        )
    _add_maya_attrs(
        "checkerboard",
        cycles_graph_procedural._CHECKER_DEFAULTS.keys(),
        "cycles_graph_procedural._CHECKER_DEFAULTS",
        maya_nodes=("checker",),
    )
    _add_maya_attrs(
        "MayaGrid",
        cycles_graph_procedural._GRID_DEFAULTS.keys(),
        "cycles_graph_procedural._GRID_DEFAULTS",
        maya_nodes=("grid",),
    )

    bump_attrs = _ast_extract_bump_attrs(MAYA_SCRIPTS_DIR / "cycles_graph_procedural.py")
    for mtype, attrs in bump_attrs.items():
        _add_maya_attrs(
            "bump2d",
            attrs,
            f"cycles_graph_procedural.{mtype}",
            maya_nodes=(mtype,),
        )
    _add_maya_attrs(
        "normal_map",
        [k for k in cycles_graph_procedural._AI_NORMAL_DEFAULTS if k != "order"] + ["input"],
        "cycles_graph_procedural._AI_NORMAL_DEFAULTS",
        maya_nodes=("aiNormalMap", "bump2d"),
    )
    _add_maya_attrs(
        "normal_map",
        cycles_graph_procedural.BUMP_NORMAL_OPTIONS.keys(),
        "cycles_graph_procedural.BUMP_NORMAL_OPTIONS",
        warned=True,
        maya_nodes=("bump2d",),
    )

    # Utility graph handlers extracted via AST from cycles_graph_utility.py
    util_handlers = _ast_extract_utility_handlers(MAYA_SCRIPTS_DIR / "cycles_graph_utility.py")
    for mtype, attrs in util_handlers.items():
        for arnold_node in MAYA_TO_ARNOLD_NODES.get(mtype, ()):
            _add_maya_attrs(
                arnold_node,
                attrs,
                f"cycles_graph_utility.{mtype}",
                maya_nodes=(mtype,),
            )

    # Ensure every registered graph handler node type is present even if its Maya->Arnold node has
    # only dynamic attributes.
    for mtype in cycles_graph.HANDLERS:
        for arnold_node in MAYA_TO_ARNOLD_NODES.get(mtype, ()):
            _node(arnold_node, mtype)

    # 6. Lights, sky, and light filters from arnold_lights.py and maya_usd_lights.py
    hd_warned = _ast_extract_hdcycles_light_warnings(MAYA_SCRIPTS_DIR / "maya_usd_lights.py")
    hd_warned_skydome_only = {"normalize"} & hd_warned
    hd_warned = hd_warned - hd_warned_skydome_only
    unsupported_light_controls = [attr for attr, _default in maya_usd_lights._UNSUPPORTED_CONTROLS]
    light_samples: list[tuple[str, dict]] = [
        ("areaLight", {}),
        ("aiAreaLight", {"aiTranslator": "quad"}),
        ("aiAreaLight", {"aiTranslator": "disk"}),
        ("aiAreaLight", {"aiTranslator": "cylinder"}),
        ("pointLight", {}),
        ("spotLight", {}),
        ("directionalLight", {}),
        ("aiSkyDomeLight", {}),
        ("aiMeshLight", {}),
    ]
    light_nodes_seen: set[str] = set()
    for mkind, sample_attrs in light_samples:
        alight = arnold_lights.arnold_light(mkind, sample_attrs)
        if alight is None:
            continue
        light_nodes_seen.add(alight.node)
        entry = _node(alight.node, mkind)
        for pkey in alight.params:
            if pkey in ("texture", "texture_colorspace", "rendering_space"):
                continue
            maya_attr_name = {
                "cast_shadows": "aiCastShadows",
                "exposure": "aiExposure",
                "normalize": "aiNormalize",
                "radius": "aiRadius",
                "angle": "aiAngle",
                "cone_angle": "coneAngle",
                "penumbra_angle": "penumbraAngle",
                "cosine_power": "dropoff",
                "diffuse": "aiDiffuse",
                "specular": "aiSpecular",
                "spread": "aiSpread",
                "soft_edge": "aiSoftEdge",
                "roundness": "aiRoundness",
                "lens_radius": "aiLensRadius",
                "aspect_ratio": "aiAspectRatio",
            }.get(pkey, pkey)
            if pkey in hd_warned or (alight.node == "skydome_light" and pkey in hd_warned_skydome_only):
                entry.add_warned(pkey, "maya_usd_lights._hdcycles_warnings", maya_attr=maya_attr_name)
            else:
                entry.add_translated(pkey, "arnold_lights.arnold_light", maya_attr=maya_attr_name)
        entry.add_translated("aov", "arnold_lights.light_group_name", maya_attr="aiAov")
        entry.add_translated("camera", "maya_usd_lights.camera_visibility", maya_attr="aiCamera")
        if alight.node in maya_usd_lights._TRANSMISSION_DEFAULTS:
            entry.add_warned(
                "transmission",
                "maya_usd_lights.transmission_visibility",
                maya_attr="aiTransmission",
            )
        entry.add_translated("color_temperature", "arnold_lights.arnold_light", maya_attr="aiColorTemperature")
        if alight.node != "mesh_light":
            entry.add_translated("filters", "maya_usd_lights._evaluate_light_filters", maya_attr="aiFilters")
        else:
            entry.add_warned("filters", "maya_usd_lights._evaluate_light_filters", maya_attr="aiFilters")
        _add_maya_attrs(
            alight.node,
            unsupported_light_controls,
            "maya_usd_lights._UNSUPPORTED_CONTROLS",
            warned=True,
        )
        # Spot-only warnings from _hdcycles_warnings
        if alight.node == "spot_light":
            for sp in ("lens_radius", "aspect_ratio"):
                if sp in hd_warned:
                    entry.add_warned(sp, "maya_usd_lights._hdcycles_warnings")

    # Also add unsupported controls & hdcycles warnings to photometric_light
    photo_entry = _node("photometric_light", "aiPhotometricLight")
    _add_maya_attrs(
        "photometric_light",
        unsupported_light_controls,
        "maya_usd_lights._UNSUPPORTED_CONTROLS",
        warned=True,
    )
    for wkey in ("diffuse", "specular"):
        if wkey in hd_warned:
            photo_entry.add_warned(wkey, "maya_usd_lights._hdcycles_warnings")

    # Physical sky from arnold_lights.physical_sky_params
    sky_entry = _node("physical_sky", "aiPhysicalSky")
    for skey in arnold_lights.physical_sky_params({}):
        sky_entry.add_translated(skey, "arnold_lights.physical_sky_params")

    # Barndoor light filter from maya_usd_lights._BARNDOOR_DEFAULTS
    bd_entry = _node("barndoor", "aiBarndoor")
    for key, aliases, _default in maya_usd_lights._BARNDOOR_DEFAULTS:
        bd_entry.add_translated(f"barndoor_{key}", "maya_usd_lights._BARNDOOR_DEFAULTS", maya_attr=aliases[0])

    # 7. Shape subdivision & displacement settings from cycles_render.py
    cr_path = MAYA_SCRIPTS_DIR / "cycles_render.py"
    subdiv_attrs = (
        _ast_extract_function_string_calls(cr_path, "arnold_subdivision", arg_index=2)
        | _ast_extract_function_string_calls(cr_path, "apply_arnold_subdivision", arg_index=2)
    )
    _add_maya_attrs(
        "polymesh",
        [a for a in subdiv_attrs if a.startswith("aiSubdiv")],
        "cycles_render.arnold_subdivision",
        maya_nodes=("mesh",),
    )
    subdiv_warn_attrs = _ast_extract_function_string_calls(
        cr_path, "arnold_subdivision_warnings", arg_index=2
    )
    _add_maya_attrs(
        "polymesh",
        [a for a in subdiv_warn_attrs if a == "aiSubdivPixelError"],
        "cycles_render.arnold_subdivision_warnings",
        warned=True,
        maya_nodes=("mesh",),
    )
    disp_attrs = _ast_extract_function_string_calls(cr_path, "arnold_shape_displacement", arg_index=2)
    _add_maya_attrs(
        "polymesh",
        [a for a in disp_attrs if a.startswith("aiDisp")],
        "cycles_render.arnold_shape_displacement",
        maya_nodes=("mesh",),
    )
    _add_maya_attrs(
        "polymesh",
        cycles_render.ARNOLD_SHAPE_UNSUPPORTED.keys(),
        "cycles_render.ARNOLD_SHAPE_UNSUPPORTED",
        warned=True,
        maya_nodes=("mesh",),
    )
    for cam_node in ("persp_camera", "ortho_camera"):
        _add_maya_attrs(
            cam_node,
            cycles_render.ARNOLD_CAMERA_UNSUPPORTED.keys(),
            "cycles_render.ARNOLD_CAMERA_UNSUPPORTED",
            warned=True,
            maya_nodes=("camera",),
        )
    _add_maya_attrs(
        "options",
        cycles_render.ARNOLD_OPTIONS_UNSUPPORTED.keys(),
        "cycles_render.ARNOLD_OPTIONS_UNSUPPORTED",
        warned=True,
        maya_nodes=("defaultArnoldRenderOptions",),
    )

    # 8. Small explicit supplements for dynamic paths (with code pointers)
    for arnold_node, items in DYNAMIC_TRANSLATOR_SUPPLEMENTS.items():
        entry = _node(arnold_node)
        for aparam, source, mattrs in items:
            entry.add_translated(aparam, source)
            for ma in mattrs:
                entry.maya_attrs[aparam.lower()].add(ma)
    for arnold_node, items in DYNAMIC_WARNING_SUPPLEMENTS.items():
        entry = _node(arnold_node)
        for aparam, source, mattrs in items:
            entry.add_warned(aparam, source)
            for ma in mattrs:
                entry.maya_attrs[aparam.lower()].add(ma)

    # Populate reverse Maya node links for any node types registered only via supplements.
    for mtype, anodes in MAYA_TO_ARNOLD_NODES.items():
        for anode in anodes:
            if anode in table:
                table[anode].maya_nodes.add(mtype)

    return table


def silica_table_to_dict(table: dict[str, NodeTranslation]) -> dict:
    """Serialize an extracted Moldavite translation table to plain JSON-compatible dicts."""
    out = {}
    for node_type in sorted(table):
        entry = table[node_type]
        out[node_type] = {
            "category": node_category(node_type),
            "maya_nodes": sorted(entry.maya_nodes),
            "translated": {
                p: {
                    "sources": sorted(entry.translated[p]),
                    "maya_attrs": sorted(entry.maya_attrs.get(p, ())),
                }
                for p in sorted(entry.translated)
            },
            "warned_ignored": {
                p: {
                    "sources": sorted(entry.warned_ignored[p]),
                    "maya_attrs": sorted(entry.maya_attrs.get(p, ())),
                }
                for p in sorted(entry.warned_ignored)
            },
        }
    return out


# ---------------------------------------------------------------------------
# Kick-comparison verification scanner (tests/verify_*.py, tests/calibrate_*.py)
# ---------------------------------------------------------------------------

_KICK_MARKERS = ("arnold_reference", "arnoldExportAss", "render_ass", "find_kick")
_FILE_EXT_NOISE = frozenset((
    "py", "exr", "png", "jpg", "jpeg", "tif", "tiff", "tga", "webp", "hdr", "tx",
    "ass", "usd", "usda", "usdc", "json", "log", "mel", "ocio", "vdb", "ies", "pfm", "pam",
))
_MAYA_CMD_TO_ARNOLD: dict[str, tuple[str, ...]] = {
    "polySphere": ("polymesh",),
    "polyPlane": ("polymesh",),
    "polyCube": ("polymesh",),
    "polyCylinder": ("polymesh",),
    "polyCreateFacet": ("polymesh",),
    "camera": ("persp_camera", "ortho_camera"),
    "directionalLight": ("distant_light",),
    "pointLight": ("point_light",),
    "spotLight": ("spot_light",),
    "areaLight": ("quad_light",),
    "colorManagementPrefs": ("color_manager_ocio",),
}
# Indirect Maya commands / attributes in kick tests whose Arnold parameter names are non-obvious.
_KICK_TOKEN_HINTS: dict[str, tuple[tuple[str, str], ...]] = {
    "polyCrease": (("polymesh", "crease_idxs"), ("polymesh", "crease_sharpness")),
    "lightlink": (
        ("polymesh", "use_light_group"),
        ("polymesh", "light_group"),
        ("polymesh", "use_shadow_group"),
        ("polymesh", "shadow_group"),
    ),
    "surfaceShader": (("polymesh", "shader"),),
    "colorManagementPrefs": (("color_manager_ocio", "config"), ("color_manager_ocio", "color_space_linear")),
    "filmFit": (("persp_camera", "screen_window_min"), ("persp_camera", "screen_window_max"), ("persp_camera", "fov")),
    "focalLength": (("persp_camera", "fov"),),
    "horizontalFilmAperture": (("persp_camera", "fov"),),
    "nearClipPlane": (("persp_camera", "near_clip"), ("ortho_camera", "near_clip")),
    "farClipPlane": (("persp_camera", "far_clip"), ("ortho_camera", "far_clip")),
    "motionBlurShutter": (
        ("persp_camera", "shutter_start"),
        ("persp_camera", "shutter_end"),
        ("persp_camera", "motion_start"),
        ("persp_camera", "motion_end"),
    ),
    "areaLight": (("quad_light", "vertices"),),
    "aiAreaLight": (("quad_light", "vertices"),),
    "primaryVisibility": (("polymesh", "visibility"),),
    "castsShadows": (("polymesh", "visibility"),),
    "aiSubdivType": (("polymesh", "subdiv_type"),),
    "aiSubdivIterations": (("polymesh", "subdiv_iterations"),),
    "aiSubdivUvSmoothing": (("polymesh", "subdiv_uv_smoothing"),),
    "osdFvarBoundary": (("polymesh", "subdiv_uv_smoothing"),),
    "aiDispHeight": (("polymesh", "disp_height"),),
    "aiDispZeroValue": (("polymesh", "disp_zero_value"),),
    "aiDispAutobump": (("polymesh", "disp_autobump"),),
    "aiDisplacementAutoBump": (("polymesh", "disp_autobump"),),
    "aiDisplacementZeroValue": (("polymesh", "disp_zero_value"),),
    "fileTextureName": (("image", "filename"), ("image", "ignore_missing_textures")),
    "defaultColor": (("image", "missing_texture_color"), ("uv_transform", "wrap_frame_color")),
    "outUV": (("uv_transform", "passthrough"),),
    "colorEntryList": (("ramp_rgb", "position"), ("ramp_rgb", "color"), ("ramp_float", "position"), ("ramp_float", "value")),
    "camera": (("options", "camera"),),
    "width": (("options", "xres"),),
    "height": (("options", "yres"),),
    "currentTime": (("options", "frame"),),
}


def _collect_docstring_ids(tree: ast.AST) -> set[int]:
    """Return AST node ids of module/class/function docstrings so comments/docs are not counted."""
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_ids.add(id(node.body[0].value))
    return doc_ids


def _extract_test_tokens(path: Path) -> tuple[set[str], set[str], set[tuple[str, str]]]:
    """Extract (arnold_node_types, candidate_attr_tokens, scoped_node_attrs) from a test file."""
    text = path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(text, filename=str(path))
    doc_ids = _collect_docstring_ids(tree)

    arnold_nodes: set[str] = set()
    tokens: set[str] = set()
    scoped_attrs: set[tuple[str, str]] = set()

    def _record_str(value: str) -> None:
        if value in MAYA_TO_ARNOLD_NODES:
            arnold_nodes.update(MAYA_TO_ARNOLD_NODES[value])
        if _IDENT_RE.match(value):
            tokens.add(value)
        # Extract ".attr" or "node.attr" segments from plug strings / f-strings
        for m in re.finditer(r"\.([A-Za-z_][A-Za-z0-9_]*)", value):
            attr = m.group(1)
            if attr.lower() not in _FILE_EXT_NOISE:
                tokens.add(attr)
                # Strip single-channel Maya suffixes like colorOffsetB -> colorOffset
                if len(attr) > 2 and attr[-1] in "RGBAXYZ" and attr[-2].islower():
                    tokens.add(attr[:-1])

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in doc_ids:
                continue
            _record_str(node.value)
        elif isinstance(node, ast.Call):
            # Helper calls like s.node("aiRange", outputMin=0.2, outputMax=0.8) scope kwargs
            # strictly to that Maya node type so shared names like contrastPivot do not bleed.
            if (
                node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and node.args[0].value in MAYA_TO_ARNOLD_NODES
                and node.keywords
            ):
                for anode in MAYA_TO_ARNOLD_NODES[node.args[0].value]:
                    for kw in node.keywords:
                        if kw.arg:
                            scoped_attrs.add((anode, kw.arg))
            if isinstance(node.func, ast.Attribute):
                cmd = node.func.attr
                if cmd in _MAYA_CMD_TO_ARNOLD:
                    arnold_nodes.update(_MAYA_CMD_TO_ARNOLD[cmd])
                if cmd in _KICK_TOKEN_HINTS:
                    tokens.add(cmd)
                # Keyword args on light/camera creation calls (e.g. directionalLight(intensity=1.0))
                if cmd in _MAYA_CMD_TO_ARNOLD:
                    for kw in node.keywords:
                        if kw.arg:
                            tokens.add(kw.arg)
                            if kw.arg == "penumbra":
                                tokens.add("penumbraAngle")
    return arnold_nodes, tokens, scoped_attrs


def scan_kick_verified(
    tests_dir: Path | None = None,
    *,
    exclude: Iterable[str] = (),
    silica_table: dict[str, NodeTranslation] | None = None,
) -> dict[tuple[str, str], list[str]]:
    """Scan ``verify_*.py`` and ``calibrate_*.py`` for kick-compared attributes.

    Returns ``{(arnold_node, arnold_param_lower): sorted_list_of_test_filenames}``.
    ``exclude`` accepts filenames (``verify_cycles_diffuse_roughness.py``) or stems.
    """
    tdir = Path(tests_dir) if tests_dir is not None else TESTS_DIR
    table = silica_table if silica_table is not None else extract_silica_table()
    excluded = {Path(e).name for e in exclude} | {Path(e).stem for e in exclude}

    # Build lookup: arnold_node -> {token_lower: set(arnold_param_lower)}
    token_to_params: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for anode, entry in table.items():
        for aparam in entry.translated:
            token_to_params[anode][aparam].add(aparam)
            for ma in entry.maya_attrs.get(aparam, ()):
                token_to_params[anode][ma.lower()].add(aparam)
                token_to_params[anode][camel_to_snake(ma)].add(aparam)
        # Also include irregular Maya names whose target is translated on this node
        for (ir_node, ir_maya), ir_target in IRREGULAR_ATTR_MAP.items():
            if ir_node != anode:
                continue
            targets = ir_target if isinstance(ir_target, tuple) else (ir_target,)
            for t in targets:
                tl = t.lower()
                if tl in entry.translated:
                    token_to_params[anode][ir_maya.lower()].add(tl)

    candidates = sorted(list(tdir.glob("verify_*.py")) + list(tdir.glob("calibrate_*.py")))
    verified: dict[tuple[str, str], set[str]] = defaultdict(set)

    for path in candidates:
        if path.name in excluded or path.stem in excluded:
            continue
        raw = path.read_text(encoding="utf-8", errors="replace")
        if not any(marker in raw for marker in _KICK_MARKERS):
            continue

        scan_paths = [path]
        # verify_cycles_golden.py delegates its kick-compared scene construction to golden_scenes.py.
        if path.name == "verify_cycles_golden.py":
            golden = tdir / "golden_scenes.py"
            if golden.is_file() and golden.name not in excluded and golden.stem not in excluded:
                scan_paths.append(golden)

        file_nodes: set[str] = set()
        file_tokens: set[str] = set()
        file_scoped: set[tuple[str, str]] = set()
        for sp in scan_paths:
            nodes, toks, scoped = _extract_test_tokens(sp)
            file_nodes.update(nodes)
            file_tokens.update(toks)
            file_scoped.update(scoped)

        # Direct token hints (commands/features whose Maya API name differs from Arnold's param)
        for tok in file_tokens:
            for anode, aparam in _KICK_TOKEN_HINTS.get(tok, ()):
                if anode in table and aparam.lower() in table[anode].translated:
                    verified[(anode, aparam.lower())].add(path.name)

        # Node-scoped keyword argument matches (e.g. s.node("aiRange", outputMin=0.2))
        for anode, attr in file_scoped:
            lookup = token_to_params.get(anode)
            if not lookup:
                continue
            for key in (attr.lower(), camel_to_snake(attr)):
                for aparam in lookup.get(key, ()):
                    verified[(anode, aparam)].add(path.name)

        # Per-node attribute matches (scoped to Arnold node types actually exercised by this test)
        tokens_lower = {t.lower() for t in file_tokens}
        tokens_snake = {camel_to_snake(t) for t in file_tokens}
        all_keys = tokens_lower | tokens_snake

        for anode in file_nodes:
            lookup = token_to_params.get(anode)
            if not lookup:
                continue
            for key in all_keys:
                for aparam in lookup.get(key, ()):
                    verified[(anode, aparam)].add(path.name)

    return {pair: sorted(tests) for pair, tests in sorted(verified.items())}


# ---------------------------------------------------------------------------
# Usage matrix aggregation, ranking and reporting
# ---------------------------------------------------------------------------

def build_usage_matrix(
    ass_paths: Iterable[str | Path],
    *,
    tests_dir: Path | None = None,
    exclude_verify: Iterable[str] = (),
    silica_table: dict[str, NodeTranslation] | None = None,
) -> dict:
    """Analyze ASS files against Moldavite's translator table and kick-verified tests."""
    paths = [Path(p) for p in ass_paths]
    table = silica_table if silica_table is not None else extract_silica_table()
    verified = scan_kick_verified(tests_dir=tests_dir, exclude=exclude_verify, silica_table=table)

    node_scenes: dict[str, set[str]] = defaultdict(set)
    node_counts: Counter = Counter()
    # (node_type, param_lower) -> canonical display spelling from ASS
    param_display: dict[tuple[str, str], str] = {}
    param_scenes: dict[tuple[str, str], set[str]] = defaultdict(set)
    param_counts: Counter = Counter()
    # node_type -> Counter(param_display) for summarizing top params on untranslated nodes
    node_top_params: dict[str, Counter] = defaultdict(Counter)

    scene_names: list[str] = []
    for path in paths:
        usage = parse_ass_usage_file(path)
        scene_name = path.stem
        scene_names.append(scene_name)
        for ntype, cnt in usage.node_counts.items():
            node_counts[ntype] += cnt
            node_scenes[ntype].add(scene_name)
        for (ntype, param), cnt in usage.param_counts.items():
            key = (ntype, param.lower())
            param_display.setdefault(key, param)
            param_counts[key] += cnt
            param_scenes[key].add(scene_name)
            node_top_params[ntype][param] += cnt

    # (a) Arnold node types with no Moldavite translator (excluding pipeline driver/filter plumbing)
    untranslated_nodes = []
    not_applicable_nodes = []
    for ntype, cnt in node_counts.items():
        if ntype in table:
            continue
        top_p = [p for p, _ in node_top_params[ntype].most_common(6)]
        row = {
            "node_type": ntype,
            "category": node_category(ntype),
            "scenes": len(node_scenes[ntype]),
            "nodes": cnt,
            "scene_names": sorted(node_scenes[ntype]),
            "top_params": top_p,
        }
        if is_not_applicable_node(ntype):
            not_applicable_nodes.append(row)
        else:
            untranslated_nodes.append(row)
    untranslated_nodes.sort(key=lambda r: (-r["scenes"], -r["nodes"], r["node_type"]))
    not_applicable_nodes.sort(key=lambda r: (-r["scenes"], -r["nodes"], r["node_type"]))

    # (b) Parameters Moldavite ignores (warned vs silent), noise-only by design, and (c) Mapped params without kick test
    ignored_params = []
    noise_only_params = []
    unverified_mapped_params = []
    verified_mapped_params = []

    for (ntype, plower), cnt in param_counts.items():
        entry = table.get(ntype)
        if entry is None:
            continue  # Node itself is untranslated (covered in list a)
        display = param_display[(ntype, plower)]
        sc = len(param_scenes[(ntype, plower)])
        snames = sorted(param_scenes[(ntype, plower)])

        if plower in entry.translated:
            tests = verified.get((ntype, plower), [])
            item = {
                "node_type": ntype,
                "param": display,
                "category": node_category(ntype),
                "scenes": sc,
                "nodes": cnt,
                "scene_names": snames,
                "maya_attrs": sorted(entry.maya_attrs.get(plower, ())),
                "sources": sorted(entry.translated[plower]),
            }
            if tests:
                item["tests"] = tests
                verified_mapped_params.append(item)
            else:
                unverified_mapped_params.append(item)
        elif is_noise_only_param(ntype, plower):
            noise_only_params.append({
                "node_type": ntype,
                "param": display,
                "handling": "noise-only, by design",
                "category": node_category(ntype),
                "scenes": sc,
                "nodes": cnt,
                "scene_names": snames,
            })
        else:
            warn_sources = sorted(entry.warned_ignored.get(plower, ()))
            handling = "warned" if warn_sources else "silent"
            ignored_params.append({
                "node_type": ntype,
                "param": display,
                "handling": handling,
                "warning_sources": warn_sources,
                "category": node_category(ntype),
                "scenes": sc,
                "nodes": cnt,
                "scene_names": snames,
            })

    ignored_params.sort(key=lambda r: (-r["scenes"], -r["nodes"], r["node_type"], r["param"]))
    noise_only_params.sort(key=lambda r: (-r["scenes"], -r["nodes"], r["node_type"], r["param"]))
    unverified_mapped_params.sort(key=lambda r: (-r["scenes"], -r["nodes"], r["node_type"], r["param"]))
    verified_mapped_params.sort(key=lambda r: (-r["scenes"], -r["nodes"], r["node_type"], r["param"]))

    warned_count = sum(1 for r in ignored_params if r["handling"] == "warned")
    silent_count = len(ignored_params) - warned_count

    return {
        "scenes": scene_names,
        "ass_files": [str(p) for p in paths],
        "exclude_verify": sorted(exclude_verify),
        "summary": {
            "scene_count": len(scene_names),
            "total_nodes": sum(node_counts.values()),
            "unique_node_types": len(node_counts),
            "untranslated_node_types": len(untranslated_nodes),
            "not_applicable_node_types": len(not_applicable_nodes),
            "ignored_params": len(ignored_params),
            "ignored_params_warned": warned_count,
            "ignored_params_silent": silent_count,
            "noise_only_params": len(noise_only_params),
            "unverified_mapped_params": len(unverified_mapped_params),
            "verified_mapped_params": len(verified_mapped_params),
        },
        "untranslated_nodes": untranslated_nodes,
        "not_applicable_nodes": not_applicable_nodes,
        "ignored_params": ignored_params,
        "noise_only_params": noise_only_params,
        "unverified_mapped_params": unverified_mapped_params,
        "verified_mapped_params": verified_mapped_params,
        "silica_table": silica_table_to_dict(table),
    }


def format_markdown(report: dict) -> str:
    """Render the usage matrix report as Markdown."""
    s = report["summary"]
    lines = [
        "# Arnold vs Moldavite Usage Matrix",
        "",
        f"- **Scenes ({s['scene_count']}):** {', '.join(f'`{name}`' for name in report['scenes'])}",
        f"- **Total Arnold nodes parsed:** {s['total_nodes']} ({s['unique_node_types']} node types)",
        f"- **(a) Untranslated Arnold node types:** {s['untranslated_node_types']}",
        f"- **Not applicable (pipeline output/filter) node types:** {s.get('not_applicable_node_types', 0)}",
        (
            f"- **(b) Ignored parameters on translated nodes:** {s['ignored_params']} "
            f"({s['ignored_params_warned']} warned, {s['ignored_params_silent']} silent)"
        ),
        f"- **Noise-only, by design parameters (silently ignored):** {s.get('noise_only_params', 0)}",
        f"- **(c) Mapped parameters with no kick test:** {s['unverified_mapped_params']}",
        f"- **Mapped parameters with kick test coverage:** {s['verified_mapped_params']}",
        "",
        "Lists are ranked by number of scenes (descending), then by total node count (descending).",
        "",
        "## (a) Arnold Node Types With No Moldavite Translator",
        "",
    ]

    if report["untranslated_nodes"]:
        lines.extend([
            "| # | Arnold Node Type | Category | Scenes | Nodes | Top Params | Scenes List |",
            "|---:|---|---|---:|---:|---|---|",
        ])
        for i, row in enumerate(report["untranslated_nodes"], 1):
            top_p = ", ".join(f"`{p}`" for p in row["top_params"]) or "—"
            sc_list = ", ".join(row["scene_names"])
            lines.append(
                f"| {i} | `{row['node_type']}` | {row['category']} | {row['scenes']} | {row['nodes']} "
                f"| {top_p} | {sc_list} |"
            )
    else:
        lines.append("_None._")

    if report.get("not_applicable_nodes"):
        lines.extend([
            "",
            "## Not Applicable (Pipeline Output / Filter) Node Types",
            "",
            "| # | Arnold Node Type | Category | Scenes | Nodes | Top Params | Scenes List |",
            "|---:|---|---|---:|---:|---|---|",
        ])
        for i, row in enumerate(report["not_applicable_nodes"], 1):
            top_p = ", ".join(f"`{p}`" for p in row["top_params"]) or "—"
            sc_list = ", ".join(row["scene_names"])
            lines.append(
                f"| {i} | `{row['node_type']}` | {row['category']} | {row['scenes']} | {row['nodes']} "
                f"| {top_p} | {sc_list} |"
            )

    lines.extend([
        "",
        "## (b) Parameters Moldavite Ignores (Warned vs Silent)",
        "",
    ])
    if report["ignored_params"]:
        lines.extend([
            "| # | Arnold Parameter | Handling | Category | Scenes | Nodes | Warning Source |",
            "|---:|---|---|---|---:|---:|---|",
        ])
        for i, row in enumerate(report["ignored_params"], 1):
            wsrc = ", ".join(f"`{w}`" for w in row["warning_sources"]) or "—"
            lines.append(
                f"| {i} | `{row['node_type']}.{row['param']}` | {row['handling']} | {row['category']} "
                f"| {row['scenes']} | {row['nodes']} | {wsrc} |"
            )
    else:
        lines.append("_None._")

    if report.get("noise_only_params"):
        lines.extend([
            "",
            "## Noise-Only, By Design Parameters",
            "",
            "| # | Arnold Parameter | Handling | Category | Scenes | Nodes |",
            "|---:|---|---|---|---:|---:|",
        ])
        for i, row in enumerate(report["noise_only_params"], 1):
            lines.append(
                f"| {i} | `{row['node_type']}.{row['param']}` | {row['handling']} | {row['category']} "
                f"| {row['scenes']} | {row['nodes']} |"
            )

    lines.extend([
        "",
        "## (c) Mapped Parameters Without Kick Verification",
        "",
    ])
    if report["unverified_mapped_params"]:
        lines.extend([
            "| # | Arnold Parameter | Category | Scenes | Nodes | Maya Attr(s) | Translator Source |",
            "|---:|---|---|---:|---:|---|---|",
        ])
        for i, row in enumerate(report["unverified_mapped_params"], 1):
            mattrs = ", ".join(f"`{a}`" for a in row["maya_attrs"]) or "—"
            srcs = ", ".join(f"`{src}`" for src in row["sources"])
            lines.append(
                f"| {i} | `{row['node_type']}.{row['param']}` | {row['category']} | {row['scenes']} "
                f"| {row['nodes']} | {mattrs} | {srcs} |"
            )
    else:
        lines.append("_None._")

    lines.extend([
        "",
        "## Verified Mapped Parameters Observed in Corpus",
        "",
    ])
    if report["verified_mapped_params"]:
        lines.extend([
            "| # | Arnold Parameter | Category | Scenes | Nodes | Kick Tests |",
            "|---:|---|---|---:|---:|---|",
        ])
        for i, row in enumerate(report["verified_mapped_params"], 1):
            tests = ", ".join(f"`{t}`" for t in row["tests"][:4])
            if len(row["tests"]) > 4:
                tests += f" (+{len(row['tests']) - 4} more)"
            lines.append(
                f"| {i} | `{row['node_type']}.{row['param']}` | {row['category']} | {row['scenes']} "
                f"| {row['nodes']} | {tests} |"
            )
    else:
        lines.append("_None._")
    lines.append("")
    return "\n".join(lines)


def write_usage_matrix(
    out_dir: str | Path,
    ass_paths: Iterable[str | Path],
    *,
    tests_dir: Path | None = None,
    exclude_verify: Iterable[str] = (),
) -> dict:
    """Corpus-runner entry point: compute and write ``usage_matrix.json`` and ``usage_matrix.md``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = build_usage_matrix(ass_paths, tests_dir=tests_dir, exclude_verify=exclude_verify)
    write_json(out / "usage_matrix.json", report)
    atomic_text(out / "usage_matrix.md", format_markdown(report))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare Arnold ASS scene usage against Moldavite's translators and kick tests."
    )
    parser.add_argument("out_dir", help="Output directory for usage_matrix.md and usage_matrix.json")
    parser.add_argument("ass_files", nargs="+", help="One or more Arnold .ass files to analyze")
    parser.add_argument(
        "--tests-dir",
        default=None,
        help="Directory holding verify_*.py / calibrate_*.py (defaults to tests)",
    )
    parser.add_argument(
        "--exclude-verify",
        action="append",
        default=[],
        help="Exclude a verify/calibrate filename from the kick-verified scan (repeatable)",
    )
    args = parser.parse_args(argv)
    report = write_usage_matrix(
        args.out_dir,
        args.ass_files,
        tests_dir=Path(args.tests_dir) if args.tests_dir else None,
        exclude_verify=args.exclude_verify,
    )
    s = report["summary"]
    print(
        f"usage_matrix: {s['scene_count']} scene(s), {s['total_nodes']} nodes "
        f"({s['unique_node_types']} types) -> "
        f"(a) {s['untranslated_node_types']} untranslated nodes, "
        f"(b) {s['ignored_params']} ignored params ({s['ignored_params_warned']} warned, "
        f"{s['ignored_params_silent']} silent), "
        f"(c) {s['unverified_mapped_params']} unverified mapped params "
        f"({s['verified_mapped_params']} verified)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
