"""Maya lights -> UsdLux, with Arnold (MtoA) light semantics, for the Cycles (hdCycles) path.

MayaUSD's own light export loses most of what a Maya user sets up for Arnold: area lights come out
as 1x1 instead of Maya's 2x2 quad, aiExposure / aiNormalize / aiRadius / aiAngle are dropped, and
aiSkyDomeLight / aiAreaLight are not exported at all. Users light Maya scenes for Arnold, so this
module reproduces what MtoA hands to Arnold and writes it as UsdLux:

1. ``arnold_light(kind, attrs)`` - the Arnold node MtoA writes for a Maya light. Checked against
   ``arnoldExportAss`` output (MtoA, Maya 2027): area lights are a +-1 quad times the transform,
   spot cone_angle = coneAngle + 2 * max(penumbra, 0), penumbra_angle = |penumbra|,
   cosine_power = dropoff and decayRate is ignored (Arnold lights are always inverse square).
2. ``usdlux_from_arnold(node)`` - the UsdLux prim with the same meaning (the inverse of what
   Arnold's own USD reader, arnold-usd, does: cone angle halved, width/height from the quad).
3. Maya-facing helpers read the scene and author the prims. A Moldavite HDRI ambientLight uses
   the Arnold skydome mapping. Plain Maya ambient lights are skipped.

tests/calibrate_cycles_lights.py renders the same scenes with Arnold and hdCycles and checks the
result per light type; ``HDCYCLES_CORRECTIONS`` holds any factor that calibration showed is needed
where hdCycles does not follow UsdLux.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

# Arnold semantics live in arnold_lights. Keep these names importable here.
from arnold_lights import (  # noqa: F401
    IGNORED, MESH_LIGHTS, NOT_YET, PHYSICAL_SKY_ATTRS, SUPPORTED, ArnoldLight, _get, arnold_light,
    blackbody_in_space, blackbody_rec709, cone_falloff_power, light_group_name, physical_sky_params,
    read_light_attrs, read_physical_sky_attrs, rec709_to_rendering_space, temperature_color, temperature_scale,
)

_temperature_scale = temperature_scale
_cone_falloff_power = cone_falloff_power

# Multipliers on the UsdLux intensity where hdCycles was measured to differ from Arnold for the
# same UsdLux values. Filled from tests/calibrate_cycles_lights.py; 1.0 = no correction.
HDCYCLES_CORRECTIONS: dict[str, float] = {}

# Photometric lights have a separate translation below.
USD_LIGHT_TYPES = SUPPORTED + ("aiPhotometricLight",)
CAMERA_VISIBILITY_ATTR = "visibleInPrimaryRay"
TRANSMISSION_VISIBILITY_PRIMVAR = "cycles:use_transmission"
IES_FILE_INPUT = "shaping:ies:file"
TEXTURE_COLORSPACE_PRIMVAR = "cycles:texture:colorspace"
FILTER_COUNT_PRIMVAR = "cycles:silica:filter:count"
FILTER_PRIMVAR_PREFIX = "cycles:silica:filter"  # + index: a USD name component cannot start with a digit
# hdCycles passes raw candela through unnormalized UsdLux IES shaping. Arnold uses the
# photopic conversion, 683 lm/W, for radiometric intensity in the same scene units.
PHOTOPIC_LUMENS_PER_WATT = 683.0
_ASSET_INPUTS = {"texture:file", IES_FILE_INPUT}
# Light sample counts (aiSamples, aiVolumeSamples, aiSamplingMode) are silently ignored on
# purpose (noise-only, by design; tracked as noise_only in usage_matrix.py).
_UNSUPPORTED_CONTROLS = (
    ("aiShadowDensity", 1.0), ("aiShadowColor", (0.0, 0.0, 0.0)),
    ("aiIndirect", 1.0), ("aiSss", 1.0), ("aiVolume", 1.0),
    ("aiCastVolumetricShadows", True),
    ("aiMaxBounces", 999),
    ("aiAovIndirect", False), ("aiPortalMode", 1),
)
# Arnold light types that expose a transmission weight and their MtoA/kick defaults.
_TRANSMISSION_DEFAULTS: dict[str, float] = {
    "skydome_light": 1.0,
    "quad_light": 0.0,
    "disk_light": 0.0,
    "cylinder_light": 0.0,
    "point_light": 0.0,
}
# MtoA/kick defaults for aiResolution (only affects rendering when a light texture is connected).
_RESOLUTION_DEFAULTS: dict[str, int] = {
    "skydome_light": 1000,
    "quad_light": 512,
}
_DECAY_LIGHT_NODES = frozenset(("point_light", "spot_light", "quad_light", "disk_light", "cylinder_light"))
_GOBO_WRAP_MODES = frozenset(("clamp", "periodic", "black", "mirror"))
_GOBO_FILTER_MODE_ENUM = {0: "blend", 1: "replace", 2: "add", 3: "sub", 4: "mix"}
_GOBO_WRAP_ENUM = {0: "periodic", 1: "black", 2: "clamp", 3: "mirror"}
_BARNDOOR_DEFAULTS = (
    ("top_left", ("barndoorTopLeft", "barndoor_top_left", "topLeft"), 0.0),
    ("top_right", ("barndoorTopRight", "barndoor_top_right", "topRight"), 0.0),
    ("top_edge", ("barndoorTopEdge", "barndoor_top_edge", "topEdge"), 0.0),
    ("right_top", ("barndoorRightTop", "barndoor_right_top", "rightTop"), 1.0),
    ("right_bottom", ("barndoorRightBottom", "barndoor_right_bottom", "rightBottom"), 1.0),
    ("right_edge", ("barndoorRightEdge", "barndoor_right_edge", "rightEdge"), 0.0),
    ("bottom_left", ("barndoorBottomLeft", "barndoor_bottom_left", "bottomLeft"), 1.0),
    ("bottom_right", ("barndoorBottomRight", "barndoor_bottom_right", "bottomRight"), 1.0),
    ("bottom_edge", ("barndoorBottomEdge", "barndoor_bottom_edge", "bottomEdge"), 0.0),
    ("left_top", ("barndoorLeftTop", "barndoor_left_top", "leftTop"), 0.0),
    ("left_bottom", ("barndoorLeftBottom", "barndoor_left_bottom", "leftBottom"), 0.0),
    ("left_edge", ("barndoorLeftEdge", "barndoor_left_edge", "leftEdge"), 0.0),
)


@dataclass
class UsdLight:
    usd_type: str                  # RectLight, DiskLight, CylinderLight, SphereLight, DistantLight, DomeLight
    inputs: dict                   # UsdLux inputs without the "inputs:" prefix
    attrs: dict = field(default_factory=dict)        # plain attributes, e.g. treatAsPoint
    api_schemas: list = field(default_factory=list)  # e.g. ShapingAPI
    primvars: dict = field(default_factory=dict)     # constant primvars for hdCycles extensions
    warnings: list = field(default_factory=list)
    strip_scale: bool = False      # write the transform without scale (Arnold ignores it for this light)


def _hdcycles_warnings(light: ArnoldLight) -> list:
    """What hdCycles cannot reproduce from the Arnold parameters."""
    p = light.params
    warnings = []
    if p.get("diffuse", 1.0) != 1.0:
        warnings.append("diffuse contribution is not adjustable in hdCycles; rendered at 1")
    if p.get("specular", 1.0) != 1.0:
        warnings.append("specular contribution is not adjustable in hdCycles; rendered at 1")
    if p.get("spread", 1.0) != 1.0:
        warnings.append("aiSpread is not supported by hdCycles; rendered with spread 1")
    if p.get("soft_edge", 0.0) != 0.0 or p.get("roundness", 0.0) != 0.0:
        warnings.append("aiSoftEdge / aiRoundness are not supported; rendered as a hard quad")
    if p.get("lens_radius", 0.0) != 0.0 or p.get("aspect_ratio", 1.0) != 1.0:
        warnings.append("aiLensRadius / aiAspectRatio are not supported; rendered as a round point spot")
    if light.node == "skydome_light" and p.get("normalize", True) is False:
        warnings.append("skydome normalize=False is not supported by hdCycles; dome stays normalized")
    if p.get("texture") and light.node != "skydome_light":
        warnings.append("light textures are only translated for dome lights; this texture is ignored")
    return warnings


def usdlux_from_arnold(light: ArnoldLight) -> UsdLight:
    """UsdLux prim with the same meaning as the Arnold light (inverse of arnold-usd's reader)."""
    p = light.params
    inputs = {"color": p["color"], "intensity": p["intensity"], "exposure": p.get("exposure", 0.0),
              "shadow:enable": p["cast_shadows"]}
    if "color_temperature" in p:
        inputs["enableColorTemperature"] = True
        inputs["colorTemperature"] = p["color_temperature"]
        inputs["intensity"] = inputs["intensity"] * temperature_scale(p["color_temperature"], p.get("rendering_space"))
    warnings = list(light.warnings) + _hdcycles_warnings(light)
    attrs: dict = {}
    primvars: dict = {}
    schemas = ["ShadowAPI"]
    node = light.node

    if node == "quad_light":
        (x0, y0), (x1, y1) = p["vertices"]
        usd_type = "RectLight"
        inputs.update(width=x1 - x0, height=y1 - y0, normalize=p["normalize"])
    elif node == "disk_light":
        usd_type = "DiskLight"
        inputs.update(radius=p["radius"], normalize=p["normalize"])
    elif node == "cylinder_light":
        usd_type = "CylinderLight"
        inputs.update(radius=p["radius"], length=2.0, normalize=p["normalize"])
    elif node in ("point_light", "spot_light"):
        usd_type = "SphereLight"
        inputs.update(radius=p["radius"], normalize=p["normalize"])
        attrs["treatAsPoint"] = p["radius"] == 0.0
        if p["normalize"] and p["radius"] > 0.0:
            # Arnold keeps a normalized sphere as bright as the point light of the same intensity
            # (divides by the projected area pi r^2); UsdLux divides by the surface area 4 pi r^2.
            inputs["intensity"] = inputs["intensity"] * 4.0
        if node == "spot_light":
            schemas.append("ShapingAPI")
            half = 0.5 * p["cone_angle"]
            inputs["shaping:cone:angle"] = half
            inputs["shaping:cone:softness"] = min(1.0, p["penumbra_angle"] / half) if half > 0 else 0.0
            if p["cosine_power"] > 0.0:
                inputs["shaping:focus"] = cone_falloff_power(p["cosine_power"], half)
                # Exact Arnold falloff for the patched hdCycles (custom inputs do not reach Hydra).
                primvars["cycles:shaping:conePower"] = p["cosine_power"]
    elif node == "distant_light":
        usd_type = "DistantLight"
        inputs.update(angle=p["angle"], normalize=p["normalize"])
    elif node == "skydome_light":
        usd_type = "DomeLight"
        if p.get("texture"):
            inputs["texture:file"] = p["texture"]
            inputs["texture:format"] = "latlong"
            if p.get("texture_colorspace"):
                primvars[TEXTURE_COLORSPACE_PRIMVAR] = p["texture_colorspace"]
    else:
        raise ValueError(f"unsupported Arnold light {node}")

    correction = HDCYCLES_CORRECTIONS.get(node, 1.0)
    if correction != 1.0:
        inputs["intensity"] = inputs["intensity"] * correction
    # Arnold ignores the transform scale of point and spot lights (radius and cone stay as set;
    # measured: a point light scaled 2x keeps its radius, a spot scaled (1, 3, 1) keeps a round
    # cone). hdCycles would scale both, so these lights get a scale-free transform.
    strip = node in ("point_light", "spot_light")
    return UsdLight(usd_type, inputs, attrs, schemas, primvars, warnings, strip)


def camera_visibility(kind: str, attrs: dict, enabled: bool = True) -> tuple[bool, str | None]:
    """Apply the master camera switch and Arnold's defaults: 1 for domes, 0 for other lights."""
    if is_silica_dome(kind, attrs):
        plug, default = "cameraVisibility", 1.0
    elif kind == "aiSkyDomeLight":
        plug, default = "camera", 1.0
    else:
        plug, default = "aiCamera", 0.0
    weight = float(_get(attrs, plug, default))
    warning = None
    if 0.0 < weight < 1.0:
        warning = f"{plug}={weight:g} is fractional. Cycles uses on/off camera visibility"
    return enabled and weight > 0.0, warning


def transmission_visibility(arnold_node: str | None, attrs: dict) -> tuple[bool | None, str | None]:
    """Check Arnold's transmission/aiTransmission weight without mapping it to cycles:use_transmission.

    Cycles' light transmission visibility removes the light from every point reached through glass
    (darkening refractive objects relative to kick). Keep cycles:use_transmission unauthored by
    default (still available in hdCycles for explicit use) and warn only for a non-default weight
    other than 1.
    """
    plug = "transmission" if ("transmission" in attrs and attrs["transmission"] is not None) else "aiTransmission"
    if plug not in attrs or attrs[plug] is None:
        return None, None
    weight = float(attrs[plug])
    default = _TRANSMISSION_DEFAULTS.get(arnold_node) if arnold_node is not None else None
    if abs(weight - 1.0) <= 1e-6:
        return None, None
    if default is not None and abs(weight - default) <= 1e-6:
        return None, None
    return None, f"{plug}={weight:g} is unsupported in Cycles. Using 1.0"


def lights_visible_in_camera(cmds) -> bool:
    """The scene's master switch, defaulting to on when Moldavite globals have yet to be created."""
    node, attr = "silicaGlobals", "lightsVisibleInCamera"
    if cmds.objExists(node) and cmds.attributeQuery(attr, node=node, exists=True):
        return bool(cmds.getAttr(f"{node}.{attr}"))
    return True


def _clamp01(value: float) -> float:
    return min(max(float(value), 0.0), 1.0)


def _barndoor_is_open(params: dict) -> bool:
    return all(abs(float(params.get(key, default)) - default) <= 1e-6 for key, _names, default in _BARNDOOR_DEFAULTS)


def _evaluate_light_filters(attrs: dict, *, arnold_node: str | None = None,
                            viewport: bool = False) -> tuple[dict, list[str]]:
    """Translate attached Arnold light filters to hdCycles primvars and precise loss warnings."""
    filters = attrs.get("light_filters")
    raw_plugs = attrs.get("aiFilters") or []
    if not filters:
        if not raw_plugs:
            return {}, []
        suffix = " in the live viewport" if viewport else ""
        return {}, [f"Cycles ignores the attached aiFilters ({', '.join(raw_plugs)}){suffix}"]

    if viewport:
        names = [flt.get("node") or flt.get("plug") or flt.get("kind", "filter") for flt in filters]
        return {}, [f"Cycles ignores the attached aiFilters ({', '.join(names)}) in the live viewport"]

    if arnold_node is None or arnold_node == "mesh_light":
        names = [flt.get("plug") or flt.get("node") or flt.get("kind", "filter") for flt in filters]
        return {}, [f"Cycles ignores the attached aiFilters ({', '.join(names)})"]

    primvars: dict = {}
    warnings: list[str] = []
    unknown_plugs: list[str] = []
    index = 0

    for flt in filters:
        kind = flt.get("kind", "unknown")
        name = flt.get("node") or flt.get("plug") or kind
        params = flt.get("params") or {}

        if kind == "light_decay":
            if arnold_node not in _DECAY_LIGHT_NODES:
                warnings.append(f"aiFilters: aiLightDecay '{name}' is not supported on {arnold_node}; ignored")
                continue
            use_near = bool(params.get("use_near_atten", False))
            use_far = bool(params.get("use_far_atten", False))
            if not use_near and not use_far:
                continue
            prefix = f"{FILTER_PRIMVAR_PREFIX}{index}:"
            primvars[f"{prefix}type"] = "decay"
            primvars[f"{prefix}decay:use_near"] = use_near
            primvars[f"{prefix}decay:near_start"] = max(0.0, float(params.get("near_start", 0.0)))
            primvars[f"{prefix}decay:near_end"] = max(0.0, float(params.get("near_end", 0.0)))
            primvars[f"{prefix}decay:use_far"] = use_far
            primvars[f"{prefix}decay:far_start"] = max(0.0, float(params.get("far_start", 0.0)))
            primvars[f"{prefix}decay:far_end"] = max(0.0, float(params.get("far_end", 0.0)))
            index += 1
        elif kind == "barndoor":
            if arnold_node != "spot_light":
                warnings.append(f"aiFilters: aiBarndoor '{name}' only applies to spot lights; ignored on {arnold_node}")
                continue
            if _barndoor_is_open(params):
                continue
            prefix = f"{FILTER_PRIMVAR_PREFIX}{index}:"
            primvars[f"{prefix}type"] = "barndoor"
            for key, _names, default in _BARNDOOR_DEFAULTS:
                primvars[f"{prefix}barndoor:{key}"] = _clamp01(params.get(key, default))
            index += 1
        elif kind == "gobo":
            if arnold_node != "spot_light":
                warnings.append(f"aiFilters: aiGobo '{name}' only applies to spot lights; ignored on {arnold_node}")
                continue
            mode = str(params.get("filter_mode", "blend") or "blend").strip().lower()
            if mode != "blend":
                warnings.append(
                    f"aiFilters: aiGobo '{name}' filter_mode={mode!r} is not supported in Cycles "
                    "(only 'blend' is supported); filter ignored"
                )
                continue
            warnings.extend(flt.get("warnings") or ())
            density = max(0.0, float(params.get("density", 0.0)))
            if density != 0.0:
                warnings.append(
                    f"aiFilters: aiGobo '{name}' density={density:g} is not supported in Cycles; "
                    "rendered with density=0"
                )
            swrap = str(params.get("swrap", "clamp") or "clamp").strip().lower()
            if swrap not in _GOBO_WRAP_MODES:
                warnings.append(f"aiFilters: aiGobo '{name}' swrap={swrap!r} is unsupported; using 'clamp'")
                swrap = "clamp"
            twrap = str(params.get("twrap", "clamp") or "clamp").strip().lower()
            if twrap not in _GOBO_WRAP_MODES:
                warnings.append(f"aiFilters: aiGobo '{name}' twrap={twrap!r} is unsupported; using 'clamp'")
                twrap = "clamp"
            texture = (params.get("slidemap_texture") or "").strip()
            color = tuple(float(c) for c in params.get("slidemap_color", (1.0, 1.0, 1.0)))
            if not texture and color == (1.0, 1.0, 1.0):
                continue
            offset = params.get("offset", (0.0, 0.0))
            offset_s = float(offset[0]) if len(offset) > 0 else 0.0
            offset_t = float(offset[1]) if len(offset) > 1 else 0.0
            prefix = f"{FILTER_PRIMVAR_PREFIX}{index}:"
            primvars[f"{prefix}type"] = "gobo"
            if texture:
                primvars[f"{prefix}gobo:slidemap"] = texture
                if params.get("slidemap_colorspace"):
                    primvars[f"{prefix}gobo:colorspace"] = str(params["slidemap_colorspace"])
            else:
                primvars[f"{prefix}gobo:color"] = color
            primvars[f"{prefix}gobo:rotate"] = float(params.get("rotate", 0.0))
            primvars[f"{prefix}gobo:offset_s"] = offset_s
            primvars[f"{prefix}gobo:offset_t"] = offset_t
            primvars[f"{prefix}gobo:sscale"] = max(0.0, float(params.get("sscale", 1.0)))
            primvars[f"{prefix}gobo:tscale"] = max(0.0, float(params.get("tscale", 1.0)))
            primvars[f"{prefix}gobo:swrap"] = swrap
            primvars[f"{prefix}gobo:twrap"] = twrap
            primvars[f"{prefix}gobo:density"] = density
            primvars[f"{prefix}gobo:filter_mode"] = mode
            index += 1
        elif kind == "light_blocker":
            warnings.append(f"aiFilters: aiLightBlocker '{name}' is not supported in Cycles; ignored")
        else:
            unknown_plugs.append(flt.get("plug") or name)

    if unknown_plugs:
        warnings.append(f"Cycles ignores the attached aiFilters ({', '.join(unknown_plugs)})")
    if index > 0:
        primvars[FILTER_COUNT_PRIMVAR] = index
    return primvars, warnings


def _control_attr_warnings(attrs: dict, *, arnold_node: str | None = None) -> list[str]:
    warnings = [f"{plug}={attrs[plug]} is unsupported in Cycles. Using {default}"
                for plug, default in _UNSUPPORTED_CONTROLS if _get(attrs, plug, default) != default]
    if bool(attrs.get("texture")):
        res_default = _RESOLUTION_DEFAULTS.get(arnold_node, 1000)
        if _get(attrs, "aiResolution", res_default) != res_default:
            warnings.append(
                f"aiResolution={attrs['aiResolution']} is unsupported in Cycles. Using {res_default}"
            )
    return warnings


def light_control_warnings(attrs: dict, *, arnold_node: str | None = None,
                           viewport: bool = False) -> list[str]:
    warnings = _control_attr_warnings(attrs, arnold_node=arnold_node)
    _use_trans, trans_warning = transmission_visibility(arnold_node, attrs)
    if trans_warning:
        warnings.append(trans_warning)
    _primvars, filter_warnings = _evaluate_light_filters(attrs, arnold_node=arnold_node, viewport=viewport)
    warnings.extend(filter_warnings)
    return warnings


def is_silica_dome(kind: str, attrs: dict) -> bool:
    """Whether read_maya_light found a texture path on a connected file node or a usable legacy
    HDRI path. A file node without a path is treated as a plain ambient light."""
    return kind == "ambientLight" and bool(attrs.get("texture"))


def _skip_reason(kind: str, attrs: dict) -> str:
    if is_silica_dome(kind, attrs):
        return ""
    if kind == "ambientLight" and attrs.get("texture_node"):
        return f"the dome's file node {attrs['texture_node']} has no texture path"
    if kind == "ambientLight" and attrs.get("silicaHdriTexture"):
        return f"dome texture not found: silicaHdriTexture={attrs['silicaHdriTexture']!r}"
    if kind in IGNORED:
        return IGNORED[kind]
    if kind == "aiLightPortal":
        return "hdCycles skips aiLightPortal and uses its own dome light sampling"
    if kind == "aiAreaLight" and attrs.get("aiTranslator") == "cylinder":
        return "hdCycles skips aiAreaLight.aiTranslator='cylinder'"
    if kind == "aiPhotometricLight" and not attrs.get("ies_profile"):
        return attrs.get("ies_warning") or "aiFilename='' has no IES profile"
    if kind not in USD_LIGHT_TYPES:
        return f"{kind} is unsupported in the Cycles light export"
    return ""


def usdlux_for_maya_light(kind: str, attrs: dict, camera_enabled: bool = True, *,
                          viewport: bool = False) -> UsdLight | None:
    """UsdLux description of a Maya light shape supported by hdCycles."""
    if _skip_reason(kind, attrs):
        return None
    arnold_kind = kind
    if is_silica_dome(kind, attrs):
        arnold_kind = "aiSkyDomeLight"
    elif kind == "aiPhotometricLight":
        # Photometric emitters use the same scale-free sphere and size normalization as points.
        arnold_kind = "pointLight"
    arnold = arnold_light(arnold_kind, attrs)
    light = usdlux_from_arnold(arnold)
    if kind == "aiPhotometricLight":
        light.inputs["intensity"] /= PHOTOPIC_LUMENS_PER_WATT
        light.inputs["shaping:ies:normalize"] = False
    visible, warning = camera_visibility(kind, attrs, camera_enabled)
    light.attrs[CAMERA_VISIBILITY_ATTR] = visible
    if warning:
        light.warnings.append(warning)
    use_transmission, trans_warning = transmission_visibility(arnold.node, attrs)
    if use_transmission is not None:
        light.primvars[TRANSMISSION_VISIBILITY_PRIMVAR] = use_transmission
    if trans_warning:
        light.warnings.append(trans_warning)
    filter_primvars, filter_warnings = _evaluate_light_filters(
        attrs, arnold_node=arnold.node, viewport=viewport
    )
    light.primvars.update(filter_primvars)
    light.warnings.extend(_control_attr_warnings(attrs, arnold_node=arnold.node))
    light.warnings.extend(filter_warnings)
    if attrs.get("ies_warning"):
        light.warnings.append(f"{attrs['ies_warning']}. Cycles renders without an IES profile")
    if attrs.get("ies_profile"):
        if "ShapingAPI" not in light.api_schemas:
            light.api_schemas.append("ShapingAPI")
        light.inputs[IES_FILE_INPUT] = attrs["ies_profile"]
    requested = (attrs.get("silicaLightShape") or "").strip().lower()
    if arnold.node in ("quad_light", "disk_light") and requested and requested != "rect":
        shape = {"quad_light": "rect", "disk_light": "disk"}[arnold.node]
        if requested != shape:
            light.warnings.append(f"Cycles ignores silicaLightShape={requested!r} and renders Arnold's {shape} light")
    return light


# ---------------------------------------------------------------------------
# Maya side (needs maya.cmds) and USD side (needs pxr)
# ---------------------------------------------------------------------------

_LINEAR_SPACES = ("raw", "linear", "scene-linear", "acescg", "aces2065", "utility - raw", "data")
_RAW_SPACES = frozenset(("raw", "utility - raw", "data", "non-color"))
_FLOAT_FORMATS = (".exr", ".hdr", ".tx", ".tif", ".tiff")


def dome_texture_colorspace(color_space: str | None, *, ocio_active: bool) -> str | None:
    """Cycles OCIO colour space for a dome file texture, or None when OCIO is inactive or untagged."""
    if not ocio_active:
        return None
    cleaned = (color_space or "").strip()
    if not cleaned:
        return None
    if cleaned.lower() in _RAW_SPACES:
        return "data"
    return cleaned


def _maya_color_context(cmds) -> tuple[bool, str]:
    """Return (ocio_active, rendering_space) for the current Maya session."""
    try:
        import cycles_render

        ocio_path, _warning = cycles_render.resolve_maya_ocio_config(cmds)
        if not ocio_path:
            return False, ""
        _enabled, _config, rendering_space = cycles_render.read_maya_color_management(cmds)
        return True, rendering_space
    except (ImportError, RuntimeError, AttributeError):
        return False, ""


def _maya_ocio_config_path(cmds) -> str:
    try:
        import cycles_render

        ocio_path, _warning = cycles_render.resolve_maya_ocio_config(cmds)
        return str(ocio_path or "")
    except (ImportError, RuntimeError, AttributeError):
        return ""


def _sky_cache_root() -> Path:
    override = os.environ.get("SILICA_TEXTURE_CACHE_DIR")
    return Path(override).expanduser().absolute() if override else Path.home() / "Library/Caches/Silica/textures"


def bake_physical_sky_texture(
    sky_params: dict,
    *,
    ocio_active: bool = False,
    rendering_space: str | None = None,
    ocio_config: str = "",
    cache_dir: Path | None = None,
    oiiotool: str | None = None,
    width: int = 1024,
    height: int = 512,
) -> tuple[str, str | None]:
    """Generate or reuse a cached unit-intensity latlong sky image for an aiPhysicalSky node."""
    import silica_pipeline as pipeline

    params = physical_sky_params(sky_params)
    space = (rendering_space or "").strip() if ocio_active else ""
    cfg = (ocio_config or "").strip() if ocio_active else ""
    key_payload = repr((
        "physical_sky_v1",
        round(params["turbidity"], 6),
        tuple(round(c, 6) for c in params["ground_albedo"]),
        round(params["elevation"], 6),
        round(params["azimuth"], 6),
        tuple(round(c, 6) for c in params["sky_tint"]),
        bool(params["enable_sun"]),
        round(params["sun_size"], 6),
        tuple(round(c, 6) for c in params["sun_tint"]),
        bool(params["use_degrees"]),
        tuple(round(c, 6) for c in params["sun_direction"]),
        tuple(round(c, 6) for c in params["x_axis"]),
        tuple(round(c, 6) for c in params["y_axis"]),
        tuple(round(c, 6) for c in params["z_axis"]),
        space.lower(),
        cfg,
        int(width),
        int(height),
    )).encode("utf-8")
    digest = hashlib.sha256(key_payload).hexdigest()
    tool = pipeline.find_tool("oiiotool") if oiiotool is None else oiiotool
    root = Path(cache_dir) if cache_dir is not None else _sky_cache_root()
    ext = ".exr" if tool else ".pfm"
    target = root / f"physical_sky_{digest}{ext}"
    if not pipeline.complete_file(target):
        target = pipeline.generate_physical_sky_pfm(
            target,
            elevation_deg=params["elevation"],
            azimuth_deg=params["azimuth"],
            turbidity=params["turbidity"],
            width=width,
            height=height,
            oiiotool=tool,
            ground_albedo=params["ground_albedo"],
            intensity=1.0,
            sky_tint=params["sky_tint"],
            enable_sun=params["enable_sun"],
            sun_size=params["sun_size"],
            sun_tint=params["sun_tint"],
            use_degrees=params["use_degrees"],
            sun_direction=params["sun_direction"],
            x_axis=params["x_axis"],
            y_axis=params["y_axis"],
            z_axis=params["z_axis"],
            rendering_space=space,
            ocio_config=cfg,
        )
    return str(target), ("data" if ocio_active else None)


def _texture_info(cmds, file_node: str, *, ocio_active: bool = False, label: str = "dome") -> tuple[str, list, str | None]:
    """Absolute path of a file node's texture, warnings, and OCIO colour space (when OCIO is active)."""
    path = cmds.getAttr(f"{file_node}.fileTextureName") or ""
    warnings = []
    if "<udim>" in path.lower() or "<uvtile>" in path.lower() or int(cmds.getAttr(f"{file_node}.uvTilingMode") or 0):
        warnings.append(f"UDIM / tiled {label} textures are not supported")
    if path and not os.path.isabs(path):
        path = cmds.workspace(expandName=path)
    if path and not os.path.exists(path):
        warnings.append(f"{label} texture not found: {path}")
    raw_space = (cmds.getAttr(f"{file_node}.colorSpace") or "").strip()
    texture_colorspace = dome_texture_colorspace(raw_space, ocio_active=ocio_active)
    space = raw_space.lower()
    ext = os.path.splitext(path)[1].lower()
    if not ocio_active:
        if ext in (".exr", ".hdr") and space and not any(k in space for k in _LINEAR_SPACES):
            warnings.append(f"{label} texture colour space '{space}' is not applied; hdCycles reads {ext} as linear")
        if ext not in _FLOAT_FORMATS and space and "srgb" not in space:
            warnings.append(f"{label} texture colour space '{space}' is not applied; hdCycles reads {ext} as sRGB")
    for attr, default in (("colorGain", (1.0, 1.0, 1.0)), ("colorOffset", (0.0, 0.0, 0.0)), ("exposure", 0.0)):
        if cmds.attributeQuery(attr, node=file_node, exists=True):
            value = cmds.getAttr(f"{file_node}.{attr}")
            value = tuple(value[0]) if isinstance(value, list) else value
            if value != default:
                warnings.append(f"file node {attr} is not applied to the {label} texture")
    return path, warnings, texture_colorspace


def _read_optional_attrs(cmds, shape: str, names) -> dict:
    return {name: cmds.getAttr(f"{shape}.{name}") for name in names
            if cmds.attributeQuery(name, node=shape, exists=True)}


_AI_FILTER_INDEX_RE = re.compile(r"\.aiFilters\[(\d+)\]$")


def _ai_filter_connections(cmds, shape: str) -> list[str]:
    """Connected source plugs on shape.aiFilters in multi-index order."""
    raw = cmds.listConnections(
        f"{shape}.aiFilters", source=True, destination=False, plugs=True, connections=True
    ) or []
    if not raw:
        return []
    if len(raw) % 2 == 0 and all(_AI_FILTER_INDEX_RE.search(str(plug)) for plug in raw[0::2]):
        indexed = []
        for dest, src in zip(raw[0::2], raw[1::2]):
            match = _AI_FILTER_INDEX_RE.search(str(dest))
            indexed.append((int(match.group(1)), str(src)))
        indexed.sort(key=lambda item: item[0])
        return [src for _, src in indexed]
    return list(dict.fromkeys(str(item) for item in raw))


def _unwrap_maya_value(value):
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], tuple):
        return value[0]
    return value


def _read_gobo_rotate(cmds, node: str) -> float:
    """aiGobo.rotate is a multi attribute (Arnold FLOAT[], one value per motion key): its first element."""
    if not cmds.attributeQuery("rotate", node=node, exists=True):
        return 0.0
    try:
        indices = cmds.getAttr(f"{node}.rotate", multiIndices=True) or []
    except TypeError:  # test doubles without multiIndices
        indices = None
    if indices is not None:
        return float(cmds.getAttr(f"{node}.rotate[{indices[0]}]")) if indices else 0.0
    value = _read_filter_attr(cmds, node, ("rotate",), 0.0)
    while isinstance(value, (tuple, list)):
        value = value[0] if value else 0.0
    return float(value)


def _read_filter_attr(cmds, node: str, names, default):
    for name in names:
        if cmds.attributeQuery(name, node=node, exists=True):
            value = _unwrap_maya_value(cmds.getAttr(f"{node}.{name}"))
            return default if value is None else value
    return default


def _read_filter_enum(cmds, node: str, names, default: str, int_map: dict[int, str]) -> str:
    for name in names:
        if cmds.attributeQuery(name, node=node, exists=True):
            plug = f"{node}.{name}"
            value = None
            try:
                value = cmds.getAttr(plug, asString=True)
            except TypeError:
                value = cmds.getAttr(plug)
            if isinstance(value, str):
                cleaned = value.strip().lower()
                return cleaned or default
            if isinstance(value, (int, float)):
                return int_map.get(int(value), default)
    return default


def _read_filter_offset(cmds, node: str) -> tuple[float, float]:
    raw = _read_filter_attr(cmds, node, ("offset",), None)
    if isinstance(raw, (tuple, list)) and len(raw) >= 2:
        return (float(raw[0]), float(raw[1]))
    for x_attr, y_attr in (("offsetX", "offsetY"), ("offsetU", "offsetV")):
        if cmds.attributeQuery(x_attr, node=node, exists=True) or cmds.attributeQuery(y_attr, node=node, exists=True):
            x = float(_read_filter_attr(cmds, node, (x_attr,), 0.0))
            y = float(_read_filter_attr(cmds, node, (y_attr,), 0.0))
            return (x, y)
    return (0.0, 0.0)


def _read_light_filter(cmds, src_plug: str, *, ocio_active: bool = False) -> dict:
    """Read one node connected to a light's aiFilters multi-attribute."""
    node = src_plug.split(".", 1)[0]
    try:
        node_type = cmds.nodeType(node)
    except (RuntimeError, ValueError, TypeError, KeyError):
        node_type = ""

    if node_type == "aiLightDecay":
        params = {
            "use_near_atten": bool(_read_filter_attr(cmds, node, ("useNearAtten", "use_near_atten"), False)),
            "use_far_atten": bool(_read_filter_attr(cmds, node, ("useFarAtten", "use_far_atten"), False)),
            "near_start": max(0.0, float(_read_filter_attr(cmds, node, ("nearStart", "near_start"), 0.0))),
            "near_end": max(0.0, float(_read_filter_attr(cmds, node, ("nearEnd", "near_end"), 0.0))),
            "far_start": max(0.0, float(_read_filter_attr(cmds, node, ("farStart", "far_start"), 0.0))),
            "far_end": max(0.0, float(_read_filter_attr(cmds, node, ("farEnd", "far_end"), 0.0))),
        }
        return {"kind": "light_decay", "node_type": node_type, "node": node, "plug": src_plug,
                "params": params, "warnings": []}

    if node_type == "aiBarndoor":
        params = {
            key: _clamp01(_read_filter_attr(cmds, node, attr_names, default))
            for key, attr_names, default in _BARNDOOR_DEFAULTS
        }
        return {"kind": "barndoor", "node_type": node_type, "node": node, "plug": src_plug,
                "params": params, "warnings": []}

    if node_type == "aiGobo":
        warnings: list[str] = []
        raw_rotate = _read_gobo_rotate(cmds, node)
        params = {
            "rotate": float(raw_rotate),
            "offset": _read_filter_offset(cmds, node),
            "density": max(0.0, float(_read_filter_attr(cmds, node, ("density",), 0.0))),
            "filter_mode": _read_filter_enum(
                cmds, node, ("filterMode", "filter_mode"), "blend", _GOBO_FILTER_MODE_ENUM
            ),
            "swrap": _read_filter_enum(cmds, node, ("swrap", "sWrap"), "clamp", _GOBO_WRAP_ENUM),
            "twrap": _read_filter_enum(cmds, node, ("twrap", "tWrap"), "clamp", _GOBO_WRAP_ENUM),
            "sscale": max(0.0, float(_read_filter_attr(cmds, node, ("sscale", "sScale"), 1.0))),
            "tscale": max(0.0, float(_read_filter_attr(cmds, node, ("tscale", "tScale"), 1.0))),
            "slidemap_color": (1.0, 1.0, 1.0),
        }
        drivers = cmds.listConnections(f"{node}.slidemap", source=True, destination=False) or []
        if drivers:
            driver = drivers[0]
            try:
                driver_type = cmds.nodeType(driver)
            except (RuntimeError, ValueError, TypeError, KeyError):
                driver_type = ""
            if driver_type == "file":
                texture, tex_warnings, texture_colorspace = _texture_info(
                    cmds, driver, ocio_active=ocio_active, label="gobo"
                )
                warnings.extend(tex_warnings)
                if texture:
                    params["slidemap_texture"] = texture
                    if texture_colorspace:
                        params["slidemap_colorspace"] = texture_colorspace
                else:
                    warnings.append(f"aiGobo '{node}' file node {driver} has no texture path")
            else:
                warnings.append(
                    f"aiGobo '{node}' slidemap is driven by a {driver_type or 'connected'} node; "
                    "its current colour is used"
                )
                col = _read_filter_attr(cmds, node, ("slidemap",), (1.0, 1.0, 1.0))
                if isinstance(col, (tuple, list)) and len(col) >= 3:
                    params["slidemap_color"] = tuple(float(c) for c in col[:3])
        else:
            col = _read_filter_attr(cmds, node, ("slidemap",), (1.0, 1.0, 1.0))
            if isinstance(col, (tuple, list)) and len(col) >= 3:
                params["slidemap_color"] = tuple(float(c) for c in col[:3])
        return {"kind": "gobo", "node_type": node_type, "node": node, "plug": src_plug,
                "params": params, "warnings": warnings}

    if node_type == "aiLightBlocker":
        return {"kind": "light_blocker", "node_type": node_type, "node": node, "plug": src_plug,
                "params": {}, "warnings": []}

    return {"kind": "unknown", "node_type": node_type, "node": node, "plug": src_plug,
            "params": {}, "warnings": []}


def read_light_controls(cmds, shape: str, *, ocio_active: bool = False) -> dict:
    """Values and connections used for Cycles light loss diagnostics and Arnold light filters."""
    control_names = tuple(plug for plug, _ in _UNSUPPORTED_CONTROLS) + ("transmission", "aiTransmission", "aiResolution")
    values = _read_optional_attrs(cmds, shape, control_names)
    if cmds.attributeQuery("aiFilters", node=shape, exists=True):
        plugs = _ai_filter_connections(cmds, shape)
        values["aiFilters"] = plugs
        if plugs:
            values["light_filters"] = [_read_light_filter(cmds, plug, ocio_active=ocio_active) for plug in plugs]
    return values


def _check_ies(path: str) -> None:
    """Check the LM-63 data that Cycles consumes before handing it to the delegate."""
    lines = Path(path).read_bytes().decode("latin-1").split("\n")
    tilt = next((i for i, line in enumerate(lines) if line.strip().startswith("TILT=")), -1)
    if tilt < 0:
        raise ValueError("missing LM-63 TILT header")
    data = " ".join(lines[tilt + 1:]).replace(",", " ").split()
    if lines[tilt].strip() == "TILT=INCLUDE":
        if len(data) < 2:
            raise ValueError("incomplete TILT data")
        count = int(data[1])
        if count < 1 or len(data) < 2 + 2 * count:
            raise ValueError("incomplete TILT data")
        tilt_values = [float(value) for value in data[:2 + 2 * count]]
        if not all(math.isfinite(value) for value in tilt_values):
            raise ValueError("non-finite TILT data")
        if any(value != 1.0 for value in tilt_values[2 + count:]):
            raise ValueError("Cycles cannot apply embedded TILT multipliers")
        data = data[2 + 2 * count:]
    elif lines[tilt].strip() != "TILT=NONE":
        raise ValueError("Cycles cannot apply an external TILT file")
    if len(data) < 13:
        raise ValueError("incomplete photometric header")
    lamps, vertical, horizontal, kind, units = (int(data[i]) for i in (0, 3, 4, 5, 6))
    if lamps < 1 or vertical < 2 or horizontal < 1 or kind not in (1, 2, 3) or units not in (1, 2):
        raise ValueError("invalid photometric header")
    length = 13 + vertical + horizontal + vertical * horizontal
    if len(data) < length:
        raise ValueError("incomplete angle or candela table")
    values = [float(value) for value in data[:length]]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("non-finite photometric data")
    v = values[13:13 + vertical]
    h = values[13 + vertical:13 + vertical + horizontal]
    angle_bounds = ((v, 0, 180), (h, 0, 360)) if kind == 1 else ((v, -90, 90), (h, -90, 90))
    for angles, lo, hi in angle_bounds:
        if angles[0] < lo or angles[-1] > hi or any(a >= b for a, b in zip(angles, angles[1:])):
            raise ValueError("invalid or non-increasing photometric angles")
    multiplier = values[2] * values[10] * values[11]
    candela = values[13 + vertical + horizontal:]
    if multiplier < 0 or min(candela) < 0 or not math.isfinite(multiplier * max(candela)):
        raise ValueError("invalid candela values")


def _workspace_rule(cmds, rule: str) -> str:
    try:
        found = cmds.workspace(fileRuleEntry=rule)
    except (RuntimeError, ValueError, TypeError):
        return ""
    return found or ""


def _scene_directory(cmds) -> str:
    try:
        scene = cmds.file(query=True, sceneName=True)
    except (RuntimeError, ValueError, TypeError, AttributeError):
        return ""
    return os.path.dirname(scene) if scene else ""


def _search_path_entries(text: str) -> list[str]:
    """Arnold's texture search path: ``;`` separates entries, otherwise ``:``."""
    text = (text or "").strip()
    if not text:
        return []
    chunks = text.split(";") if ";" in text else text.split(":")
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def _texture_search_dirs(cmds) -> list[str]:
    node, attr = "defaultArnoldRenderOptions", "texture_searchpath"
    if not (cmds.objExists(node) and cmds.attributeQuery(attr, node=node, exists=True)):
        return []
    dirs = []
    for entry in _search_path_entries(cmds.getAttr(f"{node}.{attr}") or ""):
        entry = os.path.expanduser(os.path.expandvars(entry))
        if not os.path.isabs(entry):
            entry = cmds.workspace(expandName=entry)
        dirs.append(entry)
    return dirs


def _ies_attrs(cmds, shape: str, kind: str) -> dict:
    plug = {"aiPhotometricLight": "aiFilename", "pointLight": "silicaIesProfile",
            "spotLight": "silicaIesProfile"}.get(kind)
    if not plug:
        return {}
    raw = (_read_optional_attrs(cmds, shape, (plug,)).get(plug) or "").strip()
    if not raw:
        return {"ies_warning": f"{plug}='' has no IES profile"} if kind == "aiPhotometricLight" else {}
    path = os.path.expanduser(os.path.expandvars(raw))
    if os.path.isabs(path):
        candidates = [path]
    else:
        # Workspace location, the IES file rule, sourceImages, the scene folder, then MtoA's
        # texture search path. The first readable profile wins.
        candidates = [cmds.workspace(expandName=path)]
        for rule in ("IES", "sourceImages"):
            root = _workspace_rule(cmds, rule)
            if root:
                candidates.append(cmds.workspace(expandName=os.path.join(root, path)))
        folder = _scene_directory(cmds)
        if folder:
            candidates.append(os.path.join(folder, path))
        candidates.extend(os.path.join(directory, path) for directory in _texture_search_dirs(cmds))
    for candidate in dict.fromkeys(candidates):
        try:
            _check_ies(candidate)
        except FileNotFoundError:
            continue
        except OSError as exc:
            return {"ies_warning": f"{plug}={raw!r} points to an unreadable IES profile at {candidate!r} ({exc.strerror})"}
        except ValueError as exc:
            return {"ies_warning": f"{plug}={raw!r} points to an invalid or unsupported IES profile at {candidate!r} ({exc})"}
        return {"ies_profile": candidate}
    checked = ", ".join(repr(candidate) for candidate in dict.fromkeys(candidates))
    return {"ies_warning": f"IES profile not found for {plug}={raw!r} (checked {checked})"}


def read_maya_light(cmds, shape: str, kind: str | None = None) -> dict:
    """Attribute values of a Maya light shape, plus what drives its colour."""
    kind = kind or cmds.nodeType(shape)
    ocio_active, rendering_space = _maya_color_context(cmds)
    if kind == "ambientLight":
        drivers = cmds.listConnections(f"{shape}.color", source=True, destination=False) or []
        file_node = next((node for node in drivers if cmds.nodeType(node) == "file"), None)
        sky_node = next((node for node in drivers if cmds.nodeType(node) == "aiPhysicalSky"), None)
        if file_node:
            texture, warnings, texture_colorspace = _texture_info(cmds, file_node, ocio_active=ocio_active)
            values = {"texture_node": file_node, "texture": texture, "texture_warnings": warnings}
            if texture_colorspace:
                values["texture_colorspace"] = texture_colorspace
        elif sky_node:
            sky_params = physical_sky_params(read_physical_sky_attrs(cmds, sky_node))
            texture, texture_colorspace = bake_physical_sky_texture(
                sky_params, ocio_active=ocio_active, rendering_space=rendering_space,
                ocio_config=_maya_ocio_config_path(cmds),
            )
            values = {"physical_sky_node": sky_node, "physical_sky": sky_params, "texture": texture}
            if texture_colorspace:
                values["texture_colorspace"] = texture_colorspace
        else:
            raw = (_read_optional_attrs(cmds, shape, ("silicaHdriTexture",)).get("silicaHdriTexture") or "").strip()
            if not raw:
                return {}
            path = os.path.expanduser(os.path.expandvars(raw))
            if not os.path.isabs(path):
                path = cmds.workspace(expandName=path)
            if not os.path.isfile(path):
                return {"silicaHdriTexture": raw}
            values = {"texture": path}
        values.update(_read_optional_attrs(cmds, shape, ("intensity", "exposure", "cameraVisibility")))
        return values
    if kind not in USD_LIGHT_TYPES:
        return {}
    values = read_light_attrs(cmds, shape)
    values.update(read_light_controls(cmds, shape, ocio_active=ocio_active))
    values.update(_read_optional_attrs(cmds, shape, ("silicaLightShape",)))
    values.update(_ies_attrs(cmds, shape, kind))
    if ocio_active and rendering_space:
        values["rendering_space"] = rendering_space
    drivers = cmds.listConnections(f"{shape}.color", source=True, destination=False) or []
    if drivers:
        if cmds.nodeType(drivers[0]) == "file":
            values["texture"], values["texture_warnings"], texture_colorspace = _texture_info(
                cmds, drivers[0], ocio_active=ocio_active)
            if texture_colorspace:
                values["texture_colorspace"] = texture_colorspace
            if kind == "aiSkyDomeLight":
                values["texture_node"] = drivers[0]
        elif kind == "aiSkyDomeLight" and cmds.nodeType(drivers[0]) == "aiPhysicalSky":
            sky_params = physical_sky_params(read_physical_sky_attrs(cmds, drivers[0]))
            texture, texture_colorspace = bake_physical_sky_texture(
                sky_params, ocio_active=ocio_active, rendering_space=rendering_space,
                ocio_config=_maya_ocio_config_path(cmds),
            )
            values["physical_sky_node"] = drivers[0]
            values["physical_sky"] = sky_params
            values["texture"] = texture
            if texture_colorspace:
                values["texture_colorspace"] = texture_colorspace
        else:
            values["color_driver"] = cmds.nodeType(drivers[0])
    return values


def light_group(cmds, shape: str, transform: str = "") -> str:
    """The light's group from arnold_lights.light_group_name, or ""."""
    return light_group_name(cmds, shape, transform)


def maya_lights(cmds) -> list[dict]:
    """Maya light shapes, one entry per DAG instance, with world matrix (internal cm) and attributes."""
    import maya.api.OpenMaya as om2

    found = []
    registered = set(cmds.allNodeTypes() or [])
    kinds = registered.intersection((*USD_LIGHT_TYPES, *IGNORED, *NOT_YET, *(cmds.listNodeTypes("light") or [])))
    shapes = sorted(set(cmds.ls(type=sorted(kinds), long=True) or []) | set(cmds.ls(lights=True, long=True) or []))
    seen = set()
    for node in shapes:
        kind = cmds.nodeType(node)
        if kind in MESH_LIGHTS:
            continue
        selection = om2.MSelectionList()
        selection.add(node)
        obj = selection.getDependNode(0)
        if not obj.hasFn(om2.MFn.kDagNode) or node in seen:
            continue
        attrs = read_maya_light(cmds, node, kind)
        for dag in om2.MDagPath.getAllPathsTo(obj):
            shape_path = dag.fullPathName()
            seen.add(shape_path)
            transform = shape_path.rsplit("|", 1)[0] or shape_path
            entry = {"kind": kind, "shape": shape_path, "transform": transform, "visible": dag.isVisible(),
                     "attrs": dict(attrs)}
            if kind in USD_LIGHT_TYPES or is_silica_dome(kind, attrs):
                # The API matrix is in Maya's internal unit (cm) like MayaUSD's geometry; cmds.xform
                # would return the UI unit.
                matrix = dag.inclusiveMatrix()
                entry["matrix"] = [matrix[i] for i in range(16)]
                try:
                    entry["attrs"]["linked"] = bool(cmds.sets(transform, isMember="defaultLightSet"))
                except (RuntimeError, ValueError):
                    pass
                entry["light_group"] = light_group(cmds, shape_path, transform)
            found.append(entry)
    return found


def _prim_name(path: str) -> str:
    name = path.split("|")[-1].split(":")[-1]
    clean = "".join(c if c.isalnum() or c == "_" else "_" for c in name)
    return clean if clean and not clean[0].isdigit() else f"L_{clean}"


def disk_world_radius(radius: float, matrix: list[float]) -> float:
    """Disk radius with the mean world X/Y scale baked in, as MtoA does.

    The matrix is 16 floats, row-major, the same order as ``MMatrix``. X and Y are the first
    two rows. The export and the viewport override both use this so a scaled disk stays a circle.
    """
    lengths = [math.hypot(matrix[axis * 4], matrix[axis * 4 + 1], matrix[axis * 4 + 2]) for axis in range(2)]
    return float(radius) * (lengths[0] + lengths[1]) * 0.5


def _light_transform(light: UsdLight, kind: str, matrix: list[float]):
    from pxr import Gf

    rows = [list(matrix[i:i + 4]) for i in range(0, 16, 4)]
    disk = light.usd_type == "DiskLight"
    dome = light.usd_type == "DomeLight"
    if light.strip_scale or disk:
        scales = [math.hypot(*row[:3]) for row in rows[:3]]
        for row, scale in zip(rows, scales):
            if scale:
                row[:3] = [value / scale for value in row[:3]]
        if disk:
            light.inputs["radius"] = disk_world_radius(light.inputs["radius"], matrix)
    if dome:
        # Keep the same frame as an Arnold skydome. The existing HDRI calibration uses
        # its rotation directly. Remove scale and any shear from the inherited transform.
        rows[3] = [0.0, 0.0, 0.0, 1.0]
        return Gf.Matrix4d(*rows).RemoveScaleShear()
    if kind == "aiPhotometricLight":
        # Arnold's Type C nadir is -Y toward the receiver, and C0 points to +X.
        # hdCycles' swapped XY lookup has its nadir at -Z and C0 at -X.
        x, y, z, translation = rows
        rows = [[-value for value in x], z, y, translation]
    return Gf.Matrix4d(*rows)


def translated_lights(lights: list[dict]):
    """Yield each entry, its UsdLux values if rendered, and its skip reason. First visible dome wins."""
    dome = None
    for entry in lights:
        kind, shape = entry["kind"], entry["shape"]
        if not entry.get("visible", True):
            yield entry, None, "hidden"
            continue
        attrs = entry.get("attrs") or {}
        light = usdlux_for_maya_light(kind, attrs, entry.get("camera_enabled", True))
        reason = ""
        if light is None:
            reason = _skip_reason(kind, attrs)
        elif light.usd_type == "DomeLight" and dome:
            reason = f"hdCycles skips this extra active dome and uses {dome} as the scene dome"
        if light is not None and light.usd_type == "DomeLight" and not reason:
            dome = shape
        yield entry, None if reason else light, reason


def author_light_prim(stage, path, light: UsdLight, matrix, light_group=""):
    """Write translated light values and a world matrix, reusing the prim's matrix op on edits."""
    from pxr import Sdf, UsdGeom, UsdLux

    prim = getattr(UsdLux, light.usd_type).Define(stage, path).GetPrim()
    for schema in light.api_schemas:
        getattr(UsdLux, schema).Apply(prim)
    for key, value in light.inputs.items():
        if key in _ASSET_INPUTS:
            type_name = Sdf.ValueTypeNames.Asset
            value = Sdf.AssetPath(value)
        elif isinstance(value, bool):
            type_name = Sdf.ValueTypeNames.Bool
        elif isinstance(value, tuple):
            type_name = Sdf.ValueTypeNames.Color3f
        elif isinstance(value, str):
            type_name = Sdf.ValueTypeNames.Token
        else:
            type_name = Sdf.ValueTypeNames.Float
        prim.CreateAttribute(f"inputs:{key}", type_name).Set(value)
    for key, value in light.attrs.items():
        prim.CreateAttribute(key, Sdf.ValueTypeNames.Bool, custom=(key == CAMERA_VISIBILITY_ATTR)).Set(value)
    primvars_api = UsdGeom.PrimvarsAPI(prim)
    for key, value in light.primvars.items():
        if key.endswith(":gobo:slidemap"):
            primvars_api.CreatePrimvar(key, Sdf.ValueTypeNames.Asset, UsdGeom.Tokens.constant).Set(
                Sdf.AssetPath(str(value))
            )
        elif isinstance(value, bool):
            primvars_api.CreatePrimvar(key, Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant).Set(value)
        elif isinstance(value, int):
            primvars_api.CreatePrimvar(key, Sdf.ValueTypeNames.Int, UsdGeom.Tokens.constant).Set(value)
        elif isinstance(value, tuple):
            primvars_api.CreatePrimvar(key, Sdf.ValueTypeNames.Color3f, UsdGeom.Tokens.constant).Set(value)
        elif isinstance(value, str):
            primvars_api.CreatePrimvar(key, Sdf.ValueTypeNames.String, UsdGeom.Tokens.constant).Set(value)
        else:
            primvars_api.CreatePrimvar(key, Sdf.ValueTypeNames.Float, UsdGeom.Tokens.constant).Set(float(value))
    if light_group:
        # Read by silica-cycles-render (hdCycles has no light group input).
        primvars_api.CreatePrimvar("cycles:lightgroup", Sdf.ValueTypeNames.String,
                                   UsdGeom.Tokens.constant).Set(light_group)
    xform = UsdGeom.Xformable(prim)
    ops = xform.GetOrderedXformOps()
    (ops[0] if ops else xform.AddTransformOp()).Set(matrix)
    return prim


def author_lights(stage, lights: list[dict], root: str = "/Lights") -> dict:
    """Author UsdLux prims for maya_lights() output under a new scope ``root`` (made unique if
    the stage already has that prim). Returns a report with the root, prims and warnings."""
    from pxr import Sdf, UsdGeom

    base, suffix = root, 1
    while stage.GetPrimAtPath(root):  # never retype or reuse a prim the geometry export created
        root = f"{base}_{suffix}"
        suffix += 1
    UsdGeom.Scope.Define(stage, root)
    report = {"root": root, "authored": [], "skipped": [], "warnings": {}}
    used = set()
    for entry, light, reason in translated_lights(lights):
        kind, shape = entry["kind"], entry["shape"]
        if reason:
            report["skipped"].append({"shape": shape, "reason": reason})
            if reason != "hidden":
                report["warnings"][shape] = [reason]
            continue
        matrix = _light_transform(light, kind, entry["matrix"])
        name = _prim_name(entry["transform"])
        while name in used:
            name += "_"
        used.add(name)
        path = Sdf.Path(root).AppendChild(name)
        author_light_prim(stage, path, light, matrix, entry.get("light_group", ""))
        report["authored"].append({"shape": shape, "prim": str(path), "type": light.usd_type,
                                   "light_group": entry.get("light_group", "")})
        if light.warnings:
            report["warnings"][shape] = light.warnings
    return report
