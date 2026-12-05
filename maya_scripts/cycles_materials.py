"""Maya surface shaders -> native Cycles shader networks in USD, for the Cycles (hdCycles) path.

MayaUSD writes a UsdPreviewSurface for every material. For each Maya shading group this module adds
a Cycles network under the "cycles" render context (outputs:cycles:surface -> Shader info:id
"cycles:principled_bsdf"). hdCycles asks only for that context, so other renderers keep the
UsdPreviewSurface while Cycles gets the full material.

- openPBRSurface: every lobe (Cycles' Principled BSDF is based on OpenPBR).
- standardSurface / aiStandardSurface: every lobe of Autodesk Standard Surface.
- surfaceShader / aiFlat: unlit Cycles emission (strength 1, emission sampling disabled), mixed
  with a transparent BSDF for surfaceShader.outTransparency.
- Everything else (lambert, blinn, phong, layeredShader, aiMixShader, ...): the reduced PBR set the
  Cycles texture resolver reads for each layer.
- usdPreviewSurface nodes are left to MayaUSD's UsdPreviewSurface, which hdCycles maps itself.

Displacement: a shading group's Maya displacementShader becomes a cycles:displacement (height map)
or cycles:vector_displacement node on the material's "cycles" displacement output, true
displacement as Arnold renders it (Arnold's auto bump on the shader, on by default
with MtoA: true + bump).
cycles_render subdivides the displaced meshes (subdivision_level).

cycles_graph translates supported Maya plugs. cycles_textures supplies the legacy resolver and
the texture cache for procedural bakes, height conversions and layer composites.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

import cycles_graph as graph
import cycles_graph_utility as graph_utility
import cycles_graph_procedural as procedural
import cycles_hair
from legacy_shaders import (LEGACY_DEFAULTS, WHITE, legacy_constant_inputs, legacy_openpbr_values,
                            file_opacity_source, legacy_texture_inputs, legacy_to_standard, read_legacy_attrs,
                            scalar_texture_operations)

# Maya openPBRSurface attribute -> Cycles principled_bsdf socket (direct copies).
DIRECT = {
    "baseMetalness": "metallic",
    "baseDiffuseRoughness": "diffuse_roughness",
    "specularRoughness": "roughness",
    "specularRoughnessAnisotropy": "anisotropic",
    "specularIOR": "ior",
    "transmissionWeight": "transmission_weight",
    "subsurfaceWeight": "subsurface_weight",
    "coatWeight": "coat_weight",
    "coatRoughness": "coat_roughness",
    "coatIOR": "coat_ior",
    "fuzzWeight": "sheen_weight",
    "fuzzRoughness": "sheen_roughness",
    "thinFilmIOR": "thin_film_ior",
}
COLORS = {"specularColor": "specular_tint", "coatColor": "coat_tint", "fuzzColor": "sheen_tint"}

# Autodesk Standard Surface (standardSurface, aiStandardSurface) -> principled_bsdf.
STANDARD_DIRECT = {
    "metalness": "metallic",
    "diffuseRoughness": "diffuse_roughness",
    "specularRoughness": "roughness",
    "specularAnisotropy": "anisotropic",
    "specularRotation": "anisotropic_rotation",
    "specularIOR": "ior",
    "transmission": "transmission_weight",
    "subsurface": "subsurface_weight",
    "subsurfaceScale": "subsurface_scale",
    "coat": "coat_weight",
    "coatRoughness": "coat_roughness",
    "coatIOR": "coat_ior",
    "sheen": "sheen_weight",
    "sheenRoughness": "sheen_roughness",
    "thinFilmIOR": "thin_film_ior",
    "emission": "emission_strength",
}
_STANDARD_UNSUPPORTED_WARNINGS = {
    "transmissionDepth": (
        "Cycles Principled BSDF has no volumetric transmission depth; "
        "leaving transmission unattenuated by distance"
    ),
}
_OPENPBR_UNSUPPORTED_WARNINGS = {
    "geometryTangent": (
        "Cycles Principled BSDF uses the mesh UV tangent instead of a custom geometryTangent vector"
    ),
}
_STANDARD_UNSUPPORTED_DEFAULTS = {"transmissionDepth": 0.0}
_OPENPBR_UNSUPPORTED_DEFAULTS = {"geometryTangent": (0.0, 0.0, 0.0)}
STANDARD_COLORS = {"specularColor": "specular_tint", "coatColor": "coat_tint", "sheenColor": "sheen_tint",
                   "subsurfaceRadius": "subsurface_radius", "emissionColor": "emission_color"}

# Principled, hair and unlit sockets that take a colour; the rest are floats.
COLOR_SOCKETS = {"base_color", "specular_tint", "coat_tint", "sheen_tint", "subsurface_radius", "emission_color",
                 "color", "tint", "diffuse_color"}

# Cycles' built-in / OCIO role colour spaces.
SRGB, LINEAR, DATA, OCIO_DEFAULT = graph.SRGB, graph.LINEAR, graph.DATA, graph.OCIO_DEFAULT


@dataclass
class TextureInput:
    """A texture signal feeding a Cycles input, with image metadata when available."""
    path: str
    colorspace: str = SRGB
    output: str = "color"          # image_texture output: color, alpha, r, g or b
    repeat: tuple = (1.0, 1.0)
    offset: tuple = (0.0, 0.0)
    scalar_operations: tuple[str, ...] = ()
    multiplier: tuple | None = None     # Base weight for an image inside a layered blend.
    signal: graph.Output | None = None  # Native graph, when the upstream Maya plug has a handler.
    default_color: tuple = graph.FILE_DEFAULT_COLOR  # Missing UDIM tiles on the legacy image path.


@dataclass
class TextureMix:
    """A reduced layer's per-socket blend, preserving each image's UV and channel."""
    base: float | tuple | TextureInput | TextureMix
    top: float | tuple | TextureInput | TextureMix
    factor: float | TextureInput


@dataclass
class DisplacementInput:
    """A Maya displacementShader: (map - midlevel) * scale along the normal (height map) or as a
    vector (vector displacement map)."""
    texture: TextureInput
    scale: float = 1.0
    midlevel: float = 0.0     # the map value that leaves the surface in place
    vector: bool = False
    space: str = "object"     # height: object | world; vector: tangent | object | world
    method: str = "true"      # Cycles' displacement method: true, or both (true + bump)
    # MtoA's settings on the meshes (height maps only): ((map - midlevel) * scale - shape_zero) *
    # shape_height, as Arnold displaces. per_shape: the meshes differ and each carries its own
    # (cycles_render.DISP_HEIGHT_PRIMVAR / DISP_ZERO_PRIMVAR).
    shape_height: float = 1.0
    shape_zero: float = 0.0
    per_shape: bool = False


@dataclass
class VolumeInput:
    """An aiStandardVolume shader mapped to Cycles' principled_volume (+ attribute/math helpers)."""
    params: dict                                   # principled_volume sockets -> constant
    textures: dict = field(default_factory=dict)   # principled_volume sockets -> TextureInput
    emission_mode: str = "blackbody"               # "none" | "channel" | "density" | "blackbody"
    emission_channel: str = ""                     # channel name for "channel" / "density" modes
    density_channel: str = "density"               # channel name driving density emission
    temperature_channel: str = "temperature"       # channel name for "blackbody" mode
    temperature_scale: float = 5000.0              # temperature * blackbodyKelvin
    density_emission_scale: float = 0.0            # density * emission for "density" mode
    interpolation: str = "linear"                  # "linear" | "cubic" (silica:volume_interpolation)


@dataclass
class TwoSidedClosure:
    """aiTwoSided: front / back child shaders mixed by cycles:geometry.backfacing."""
    front: CyclesMaterial | None = None
    back: CyclesMaterial | None = None


@dataclass
class LayerShaderEntry:
    """One enabled layer of an aiLayerShader."""
    shader: CyclesMaterial | None = None
    mix: float = 1.0
    mix_texture: TextureInput | TextureMix | None = None


@dataclass
class LayerShaderClosure:
    """aiLayerShader: up to 8 enabled layers authored as nested cycles:mix_closure nodes."""
    layers: tuple = ()


@dataclass
class MatteClosure:
    """aiMatte: cycles:holdout optionally gated to camera rays (passthrough) and mixed by opacity."""
    opacity: float = 1.0
    opacity_texture: TextureInput | TextureMix | None = None
    passthrough: CyclesMaterial | None = None


@dataclass
class TransparentClosure:
    """aiClipGeo fallback: transparent BSDF (Cycles has no boolean clipping-geometry shader)."""
    pass


@dataclass
class RaySwitchSlot:
    """One ray-type branch of an aiRaySwitch shader."""
    material: CyclesMaterial | None = None
    color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    texture: TextureInput | None = None


@dataclass
class RaySwitchInput:
    """An aiRaySwitch (ray_switch_shader) node mapped to cycles:light_path + cycles:mix_closure."""
    slots: dict[str, RaySwitchSlot] = field(default_factory=dict)


@dataclass
class CyclesMaterial:
    params: dict                                   # principled or unlit socket -> constant
    textures: dict = field(default_factory=dict)   # principled or unlit socket -> TextureInput or TextureMix
    base_chain: list = field(default_factory=list)  # base colour texture: [("multiply", (r, g, b)) | ("mix", w, tint)]
    normal_map: TextureInput | None = None
    normal_strength: float = 1.0
    coat_normal_map: TextureInput | None = None
    displacement: DisplacementInput | None = None
    volume: VolumeInput | None = None
    ray_switch: RaySwitchInput | None = None
    warnings: list = field(default_factory=list)
    animated_graph: bool = False
    unlit: bool = False
    hair: bool = False
    has_surface: bool = True
    closure_graph: TwoSidedClosure | LayerShaderClosure | MatteClosure | TransparentClosure | None = None


def _blend_tints(base: list, blends) -> list:
    for weight, tint in blends:
        base = [b * (1 - weight) + t * weight for b, t in zip(base, tint)]
    return base


def _tint_blends(get, pairs) -> list:
    """Transmission and subsurface tint come from the base colour in Cycles; OpenPBR and Standard
    Surface have their own colours, blended into the base by weight."""
    blends = []
    for weight_attr, color_attr in pairs:
        w = max(0.0, min(1.0, float(get(weight_attr))))
        if w > 0:
            blends.append((w, tuple(get(color_attr))))
    return blends


def openpbr_to_principled(get) -> dict:
    """Map openPBRSurface values (get(attr) -> float or 3-tuple) to principled_bsdf inputs.

    Cycles' Principled BSDF is based on OpenPBR, so most inputs copy across. Differences:
    base weight multiplies base colour; transmission and subsurface tint come from base colour
    in Cycles, so their OpenPBR colours are blended into it by weight; specular weight 1.0
    corresponds to Specular IOR Level 0.5; thin-film thickness is micrometres in OpenPBR and
    nanometres in Cycles; emission luminance in nits is scaled down as in the RDLA exporter.
    """
    out: dict = {}
    for attr, socket in DIRECT.items():
        out[socket] = float(get(attr))
    for attr, socket in COLORS.items():
        out[socket] = tuple(get(attr))
    bw = float(get("baseWeight"))
    base = [c * bw for c in get("baseColor")]
    out["base_color"] = tuple(_blend_tints(base, _tint_blends(get, OPENPBR_TINTS)))
    out["specular_ior_level"] = 0.5 * float(get("specularWeight"))
    out["subsurface_scale"] = float(get("subsurfaceRadius"))
    out["subsurface_radius"] = tuple(get("subsurfaceRadiusScale"))
    film = float(get("thinFilmWeight"))
    out["thin_film_thickness"] = 1000.0 * float(get("thinFilmThickness")) if film > 0 else 0.0
    lum = float(get("emissionLuminance"))
    out["emission_color"] = tuple(get("emissionColor"))
    out["emission_strength"] = lum / 1000.0 if lum > 20.0 else lum
    out["alpha"] = float(get("geometryOpacity"))
    out["thin_wall"] = 1 if float(get("geometryThinWalled")) > 0.5 else 0
    try:
        out["anisotropic_rotation"] = float(get("specularRotation"))
    except (KeyError, RuntimeError, TypeError, ValueError):
        pass
    return out


OPENPBR_TINTS = (("transmissionWeight", "transmissionColor"), ("subsurfaceWeight", "subsurfaceColor"))
STANDARD_TINTS = (("transmission", "transmissionColor"), ("subsurface", "subsurfaceColor"))


def standard_to_principled(get) -> dict:
    """Map Autodesk Standard Surface values (standardSurface, aiStandardSurface) to principled_bsdf.

    Same rules as OpenPBR: base weight multiplies base colour, transmission and subsurface colours
    are blended into it, specular weight 1.0 is Specular IOR Level 0.5. Thin-film thickness is
    nanometres in both. Opacity is a colour in Standard Surface; Cycles' alpha is its mean.
    """
    out: dict = {}
    for attr, socket in STANDARD_DIRECT.items():
        if attr == "specularRotation":
            try:
                out[socket] = float(get(attr))
            except (KeyError, RuntimeError, TypeError, ValueError):
                out[socket] = 0.0
        else:
            out[socket] = float(get(attr))
    # Negative diffuse_roughness selects Arnold's qualitative Oren-Nayar in Cycles; 0 stays 0.
    out["diffuse_roughness"] = -out["diffuse_roughness"] if out["diffuse_roughness"] > 0.0 else 0.0
    for attr, socket in STANDARD_COLORS.items():
        out[socket] = tuple(get(attr))
    bw = float(get("base"))
    base = [c * bw for c in get("baseColor")]
    out["base_color"] = tuple(_blend_tints(base, _tint_blends(get, STANDARD_TINTS)))
    out["specular_ior_level"] = 0.5 * float(get("specular"))
    out["thin_film_thickness"] = float(get("thinFilmThickness"))
    opacity = tuple(get("opacity"))
    out["alpha"] = sum(opacity) / 3.0
    out["thin_wall"] = 1 if float(get("thinWalled")) > 0.5 else 0
    return out


# Deprecated Arnold standard shader (aiStandard -> Arnold `standard`).
AI_STANDARD_DEFAULTS = {
    "Kd": 0.7,
    "KdColor": (1.0, 1.0, 1.0),
    "diffuseRoughness": 0.0,
    "Ks": 0.0,
    "KsColor": (1.0, 1.0, 1.0),
    "specularRoughness": 0.467,
    "specularAnisotropy": 0.5,
    "specularRotation": 0.0,
    "specularFresnel": False,
    "Ksn": 0.0,
    "Kr": 0.0,
    "KrColor": (1.0, 1.0, 1.0),
    "Kt": 0.0,
    "KtColor": (1.0, 1.0, 1.0),
    "IOR": 1.0,
    "Fresnel": False,
    "FresnelUseIOR": False,
    "emission": 0.0,
    "emissionColor": (1.0, 1.0, 1.0),
    "opacity": (1.0, 1.0, 1.0),
    "Ksss": 0.0,
    "KsssColor": (1.0, 1.0, 1.0),
    "sssRadius": (0.1, 0.1, 0.1),
}
AI_STANDARD_TEXTURED = {
    "KdColor": "base_color",
    "diffuseRoughness": "diffuse_roughness",
    "KsColor": "specular_tint",
    "specularRoughness": "roughness",
    "specularRotation": "anisotropic_rotation",
    "Kt": "transmission_weight",
    "emissionColor": "emission_color",
    "emission": "emission_strength",
    "opacity": "alpha",
    "Ksss": "subsurface_weight",
    "sssRadius": "subsurface_radius",
}
_AI_STANDARD_CONSTANTS = {
    "Kd", "Ks", "specularAnisotropy", "Kr", "KrColor", "KtColor", "IOR", "Ksn", "KsssColor",
}
AI_STANDARD_TINTS = (("Kt", "KtColor"), ("Ksss", "KsssColor"))
RAY_SWITCH_SLOTS = (
    "camera", "shadow", "diffuseReflection", "diffuseTransmission",
    "specularReflection", "specularTransmission", "volume",
)


def ai_standard_to_principled(get, warnings: list[str] | None = None) -> dict:
    """Map Arnold's deprecated ``standard`` shader (aiStandard) to Cycles' principled_bsdf."""
    def read(attr):
        try:
            value = get(attr)
        except Exception:
            return AI_STANDARD_DEFAULTS[attr]
        return AI_STANDARD_DEFAULTS[attr] if value is None else value

    kd = max(0.0, float(read("Kd")))
    kd_color = tuple(float(c) for c in read("KdColor"))
    base = [c * kd for c in kd_color]
    base = _blend_tints(base, _tint_blends(read, AI_STANDARD_TINTS))
    dr = max(0.0, float(read("diffuseRoughness")))
    ks = max(0.0, float(read("Ks")))
    kr = max(0.0, float(read("Kr")))
    spec_w = max(ks, kr)
    spec_color = tuple(float(c) for c in (read("KsColor") if ks > 0.0 or kr <= 0.0 else read("KrColor")))
    spec_aniso = max(0.0, min(1.0, abs(2.0 * float(read("specularAnisotropy")) - 1.0)))
    kt = max(0.0, min(1.0, float(read("Kt"))))
    spec_fresnel = bool(read("specularFresnel"))
    fresnel_use_ior = bool(read("FresnelUseIOR"))
    ksn = max(0.0, min(0.98, float(read("Ksn"))))
    raw_ior = float(read("IOR"))
    if kt > 0.0:
        ior = max(1.0, raw_ior)
    elif spec_fresnel and not fresnel_use_ior and ksn > 1e-6:
        s = math.sqrt(ksn)
        ior = (1.0 + s) / max(1e-4, 1.0 - s)
    else:
        ior = raw_ior if raw_ior > 1.0001 else 1.5
    if not spec_fresnel and ks > 1e-6 and warnings is not None:
        warnings.append(
            f"aiStandard.specularFresnel=False: Arnold's non-Fresnel constant specular (Ks={ks:g}) "
            "cannot disable dielectric Fresnel in Cycles Principled BSDF"
        )
    opacity = tuple(float(c) for c in read("opacity"))
    return {
        "base_color": tuple(base),
        "metallic": 0.0,
        "diffuse_roughness": -dr if dr > 0.0 else 0.0,
        "roughness": max(0.0, min(1.0, float(read("specularRoughness")))),
        "anisotropic": spec_aniso,
        "anisotropic_rotation": float(read("specularRotation")),
        "specular_ior_level": 0.5 * spec_w,
        "specular_tint": spec_color,
        "ior": ior,
        "transmission_weight": kt,
        "subsurface_weight": max(0.0, min(1.0, float(read("Ksss")))),
        "subsurface_radius": tuple(float(c) for c in read("sssRadius")),
        "emission_strength": max(0.0, float(read("emission"))),
        "emission_color": tuple(float(c) for c in read("emissionColor")),
        "alpha": max(0.0, min(1.0, sum(opacity) / 3.0)),
        "thin_wall": 0,
    }


PRINCIPLED_VOLUME_SOCKETS = (
    "density_attribute", "color_attribute", "temperature_attribute",
    "color", "density", "anisotropy", "absorption_color",
    "emission_strength", "emission_color",
    "blackbody_intensity", "blackbody_tint", "temperature",
)
VOLUME_COLOR_SOCKETS = {"color", "absorption_color", "emission_color", "blackbody_tint"}

_INV_E = math.exp(-1.0)  # MtoA aiStandardVolume default transparent colour (~0.36787944)
AI_STANDARD_VOLUME_DEFAULTS = {
    "density": 1.0,
    "densityChannel": "density",
    "scatter": 1.0,
    "scatterColor": (0.5, 0.5, 0.5),
    "scatterColorChannel": "",
    "scatterAnisotropy": 0.0,
    "transparent": (_INV_E, _INV_E, _INV_E),
    "transparentDepth": 1.0,
    "transparentWeight": 1.0,
    "transparentChannel": "",
    "scatterDiffusion": 0.0,
    "scatterSecondaryAnisotropyMix": 0.0,
    "emissionMode": 3,
    "emissionScaling": 0,
    "emission": 1.0,
    "emissionColor": (1.0, 1.0, 1.0),
    "emissionChannel": "",
    "temperature": 1.0,
    "temperatureChannel": "temperature",
    "blackbodyKelvin": 5000.0,
    "blackbodyIntensity": 1.0,
    "blackbodyContrast": 1.0,
    "interpolation": 1,
    "displacement": (0.0, 0.0, 0.0),
}
_VOLUME_EMISSION_MODES = {
    0: "none", "0": "none", "none": "none",
    1: "channel", "1": "channel", "channel": "channel",
    2: "density", "2": "density", "density": "density",
    3: "blackbody", "3": "blackbody", "blackbody": "blackbody",
}
_VOLUME_EMISSION_SCALINGS = {
    0: "none", "0": "none", "none": "none",
    1: "opacity", "1": "opacity", "opacity": "opacity",
    2: "thermodynamic", "2": "thermodynamic", "thermodynamic": "thermodynamic",
}
_VOLUME_INTERPOLATIONS = {
    0: "closest", "0": "closest", "closest": "closest",
    1: "trilinear", "1": "trilinear", "trilinear": "trilinear", "linear": "trilinear",
    2: "tricubic", "2": "tricubic", "tricubic": "tricubic", "cubic": "tricubic",
}


def _volume_get_with_defaults(get):
    def read(attr):
        try:
            value = get(attr)
        except Exception:
            return AI_STANDARD_VOLUME_DEFAULTS[attr]
        if value is None:
            return AI_STANDARD_VOLUME_DEFAULTS[attr]
        return value
    return read


def standard_volume_to_principled(get) -> VolumeInput:
    """Map MtoA aiStandardVolume values to Cycles' principled_volume (+ channel/math metadata).

    Arnold parameterises extinction via Beer-Lambert transparency ``T`` over ``transparentDepth``
    (``tau = -ln(T) / depth * transparentWeight``, ``tau = 1`` at default ``T = exp(-1)``), with
    ``sigma_s = density * scatter * scatterColor * tau`` and
    ``sigma_a = density * max(1 - scatter * scatterColor, 0) * tau``.
    Cycles' principled_volume evaluates ``sigma_s = density * color`` and
    ``sigma_a = density * max(1 - color, 0) * max(1 - sqrt(absorption_color), 0)``; solving for
    ``(density, color, absorption_color)`` reproduces ``(sigma_s, sigma_a, sigma_t)`` identically.
    """
    read = _volume_get_with_defaults(get)
    raw_density = max(0.0, float(read("density")))
    density_channel = str(read("densityChannel") or "").strip()
    scatter = max(0.0, float(read("scatter")))
    scatter_color = tuple(max(0.0, float(c)) for c in read("scatterColor"))
    color_channel = str(read("scatterColorChannel") or "").strip()
    anisotropy = max(-0.99, min(0.99, float(read("scatterAnisotropy"))))

    transparent = tuple(max(1e-6, min(1.0, float(c))) for c in read("transparent"))
    trans_depth = max(1e-6, float(read("transparentDepth")))
    trans_weight = max(0.0, float(read("transparentWeight")))

    tau = []
    for t in transparent:
        val = (-math.log(t) / trans_depth) * trans_weight
        if abs(val - 1.0) < 1e-5:
            val = 1.0
        tau.append(val)

    sigma_s_hat = [scatter * sc * t for sc, t in zip(scatter_color, tau)]
    sigma_a_hat = [max(0.0, (1.0 - scatter * sc) * t) for sc, t in zip(scatter_color, tau)]
    sigma_t_hat = [s + a for s, a in zip(sigma_s_hat, sigma_a_hat)]
    max_ext = max(sigma_t_hat)
    if abs(max_ext - 1.0) < 1e-5:
        max_ext = 1.0

    if max_ext <= 1e-12:
        out_density = 0.0
        out_color = (0.0, 0.0, 0.0)
        out_absorption = (0.0, 0.0, 0.0)
    else:
        out_density = raw_density * max_ext
        out_color = tuple(min(1.0, max(0.0, s / max_ext)) for s in sigma_s_hat)
        abs_cols = []
        for s, a in zip(sigma_s_hat, sigma_a_hat):
            rem = max_ext - s
            q = min(1.0, max(0.0, a / rem)) if rem > 1e-12 else 1.0
            abs_val = (1.0 - q) ** 2
            abs_cols.append(0.0 if abs_val < 1e-10 else abs_val)
        out_absorption = tuple(abs_cols)

    raw_mode = read("emissionMode")
    if isinstance(raw_mode, str):
        raw_mode = raw_mode.strip().lower()
    emission_mode = _VOLUME_EMISSION_MODES.get(raw_mode, "blackbody")

    emission = max(0.0, float(read("emission")))
    emission_color = tuple(max(0.0, float(c)) for c in read("emissionColor"))
    emission_channel = str(read("emissionChannel") or "").strip()

    temperature = max(0.0, float(read("temperature")))
    temperature_channel = str(read("temperatureChannel") or "").strip()
    kelvin = max(0.0, float(read("blackbodyKelvin")))
    bb_intensity = max(0.0, float(read("blackbodyIntensity")))
    temp_scale = temperature * kelvin

    raw_interp = read("interpolation")
    if isinstance(raw_interp, str):
        raw_interp = raw_interp.strip().lower()
    arnold_interp = _VOLUME_INTERPOLATIONS.get(raw_interp, "trilinear")
    cycles_interp = "cubic" if arnold_interp == "tricubic" else "linear"

    emission_strength = 0.0
    out_emission_color = (1.0, 1.0, 1.0)
    out_bb_intensity = 0.0
    out_bb_tint = (1.0, 1.0, 1.0)
    out_temp = 1000.0
    density_emission_scale = 0.0

    if emission_mode == "channel":
        emission_strength = emission
        out_emission_color = emission_color
    elif emission_mode == "density":
        density_emission_scale = raw_density * emission
        emission_strength = density_emission_scale
        out_emission_color = emission_color
    elif emission_mode == "blackbody":
        tint = tuple(bb_intensity * emission * c for c in emission_color)
        if any(c > 0.0 for c in tint) and temp_scale > 0.0:
            out_bb_intensity = 1.0
            out_bb_tint = tint
            out_temp = temp_scale

    params = {
        "density_attribute": density_channel,
        "color_attribute": color_channel,
        "temperature_attribute": "",
        "color": out_color,
        "density": out_density,
        "anisotropy": anisotropy,
        "absorption_color": out_absorption,
        "emission_strength": emission_strength,
        "emission_color": out_emission_color,
        "blackbody_intensity": out_bb_intensity,
        "blackbody_tint": out_bb_tint,
        "temperature": out_temp,
    }
    return VolumeInput(
        params=params,
        emission_mode=emission_mode,
        emission_channel=emission_channel,
        density_channel=density_channel,
        temperature_channel=temperature_channel,
        temperature_scale=temp_scale,
        density_emission_scale=density_emission_scale,
        interpolation=cycles_interp,
    )


def default_volume_input() -> VolumeInput:
    """Default volume shader matching MtoA's default standard_volume when an aiVolume has no volume shader."""
    return standard_volume_to_principled(AI_STANDARD_VOLUME_DEFAULTS.__getitem__)


def clay_volume_input() -> VolumeInput:
    """Neutral non-emissive volume shader for clay_override."""
    overrides = {**AI_STANDARD_VOLUME_DEFAULTS, "scatterColor": (0.5, 0.5, 0.5), "emissionMode": "none"}
    return standard_volume_to_principled(overrides.__getitem__)


def volume_shader_channels(vol: VolumeInput | None) -> list[str]:
    """Active OpenVDB grid names referenced by a VolumeInput, preserving order."""
    if vol is None:
        return ["density"]
    names = []
    for candidate in (
        vol.params.get("density_attribute", ""),
        vol.params.get("color_attribute", ""),
        vol.emission_channel if vol.emission_mode in ("channel", "density") else "",
        vol.density_channel if vol.emission_mode == "density" else "",
        vol.temperature_channel if (vol.emission_mode == "blackbody"
                                    and float(vol.params.get("blackbody_intensity", 0.0)) > 0.0) else "",
    ):
        name = str(candidate or "").strip()
        if name and name not in names:
            names.append(name)
    return names or ["density"]


def remap_volume_channels(vol: VolumeInput, field_map: dict[str, str]) -> VolumeInput:
    """Remap grid channel names on a VolumeInput to the USD field relationship names hdCycles binds."""
    if not field_map:
        return vol

    def _map(name: str) -> str:
        return field_map.get(name, name) if name else name

    new_params = dict(vol.params)
    changed = False
    for key in ("density_attribute", "color_attribute", "temperature_attribute"):
        old = str(new_params.get(key) or "")
        mapped = _map(old)
        if mapped != old:
            new_params[key] = mapped
            changed = True
    new_emit = _map(vol.emission_channel)
    new_dens = _map(vol.density_channel)
    new_temp = _map(vol.temperature_channel)
    if (not changed and new_emit == vol.emission_channel
            and new_dens == vol.density_channel and new_temp == vol.temperature_channel):
        return vol
    return replace(
        vol,
        params=new_params,
        emission_channel=new_emit,
        density_channel=new_dens,
        temperature_channel=new_temp,
    )


def pbr_to_principled(pbr: dict) -> dict:
    """Write the principled inputs of a reduced PBR leaf or layer blend."""
    if "legacy_params" in pbr:
        return pbr["legacy_params"]
    return {
        "base_color": tuple(pbr["albedo"]),
        "metallic": float(pbr["metallic"]),
        "roughness": float(pbr["roughness"]),
        "specular_ior_level": 0.5 * float(pbr["specular"]),
        "ior": float(pbr["ior"]),
        "specular_tint": pbr.get("specular_tint", WHITE),
        "coat_weight": float(pbr["coat"]),
        "coat_tint": pbr.get("coat_tint", WHITE),
        "coat_roughness": float(pbr["coat_rough"]),
        "coat_ior": float(pbr.get("coat_ior", 1.5)),
        "transmission_weight": float(pbr["transmission"]),
        "emission_color": tuple(pbr["emission"]),
        "emission_strength": 1.0,
        "alpha": float(pbr["presence"]),
    }


# ---------------------------------------------------------------------------
# Maya side (needs maya.cmds)
# ---------------------------------------------------------------------------

# Shader attribute -> principled socket for which a texture connection is carried over.
OPENPBR_TEXTURED = {"baseColor": "base_color", **DIRECT, **COLORS, "emissionColor": "emission_color",
                    "geometryOpacity": "alpha"}
STANDARD_TEXTURED = {"baseColor": "base_color", **STANDARD_DIRECT, **STANDARD_COLORS, "opacity": "alpha"}
_OUTPUT_BY_PLUG = {"outAlpha": "alpha", "outColorR": "r", "outColorG": "g", "outColorB": "b", "outColor": "color"}
_SKIPPED_SHADERS = ("usdPreviewSurface",)
_OPENPBR_CONSTANTS = {
    "baseWeight", "specularWeight", "transmissionColor", "subsurfaceColor", "subsurfaceRadius",
    "subsurfaceRadiusScale", "thinFilmWeight", "thinFilmThickness", "emissionLuminance", "geometryThinWalled",
}
_STANDARD_CONSTANTS = {
    "base", "specular", "transmissionColor", "subsurfaceColor", "thinFilmThickness",
    "thinWalled", "emission",
}
_REDUCED_OPENPBR_CONSTANTS = {
    "baseWeight", "specularWeight", "specularIOR", "coatWeight", "coatRoughness", "transmissionWeight",
    "emissionLuminance", "emissionColor", "geometryOpacity",
}
_REDUCED_STANDARD_CONSTANTS = {
    "base", "specular", "specularIOR", "coat", "coatRoughness", "transmission", "emission", "emissionColor", "opacity",
}
_LEGACY_TYPES = LEGACY_DEFAULTS.keys()
_LAYER_TYPES = {"layeredShader", "aiMixShader"}
_UNLIT_SHADERS = {"surfaceShader", "aiFlat"}
_HAIR_SHADERS = {"aiStandardHair"}
_VOLUME_SHADERS = {"aiStandardVolume"}
_DIRECT_UTILITY_COLOR_SHADERS = {
    "aiImage", "aiRampRgb", "aiTriplanar", "aiUserDataColor",
    "aiAmbientOcclusion", "aiCurvature", "aiWireframe", "aiLayerRgba",
}
_DIRECT_UTILITY_FLOAT_SHADERS = {"aiRampFloat", "aiFacingRatio", "aiUserDataFloat", "aiUserDataInt"}
_CLOSURE_SHADERS = {"aiTwoSided", "aiLayerShader", "aiMatte", "aiClipGeo"}
_SPECIAL_SURFACE_SHADERS = {"aiCarPaint", "aiToon", "aiShadowMatte"}
_AI_STANDARD_SHADERS = {"aiStandard"}
_RAY_SWITCH_SHADERS = {"aiRaySwitch"}
_NATIVE_SHADERS = (_LEGACY_TYPES | _LAYER_TYPES | _UNLIT_SHADERS | _HAIR_SHADERS | _VOLUME_SHADERS
                   | _DIRECT_UTILITY_COLOR_SHADERS | _DIRECT_UTILITY_FLOAT_SHADERS
                   | _CLOSURE_SHADERS | _SPECIAL_SURFACE_SHADERS
                   | _AI_STANDARD_SHADERS | _RAY_SWITCH_SHADERS
                   | {"openPBRSurface", "standardSurface", "aiStandardSurface"})
_COAT_NORMALS = {"coatNormal", "coatNormalCamera", "geometryCoatNormal"}
_NON_RENDER_INPUTS = {"message", "hardwareShader", "hardwareColor"}
_VALUE_FALLBACK = "Cycles uses the evaluated Maya value as a constant"
_NORMAL_FALLBACK = "Cycles uses the surface normal"


def _plain_get(cmds, node):
    def get(attr):
        value = cmds.getAttr(f"{node}.{attr}")
        return value[0] if isinstance(value, list) else value
    return get


def _sources(cmds, plug, translator=None):
    if translator is not None:
        return translator.sources(plug)
    return cmds.listConnections(plug, source=True, destination=False, plugs=True) or []


def _incoming(cmds, node, translator=None):
    if translator is not None:
        return translator.incoming(node)
    pairs = cmds.listConnections(node, source=True, destination=False, plugs=True, connections=True) or []
    return dict(sorted(zip(pairs[::2], pairs[1::2])))


def _parent_plug(cmds, plug, translator=None):
    node, _, attr = plug.partition(".")
    if translator is not None:
        return f"{node}.{translator.parent(node, attr)}"
    prefix, sep, leaf = attr.rpartition(".")
    try:
        parents = cmds.attributeQuery(leaf, node=node, listParent=True) if "[" not in leaf else None
    except RuntimeError:
        return plug
    return f"{node}.{prefix + sep}{parents[0]}" if parents else plug


def _describe(cmds, plug, source, *, translator=None):
    node_type = translator.node_type if translator else cmds.nodeType
    return f"{plug} <- {source} ({node_type(source.split('.', 1)[0])})"


def _warn(cmds, warnings, plug, source, fallback, *, translator=None):
    label = _describe(cmds, plug, source, translator=translator) if source else plug
    message = f"{label}: {fallback}"
    if message not in warnings:
        warnings.append(message)


def _changed_settings(cmds, node, defaults, incoming, *, accept=None, translator=None):
    """Name driven settings by both plugs, and authored overrides by destination."""
    connected = set()
    changed = []
    for plug, source in incoming.items():
        attr = plug.split(".", 1)[1]
        if attr not in defaults:
            attr = translator.parent(node, attr) if translator else _parent_plug(cmds, plug).split(".", 1)[1]
        if attr in defaults:
            connected.add(attr)
            if not accept or not accept(plug, source):
                changed.append(_describe(cmds, plug, source, translator=translator))
    for attr, default in defaults.items():
        if attr in connected or not cmds.attributeQuery(attr, node=node, exists=True):
            continue
        plug = f"{node}.{attr}"
        try:
            value = _plain_get(cmds, node)(attr)
            if default is None:
                fallback = cmds.attributeQuery(attr, node=node, listDefault=True)
                if not fallback:
                    continue
                default = tuple(fallback) if isinstance(value, tuple) else fallback[0]
            if isinstance(default, str):
                differs = str(value or "").strip() != default
            elif isinstance(default, tuple):
                differs = any(abs(v - d) > 1e-6 for v, d in zip(value, default))
            else:
                differs = abs(value - default) > 1e-6
        except (RuntimeError, TypeError):
            continue  # Some plug-in settings do not expose numeric values/defaults to cmds.
        if differs:
            changed.append(plug)
    return sorted(set(changed))


_PLACEMENT_OPTIONS = {
    "rotateUV": 0.0, "coverage": (1.0, 1.0), "translateFrame": (0.0, 0.0), "rotateFrame": 0.0,
    "mirrorU": False, "mirrorV": False, "stagger": False, "wrapU": True, "wrapV": True,
    "noiseUV": (0.0, 0.0), "uvset": "",
}
_UV_INPUTS = {"uvCoord", "uvFilterSize", "vertexUvOne", "vertexUvTwo", "vertexUvThree", "vertexCameraOne"}
_NATIVE_FILE_OPTIONS = {
    "filterType": None, "filter": 1.0, "filterOffset": 0.0, "useFrameExtension": False,
    "disableFileLoad": False, "preFilter": False, "uvset": "",
}
_FILE_OPTIONS = {
    **_NATIVE_FILE_OPTIONS,
    "colorGain": (1.0, 1.0, 1.0), "colorOffset": (0.0, 0.0, 0.0),
    "alphaGain": 1.0, "alphaOffset": 0.0, "invert": False, "exposure": 0.0,
}
_CORRECTION_OPTIONS = {
    # lookdevKit's colorCorrect names (Maya 2027: satGain, hueShift, valGain, ...); the older names
    # stay for other builds. Missing attributes are skipped.
    "colorCorrect": ("hueShift", "satGain", "valGain", "colGain", "colOffset", "colGamma", "colClamp",
                     "colClampMin", "colClampMax", "alphaGain", "alphaOffset", "alphaGamma", "alphaClamp",
                     "alphaClampMin", "alphaClampMax", "premultiplyResult", "unpremultiplyInput",
                     "colSaturation", "colContrast", "saturation", "contrast"),
    "aiColorCorrect": ("saturation", "contrast", "contrastPivot", "hue", "hueShift", "exposure", "multiply",
                       "add", "gamma", "invert"),
}
_PROCESSOR_INPUTS = {
    "colorCorrect": {"inColor", "inputColor", "color", "input", "colInput", "inAlpha", "alpha"},
    "aiColorCorrect": {"input"}, "gammaCorrect": {"value"}, "reverse": {"input"},
    "remapHsv": {"color"}, "remapValue": {"inputValue"},
}
_UTILITY_OUTPUTS = {
    "gammaCorrect": {"outValue": "color", "outValueX": "r", "outValueY": "g", "outValueZ": "b"},
    "reverse": {"output": "color", "outputX": "r", "outputY": "g", "outputZ": "b"},
}


def _default_color_connections(cmds, file, incoming, translator):
    plug = f"{file}.defaultColor"
    return [(dst, src) for dst, src in incoming.items()
            if dst == plug or _parent_plug(cmds, dst, translator) == plug]


def _fallback_default_color(cmds, trace, path, translator):
    file = trace.get("file")
    if file and "<UDIM>" in path and cmds.attributeQuery("defaultColor", node=file, exists=True):
        if not _default_color_connections(cmds, file, _incoming(cmds, file, translator), translator):
            return tuple(_plain_get(cmds, file)("defaultColor"))
    return graph.FILE_DEFAULT_COLOR


def _native_file_warning_details(translator, file, settings):
    if settings.warning_details is None:
        cmds = translator.cmds
        details = []
        adjustments = _changed_settings(cmds, file, _file_filter_options(cmds, file, _NATIVE_FILE_OPTIONS),
                                        translator.incoming(file), translator=translator)
        if adjustments:
            details.append(f"Cycles omits file settings ({', '.join(adjustments)})")
        details.extend(settings.colorspace_warnings)
        noise = translator.uv_noise(file, settings.placer)
        if noise:
            details.append(noise)
        settings.warning_details = tuple(details)
    return settings.warning_details


def _file_filter_options(cmds, file, defaults):
    options = dict(defaults)
    if cmds.attributeQuery("useFrameExtension", node=file, exists=True) and cmds.getAttr(f"{file}.useFrameExtension"):
        options.update(frameExtension=1, frameOffset=0)
    if cmds.attributeQuery("preFilter", node=file, exists=True) and cmds.getAttr(f"{file}.preFilter"):
        options["preFilterRadius"] = 2.0
    return options


def _file_warnings(cmds, warnings, plug, source, trace, info, *, signal, composite=False, translator=None):
    file = trace.get("file")
    if not file:
        return
    placer = trace.get("placement")
    incoming = _incoming(cmds, file, translator)

    def canonical_placement(dst, src):
        if not src or not placer or src.split(".", 1)[0] != placer:
            return False
        attr = dst.split(".", 1)[1]
        output = src.split(".", 1)[1]
        return output == attr or (attr, output) in {
            ("uvCoord", "outUV"), ("uvFilterSize", "outUvFilterSize"), ("uvFilterSize", "outUVFilterSize"),
        }

    file_options = _file_filter_options(cmds, file, _FILE_OPTIONS)
    if signal != "outAlpha":
        file_options.pop("alphaGain")
        file_options.pop("alphaOffset")
    elif _has_alpha_channel(cmds, file, translator):
        file_options.pop("colorGain")
        file_options.pop("colorOffset")
    adjustments = _changed_settings(cmds, file, file_options, incoming, translator=translator)
    adjustments.extend(_describe(cmds, dst, src, translator=translator)
                       for dst, src in _default_color_connections(cmds, file, incoming, translator))
    if adjustments:
        _warn(cmds, warnings, plug, source, f"Cycles uses the image without file adjustments ({', '.join(adjustments)})",
              translator=translator)

    placement_options = {**_PLACEMENT_OPTIONS, "repeatUV": (1.0, 1.0), "offset": (0.0, 0.0)}
    uv = _changed_settings(cmds, file, placement_options, incoming, accept=canonical_placement, translator=translator)
    for dst, src in incoming.items():
        attr = dst.split(".", 1)[1]
        if attr not in _UV_INPUTS:
            attr = _parent_plug(cmds, dst, translator).split(".", 1)[1]
        if attr in _UV_INPUTS and not canonical_placement(dst, src):
            uv.append(_describe(cmds, dst, src, translator=translator))
    if placer:
        placement_inputs = _incoming(cmds, placer, translator)
        uv.extend(_changed_settings(cmds, placer, _PLACEMENT_OPTIONS, placement_inputs, translator=translator))
        for dst, src in placement_inputs.items():
            parent = _parent_plug(cmds, dst, translator).split(".", 1)[1]
            if parent in _UV_INPUTS:
                uv.append(_describe(cmds, dst, src, translator=translator))
            elif not composite and (parent in ("repeatUV", "offset") or dst.split(".", 1)[1] in ("repeatUV", "offset")):
                _warn(cmds, warnings, dst, src,
                      f"Cycles uses the evaluated placement value as a constant for {plug}", translator=translator)
    if composite and placer:
        uv.extend(f"{placer}.{attr}" for attr, default, key in (
            ("repeatUV", (1.0, 1.0), "repeat"), ("offset", (0.0, 0.0), "offset")) if info.get(key, default) != default)
    if uv:
        fallback = ("the composite samples untransformed images" if composite
                    else "Cycles uses the default UV set with exported repeat and offset only")
        _warn(cmds, warnings, plug, source, f"{fallback}, omitting UV settings ({', '.join(sorted(set(uv)))})",
              translator=translator)
    if cmds.attributeQuery("colorSpace", node=file, exists=True):
        space = (_plain_get(cmds, file)("colorSpace") or "").strip()
        if not (translator and translator.ocio_active()) and not graph.file_space_supported(space.lower()):
            _warn(cmds, warnings, plug, source, f"Cycles uses its fallback image read for unsupported {file}.colorSpace={space!r}",
                  translator=translator)


def _texture_warnings(cmds, warnings, plug, source, info, trace, output, *, reduced=False, composite=False,
                      translator=None):
    node, attr = source.split(".", 1)
    node_type = translator.node_type if translator else cmds.nodeType
    kind = node_type(node)
    processor = trace.get("processor")
    file = trace.get("file")
    signal = attr
    if processor:
        processor_kind = node_type(processor)
        inputs = _incoming(cmds, processor, translator)
        image_edges = [(dst, src) for dst, src in inputs.items()
                       if src.split(".", 1)[0] == file and
                       _parent_plug(cmds, dst, translator).split(".", 1)[1] in _PROCESSOR_INPUTS[processor_kind]]
        if image_edges:
            signal = image_edges[0][1].split(".", 1)[1]
        options = ({"gamma": (1.0, 1.0, 1.0)} if processor_kind == "gammaCorrect"
                   else dict.fromkeys(_CORRECTION_OPTIONS.get(processor_kind, ())))
        settings = _changed_settings(cmds, processor, options, inputs, translator=translator)
        corrections = [key for key in ("saturation", "gamma_adjust", "gain", "cc_offset") if key in info]
        if not image_edges:
            _warn(cmds, warnings, plug, source,
                  f"Cycles uses {file} as the image, bypassing the processing node's image input",
                  translator=translator)
        elif processor_kind in ("remapHsv", "remapValue", "reverse") or corrections or settings:
            details = settings or corrections
            operation = processor_kind
            if details and processor_kind != "reverse":
                operation += f" ({', '.join(details)})"
            _warn(cmds, warnings, plug, source, f"Cycles bypasses {operation} and uses the image from {file}",
                  translator=translator)
    known = _OUTPUT_BY_PLUG.get(attr) or _UTILITY_OUTPUTS.get(kind, {}).get(attr)
    baked = trace.get("baked")
    if baked:
        _bake_warning(cmds, warnings, plug, source, baked, info, translator=translator)
    if baked and attr == "outTransparency":
        _warn(cmds, warnings, plug, source, "Cycles reads the baked alpha for the source transparency output",
              translator=translator)
    elif baked and attr == "outValue" and kind == "gammaCorrect":
        _warn(cmds, warnings, plug, source, "Cycles reads the baked alpha for the source color output",
              translator=translator)
    elif not known and not (baked and attr == "outValue"):
        _warn(cmds, warnings, plug, source, f"the source output has no mapping, so Cycles reads image {output}",
              translator=translator)
    elif composite and known:
        if known != "color" and not (baked and known == "alpha"):
            if known != "alpha" or _has_alpha_channel(cmds, node, translator):
                _warn(cmds, warnings, plug, source,
                      f"the composite reads RGB pixels instead of the source {known} output", translator=translator)
    elif reduced and known and known != output and not (baked and known == "alpha"):
        _warn(cmds, warnings, plug, source, f"the reduced material reads image {output} for the source {known} output",
              translator=translator)
    elif not reduced and not composite and attr in _UTILITY_OUTPUTS.get(kind, {}) and known != output:
        _warn(cmds, warnings, plug, source, f"the output channel has no mapping, so Cycles reads image {output}",
              translator=translator)
    if processor and signal == "outAlpha" and _has_alpha_channel(cmds, file, translator) and output != "alpha":
        _warn(cmds, warnings, plug, source, f"Cycles reads image {output} in place of {file}.outAlpha",
              translator=translator)
    _file_warnings(cmds, warnings, plug, source, trace, info, signal=signal, composite=composite, translator=translator)


def _graph_warnings(translator, warnings, textures):
    """Collect diagnostics from the Cycles outputs the material actually uses."""
    cmds = translator.cmds
    pending, seen = list(reversed(textures)), set()
    while pending:
        item = pending.pop()
        if isinstance(item, TextureMix):
            pending.extend((item.factor, item.top, item.base))
            continue
        signal = item.signal if isinstance(item, TextureInput) else item
        if not isinstance(signal, graph.Output):
            continue
        for plug, source, message in signal.notes:
            _warn(cmds, warnings, plug, source, message, translator=translator)
        if signal.file_use:
            name, dest, source = signal.file_use
            for detail in _native_file_warning_details(translator, name, translator.file_settings(name)):
                _warn(cmds, warnings, dest, source, detail, translator=translator)
        key = id(signal.node)
        if key not in seen:
            seen.add(key)
            pending.extend(value for _, value in reversed(signal.node.inputs) if isinstance(value, graph.Output))


def _uses_missing_image(signal) -> bool:
    """Whether an absent image's constant (cycles_graph._missing_image) feeds this signal."""
    pending, seen = [signal.node], set()
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if node.name.startswith(("FileMissing", "AiImageMissing")):
            return True
        pending.extend(value.node for _, value in node.inputs if isinstance(value, graph.Output))
    return False


def _graph_texture(translator, dest, source, *, is_data, require_color=False, warnings=None, actual_source=None,
                   missing_image=True):
    """missing_image=False refuses a file whose image is absent (its defaultColor would be a zero normal or a
    cutout of the whole object); the caller keeps its untextured value."""
    cmds = translator.cmds
    name, attr = source.split(".", 1)
    opacity_source = (file_opacity_source(cmds, source, node_type=translator.node_type)
                      if dest.endswith((".transparency", ".outTransparency")) else None)
    signal = translator.translate_input(dest, source, is_data=is_data, actual_source=actual_source or opacity_source)
    if signal is None:
        reason = graph_utility.decline_reason(translator, source)
        if reason and warnings is not None:
            _warn(cmds, warnings, dest, source, f"Cycles cannot translate this network natively ({reason})",
                  translator=translator)
        return None
    if require_color and signal.kind == "float":
        return None
    cutout = dest.endswith((".transparency", ".outTransparency", ".opacity", ".opacityR", ".opacityG", ".opacityB",
                            ".geometryOpacity"))
    if (cutout or not missing_image) and _uses_missing_image(signal):
        return None  # also behind utilities, a height bump or a gamma (review, 30 Nov 2026)
    if translator.node_type(name) != "file":
        return TextureInput(path="", signal=signal)
    file = translator.file_settings(name)
    if file is None:  # absent image: defaultColor and alpha 0 (cycles_graph._missing_image)
        return TextureInput(path="", signal=signal)
    placement = file.placement
    if actual_source:
        attr = actual_source.split(".", 1)[1]
    output = "alpha" if opacity_source else _OUTPUT_BY_PLUG.get(attr, signal.socket)
    return TextureInput(file.path, file.space, output,
                        placement.values["repeatUV"], placement.values["offset"], signal=signal)


def _component_texture(cmds, translator, plug, incoming, warnings, handled_components):
    """Return whether this input has component wires and the assembled signal, if any."""
    shader, attr = plug.split(".", 1)
    if plug in incoming or not any(translator.parent(shader, dst.split(".", 1)[1]) == attr for dst in incoming):
        return False, None
    children = cmds.attributeQuery(attr, node=shader, listChildren=True) or []
    if len(children) != 3:
        return False, None
    values = _plain_get(cmds, shader)(attr)
    inputs = {}
    for channel, child, value in zip("rgb", children, values):
        dest = f"{shader}.{child}"
        source = incoming.get(dest)
        signal = float(value)
        if source:
            handled_components.add(dest)
            texture = _graph_texture(translator, dest, source, is_data=False, warnings=warnings)
            if texture is not None and texture.signal.kind == "float":
                signal = texture.signal
            else:
                _warn(cmds, warnings, dest, source, _VALUE_FALLBACK, translator=translator)
        inputs[channel] = signal
    if not any(isinstance(value, graph.Output) for value in inputs.values()):
        return True, None
    output = graph.Output(graph.node("ColorComponents", "combine_color", **inputs), "color", "color")
    return True, TextureInput(path="", signal=output)


# Inputs where an absent image keeps the untextured value instead of defaultColor: a cutout would hide the
# object, a displacement would push the whole surface out by half the scale.
_NO_MISSING_IMAGE = ("alpha", "displacement", "displacement_vector")


def _texture_input(cmds, resolver, shader: str, attr: str, socket: str, warnings: list, *,
                   incoming=None, fallback=_VALUE_FALLBACK, vector=False, translator=None,
                   handled_components=None) -> TextureInput | None:
    plug = f"{shader}.{attr}"
    is_color = socket in COLOR_SOCKETS
    if is_color and incoming is not None and translator is not None and handled_components is not None:
        has_components, texture = _component_texture(cmds, translator, plug, incoming, warnings, handled_components)
        if has_components:
            return texture
    if translator is not None:
        sources = translator.sources(plug, children=True)
    else:
        sources = cmds.listConnections(plug, source=True, destination=False, plugs=True, skipConversionNodes=True) or []
    if not sources:
        return None
    if translator is not None and (incoming is None or plug in incoming):
        native = _graph_texture(translator, plug, sources[0], is_data=not is_color, require_color=vector,
                                warnings=warnings, missing_image=socket not in _NO_MISSING_IMAGE)
        if native is not None:
            return native
    trace = {}
    info = resolver._find_connected_tex_info(shader, attr, is_data=not is_color, diagnostics=trace, translator=translator)
    destination, source = plug, sources[0]
    if incoming is not None and plug not in incoming:
        # Maya can also return a component connection when queried at the parent.
        # Its omission is reported by the input audit. Attribute texture warnings to it if sampled.
        source = None
        if info:
            destination, source = next(((dst, src) for dst, src in incoming.items()
                                        if src == sources[0] and _parent_plug(cmds, dst, translator) == plug), (plug, None))
    elif incoming is not None:
        source = incoming[plug]
    reason = trace.get("failure", "the connected network could not be turned into a texture")
    if not info or not info.get("path"):
        if source:
            _warn(cmds, warnings, plug, source, f"{reason}. {fallback}", translator=translator)
        return None
    output = _image_output(cmds, sources[0], "color" if is_color else "r", translator)
    if source:
        _texture_warnings(cmds, warnings, destination, source, info, trace, "color" if vector else output,
                          translator=translator)
        if vector and output in ("r", "g", "b", "alpha"):
            _warn(cmds, warnings, plug, source, "Cycles reads the full RGB image as vector displacement",
                  translator=translator)
    space = _legacy_colorspace(cmds, info, trace, is_color=is_color, ocio_active=bool(translator and translator.ocio_active()))
    path = str(info["path"])
    default = _fallback_default_color(cmds, trace, path, translator)
    if "<UDIM>" in path and output == "color" and sources[0].endswith(".outAlpha"):
        default = (0., 0., 0.)  # The fallback can approximate outAlpha with present tiles' RGB.
    return TextureInput(path=path, colorspace=space, output=output,
                        repeat=tuple(info.get("repeat", (1.0, 1.0))), offset=tuple(info.get("offset", (0.0, 0.0))),
                        default_color=default)


def _image_output(cmds, source, default, translator=None):
    node, attr = source.split(".", 1)
    output = _OUTPUT_BY_PLUG.get(attr, default)
    # On files without alpha and baked procedurals, outAlpha comes from RGB luminance.
    return "color" if output == "alpha" and not _has_alpha_channel(cmds, node, translator) else output


def _has_alpha_channel(cmds, node: str, translator=None) -> bool:
    """Whether a texture node's outAlpha is the image's alpha channel."""
    node_type = translator.node_type if translator else cmds.nodeType
    if node_type(node) != "file":
        return False
    if cmds.attributeQuery("alphaIsLuminance", node=node, exists=True) and cmds.getAttr(f"{node}.alphaIsLuminance"):
        return False
    if translator is not None:
        resolver = translator.resolver
    else:
        import cycles_textures as resolver
    file_has_alpha = getattr(resolver, "file_has_alpha", None)
    if file_has_alpha is None:
        return bool(cmds.attributeQuery("fileHasAlpha", node=node, exists=True) and cmds.getAttr(f"{node}.fileHasAlpha"))
    raw = ""
    if cmds.attributeQuery("fileTextureName", node=node, exists=True):
        raw = (cmds.getAttr(f"{node}.fileTextureName") or "").strip()
    tiling_mode = 0
    if raw and cmds.attributeQuery("uvTilingMode", node=node, exists=True):
        try:
            tiling_mode = int(cmds.getAttr(f"{node}.uvTilingMode") or 0)
        except (TypeError, ValueError):
            tiling_mode = 0
    udim_fn = getattr(resolver, "udim_template", None)
    path = udim_fn(raw, tiling_mode) if (raw and udim_fn is not None) else raw
    # A relative or remapped path must resolve as the renderer reads it, or the header check cannot find
    # the file and falls back to Maya's decode.
    resolve = getattr(resolver, "_resolve_source", None)
    if path and resolve is not None:
        path = resolve(node, path) or path
    tiles = translator.udim_tiles(path) if (translator is not None and "<UDIM>" in path) else ()
    return file_has_alpha(cmds, node, path, tiles=tiles)


def _base_chain(get, weight_attr: str, tints) -> list:
    """Operations applied to a base colour texture so it matches the constant mapping."""
    chain = []
    bw = float(get(weight_attr))
    if abs(bw - 1.0) > 1e-6:
        chain.append(("multiply", (bw, bw, bw)))
    for weight, tint in _tint_blends(get, tints):
        chain.append(("mix", weight, tint))
    return chain


def _bake_warning(cmds, warnings, plug, source, baked, info, *, translator=None):
    pixels = (info or {}).get("baked_px")
    if pixels:
        node_type = translator.node_type if translator else cmds.nodeType
        _warn(cmds, warnings, plug, source, procedural.bake_message(cmds, baked, pixels, node_type=node_type),
              translator=translator)


def _normal_warnings(translator, warnings, plug, source, info, trace):
    cmds = translator.cmds
    native = (info or {}).get("native")
    if native is not None and native.signal is not None and native.signal.kind == "vector":
        return  # a native bump or normal-map graph; its losses arrive as translator notes
    if not info or not info.get("path"):
        _warn(cmds, warnings, plug, source, f"the normal network has no usable image. {_NORMAL_FALLBACK}",
              translator=translator)
        return
    node = source.split(".", 1)[0]
    normal_node = trace.get("normal_node", node)
    kind = translator.node_type(normal_node)
    file = trace.get("file")
    signal = source.split(".", 1)[1]
    if file and kind not in ("file", "bump2d", "aiNormalMap"):
        _warn(cmds, warnings, plug, source,
              f"Cycles replaces {normal_node} with its first usable upstream file {file} as a tangent-space normal map",
              translator=translator)
    elif file and kind != "file":
        inputs = translator.incoming(normal_node)
        image_edges = [src for dst, src in inputs.items()
                       if dst.split(".", 1)[1] in ("input", "bumpValue") and src.split(".", 1)[0] == file]
        if image_edges:
            signal = image_edges[0].split(".", 1)[1]
        else:
            _warn(cmds, warnings, plug, source,
                  f"Cycles uses {file} as the normal image, bypassing the normal node's image input",
                  translator=translator)
    elif kind == "file" and signal != "outColor" and "native" not in info:
        _warn(cmds, warnings, plug, source, "Cycles uses the full RGB image as a tangent-space normal map",
              translator=translator)
    if trace.get("baked"):
        _bake_warning(cmds, warnings, plug, source, trace["baked"], info, translator=translator)
    if trace.get("bump_mode") == 2:
        _warn(cmds, warnings, plug, source, "Cycles treats object-space bump2d normals as tangent-space normals",
              translator=translator)
    if trace.get("height_failed"):
        _warn(cmds, warnings, plug, source,
              "height-to-normal conversion failed. Cycles reads the original image as a tangent-space normal map",
              translator=translator)
    elif trace.get("bump_mode") == 0 and file and (
        signal in ("outColorR", "outColorG", "outColorB") or (signal == "outAlpha" and _has_alpha_channel(cmds, file, translator))
    ):
        _warn(cmds, warnings, plug, source, f"Cycles converts RGB luminance to normals for {file}.{signal}",
              translator=translator)
    normal_inputs = translator.incoming(normal_node) if kind in ("bump2d", "aiNormalMap") else {}
    options = {"bump2d": procedural.BUMP_NORMAL_OPTIONS, "aiNormalMap": procedural.AI_NORMAL_OPTIONS}.get(kind, {})
    if options and (not info.get("is_bump") or trace.get("height_failed")):
        omitted = _changed_settings(cmds, normal_node, options, normal_inputs, translator=translator)
        if omitted:
            _warn(cmds, warnings, plug, source, f"Cycles omits normal-map settings ({', '.join(omitted)})",
                  translator=translator)
    if trace.get("bump_mode") == 1 and translator.value(normal_node, "bumpDepth", 1.) != 1.:
        _warn(cmds, warnings, normal_node, None, procedural.TANGENT_DEPTH_WARNING, translator=translator)
    for dst, src in normal_inputs.items():
        attr = dst.split(".", 1)[1]
        if (attr in ("input", "bumpValue") or translator.parent(normal_node, attr) in ("input", "bumpValue")
                or attr in options or (attr == "bumpDepth" and trace.get("bump_mode") == 1)):
            continue
        if attr in ("bumpDepth", "strength"):
            fallback = "Cycles uses the evaluated Maya strength as a constant"
        elif attr == "bumpInterp":
            fallback = "Cycles picks a single normal interpretation from the evaluated Maya value"
        else:
            fallback = "Cycles uses the tangent-space normal map without this normal-node input"
        _warn(cmds, warnings, dst, src, fallback, translator=translator)
    if float(info.get("strength", 1.0)) > 2.0:
        _warn(cmds, warnings, plug, source, "Cycles clamps normal strength to 2", translator=translator)
    if native is None:
        _file_warnings(cmds, warnings, plug, source, trace, info, signal=signal, translator=translator)


def _normal_info(cmds, resolver, shader, trace, translator):
    plug = f"{shader}.normalCamera"
    source = translator.incoming(shader).get(plug)
    if source:
        name = image_name = source.split(".", 1)[0]
        kind = translator.node_type(name)
        texture = _graph_texture(translator, plug, source, is_data=True, require_color=True, missing_image=False)
        mode, strength = None, 1.
        if texture is None and kind in ("bump2d", "aiNormalMap"):
            if kind == "bump2d":
                mode = int(translator.value(name, "bumpInterp", 0))
            if mode != 0:
                attr = "input" if kind == "aiNormalMap" else "bumpValue"
                image = _compound_source(cmds, f"{name}.{attr}", translator.incoming(name), translator)
                if image:
                    dest, signal = image
                    image_name = signal.split(".", 1)[0]
                    # Maya's tangent bump convention wires file.outAlpha to bumpValue.
                    actual = f"{image_name}.outColor" if kind == "bump2d" and translator.node_type(image_name) == "file" else None
                    texture = _graph_texture(translator, dest, signal, is_data=True, require_color=True,
                                             actual_source=actual, missing_image=False)
                    strength_attr = "strength" if kind == "aiNormalMap" else "bumpDepth"
                    if mode != 1:
                        strength = abs(float(translator.value(name, strength_attr, 1.)))
        if texture is not None:
            trace.update(normal_node=name, bump_mode=mode)
            if texture.path:
                file = translator.file_settings(image_name)
                trace.update(file=image_name, placement=file.placer)
            return {"native": texture, "path": texture.path or source, "strength": strength}
    info = resolver._find_connected_normal_info(shader, diagnostics=trace, translator=translator)
    if info and "<UDIM>" in str(info["path"]):
        info["default_color"] = _fallback_default_color(cmds, trace, str(info["path"]), translator)
    return info


def _constant_inputs(kind):
    if kind == "openPBRSurface":
        return _REDUCED_OPENPBR_CONSTANTS
    if kind in ("standardSurface", "aiStandardSurface"):
        return _REDUCED_STANDARD_CONSTANTS
    if kind in _LEGACY_TYPES:
        return legacy_constant_inputs(kind).keys()
    return {"incandescence", "transparency"}


def _constant_fallback(attr):
    return {
        "opacity": "Cycles uses the mean of the evaluated Maya opacity as constant alpha",
        "transparency": "Cycles uses one minus the mean of evaluated Maya transparency as constant alpha",
        "outTransparency": "Cycles uses one minus the mean of evaluated Maya transparency as constant alpha",
        "eccentricity": "Cycles converts the evaluated Maya eccentricity to constant roughness",
        "cosinePower": "Cycles converts the evaluated Maya cosine power to constant roughness",
        "roughness": "Cycles uses the evaluated Maya roughness as constant roughness",
    }.get(attr, _VALUE_FALLBACK)


def _compound_source(cmds, plug, incoming, translator=None):
    """Find a single signal connected as RGB or broadcast to all three channels."""
    if plug in incoming:
        return plug, incoming[plug]
    channels = [(dest, source) for dest, source in incoming.items()
                if _parent_plug(cmds, dest, translator) == plug]
    if len(channels) == 3 and len({source for _, source in channels}) == 1:
        return channels[0]
    return None


def _standard_opacity_texture(cmds, resolver, shader, incoming, warnings, translator):
    plug = f"{shader}.opacity"
    connected = _compound_source(cmds, plug, incoming, translator)
    if not connected:
        return None
    dest, source = connected
    native = _graph_texture(translator, dest, source, is_data=True, warnings=warnings, missing_image=False)
    if native is not None:
        operations = ("mean",) if native.signal.kind == "color" else ()
        return replace(native, scalar_operations=operations)
    node, output = source.split(".", 1)
    invert = output == "output" and translator.node_type(node) == "reverse"
    fallback = _constant_fallback("opacity")
    if invert:
        connected = _compound_source(cmds, f"{node}.input", translator.incoming(node), translator)
        if not connected:
            _warn(cmds, warnings, dest, source, fallback, translator=translator)
            return None
        dest, source = connected
    from silica_materials_convert import scalar_texture_source

    scalar_source = scalar_texture_source(cmds, source, translator=translator)
    if scalar_source:
        node, attr, operations = scalar_source
        if invert:
            operations += ("invert",)
    else:
        node, attr = dest.split(".", 1)
        operations = scalar_texture_operations(cmds, source, invert=invert)
    texture = _texture_input(cmds, resolver, node, attr, "alpha", warnings, fallback=fallback, translator=translator)
    if texture is not None:
        return replace(texture, scalar_operations=operations)
    return None


_PBR_EXTRA = {"specular_tint": WHITE, "coat_tint": WHITE, "coat_ior": 1.5}
_PBR_TEXTURE_SOCKETS = {
    "albedo": "base_color", "roughness": "roughness", "metallic": "metallic", "specular_tint": "specular_tint",
    "coat": "coat_weight", "coat_tint": "coat_tint", "coat_ior": "coat_ior", "emission": "emission_color",
    "presence": "alpha",
}
_PBR_TEXTURE_KEYS = {socket: channel for channel, socket in _PBR_TEXTURE_SOCKETS.items()}


def _legacy_pbr(cmds, resolver, shader, kind, trace, translator):
    standard = legacy_to_standard(kind, read_legacy_attrs(cmds, shader, kind))
    values = legacy_openpbr_values(standard)
    params = openpbr_to_principled(values.__getitem__)
    trace.update(shader=shader, limited=False, legacy_inputs={}, components=set())
    normal = _read_reduced_texture(cmds, resolver, translator, shader, "normalCamera", trace, normal=True)
    incoming = translator.incoming(shader)
    textures = {}
    for attr, target in legacy_texture_inputs(kind).items():
        plug = f"{shader}.{attr}"
        socket = OPENPBR_TEXTURED[target]
        warnings = []
        source = incoming.get(plug)
        fallback = _constant_fallback(attr)
        scalar = socket in ("alpha", "coat_weight")
        # A scalar reduction needs the whole colour input or a direct scalar source.
        texture = (_texture_input(cmds, resolver, shader, attr, socket, warnings, incoming=incoming, fallback=fallback,
                                  translator=translator, handled_components=trace["components"])
                   if source or not scalar else None)
        trace["legacy_inputs"][attr] = (texture, warnings)
        if texture is None:
            continue
        file_opacity = (socket == "alpha" and texture.signal is not None
                        and file_opacity_source(cmds, source, node_type=translator.node_type))
        operations = scalar_texture_operations(cmds, source, invert=socket == "alpha") if scalar and not file_opacity else ()
        textures[_PBR_TEXTURE_KEYS[socket]] = replace(texture, scalar_operations=operations)
    return dict(
        albedo=params["base_color"], metallic=params["metallic"], roughness=params["roughness"],
        specular=values["specularWeight"], ior=params["ior"], specular_tint=params["specular_tint"],
        coat=params["coat_weight"], coat_tint=params["coat_tint"], coat_rough=params["coat_roughness"],
        coat_ior=params["coat_ior"], transmission=params["transmission_weight"],
        emission=params["emission_color"], presence=params["alpha"],
        tex_albedo=None, tex_rough=None, tex_metal=None, tex_normal=normal,
        cycles_textures=textures, legacy_params=params, base_chain=_base_chain(values.__getitem__, "baseWeight", ()),
    )


def _legacy_colorspace(cmds, info, trace=None, *, is_color: bool, ocio_active: bool) -> str:
    if not ocio_active:
        if info.get("is_srgb", is_color):
            return SRGB
        return LINEAR if is_color else DATA
    if not is_color:
        return DATA
    file_node = (trace or {}).get("file")
    if file_node and cmds is not None and cmds.attributeQuery("colorSpace", node=file_node, exists=True):
        raw_space = (_plain_get(cmds, file_node)("colorSpace") or "").strip()
        if graph._FILE_COLOR_SPACES.get(raw_space.lower()) == DATA:
            return DATA
        if raw_space:
            return raw_space
    if info.get("is_srgb", is_color):
        return OCIO_DEFAULT
    return LINEAR


def _reduced_texture(info, *, color, cmds=None, trace=None, ocio_active=False):
    if "native" in info:
        return info["native"]
    space = _legacy_colorspace(cmds, info, trace, is_color=color, ocio_active=ocio_active)
    return TextureInput(path=str(info["path"]), colorspace=space, output="color" if color else "r",
                        repeat=tuple(info.get("repeat", (1.0, 1.0))), offset=tuple(info.get("offset", (0.0, 0.0))),
                        default_color=info.get("default_color", graph.FILE_DEFAULT_COLOR))


def _lerp_cycles_pbr(translator, shader, base, top, weight, *, mask_tex, invert_mask, diagnostics):
    cmds, resolver = translator.cmds, translator.resolver
    if base is top:
        diagnostics.update(base=base, top=top, result=base, weight=weight, mask=None, composites={})
        return base
    image_keys = {"albedo": "tex_albedo", "roughness": "tex_rough", "metallic": "tex_metal"}
    native_mask = mask_tex and "native" in mask_tex
    native_channels = {channel for channel, key in image_keys.items()
                       if any("native" in (layer[key] or {}) for layer in (base, top))
                       or (native_mask and (base[key] or top[key] or base[channel] != top[channel]))}
    result = resolver._lerp_pbr(base, top, weight, mask_tex=mask_tex, invert_mask=invert_mask,
                                diagnostics=diagnostics, live_channels=image_keys if native_mask else native_channels)
    weight = diagnostics["weight"]
    for channel, default in _PBR_EXTRA.items():
        a, b = base.get(channel, default), top.get(channel, default)
        result[channel] = (tuple(x * (1.0 - weight) + y * weight for x, y in zip(a, b)) if isinstance(a, tuple)
                           else a * (1.0 - weight) + b * weight)

    a_textures, b_textures = (layer.get("cycles_textures", {}) for layer in (base, top))
    live_channels = a_textures.keys() | b_textures.keys() | native_channels
    if mask_tex and ("specular_tint" in base or "specular_tint" in top):
        live_channels |= {key for key in ("specular_tint", "coat_tint", "coat_ior", "coat", "emission", "presence")
                          if base.get(key, _PBR_EXTRA.get(key)) != top.get(key, _PBR_EXTRA.get(key))}
    if not live_channels:
        return result

    factor = weight
    if mask_tex:
        mask_attr = diagnostics["mask_attr"]
        source = next(iter(translator.sources(f"{shader}.{mask_attr}")), None)
        if native_mask:
            factor = mask_tex["native"]
            operations = ("mean",) if factor.signal.kind == "color" else ()
            if invert_mask and not file_opacity_source(cmds, source, node_type=translator.node_type):
                operations += ("invert",)
            factor = replace(factor, scalar_operations=operations)
            output = factor.output
        else:
            output = _image_output(cmds, source, "r", translator) if source else "r"
            operations = scalar_texture_operations(cmds, source if output == "color" else None,
                                                   invert=invert_mask)
            factor = replace(_reduced_texture(mask_tex, color=False, ocio_active=translator.ocio_active()),
                             output=output, scalar_operations=operations)
        diagnostics["live_mask_output"] = output

    def layer_input(layer, channel):
        texture = layer.get("cycles_textures", {}).get(channel)
        if texture and channel == "albedo" and layer.get("base_chain"):
            texture = replace(texture, multiplier=layer["base_chain"][0][1])
        info = layer.get(image_keys.get(channel))
        if texture is None and info:
            texture = _reduced_texture(info, color=channel == "albedo", cmds=cmds, ocio_active=translator.ocio_active())
        return texture if texture is not None else layer.get(channel, _PBR_EXTRA.get(channel))

    result["cycles_textures"] = {}
    for channel in sorted(live_channels):
        a, b = layer_input(base, channel), layer_input(top, channel)
        result["cycles_textures"][channel] = a if a == b else TextureMix(a, b, factor)
    for channel in image_keys.keys() & live_channels:
        result[image_keys[channel]] = None
        diagnostics["composites"].pop(channel, None)
    diagnostics["live_channels"] = live_channels
    return result


def _read_reduced_texture(cmds, resolver, translator, shader, attr, diagnostics, *, is_data=False, normal=False):
    trace = {}
    plug = f"{shader}.{attr}"
    if normal:
        info = _normal_info(cmds, resolver, shader, trace, translator)
    else:
        incoming = translator.incoming(shader)
        components, native = False, None
        texture_warnings = trace.setdefault("warnings", [])
        if attr == "baseColor" and translator.node_type(shader) in ("openPBRSurface", "standardSurface", "aiStandardSurface"):
            handled = diagnostics.setdefault("components", set()) if diagnostics is not None else set()
            components, native = _component_texture(cmds, translator, plug, incoming, texture_warnings, handled)
        connected = None if components else _compound_source(cmds, plug, incoming, translator)
        if connected:
            native = _graph_texture(translator, *connected, is_data=is_data, warnings=texture_warnings)
        if native is not None:
            info = {"native": native, "path": native.path or (connected[1] if connected else plug)}
        elif components:
            info = None
        else:
            info = resolver._find_connected_tex_info(shader, attr, is_data=is_data, diagnostics=trace,
                                                     translator=translator)
            if info and "<UDIM>" in str(info["path"]):
                info["default_color"] = _fallback_default_color(cmds, trace, str(info["path"]), translator)
    if diagnostics is not None:
        diagnostics.setdefault("textures", {})[attr] = (info, trace)
    return info


def _extract_cycles_pbr(cmds, resolver, translator, shader, depth=0, *, diagnostics=None):
    read_texture = partial(_read_reduced_texture, cmds, resolver, translator)
    if shader and cmds.objExists(shader) and depth <= 3:
        kind = translator.node_type(shader)
        if kind in _LEGACY_TYPES:
            return _legacy_pbr(cmds, resolver, shader, kind, diagnostics, translator)
        if kind in _LAYER_TYPES:
            diagnostics.update(shader=shader, limited=False)
            read_texture(shader, "normalCamera", diagnostics, normal=True)
            return resolver._blend_layered_or_mix_pbr(
                shader, depth + 1, diagnostics=diagnostics,
                extract=partial(_extract_cycles_pbr, cmds, resolver, translator),
                lerp=partial(_lerp_cycles_pbr, translator, shader), read_texture=read_texture,
                translator=translator,
            )
    return resolver._extract_child_pbr(shader, depth, diagnostics=diagnostics, read_texture=read_texture,
                                       translator=translator)


def _mix_warnings(translator, warnings, shader, trace, origins):
    cmds = translator.cmds
    mask_attr = trace["mask_attr"]
    mask_plug = f"{shader}.{mask_attr}"
    source = next(iter(translator.sources(mask_plug)), None)
    base, top, result = (trace[key] for key in ("base", "top", "result"))
    mask = trace["mask"]
    weight = trace["weight"]
    mask_failures = []
    channels = {"albedo": "tex_albedo", "roughness": "tex_rough", "metallic": "tex_metal"}
    for channel, composite in trace["composites"].items():
        key = channels[channel]
        inputs = [texture for texture in (base[key], top[key]) if texture]
        if composite:
            # The compositor consumes pixels, so transforms and the selected output can disappear
            # even though the texture itself baked successfully.
            resolved_inputs = [entry for info in inputs for entry in origins.get(id(info), [])]
            if mask and (base[key] != top[key] or base[channel] != top[channel]):
                resolved_inputs.extend(origins.get(id(mask), []))
            origins[id(composite)] = resolved_inputs
            for plug, src, info, facts in resolved_inputs:
                _texture_warnings(cmds, warnings, plug, src, info, facts, "RGB", composite=True, translator=translator)
            continue
        if base is top or (not inputs and (not mask or base[channel] == top[channel])):
            continue
        kept = result[key]
        if not mask and inputs and ((weight == 0 and kept is base[key]) or (weight == 1 and kept is top[key])):
            continue
        fallback = f"Cycles keeps {kept['path']}" if kept else f"Cycles uses the constant blend at weight {weight:g}"
        for info in inputs:
            for plug, src, _info, _facts in origins.get(id(info), []):
                _warn(cmds, warnings, plug, src, f"the {channel} composite on {shader} failed. {fallback}",
                      translator=translator)
        if mask and (base[key] != top[key] or base[channel] != top[channel]):
            mask_failures.append(f"{channel}: {fallback}")
    if source and mask:
        if "live_mask_output" in trace:
            for plug, src, info, facts in origins.get(id(mask), []):
                if "native" in info:
                    warnings.extend(message for message in facts["warnings"] if message not in warnings)
                else:
                    _texture_warnings(cmds, warnings, plug, src, info, facts, trace["live_mask_output"],
                                      translator=translator)
        if mask_failures:
            _warn(cmds, warnings, mask_plug, source,
                  f"mask composites failed ({', '.join(mask_failures)})", translator=translator)
        constant_lobes = [name for name in ("specular", "coat", "coat_rough", "transmission", "emission", "ior", "presence")
                          if base[name] != top[name] and name not in trace.get("live_channels", ())]
        if constant_lobes:
            _warn(cmds, warnings, mask_plug, source,
                  f"Cycles uses a constant blend at weight {weight:g} for {', '.join(constant_lobes)}",
                  translator=translator)
    kept_normal = result["tex_normal"]
    if kept_normal:
        for info in (base["tex_normal"], top["tex_normal"]):
            if info and info != kept_normal and (mask or weight != 1):
                for plug, src, _info, _facts in origins.get(id(info), []):
                    _warn(cmds, warnings, plug, src,
                          f"{shader} discards this normal layer and keeps {kept_normal['path']}",
                          translator=translator)
        if source and mask and base["tex_normal"] != top["tex_normal"]:
            _warn(cmds, warnings, mask_plug, source,
                  f"Cycles uses {kept_normal['path']} across the surface without blending normals by the mask",
                  translator=translator)


def _reduced_warnings(translator, warnings, trace, origins, *, retained):
    cmds = translator.cmds
    shader = trace["shader"]
    kind = translator.node_type(shader)
    lookups = trace.get("textures", {})
    legacy = trace.get("legacy_inputs", {})
    incoming = translator.incoming(shader)
    children = trace.get("children", {})
    constants = _constant_inputs(kind)
    unused_masks = {blend["mask_attr"] for blend in trace.get("blends", []) if blend["base"] is blend["top"]}
    for plug, source in incoming.items():
        attr = plug.split(".", 1)[1]
        parent = translator.parent(shader, attr)
        if parent in _NON_RENDER_INPUTS:
            continue
        if plug in trace.get("components", ()):
            if parent in lookups:
                warnings.extend(message for message in lookups[parent][1]["warnings"] if message not in warnings)
        elif attr in children:
            child = children[attr]
            if child["limited"]:
                _warn(cmds, warnings, plug, source, "the shader recursion limit was reached. Cycles uses the default PBR layer",
                      translator=translator)
            else:
                _reduced_warnings(translator, warnings, child, origins, retained=retained)
        elif attr == trace.get("bottom_mask"):
            _warn(cmds, warnings, plug, source, "Cycles uses the bottom layer as the opaque base of the blend",
                  translator=translator)
        elif attr in legacy:
            warnings.extend(message for message in legacy[attr][1] if message not in warnings)
        elif attr in lookups:
            info, facts = lookups[attr]
            if info:
                origins.setdefault(id(info), []).append((plug, source, info, facts))
            if attr == "normalCamera":
                if not info or id(info) in retained:
                    _normal_warnings(translator, warnings, plug, source, info, facts)
            elif not info and attr not in unused_masks:
                reason = facts.get("failure", "the connected network could not be turned into a texture")
                fallback = ("Cycles uses a constant blend from the evaluated Maya mix"
                            if attr == "mix" else
                            "Cycles uses a constant blend from the evaluated Maya transparency"
                            if attr.endswith(".transparency") else _VALUE_FALLBACK)
                _warn(cmds, warnings, plug, source, f"{reason}. {fallback}", translator=translator)
            elif info and "native" in info and attr != "mix" and not attr.endswith(".transparency"):
                warnings.extend(message for message in facts["warnings"] if message not in warnings)
            elif info and id(info) in retained:
                output = "color" if attr in ("color", "baseColor") or attr.endswith(".color") else "r"
                _texture_warnings(cmds, warnings, plug, source, info, facts, output, reduced=True, translator=translator)
        elif parent in lookups or parent in children or parent in legacy:
            info, _ = lookups.get(parent, legacy.get(parent, (None, {})))
            if parent == "normalCamera":
                fallback = "Cycles uses one tangent-space map for the full normal" if info else _NORMAL_FALLBACK
            else:
                fallback = "Cycles uses one image output for the full input" if info else _VALUE_FALLBACK
            _warn(cmds, warnings, plug, source, f"the reduced shader reads the parent plug only. {fallback}",
                  translator=translator)
        elif parent in constants:
            fallback = _constant_fallback(parent)
            if parent in ("base", "baseWeight") and lookups.get("baseColor", (None,))[0]:
                fallback = "the reduced Cycles shader uses the base-color image without this base weight"
            _warn(cmds, warnings, plug, source, fallback, translator=translator)
        elif parent in _COAT_NORMALS:
            _warn(cmds, warnings, plug, source, "Cycles uses the default coat normal", translator=translator)
        else:
            _warn(cmds, warnings, plug, source, "the reduced Cycles shader has no input for this connection",
                  translator=translator)

    for attr, (_, texture_warnings) in legacy.items():
        if f"{shader}.{attr}" not in incoming:
            warnings.extend(message for message in texture_warnings if message not in warnings)
    for blend in trace.get("blends", []):
        _mix_warnings(translator, warnings, shader, blend, origins)


def _animated_texture(texture):
    if isinstance(texture, TextureMix):
        return any(_animated_texture(value) for value in (texture.base, texture.top, texture.factor))
    if not isinstance(texture, TextureInput) or texture.signal is None:
        return False
    visited = set()
    pending = [texture.signal]
    while pending:
        signal = pending.pop()
        if signal.animated:
            return True
        if id(signal.node) not in visited:
            visited.add(id(signal.node))
            pending.extend(value for _, value in signal.node.inputs if isinstance(value, graph.Output))
    return False


def material_translator(cmds):
    import cycles_textures

    return graph.Translator(cmds, cycles_textures)


def _unlit_transparency_texture(cmds, resolver, shader, attr, incoming, warnings, translator):
    plug = f"{shader}.{attr}"
    connected = _compound_source(cmds, plug, incoming, translator)
    if not connected:
        return None
    dest, source = connected
    native = _graph_texture(translator, dest, source, is_data=True, warnings=warnings, missing_image=False)
    if native is not None:
        if file_opacity_source(cmds, source, node_type=translator.node_type):
            operations = ()
        else:
            operations = ("mean", "invert") if native.signal.kind == "color" else ("invert",)
        return replace(native, scalar_operations=operations)
    fallback = _constant_fallback(attr)
    texture = _texture_input(cmds, resolver, shader, attr, "alpha", warnings, incoming=incoming,
                             fallback=fallback, translator=translator)
    if texture is not None:
        return replace(texture, scalar_operations=scalar_texture_operations(cmds, source, invert=True))
    return None


def _read_unlit_material(cmds, resolver, translator, shader: str, kind: str, warnings: list) -> CyclesMaterial:
    """Read Maya's surfaceShader (outColor, outTransparency) or MtoA's aiFlat (color) as unlit."""
    get = _plain_get(cmds, shader)
    if kind == "surfaceShader":
        color_attr, default_color, transparency_attr = "outColor", (0.0, 0.0, 0.0), "outTransparency"
        supported = {"outColor": "color", "outTransparency": "alpha"}
    else:
        color_attr, default_color, transparency_attr = "color", (1.0, 1.0, 1.0), None
        supported = {"color": "color"}
    color = (tuple(float(c) for c in get(color_attr))
             if cmds.attributeQuery(color_attr, node=shader, exists=True) else default_color)
    alpha = 1.0
    if transparency_attr and cmds.attributeQuery(transparency_attr, node=shader, exists=True):
        tr = tuple(float(c) for c in get(transparency_attr))
        alpha = max(0.0, min(1.0, 1.0 - sum(tr) / 3.0))
    params = {"color": color, "alpha": alpha}
    textures: dict = {}
    incoming = translator.incoming(shader)
    handled_components: set = set()
    if cmds.attributeQuery(color_attr, node=shader, exists=True):
        tex = _texture_input(cmds, resolver, shader, color_attr, "color", warnings, incoming=incoming,
                             translator=translator, handled_components=handled_components)
        if tex is not None:
            textures["color"] = tex
    if transparency_attr and cmds.attributeQuery(transparency_attr, node=shader, exists=True):
        tex = _unlit_transparency_texture(cmds, resolver, shader, transparency_attr, incoming, warnings, translator)
        if tex is not None:
            textures["alpha"] = tex
    for plug, source in incoming.items():
        attr = plug.split(".", 1)[1]
        parent = translator.parent(shader, attr)
        if parent in _NON_RENDER_INPUTS or plug in handled_components:
            continue
        if attr in supported:
            continue
        if parent in supported:
            if parent == transparency_attr:
                if "alpha" not in textures:
                    _warn(cmds, warnings, plug, source, _constant_fallback(parent), translator=translator)
                continue
            fallback = ("Cycles uses one image output for the full input"
                        if supported[parent] in textures else _VALUE_FALLBACK)
            _warn(cmds, warnings, plug, source, f"the resolver reads the parent plug only. {fallback}",
                  translator=translator)
        else:
            _warn(cmds, warnings, plug, source, "the Cycles shader has no input for this connection",
                  translator=translator)
    return CyclesMaterial(params=params, textures=textures, warnings=warnings, unlit=True)


def _read_hair_material(cmds, resolver, translator, shader: str, warnings: list) -> CyclesMaterial:
    """Read MtoA's aiStandardHair into a Cycles Principled Hair BSDF material."""
    get = _plain_get(cmds, shader)
    params, hair_warnings = cycles_hair.standard_hair_to_cycles(get)
    warnings.extend(hair_warnings)
    textures: dict = {}
    chain: list = []
    incoming = translator.incoming(shader)
    handled_components: set = set()
    aniso = bool(params.get("_roughness_anisotropic", False))
    is_chiang = params.get("model") == "Chiang"
    supported = dict(cycles_hair.STANDARD_HAIR_TEXTURED)
    if not aniso:
        supported.pop("azimuthalRoughness", None)
    if is_chiang:
        for attr in cycles_hair.STANDARD_HAIR_LOBE_WEIGHTS:
            supported.pop(attr, None)

    for attr, socket in supported.items():
        if not cmds.attributeQuery(attr, node=shader, exists=True):
            continue
        if attr == "opacity":
            tex = _standard_opacity_texture(cmds, resolver, shader, incoming, warnings, translator)
        else:
            tex = _texture_input(cmds, resolver, shader, attr, socket, warnings, incoming=incoming,
                                 translator=translator, handled_components=handled_components)
        if tex is None:
            continue
        textures[socket] = tex
        if socket == "tint":
            bw = float(params.get("_base_weight", 1.0))
            if abs(bw - 1.0) > 1e-6:
                chain = [("multiply", (bw, bw, bw))]

    for plug, source in incoming.items():
        attr = plug.split(".", 1)[1]
        parent = translator.parent(shader, attr)
        if parent in _NON_RENDER_INPUTS or plug in handled_components:
            continue
        if attr in supported:
            continue
        if attr in cycles_hair.STANDARD_HAIR_CONSTANTS or parent in cycles_hair.STANDARD_HAIR_CONSTANTS:
            _warn(cmds, warnings, plug, source,
                  _constant_fallback(parent if parent in cycles_hair.STANDARD_HAIR_CONSTANTS else attr),
                  translator=translator)
        elif parent in supported:
            if parent == "opacity":
                if "alpha" not in textures:
                    _warn(cmds, warnings, plug, source, _constant_fallback("opacity"), translator=translator)
                continue
            fallback = ("Cycles uses one image output for the full input"
                        if supported[parent] in textures else _VALUE_FALLBACK)
            _warn(cmds, warnings, plug, source, f"the resolver reads the parent plug only. {fallback}",
                  translator=translator)
        else:
            _warn(cmds, warnings, plug, source, "the Cycles hair shader has no input for this connection",
                  translator=translator)
    return CyclesMaterial(params=params, textures=textures, base_chain=chain, warnings=warnings, hair=True)


def _collect_material_textures(material: CyclesMaterial | None) -> list:
    """Every TextureInput / TextureMix reachable from ``material`` (including nested closure graphs)."""
    if material is None:
        return []
    out: list = [*material.textures.values()]
    if material.normal_map is not None:
        out.append(material.normal_map)
    if material.coat_normal_map is not None:
        out.append(material.coat_normal_map)
    if material.displacement is not None:
        out.append(material.displacement.texture)
    if material.volume is not None:
        out.extend(material.volume.textures.values())
    if material.ray_switch is not None:
        for slot in material.ray_switch.slots.values():
            if slot.texture is not None:
                out.append(slot.texture)
            elif slot.material is not None:
                out.extend(_collect_material_textures(slot.material))
    cg = material.closure_graph
    if isinstance(cg, TwoSidedClosure):
        out.extend(_collect_material_textures(cg.front))
        out.extend(_collect_material_textures(cg.back))
    elif isinstance(cg, LayerShaderClosure):
        for entry in cg.layers:
            if entry.mix_texture is not None:
                out.append(entry.mix_texture)
            out.extend(_collect_material_textures(entry.shader))
    elif isinstance(cg, MatteClosure):
        if cg.opacity_texture is not None:
            out.append(cg.opacity_texture)
        out.extend(_collect_material_textures(cg.passthrough))
    return out


def _is_surface_shader_node(cmds, node: str, translator=None) -> bool:
    kind = translator.node_type(node) if translator else cmds.nodeType(node)
    if kind in _NATIVE_SHADERS:
        return kind not in _VOLUME_SHADERS
    try:
        return bool(cmds.getClassification(kind, satisfies="shader/surface"))
    except Exception:
        return False


def _read_ray_switch(cmds, resolver, translator, shader: str, warnings: list, *, depth: int = 0) -> CyclesMaterial:
    """Read MtoA's aiRaySwitch (ray_switch_shader) into a RaySwitchInput."""
    get = _plain_get(cmds, shader)
    incoming = translator.incoming(shader)
    slots: dict[str, RaySwitchSlot] = {}
    for slot in RAY_SWITCH_SLOTS:
        plug = f"{shader}.{slot}"
        source = incoming.get(plug)
        if source:
            src_node = source.split(".", 1)[0]
            if depth < 3 and _is_surface_shader_node(cmds, src_node, translator):
                child = _read_child_material(cmds, resolver, translator, source, warnings, depth)
                if child is not None:
                    warnings.extend(w for w in child.warnings if w not in warnings)
                    slots[slot] = RaySwitchSlot(material=child)
                    continue
            tex = _texture_input(cmds, resolver, shader, slot, "color", warnings, incoming=incoming,
                                 translator=translator)
            if tex is not None:
                slots[slot] = RaySwitchSlot(texture=tex)
                continue
        if cmds.attributeQuery(slot, node=shader, exists=True):
            raw = get(slot)
            color = tuple(float(c) for c in raw) if isinstance(raw, (tuple, list)) else (float(raw),) * 3
        else:
            color = (0.0, 0.0, 0.0)
        slots[slot] = RaySwitchSlot(color=color)
    return CyclesMaterial(params={}, ray_switch=RaySwitchInput(slots=slots), warnings=warnings)


def _read_attr_default(cmds, node: str, attr: str, default):
    if not cmds.attributeQuery(attr, node=node, exists=True):
        return default
    value = cmds.getAttr(f"{node}.{attr}")
    if isinstance(value, list):
        value = value[0]
    if isinstance(default, tuple) and isinstance(value, (list, tuple)):
        return tuple(float(v) for v in value[:len(default)])
    if isinstance(default, bool):
        return bool(value)
    if isinstance(default, int):
        return int(value)
    if isinstance(default, float):
        return float(value)
    return value


def _read_direct_utility_material(cmds, resolver, translator, shader: str, kind: str, warnings: list) -> CyclesMaterial:
    """Assigning an Arnold RGB/float utility shader directly to a shadingEngine renders it unlit."""
    is_float = kind in _DIRECT_UTILITY_FLOAT_SHADERS
    out_attr = "outValue" if is_float else "outColor"
    source = f"{shader}.{out_attr}"
    sig = translator.translate(source, is_data=is_float)
    if sig is None:
        reason = graph_utility.decline_reason(translator, source)
        detail = f" ({reason})" if reason else ""
        _warn(cmds, warnings, source, None,
              f"Cycles cannot translate {kind} natively{detail}; using constant black surface",
              translator=translator)
        return CyclesMaterial(params={"color": (0.0, 0.0, 0.0), "alpha": 1.0}, warnings=warnings, unlit=True)
    if sig.kind == "float":
        sig = graph.Output(graph.node("UtilityRGB", "combine_color", r=sig, g=sig, b=sig), "color", "color",
                           animated=sig.animated, notes=sig.notes)
    cs = DATA if is_float else (LINEAR if translator.ocio_active() else LINEAR)
    tex = TextureInput(path="", colorspace=cs, signal=sig)
    return CyclesMaterial(params={"color": (0.0, 0.0, 0.0), "alpha": 1.0},
                          textures={"color": tex}, warnings=warnings, unlit=True)


def _read_child_material(cmds, resolver, translator, source: str, warnings: list, depth: int) -> CyclesMaterial | None:
    """Recursively translate a closure input (aiTwoSided front/back, aiLayerShader input, aiMatte passthrough)."""
    if depth > 8:
        _warn(cmds, warnings, source, None,
              "the shader recursion limit (8) was reached; Cycles uses a black diffuse closure",
              translator=translator)
        return None
    node = source.split(".", 1)[0]
    kind = translator.node_type(node)
    if kind in _SKIPPED_SHADERS:
        _warn(cmds, warnings, source, None,
              f"{kind} cannot be nested inside a Cycles closure shader; using default Principled BSDF",
              translator=translator)
        return CyclesMaterial(params={"base_color": (0.5, 0.5, 0.5), "roughness": 0.5})
    if (kind in _NATIVE_SHADERS or kind in _LEGACY_TYPES or kind in _LAYER_TYPES
            or kind in ("openPBRSurface", "standardSurface", "aiStandardSurface")):
        return _read_surface_material(cmds, resolver, translator, node, kind, warnings, depth=depth + 1)
    # Non-surface utility/texture node connected directly to a closure slot -> unlit emission closure.
    sig = translator.translate(source, is_data=False)
    if sig is not None:
        if sig.kind == "float":
            sig = graph.Output(graph.node("ClosureRGB", "combine_color", r=sig, g=sig, b=sig), "color", "color",
                               animated=sig.animated, notes=sig.notes)
        return CyclesMaterial(params={"color": (0.0, 0.0, 0.0), "alpha": 1.0},
                              textures={"color": TextureInput(path="", colorspace=LINEAR, signal=sig)},
                              unlit=True)
    return _read_surface_material(cmds, resolver, translator, node, kind, warnings, depth=depth + 1)


def _read_two_sided(cmds, resolver, translator, shader: str, warnings: list, depth: int) -> CyclesMaterial:
    """Read MtoA aiTwoSided (front, back) into a TwoSidedClosure (Geometry.Backfacing + Mix Shader)."""
    incoming = translator.incoming(shader)
    front_src = incoming.get(f"{shader}.front")
    back_src = incoming.get(f"{shader}.back")
    front = _read_child_material(cmds, resolver, translator, front_src, warnings, depth) if front_src else None
    back = _read_child_material(cmds, resolver, translator, back_src, warnings, depth) if back_src else None
    for plug, source in incoming.items():
        attr = plug.split(".", 1)[1]
        parent = translator.parent(shader, attr)
        if parent in _NON_RENDER_INPUTS or attr in ("front", "back"):
            continue
        _warn(cmds, warnings, plug, source, "Cycles aiTwoSided only supports front and back closure inputs",
              translator=translator)
    return CyclesMaterial(params={}, warnings=warnings, closure_graph=TwoSidedClosure(front=front, back=back))


def _read_layer_shader(cmds, resolver, translator, shader: str, warnings: list, depth: int) -> CyclesMaterial:
    """Read MtoA aiLayerShader (enable1..8, input1..8, mix1..8) as nested Mix Shader closures."""
    incoming = translator.incoming(shader)
    layers: list[LayerShaderEntry] = []
    handled: set[str] = set()
    for idx in range(1, 9):
        enable_attr = f"enable{idx}"
        input_attr = f"input{idx}"
        mix_attr = f"mix{idx}"
        if not _read_attr_default(cmds, shader, enable_attr, True):
            continue
        input_plug = f"{shader}.{input_attr}"
        input_src = incoming.get(input_plug)
        if not input_src:
            continue
        handled.add(input_plug)
        mix_plug = f"{shader}.{mix_attr}"
        mix_tex = None
        mix_val = _read_attr_default(cmds, shader, mix_attr, 1.0)
        if mix_plug in incoming:
            handled.add(mix_plug)
            mix_tex = _texture_input(cmds, resolver, shader, mix_attr, "alpha", warnings,
                                     incoming=incoming, translator=translator)
        elif mix_val > 1.0 + 1e-6:
            _warn(cmds, warnings, mix_plug, None,
                  f"Cycles mix_closure clamps mix factors to [0, 1] (aiLayerShader {mix_attr}={mix_val:g} clamped to 1.0)",
                  translator=translator)
            mix_val = 1.0
        else:
            mix_val = max(0.0, mix_val)
        if mix_tex is None and mix_val <= 1e-6:
            continue
        child = _read_child_material(cmds, resolver, translator, input_src, warnings, depth)
        layers.append(LayerShaderEntry(shader=child, mix=mix_val, mix_texture=mix_tex))
    for plug, source in incoming.items():
        attr = plug.split(".", 1)[1]
        parent = translator.parent(shader, attr)
        if parent in _NON_RENDER_INPUTS or plug in handled:
            continue
        if re.fullmatch(r"(?:input|mix|enable)[1-8]", attr):
            continue
        _warn(cmds, warnings, plug, source, "Cycles aiLayerShader has no input for this connection",
              translator=translator)
    return CyclesMaterial(params={}, warnings=warnings, closure_graph=LayerShaderClosure(layers=tuple(layers)))


def _read_car_paint(cmds, resolver, translator, shader: str, warnings: list) -> CyclesMaterial:
    """Approximate MtoA aiCarPaint with Cycles Principled BSDF + clearcoat + Voronoi procedural flakes."""
    _warn(cmds, warnings, shader, None,
          "aiCarPaint is approximated in Cycles with Principled BSDF (base, specular, coat, and procedural "
          "Voronoi flakes); flip-flop/light-facing colour shifts and multi-layer flakes are not supported",
          translator=translator)
    base = max(0.0, min(1.0, _read_attr_default(cmds, shader, "base", 0.8)))
    base_color = _read_attr_default(cmds, shader, "baseColor", (1.0, 0.0, 0.0))
    base_roughness = max(0.0, min(1.0, _read_attr_default(cmds, shader, "baseRoughness", 0.5)))
    specular = max(0.0, min(1.0, _read_attr_default(cmds, shader, "specular", 1.0)))
    specular_color = _read_attr_default(cmds, shader, "specularColor", (1.0, 1.0, 1.0))
    specular_roughness = max(0.0, min(1.0, _read_attr_default(cmds, shader, "specularRoughness", 0.05)))
    specular_ior = max(1.0, _read_attr_default(cmds, shader, "specularIOR", 1.52))
    coat = max(0.0, min(1.0, _read_attr_default(cmds, shader, "coat", 1.0)))
    coat_color = _read_attr_default(cmds, shader, "coatColor", (1.0, 1.0, 1.0))
    coat_roughness = max(0.0, min(1.0, _read_attr_default(cmds, shader, "coatRoughness", 0.0)))
    coat_ior = max(1.0, _read_attr_default(cmds, shader, "coatIOR", 1.5))

    flake_color = _read_attr_default(cmds, shader, "flakeColor", (1.0, 1.0, 1.0))
    flake_roughness = max(0.0, min(1.0, _read_attr_default(cmds, shader, "flakeRoughness", 0.4)))
    flake_ior = max(1.0, _read_attr_default(cmds, shader, "flakeIOR", 100.0))
    flake_scale = max(1e-6, _read_attr_default(cmds, shader, "flakeScale", 0.001))
    flake_density = max(0.0, min(1.0, _read_attr_default(cmds, shader, "flakeDensity", 0.0)))
    flake_normal_rand = max(0.0, min(1.0, _read_attr_default(cmds, shader, "flakeNormalRandomize", 0.5)))
    raw_space = _read_attr_default(cmds, shader, "flakeCoordSpace", "Pref")
    flake_space = str(raw_space).strip().lower() if isinstance(raw_space, str) else {0: "world", 1: "object", 2: "pref"}.get(int(raw_space), "object")

    params = {
        "base_color": tuple(c * base for c in base_color),
        "diffuse_roughness": -base_roughness if base_roughness > 0.0 else 0.0,
        "metallic": 0.0,
        "roughness": specular_roughness,
        "ior": specular_ior,
        "specular_ior_level": specular,
        "specular_tint": specular_color,
        "coat_weight": coat,
        "coat_roughness": coat_roughness,
        "coat_ior": coat_ior,
        "coat_tint": coat_color,
        "alpha": 1.0,
    }
    incoming = translator.incoming(shader)
    textures: dict = {}
    chain: list = []
    handled: set[str] = set()
    cp_textured = {
        "baseColor": "base_color",
        "specularColor": "specular_tint",
        "specularRoughness": "roughness",
        "coat": "coat_weight",
        "coatColor": "coat_tint",
        "coatRoughness": "coat_roughness",
    }
    for attr, socket in cp_textured.items():
        if not cmds.attributeQuery(attr, node=shader, exists=True):
            continue
        tex = _texture_input(cmds, resolver, shader, attr, socket, warnings, incoming=incoming,
                             translator=translator, handled_components=handled)
        if tex is None:
            continue
        textures[socket] = tex
        if socket == "base_color" and abs(base - 1.0) > 1e-6:
            chain = [("multiply", (base, base, base))]

    coat_normal_map = None
    coat_normal_src = incoming.get(f"{shader}.coatNormal")
    if coat_normal_src:
        import cycles_graph_procedural as procedural

        handled.add(f"{shader}.coatNormal")
        cn_sig = procedural.normal_signal(translator, coat_normal_src) or translator.translate_input(
            f"{shader}.coatNormal", coat_normal_src, is_data=True)
        if cn_sig is not None:
            coat_normal_map = TextureInput(path="", colorspace=DATA, signal=cn_sig)
        else:
            _warn(cmds, warnings, f"{shader}.coatNormal", coat_normal_src,
                  "Cycles uses the default coat normal", translator=translator)

    normal_map = None
    if flake_density > 1e-6:
        if flake_space == "world":
            coord = graph.Output(graph.node("FlakeGeom", "geometry"), "position", "vector")
        else:
            coord = graph.Output(graph.node("TexCoord", "texture_coordinate"), "object", "vector")
        freq = 1.0 / flake_scale
        vor = graph.node("CarPaintFlakes", "voronoi_texture", dimensions="3D", feature="f1",
                         vector=coord, scale=freq)
        cell_col = graph.Output(vor, "color", "color")
        cell_id = graph.Output(graph.node("CarPaintFlakeID", "separate_color", color=cell_col), "r", "float")
        flake_mask = graph.Output(graph.node("CarPaintFlakeMask", "math", math_type="less_than",
                                             value1=cell_id, value2=flake_density), "value", "float")
        mask_tex = TextureInput(path="", colorspace=DATA, signal=flake_mask)
        # Keep the metallic flake blend moderate in a single Principled BSDF so flake cells add
        # bright metallic reflection without extinguishing the underlying diffuse primer or
        # base-coat specular highlight under directional lighting.
        flake_metal = min(0.85, max(0.0, (flake_ior - 1.0) / 10.0))
        metal_sig = graph.Output(graph.node("CarPaintFlakeMetal", "math", math_type="multiply",
                                            value1=flake_mask, value2=flake_metal), "value", "float")
        textures["metallic"] = TextureInput(path="", colorspace=DATA, signal=metal_sig)

        # Blend base colour and roughness toward metallic flakes where flake_mask == 1.
        base_tex = textures.get("base_color")
        if base_tex is not None:
            textures["base_color"] = TextureMix(base=base_tex, top=flake_color, factor=mask_tex)
        else:
            mix_col = graph.Output(graph.node("CarPaintFlakeCol", "mix_color", blend_type="mix",
                                              fac=flake_mask, a=params["base_color"], b=flake_color),
                                   "result", "color")
            textures["base_color"] = TextureInput(path="", colorspace=LINEAR, signal=mix_col)

        # Blend toward flake roughness gently so the base-coat specular highlight stays intact.
        flake_eff_rough = 0.5 * (specular_roughness + flake_roughness)
        rough_tex = textures.get("roughness")
        if rough_tex is not None:
            textures["roughness"] = TextureMix(base=rough_tex, top=flake_eff_rough, factor=mask_tex)
        else:
            mix_r = graph.Output(graph.node("CarPaintFlakeRough", "mix_float",
                                            fac=flake_mask, a=specular_roughness, b=flake_eff_rough),
                                 "result", "float")
            textures["roughness"] = TextureInput(path="", colorspace=DATA, signal=mix_r)

        if flake_normal_rand > 1e-6:
            # Perturb the flake normal (underneath the smooth clearcoat) with restrained jitter
            # so metallic flakes still catch directional highlights rather than scattering black.
            surf_n = graph.Output(graph.node("FlakeSurfN", "geometry"), "normal", "vector")
            rand_v = graph.Output(graph.node("FlakeNShift", "vector_math", math_type="multiply_add",
                                             vector1=cell_col, vector2=(2.0, 2.0, 2.0), vector3=(-1.0, -1.0, -1.0)),
                                  "vector", "vector")
            strength = graph.Output(graph.node("FlakeNWeight", "math", math_type="multiply",
                                               value1=flake_mask, value2=flake_normal_rand * 0.12),
                                    "value", "float")
            delta_n = graph.Output(graph.node("FlakeNDelta", "vector_math", math_type="scale",
                                              vector1=rand_v, scale=strength), "vector", "vector")
            added_n = graph.Output(graph.node("FlakeNAdd", "vector_math", math_type="add",
                                              vector1=surf_n, vector2=delta_n), "vector", "vector")
            flake_n = graph.Output(graph.node("FlakeNNorm", "vector_math", math_type="normalize",
                                              vector1=added_n), "vector", "vector")
            normal_map = TextureInput(path="", colorspace=DATA, signal=flake_n)

    for plug, source in incoming.items():
        attr = plug.split(".", 1)[1]
        parent = translator.parent(shader, attr)
        if parent in _NON_RENDER_INPUTS or plug in handled or attr in cp_textured:
            continue
        _warn(cmds, warnings, plug, source, "Cycles aiCarPaint approximation does not support this input connection",
              translator=translator)

    return CyclesMaterial(params=params, textures=textures, base_chain=chain,
                          normal_map=normal_map, coat_normal_map=coat_normal_map, warnings=warnings)


def _read_toon(cmds, resolver, translator, shader: str, warnings: list) -> CyclesMaterial:
    """Warn that aiToon is not supported and fall back to a Principled BSDF with its basic colours."""
    _warn(cmds, warnings, shader, None,
          "aiToon is not supported in Cycles (toon edge detection, silhouettes, and cel tonemapping have no "
          "Cycles equivalent); falling back to Principled BSDF",
          translator=translator)
    base = max(0.0, min(1.0, _read_attr_default(cmds, shader, "base", 0.8)))
    base_color = _read_attr_default(cmds, shader, "baseColor", (1.0, 1.0, 1.0))
    specular = max(0.0, min(1.0, _read_attr_default(cmds, shader, "specular", 0.0)))
    specular_color = _read_attr_default(cmds, shader, "specularColor", (1.0, 1.0, 1.0))
    specular_roughness = max(0.0, min(1.0, _read_attr_default(cmds, shader, "specularRoughness", 0.0)))
    transmission = max(0.0, min(1.0, _read_attr_default(cmds, shader, "transmission", 0.0)))
    sheen = max(0.0, min(1.0, _read_attr_default(cmds, shader, "sheen", 0.0)))
    sheen_color = _read_attr_default(cmds, shader, "sheenColor", (1.0, 1.0, 1.0))
    sheen_roughness = max(0.0, min(1.0, _read_attr_default(cmds, shader, "sheenRoughness", 0.3)))
    emission = max(0.0, _read_attr_default(cmds, shader, "emission", 0.0))
    emission_color = _read_attr_default(cmds, shader, "emissionColor", (1.0, 1.0, 1.0))
    ior = max(1.0, _read_attr_default(cmds, shader, "IOR", 1.52))
    params = {
        "base_color": tuple(c * base for c in base_color),
        "metallic": 0.0,
        "roughness": specular_roughness,
        "ior": ior,
        "specular_ior_level": 0.5 * specular,
        "specular_tint": specular_color,
        "transmission_weight": transmission,
        "sheen_weight": sheen,
        "sheen_tint": sheen_color,
        "sheen_roughness": sheen_roughness,
        "emission_strength": emission,
        "emission_color": emission_color,
        "alpha": 1.0,
    }
    incoming = translator.incoming(shader)
    textures: dict = {}
    chain: list = []
    if cmds.attributeQuery("baseColor", node=shader, exists=True):
        tex = _texture_input(cmds, resolver, shader, "baseColor", "base_color", warnings,
                             incoming=incoming, translator=translator)
        if tex is not None:
            textures["base_color"] = tex
            if abs(base - 1.0) > 1e-6:
                chain = [("multiply", (base, base, base))]
    return CyclesMaterial(params=params, textures=textures, base_chain=chain, warnings=warnings)


def _read_shadow_matte(cmds, resolver, translator, shader: str, warnings: list) -> CyclesMaterial:
    """Read MtoA aiShadowMatte into a Principled BSDF (the object flag cycles:is_shadow_catcher handles catching)."""
    diffuse_color = _read_attr_default(cmds, shader, "diffuseColor", (1.0, 1.0, 1.0))
    diffuse_intensity = max(0.0, _read_attr_default(cmds, shader, "diffuseIntensity", 0.7))
    indirect_spec = _read_attr_default(cmds, shader, "indirectSpecularEnable", False)
    spec_color = _read_attr_default(cmds, shader, "specularColor", (1.0, 1.0, 1.0))
    spec_intensity = max(0.0, _read_attr_default(cmds, shader, "specularIntensity", 1.0))
    spec_roughness = max(0.0, min(1.0, _read_attr_default(cmds, shader, "specularRoughness", 0.2)))
    spec_ior = max(1.0, _read_attr_default(cmds, shader, "specularIOR", 1.5))

    shadow_color = _read_attr_default(cmds, shader, "shadowColor", (0.0, 0.0, 0.0))
    shadow_opacity = _read_attr_default(cmds, shader, "shadowOpacity", 1.0)
    backlighting = _read_attr_default(cmds, shader, "backlighting", 0.0)
    raw_bg = _read_attr_default(cmds, shader, "background", 0)
    bg_is_color = (str(raw_bg).strip().lower() == "background_color") if isinstance(raw_bg, str) else int(raw_bg) == 1
    if any(abs(c) > 1e-6 for c in shadow_color) or abs(shadow_opacity - 1.0) > 1e-6:
        _warn(cmds, warnings, shader, None,
              "Cycles shadow catcher uses black shadows at full opacity (aiShadowMatte shadowColor/shadowOpacity "
              "are ignored)", translator=translator)
    if backlighting > 1e-6:
        _warn(cmds, warnings, f"{shader}.backlighting", None,
              "Cycles shadow catcher does not support backlighting", translator=translator)
    if bg_is_color:
        _warn(cmds, warnings, f"{shader}.background", None,
              "Cycles shadow catcher always composites over the scene background (background_color mode is ignored)",
              translator=translator)

    params = {
        "base_color": tuple(c * diffuse_intensity for c in diffuse_color),
        "metallic": 0.0,
        "roughness": spec_roughness if indirect_spec else 1.0,
        "ior": spec_ior,
        "specular_ior_level": (0.5 * spec_intensity) if indirect_spec else 0.0,
        "specular_tint": spec_color,
        "alpha": 1.0,
    }
    incoming = translator.incoming(shader)
    textures: dict = {}
    chain: list = []
    if cmds.attributeQuery("diffuseColor", node=shader, exists=True):
        tex = _texture_input(cmds, resolver, shader, "diffuseColor", "base_color", warnings,
                             incoming=incoming, translator=translator)
        if tex is not None:
            textures["base_color"] = tex
            if abs(diffuse_intensity - 1.0) > 1e-6:
                chain = [("multiply", (diffuse_intensity, diffuse_intensity, diffuse_intensity))]
    return CyclesMaterial(params=params, textures=textures, base_chain=chain, warnings=warnings)


def _read_matte(cmds, resolver, translator, shader: str, warnings: list, depth: int) -> CyclesMaterial:
    """Read MtoA aiMatte into a MatteClosure (cycles:holdout + optional camera-ray passthrough/opacity)."""
    color = _read_attr_default(cmds, shader, "color", (0.0, 0.0, 0.0))
    color_a = _read_attr_default(cmds, shader, "colorA", 0.0)
    if any(abs(c) > 1e-6 for c in color) or abs(color_a) > 1e-6:
        _warn(cmds, warnings, f"{shader}.color", None,
              "Cycles holdout always outputs transparent black (0, 0, 0, 0); non-black aiMatte color is ignored",
              translator=translator)
    opacity_rgb = _read_attr_default(cmds, shader, "opacity", (1.0, 1.0, 1.0))
    opacity_val = max(0.0, min(1.0, sum(opacity_rgb) / 3.0))
    incoming = translator.incoming(shader)
    opacity_tex = (_standard_opacity_texture(cmds, resolver, shader, incoming, warnings, translator)
                   if cmds.attributeQuery("opacity", node=shader, exists=True) else None)
    passthrough_src = incoming.get(f"{shader}.passthrough")
    passthrough = (_read_child_material(cmds, resolver, translator, passthrough_src, warnings, depth)
                   if passthrough_src else None)
    return CyclesMaterial(
        params={},
        warnings=warnings,
        closure_graph=MatteClosure(opacity=opacity_val, opacity_texture=opacity_tex, passthrough=passthrough),
    )


def _read_clip_geo(cmds, resolver, translator, shader: str, warnings: list) -> CyclesMaterial:
    """Warn that aiClipGeo is not supported and render the clipping mesh as transparent."""
    _warn(cmds, warnings, shader, None,
          "aiClipGeo is not supported in Cycles (boolean ray-clipping geometry has no Cycles equivalent); "
          "rendering the clip mesh as transparent",
          translator=translator)
    return CyclesMaterial(params={}, warnings=warnings, closure_graph=TransparentClosure())


def _read_surface_material(cmds, resolver, translator, shader: str, kind: str, warnings: list,
                           *, depth: int = 0) -> CyclesMaterial:
    if kind in _RAY_SWITCH_SHADERS:
        return _read_ray_switch(cmds, resolver, translator, shader, warnings, depth=depth)
    if kind in _UNLIT_SHADERS:
        return _read_unlit_material(cmds, resolver, translator, shader, kind, warnings)
    if kind in _HAIR_SHADERS:
        return _read_hair_material(cmds, resolver, translator, shader, warnings)
    if kind in _DIRECT_UTILITY_COLOR_SHADERS or kind in _DIRECT_UTILITY_FLOAT_SHADERS:
        return _read_direct_utility_material(cmds, resolver, translator, shader, kind, warnings)
    if kind == "aiTwoSided":
        return _read_two_sided(cmds, resolver, translator, shader, warnings, depth)
    if kind == "aiLayerShader":
        return _read_layer_shader(cmds, resolver, translator, shader, warnings, depth)
    if kind == "aiCarPaint":
        return _read_car_paint(cmds, resolver, translator, shader, warnings)
    if kind == "aiToon":
        return _read_toon(cmds, resolver, translator, shader, warnings)
    if kind == "aiShadowMatte":
        return _read_shadow_matte(cmds, resolver, translator, shader, warnings)
    if kind == "aiMatte":
        return _read_matte(cmds, resolver, translator, shader, warnings, depth)
    if kind == "aiClipGeo":
        return _read_clip_geo(cmds, resolver, translator, shader, warnings)

    get = _plain_get(cmds, shader)
    textures: dict = {}
    chain: list = []
    normal = None
    unsupported_warnings: dict = {}
    unsupported_defaults: dict = {}
    if kind == "openPBRSurface":
        params = openpbr_to_principled(get)
        textured, weight_attr, tints = OPENPBR_TEXTURED, "baseWeight", OPENPBR_TINTS
        constants = _OPENPBR_CONSTANTS
        unsupported_warnings = _OPENPBR_UNSUPPORTED_WARNINGS
        unsupported_defaults = _OPENPBR_UNSUPPORTED_DEFAULTS
    elif kind in ("standardSurface", "aiStandardSurface"):
        params = standard_to_principled(get)
        textured, weight_attr, tints = STANDARD_TEXTURED, "base", STANDARD_TINTS
        constants = _STANDARD_CONSTANTS
        unsupported_warnings = _STANDARD_UNSUPPORTED_WARNINGS
        unsupported_defaults = _STANDARD_UNSUPPORTED_DEFAULTS
    elif kind in _AI_STANDARD_SHADERS:
        params = ai_standard_to_principled(get, warnings=warnings)
        textured, weight_attr, tints = AI_STANDARD_TEXTURED, "Kd", AI_STANDARD_TINTS
        constants = _AI_STANDARD_CONSTANTS
    else:
        trace = {}
        pbr = _extract_cycles_pbr(cmds, resolver, translator, shader, diagnostics=trace)
        retained = {id(pbr[key]) for key in ("tex_albedo", "tex_rough", "tex_metal", "tex_normal") if pbr[key]}
        _reduced_warnings(translator, warnings, trace, {}, retained=retained)
        params = pbr_to_principled(pbr)
        for key, socket in (("tex_albedo", "base_color"), ("tex_rough", "roughness"), ("tex_metal", "metallic")):
            info = pbr.get(key)
            if info and info.get("path"):
                textures[socket] = _reduced_texture(info, color=socket == "base_color", cmds=cmds,
                                                    ocio_active=translator.ocio_active())
        textures.update({_PBR_TEXTURE_SOCKETS[key]: texture for key, texture in pbr.get("cycles_textures", {}).items()})
        if "base_color" in textures:
            chain = pbr.get("base_chain", [])
        normal = pbr.get("tex_normal")
        textured = {}
    incoming = translator.incoming(shader) if textured else {}
    handled_components = set()
    for attr, socket in textured.items():
        if attr in constants or not cmds.attributeQuery(attr, node=shader, exists=True):
            continue
        source = incoming.get(f"{shader}.{attr}")
        scalar_source = None
        if source and attr != "opacity" and socket in ("alpha", "roughness", "metallic", "coat_weight"):
            from silica_materials_convert import scalar_texture_source

            scalar_source = scalar_texture_source(cmds, source, translator=translator)
        if attr == "opacity":
            tex = _standard_opacity_texture(cmds, resolver, shader, incoming, warnings, translator)
        elif scalar_source:
            node, input_attr, operations = scalar_source
            tex = _texture_input(cmds, resolver, node, input_attr, socket, warnings, translator=translator)
            if tex is not None:
                tex = replace(tex, scalar_operations=operations)
        else:
            tex = _texture_input(cmds, resolver, shader, attr, socket, warnings, incoming=incoming,
                                 translator=translator, handled_components=handled_components)
        if tex is None:
            continue
        if kind in ("standardSurface", "aiStandardSurface", "aiStandard") and socket == "diffuse_roughness":
            tex = replace(tex, scalar_operations=tex.scalar_operations + ("negate",))
        textures[socket] = tex
        if socket == "base_color":
            chain = _base_chain(get, weight_attr, tints)
    normal_trace = {}
    if textured:
        normal = _normal_info(cmds, resolver, shader, normal_trace, translator)
    if unsupported_warnings:
        for attr in _changed_settings(cmds, shader, unsupported_defaults, incoming, translator=translator):
            bare = attr.split(" <- ", 1)[0].split(".", 1)[1]
            parent = translator.parent(shader, bare)
            key = bare if bare in unsupported_warnings else (parent if parent in unsupported_warnings else None)
            if key is not None and f"{shader}.{bare}" not in incoming:
                _warn(cmds, warnings, f"{shader}.{key}", None, unsupported_warnings[key], translator=translator)
    for plug, source in incoming.items():
        attr = plug.split(".", 1)[1]
        parent = translator.parent(shader, attr)
        if parent in _NON_RENDER_INPUTS or plug in handled_components:
            continue
        unsupported_key = attr if attr in unsupported_warnings else (
            parent if parent in unsupported_warnings else None
        )
        if unsupported_key is not None:
            _warn(cmds, warnings, plug, source, unsupported_warnings[unsupported_key], translator=translator)
        elif attr == "normalCamera":
            _normal_warnings(translator, warnings, plug, source, normal, normal_trace)
        elif attr in constants or parent in constants:
            _warn(cmds, warnings, plug, source, _constant_fallback(parent if parent in constants else attr),
                  translator=translator)
        elif attr in textured:
            continue
        elif parent in textured or parent == "normalCamera":
            if parent == "opacity":
                if "alpha" not in textures:
                    _warn(cmds, warnings, plug, source, _constant_fallback("opacity"), translator=translator)
                continue
            if parent == "normalCamera":
                fallback = ("Cycles uses one tangent-space map for the full normal" if normal else _NORMAL_FALLBACK)
            elif textured[parent] in textures:
                fallback = "Cycles uses one image output for the full input"
            else:
                fallback = _VALUE_FALLBACK
            _warn(cmds, warnings, plug, source, f"the resolver reads the parent plug only. {fallback}",
                  translator=translator)
        elif attr in _COAT_NORMALS or parent in _COAT_NORMALS:
            _warn(cmds, warnings, plug, source, "Cycles uses the default coat normal", translator=translator)
        else:
            _warn(cmds, warnings, plug, source, "the Cycles shader has no input for this connection",
                  translator=translator)
    material = CyclesMaterial(params=params, textures=textures, base_chain=chain, warnings=warnings)
    if normal and normal.get("path"):
        material.normal_map = normal.get("native") or TextureInput(
            path=str(normal["path"]), colorspace=DATA, repeat=tuple(normal.get("repeat", (1.0, 1.0))),
            offset=tuple(normal.get("offset", (0.0, 0.0))),
            default_color=normal.get("default_color", graph.FILE_DEFAULT_COLOR))
        # Clamp the normal strength to [0, 2]. Bump heights arrive as converted normal maps.
        material.normal_strength = min(2.0, max(0.0, float(normal.get("strength", 1.0))))
    return material


def read_material(cmds, shader: str, *, shading_group=None, translator=None) -> CyclesMaterial | None:
    """Read a Maya surface shader, sharing its translator with any shading-group displacement.

    Return None to keep MayaUSD's UsdPreviewSurface.
    """
    kind = translator.node_type(shader) if translator else cmds.nodeType(shader)
    if kind in _SKIPPED_SHADERS:
        return None
    translator = translator or material_translator(cmds)
    translator.begin_material()
    resolver = translator.resolver
    warnings: list = []
    if kind in _VOLUME_SHADERS:
        vol = _read_volume_shader(cmds, resolver, translator, shader, warnings)
        disp = read_displacement(cmds, shading_group, warnings, translator=translator) if shading_group else None
        maps = [*vol.textures.values(), disp.texture if disp else None]
        _graph_warnings(translator, warnings, maps)
        return CyclesMaterial(
            params={}, volume=vol, displacement=disp, warnings=warnings,
            animated_graph=any(_animated_texture(texture) for texture in maps),
            has_surface=False,
        )
    material = _read_surface_material(cmds, resolver, translator, shader, kind, warnings, depth=0)
    if shading_group is not None:
        material.displacement = read_displacement(cmds, shading_group, warnings, translator=translator)
    maps = _collect_material_textures(material)
    _graph_warnings(translator, warnings, maps)
    material.animated_graph = any(_animated_texture(texture) for texture in maps)
    return material


# Maya displacementShader enums: vectorSpace World:Object:Tangent (Object by default), vectorEncoding
# Floating-Point Absolute:Signed Encoding. Tangent space is X tangent, Y normal, Z bitangent
# (normal x tangent) in Arnold and in Cycles alike. Not read, as Arnold does not read them (checked
# against kick, 23 Nov 2026): yIsUp (hidden; in tangent, object and world space alike) and
# displacementMode (an older attribute the Attribute Editor does not show).
_VECTOR_SPACES = {0: "world", 1: "object", 2: "tangent"}
_SIGNED_ENCODING = 1


def read_displacement(cmds, sg: str, warnings: list, *, translator=None) -> DisplacementInput | None:
    """The displacement of a shading group (its displacementShader), or None.

    Apply the shader scale to the displacement or vectorDisplacement texture. Read Arnold's
    aiDisplacementZeroValue (the map value that leaves the surface in place) and
    aiDisplacementAutoBump (bump detail between displaced vertices).
    """
    plug = f"{sg}.displacementShader"
    source = (translator.incoming(sg).get(plug) if translator else next(iter(_sources(cmds, plug)), None))
    if not source:
        return None
    standalone = translator is None
    translator = translator or material_translator(cmds)
    resolver = translator.resolver
    node = source.split(".", 1)[0]
    kind = translator.node_type(node)
    if kind != "displacementShader":
        _warn(cmds, warnings, plug, source, "Cycles supports displacementShader here and leaves the surface in place",
              translator=translator)
        return None

    def number(attr, default):
        if cmds.attributeQuery(attr, node=node, exists=True):
            return float(cmds.getAttr(f"{node}.{attr}"))
        return default

    incoming = translator.incoming(node)
    vector = any(translator.parent(node, dst.split(".", 1)[1]) == "vectorDisplacement" for dst in incoming)
    attr = "vectorDisplacement" if vector else "displacement"
    if not any(translator.parent(node, dst.split(".", 1)[1]) == attr for dst in incoming):
        _warn(cmds, warnings, plug, source, "no texture is connected to the displacement shader. Cycles leaves the surface in place",
              translator=translator)
        return None
    # A vector map is read as a colour, a height map as a single channel; both as data.
    tex = _texture_input(cmds, resolver, node, attr, "displacement_vector" if vector else "displacement", warnings,
                         fallback="Cycles leaves the surface in place", vector=vector,
                         translator=translator)
    if tex is None:
        return None
    tex.colorspace = DATA
    if vector and tex.output in ("r", "g", "b", "alpha"):
        tex.output = "color"
    for dst, src in incoming.items():
        setting = dst.split(".", 1)[1]
        if setting == attr:
            continue
        if setting == "displacement" and vector:
            fallback = "Cycles uses vector displacement in place of height displacement"
        elif setting in ("scale", "aiScale", "aiDisplacementAutoBump", "aiDisplacementZeroValue", "vectorSpace", "vectorEncoding"):
            used = ((setting != "aiDisplacementZeroValue" or not vector)
                    and (setting not in ("vectorSpace", "vectorEncoding") or vector)
                    and (setting != "aiScale" or not cmds.attributeQuery("scale", node=node, exists=True)))
            fallback = _VALUE_FALLBACK if used else "Cycles leaves this setting out of the exported displacement"
        elif setting in ("yIsUp", "displacementMode"):
            continue  # Maya/Arnold disregard these hidden legacy settings.
        else:
            fallback = "the Cycles displacement shader has no input for this connection"
        _warn(cmds, warnings, dst, src, fallback, translator=translator)
    scale = number("scale", number("aiScale", 1.0))
    midlevel = number("aiDisplacementZeroValue", 0.0)  # Arnold's "Scalar Zero Value": height maps only
    space = "object"
    if vector:
        space = _VECTOR_SPACES.get(int(number("vectorSpace", 1)), "object")
        midlevel = 0.0
        if int(number("vectorEncoding", 0)) == _SIGNED_ENCODING:
            # Signed: the map's 0..1 stands for -1..1, so (2v - 1) * scale = (v - 0.5) * 2 scale.
            midlevel, scale = 0.5, 2.0 * scale
    method = "both" if number("aiDisplacementAutoBump", 0.0) > 0.5 else "true"
    if standalone:
        _graph_warnings(translator, warnings, [tex])
    return DisplacementInput(texture=tex, scale=scale, midlevel=midlevel, vector=vector, space=space, method=method)


_VOLUME_TEXTURED = {
    "density": "density",
    "scatterColor": "color",
    "scatterAnisotropy": "anisotropy",
    "emissionColor": "emission_color",
}
_VOLUME_CONSTANTS = {
    "scatter", "transparent", "transparentDepth", "transparentWeight",
    "emission", "temperature", "blackbodyKelvin", "blackbodyIntensity",
}


def _volume_shader_source(cmds, sg: str, translator=None) -> str | None:
    """Connected supported volume shader plug on a shadingEngine (aiVolumeShader or volumeShader)."""
    for attr in ("aiVolumeShader", "volumeShader"):
        plug = f"{sg}.{attr}"
        try:
            sources = _sources(cmds, plug, translator)
        except Exception:
            sources = ()
        source = sources[0] if sources else None
        if not source:
            continue
        node = source.split(".", 1)[0]
        try:
            kind = translator.node_type(node) if translator else cmds.nodeType(node)
        except Exception:
            kind = None
        if kind in _VOLUME_SHADERS:
            return source
    return None


_VOLUME_UNSUPPORTED_WARNINGS = {
    "displacement": "Cycles Principled Volume has no volume sample displacement; leaving volume undisplaced",
    "transparentChannel": "Cycles Principled Volume has no per-voxel transparency channel; using constant transparent colour",
    "emissionScaling": "Cycles Principled Volume has no emission scaling; using unscaled emission",
    "blackbodyContrast": "Cycles Principled Volume has no blackbody contrast control; using default contrast (1.0)",
    "scatterSecondaryAnisotropyMix": (
        "Cycles Principled Volume has a single phase lobe (no secondary anisotropy mix); "
        "using primary scatterAnisotropy only"
    ),
    "scatterDiffusion": "Cycles Principled Volume has no scatter diffusion approximation; using physical multiple scattering",
}


def _read_volume_shader(cmds, resolver, translator, shader: str, warnings: list) -> VolumeInput:
    get = _plain_get(cmds, shader)
    vol = standard_volume_to_principled(get)
    read = _volume_get_with_defaults(get)
    incoming = translator.incoming(shader)
    connected_parents = {translator.parent(shader, dst.split(".", 1)[1]) for dst in incoming}

    raw_interp = read("interpolation")
    if isinstance(raw_interp, str):
        raw_interp = raw_interp.strip().lower()
    if _VOLUME_INTERPOLATIONS.get(raw_interp) == "closest":
        _warn(cmds, warnings, f"{shader}.interpolation", None,
              "Cycles supports linear and cubic volume interpolation; using linear in place of closest",
              translator=translator)

    if "transparentChannel" not in connected_parents:
        trans_channel = str(read("transparentChannel") or "").strip()
        if trans_channel:
            _warn(cmds, warnings, f"{shader}.transparentChannel", None,
                  f"Cycles Principled Volume has no per-voxel transparency channel ({trans_channel!r}); "
                  "using constant transparent colour",
                  translator=translator)

    if "displacement" not in connected_parents:
        disp_val = read("displacement")
        if isinstance(disp_val, (tuple, list)) and any(abs(float(v)) > 1e-6 for v in disp_val):
            _warn(cmds, warnings, f"{shader}.displacement", None,
                  _VOLUME_UNSUPPORTED_WARNINGS["displacement"],
                  translator=translator)

    if "emissionScaling" not in connected_parents:
        raw_scaling = read("emissionScaling")
        if isinstance(raw_scaling, str):
            raw_scaling = raw_scaling.strip().lower()
        scaling = _VOLUME_EMISSION_SCALINGS.get(raw_scaling, str(raw_scaling))
        if scaling != "none":
            _warn(cmds, warnings, f"{shader}.emissionScaling", None,
                  f"Cycles Principled Volume has no emission scaling ({scaling}); using unscaled emission",
                  translator=translator)

    if "blackbodyContrast" not in connected_parents:
        if abs(float(read("blackbodyContrast")) - 1.0) > 1e-6:
            _warn(cmds, warnings, f"{shader}.blackbodyContrast", None,
                  _VOLUME_UNSUPPORTED_WARNINGS["blackbodyContrast"],
                  translator=translator)

    if "scatterSecondaryAnisotropyMix" not in connected_parents:
        if abs(float(read("scatterSecondaryAnisotropyMix"))) > 1e-6:
            _warn(cmds, warnings, f"{shader}.scatterSecondaryAnisotropyMix", None,
                  _VOLUME_UNSUPPORTED_WARNINGS["scatterSecondaryAnisotropyMix"],
                  translator=translator)

    if "scatterDiffusion" not in connected_parents:
        if abs(float(read("scatterDiffusion"))) > 1e-6:
            _warn(cmds, warnings, f"{shader}.scatterDiffusion", None,
                  _VOLUME_UNSUPPORTED_WARNINGS["scatterDiffusion"],
                  translator=translator)

    handled_components = set()
    for attr, socket in _VOLUME_TEXTURED.items():
        if not cmds.attributeQuery(attr, node=shader, exists=True):
            continue
        if attr == "emissionColor" and vol.emission_mode not in ("channel", "density"):
            continue
        tex = _texture_input(cmds, resolver, shader, attr, socket, warnings, incoming=incoming,
                             translator=translator, handled_components=handled_components)
        if tex is not None:
            vol.textures[socket] = tex

    for plug, source in incoming.items():
        attr = plug.split(".", 1)[1]
        parent = translator.parent(shader, attr)
        if parent in _NON_RENDER_INPUTS or plug in handled_components:
            continue
        unsupported_key = attr if attr in _VOLUME_UNSUPPORTED_WARNINGS else (
            parent if parent in _VOLUME_UNSUPPORTED_WARNINGS else None
        )
        if unsupported_key is not None:
            _warn(cmds, warnings, plug, source, _VOLUME_UNSUPPORTED_WARNINGS[unsupported_key],
                  translator=translator)
        elif attr in _VOLUME_TEXTURED and _VOLUME_TEXTURED[attr] in vol.textures:
            continue
        elif attr in _VOLUME_CONSTANTS or parent in _VOLUME_CONSTANTS or attr in _VOLUME_TEXTURED:
            _warn(cmds, warnings, plug, source, _VALUE_FALLBACK, translator=translator)
        elif parent in _VOLUME_TEXTURED:
            fallback = ("Cycles uses one image output for the full input"
                        if _VOLUME_TEXTURED[parent] in vol.textures else _VALUE_FALLBACK)
            _warn(cmds, warnings, plug, source, f"the resolver reads the parent plug only. {fallback}",
                  translator=translator)
        else:
            _warn(cmds, warnings, plug, source, "Cycles Principled Volume has no input for this connection",
                  translator=translator)

    return vol


def read_volume(cmds, sg: str, warnings: list, *, translator=None) -> VolumeInput | None:
    """The volume shader of a shading group (aiVolumeShader or volumeShader -> aiStandardVolume), or None."""
    source = _volume_shader_source(cmds, sg, translator)
    if not source:
        return None
    standalone = translator is None
    translator = translator or material_translator(cmds)
    if standalone:
        translator.begin_material()
    shader = source.split(".", 1)[0]
    vol = _read_volume_shader(cmds, translator.resolver, translator, shader, warnings)
    if standalone:
        _graph_warnings(translator, warnings, list(vol.textures.values()))
    return vol


def usd_name(name: str) -> str:
    """The prim name MayaUSD gives a Maya node (namespaces and invalid characters become '_')."""
    clean = re.sub(r"[^A-Za-z0-9_]", "_", name.split("|")[-1])
    return clean if clean and not clean[0].isdigit() else f"_{clean}"


_DEFAULT_GROUP = re.compile(r"([A-Za-z]\w*?)\d+SG")
_DEFAULT_NODE = re.compile(r"([A-Za-z]\w*?)\d*")  # <node type><N>, or the bare type name


def _is_node_type(cmds, name: str) -> bool:
    """A node type registered now (MayaUSD checks the live types: an unloaded plug-in's type no longer counts)."""
    try:
        return bool(cmds.nodeType(name, isTypeName=True))
    except RuntimeError:
        return False  # "Unrecognized node type"
    except (TypeError, AttributeError):  # test doubles without isTypeName
        return name in set(getattr(cmds, "allNodeTypes", lambda: ())() or ())


def material_name(cmds, sg: str) -> str:
    """The material prim name MayaUSD gives a shading group.

    A group with Maya's default name, <node type><N>SG, takes its surface shader's name instead: <shader>SG,
    unless the shader's own name is a default one too (<node type><N> or the bare type name): then the group
    keeps its name. Measured with mayaUSDExport (30 Nov and 1 Dec 2026): blinn14SG with bodyDisLayer ->
    bodyDisLayerSG, lambert3SG with a blinn otherShader -> otherShaderSG, aiStandardSurface3SG with aiMat -> aiMatSG,
    ns:nsShader -> ns_nsShaderSG, ns:phong2 -> ns_phong2SG, Lambert2 -> Lambert2SG, foo12 -> foo12SG;
    blinn5SG with phong3, phongE9SG with phong2, blinn8SG with phongE4, lambert5SG with a shader named phong and
    blinn11SG with rampShader5 keep the group's name (a character's phongE9SG fell back to UsdPreviewSurface);
    foo12SG, my_group5SG, ns:blinn42SG, blinn20SG1, blinnSG and A1SG keep their own names.
    """
    short = sg.split("|")[-1]
    match = _DEFAULT_GROUP.fullmatch(short)  # a namespaced group never matches
    if match and _is_node_type(cmds, match.group(1)):
        shaders = cmds.listConnections(f"{short}.surfaceShader", source=True, destination=False) or []
        if shaders:
            own = _DEFAULT_NODE.fullmatch(shaders[0])  # a namespaced shader (ns:phong2) never matches
            if not (own and _is_node_type(cmds, own.group(1))):
                return usd_name(f"{shaders[0]}SG")
    return usd_name(sg)


_PREVIEW_UNSUPPORTED = {"occlusion", "opacityThreshold", "displacement", "useSpecularWorkflow"}
_PREVIEW_INPUTS = {
    "openPBRSurface": {
        "baseColor": "diffuseColor", "specularRoughness": "roughness", "baseMetalness": "metallic",
        "geometryOpacity": "opacity", "specularIOR": "ior", "emissionColor": "emissiveColor",
        "normalCamera": "normal", "coatRoughness": "clearcoatRoughness",
    },
    "standardSurface": {
        "baseColor": "diffuseColor", "specularRoughness": "roughness", "metalness": "metallic",
        "opacity": "opacity", "specularIOR": "ior", "emissionColor": "emissiveColor",
        "normalCamera": "normal", "coatRoughness": "clearcoatRoughness",
    },
}
_LEGACY_PREVIEW_INPUTS = {"color": "diffuseColor", "transparency": "opacity", "incandescence": "emissiveColor",
                          "eccentricity": "roughness", "cosinePower": "roughness", "roughness": "roughness",
                          "normalCamera": "normal"}


def _preview_warnings(cmds, warnings, shader, kind, preview):
    authored = kind in _SKIPPED_SHADERS
    inputs = _PREVIEW_INPUTS.get("standardSurface" if kind == "aiStandardSurface" else kind, _LEGACY_PREVIEW_INPUTS)
    for plug, source in _incoming(cmds, shader).items():
        attr = _parent_plug(cmds, plug).split(".", 1)[1]
        if attr in _NON_RENDER_INPUTS:
            continue
        name = attr if authored else inputs.get(attr)
        usd_input = preview.GetInput(name) if name else None
        if not name or name in _PREVIEW_UNSUPPORTED:
            _warn(cmds, warnings, plug, source, "Cycles renders UsdPreviewSurface without this input")
        elif not usd_input or not usd_input.GetConnectedSource():
            _warn(cmds, warnings, plug, source,
                  "the connection did not carry over to UsdPreviewSurface. Cycles uses a constant surface input")


class _SceneMaterials(dict):
    """Native materials plus the report entries that need to see MayaUSD's stage."""

    def __init__(self, cmds, warnings):
        super().__init__()
        self.cmds = cmds
        self.warnings = warnings
        self.surfaces = {}

    def check_previews(self, stage, usd_materials, authored):
        from pxr import UsdShade

        cmds = self.cmds
        for sg, (source, kind, members) in self.surfaces.items():
            name = material_name(cmds, sg)
            if name in authored:
                continue
            material = usd_materials.get(name)
            if material is None:
                exported, material = _bound_material(cmds, stage, members)
                if not exported:
                    self.warnings.pop(sg, None)
                    continue  # No exported assignment to check.
            surface = material.GetSurfaceOutput() if material else None
            connected = surface.GetConnectedSource() if surface else None
            preview = UsdShade.Shader(connected[0].GetPrim()) if connected else None
            if preview and preview.GetIdAttr().Get() != "UsdPreviewSurface":
                preview = None
            notes = self.warnings.get(sg, []) if name not in self else []
            if kind not in _SKIPPED_SHADERS:
                fallback = ("Cycles uses MayaUSD's UsdPreviewSurface because the native surface did not carry over"
                            if preview else "no usable USD surface was exported. Cycles uses the default surface")
                _warn(cmds, notes, f"{sg}.surfaceShader", source, fallback)
                displacements = _sources(cmds, f"{sg}.displacementShader")
                if displacements:
                    why = ("the surface uses MayaUSD's UsdPreviewSurface" if preview
                           else "the group has no usable USD surface")
                    _warn(cmds, notes, f"{sg}.displacementShader", displacements[0],
                          f"{why}. Cycles leaves the surface in place")
            elif not preview:
                _warn(cmds, notes, f"{sg}.surfaceShader", source,
                      "no usable USD surface was exported. Cycles uses the default surface")
            if preview:
                _preview_warnings(cmds, notes, source.split(".", 1)[0], kind, preview)
            if notes:
                self.warnings[sg] = notes


def _bound_material(cmds, stage, members):
    """Find a Preview Surface even if MayaUSD picked a different material prim name."""
    from pxr import UsdGeom, UsdShade

    from cycles_render import _usd_path_of

    exported = False
    for member in members:
        node, _, component = member.partition(".")
        paths = []
        for path in cmds.ls(node, long=True) or []:
            if cmds.objectType(path, isAType="transform"):
                shapes = cmds.listRelatives(path, shapes=True, fullPath=True, noIntermediate=True) or []
                paths.extend(shapes or [path])
            else:
                paths.append(path)
        for shape in paths:
            prim = stage.GetPrimAtPath(_usd_path_of(cmds, shape))
            image = UsdGeom.Imageable(prim)
            if not image or image.ComputeVisibility() == "invisible":
                continue
            exported = True
            binding = UsdShade.MaterialBindingAPI(prim)
            faces = re.fullmatch(r"f\[(\d+)(?::(\d+))?\]", component)
            if faces:
                first, last = (int(value) if value is not None else int(faces[1]) for value in faces.groups())
                for subset in binding.GetMaterialBindSubsets():
                    if any(first <= index <= last for index in subset.GetIndicesAttr().Get() or []):
                        material, _ = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()
                        if material:
                            return exported, material
            material, _ = binding.ComputeBoundMaterial()
            if material:
                return exported, material
    return exported, None


def _sg_member_kinds(cmds, members, translator=None) -> tuple[bool, bool]:
    """Return ``(has_ai_volume, has_other)`` across a shadingEngine's members."""
    has_ai_volume = False
    has_other = False
    for member in members or ():
        node = str(member).partition(".")[0]
        if not node:
            continue
        try:
            paths = cmds.ls(node, long=True) or [node]
        except Exception:
            paths = [node]
        for path in paths:
            try:
                kind = translator.node_type(path) if translator else cmds.nodeType(path)
            except Exception:
                kind = None
            if kind == "transform":
                try:
                    shapes = cmds.listRelatives(path, shapes=True, fullPath=True, noIntermediate=True) or []
                except Exception:
                    shapes = []
                if not shapes:
                    has_other = True
                for shape in shapes:
                    try:
                        skind = translator.node_type(shape) if translator else cmds.nodeType(shape)
                    except Exception:
                        skind = None
                    if skind == "aiVolume":
                        has_ai_volume = True
                    else:
                        has_other = True
            elif kind == "aiVolume":
                has_ai_volume = True
            else:
                has_other = True
            if has_ai_volume and has_other:
                return True, True
    return has_ai_volume, has_other


def scene_materials(cmds, *, motion_blur=False) -> tuple[dict, dict]:
    """Cycles materials for every shading group with a surface shader, keyed by MayaUSD prim name.

    Returns (materials, warnings by shading group). Shading groups that keep MayaUSD's
    UsdPreviewSurface are left out of the materials. When author_networks sees the stage,
    it adds confirmed Preview Surface losses to the same warning map.
    """
    warnings = {}
    materials = _SceneMaterials(cmds, warnings)
    materials.shader_motion_warning = None
    translator = None
    shader_blur = motion_blur and graph.shader_blur_enabled(cmds)
    # Classifying every member costs a few Maya calls each; only scenes with aiVolume shapes need it.
    scene_has_ai_volume = True
    if hasattr(cmds, "allNodeTypes"):
        scene_has_ai_volume = ("aiVolume" in set(cmds.allNodeTypes() or ())
                               and bool(cmds.ls(type="aiVolume")))
    for sg in cmds.ls(type="shadingEngine") or []:
        plug = f"{sg}.surfaceShader"
        shaders = _sources(cmds, plug, translator)
        shader = shaders[0].split(".", 1)[0] if shaders else None
        members = cmds.sets(sg, query=True) or []
        has_ai_volume, has_other = (_sg_member_kinds(cmds, members, translator) if scene_has_ai_volume
                                    else (False, bool(members)))
        kind = (translator.node_type(shader) if translator else cmds.nodeType(shader)) if shader else None
        if shader and kind not in _VOLUME_SHADERS and has_other and sg != "initialShadingGroup":
            materials.surfaces[sg] = (shaders[0], kind, members)
        material = None
        if shader and kind not in _SKIPPED_SHADERS:
            if kind not in _VOLUME_SHADERS or (has_ai_volume and not has_other):
                translator = translator or material_translator(cmds)
                material = read_material(cmds, shader, shading_group=sg, translator=translator)
        if material is None and has_ai_volume and not has_other:
            vol_source = _volume_shader_source(cmds, sg, translator)
            if vol_source:
                translator = translator or material_translator(cmds)
                vol_warnings: list = []
                vol = read_volume(cmds, sg, vol_warnings, translator=translator)
                if vol is not None:
                    disp = read_displacement(cmds, sg, vol_warnings, translator=translator)
                    maps = [*vol.textures.values(), disp.texture if disp else None]
                    _graph_warnings(translator, vol_warnings, maps)
                    material = CyclesMaterial(
                        params={}, volume=vol, displacement=disp, warnings=vol_warnings,
                        animated_graph=any(_animated_texture(texture) for texture in maps),
                        has_surface=False,
                    )
        if material is None:
            source = _sources(cmds, f"{sg}.displacementShader", translator)
            if source and members:
                why = ("the surface uses MayaUSD's UsdPreviewSurface" if shader else "the group has no surface shader")
                _warn(cmds, warnings.setdefault(sg, []), f"{sg}.displacementShader", source[0],
                      f"{why}. Cycles leaves the surface in place", translator=translator)
            continue
        materials[material_name(cmds, sg)] = material
        if members and shader_blur and material.animated_graph:
            materials.shader_motion_warning = graph.SHADER_BLUR_WARNING
        if shader and members and kind not in _NATIVE_SHADERS:
            _warn(cmds, material.warnings, plug, shaders[0], "Cycles uses a reduced Principled BSDF for this shader",
                  translator=translator)
        if members and material.warnings:
            warnings[sg] = material.warnings
    return materials, warnings


# ---------------------------------------------------------------------------
# USD side (needs pxr)
# ---------------------------------------------------------------------------

_udim_tiles = graph.udim_tiles


def material_graph_nodes(material):
    """Visit each native graph node reachable from the material's authored sockets."""
    pending = _collect_material_textures(material)
    seen = set()
    while pending:
        value = pending.pop()
        if isinstance(value, TextureMix):
            pending.extend((value.base, value.top, value.factor))
        elif isinstance(value, TextureInput):
            pending.append(value.signal)
        elif isinstance(value, graph.Output) and id(value.node) not in seen:
            seen.add(id(value.node))
            yield value.node
            pending.extend(item for _, item in value.node.inputs)


def color_management_warning(materials):
    for material in materials:
        if not isinstance(material, CyclesMaterial):
            continue
        for node in material_graph_nodes(material):
            if space := node.rendering_space_mismatch:
                return (f"Maya's rendering space is {space!r}; Moldavite renders file textures in scene-linear Rec.709-sRGB "
                        "without converting them (Arnold converts them to the rendering space)")
    return None


def legacy_udim_tiles(material):
    """Snapshot the tile lists that are resolved when authoring legacy images."""
    pending = _collect_material_textures(material)
    paths = set()
    while pending:
        texture = pending.pop()
        if isinstance(texture, TextureMix):
            pending.extend((texture.base, texture.top, texture.factor))
        elif isinstance(texture, TextureInput) and texture.signal is None and "<UDIM>" in texture.path:
            paths.add(texture.path)
    return [(path, _udim_tiles(path)) for path in sorted(paths)]


class _Network:
    """Authors Cycles shader nodes under one material prim."""

    def __init__(self, stage, material_prim):
        self.stage = stage
        self.root = material_prim.GetPath()
        self.names: set = set()
        self.texcoord = None
        self.graph_nodes = {}

    def node(self, name: str, node_id: str):
        from pxr import UsdShade

        base, n = name, 1
        while name in self.names:
            name, n = f"{base}_{n}", n + 1
        self.names.add(name)
        shader = UsdShade.Shader.Define(self.stage, self.root.AppendChild(name))
        shader.CreateIdAttr(node_id)
        return shader

    def set(self, shader, name: str, value):
        from pxr import Sdf, Vt

        if isinstance(value, bool):
            shader.CreateInput(name, Sdf.ValueTypeNames.Bool).Set(value)
        elif isinstance(value, int):
            shader.CreateInput(name, Sdf.ValueTypeNames.Int).Set(value)
        elif isinstance(value, float):
            shader.CreateInput(name, Sdf.ValueTypeNames.Float).Set(value)
        elif isinstance(value, tuple) and len(value) == 3:
            shader.CreateInput(name, Sdf.ValueTypeNames.Color3f).Set(tuple(float(v) for v in value))
        elif isinstance(value, list):
            shader.CreateInput(name, Sdf.ValueTypeNames.IntArray).Set(Vt.IntArray(value))
        elif isinstance(value, Path):
            shader.CreateInput(name, Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(value)))
        else:
            shader.CreateInput(name, Sdf.ValueTypeNames.String).Set(str(value))

    @staticmethod
    def connect(dst, dst_input: str, src, src_output: str, dst_type=None):
        from pxr import Sdf

        output = src.CreateOutput(src_output, Sdf.ValueTypeNames.Token)
        dst.CreateInput(dst_input, dst_type or Sdf.ValueTypeNames.Token).ConnectToSource(output)

    def graph_output(self, tag, output):
        node = output.node
        key = id(node)
        cached = self.graph_nodes.get(key)
        if cached is None:
            if node.name == "TexCoord" and node.id == "cycles:texture_coordinate":
                if self.texcoord is None:
                    self.texcoord = self.node(node.name, node.id)
                shader = self.texcoord
            else:
                shader = self.node(f"{node.name}_{tag}", node.id)
            # Legacy UDIM graphs are built during authoring. Keep their nodes alive for the ID cache.
            self.graph_nodes[key] = (node, shader)
            for name, value in node.inputs:
                if isinstance(value, graph.Output):
                    self.connect(shader, name, *self.graph_output(tag, value))
                elif node.id == "cycles:image_texture" and name == "tiles":
                    self.set(shader, name, list(value))
                else:
                    self.set(shader, name, value)
        else:
            _, shader = cached
        return shader, output.socket

    def image(self, tag: str, tex: TextureInput):
        """Author the native signal or the resolver's image, including repeat/offset."""
        if tex.signal is not None:
            return self.graph_output(tag, tex.signal)
        if "<UDIM>" in tex.path:
            tiles = _udim_tiles(tex.path)
            if tiles:
                uv = graph.Output(graph.node("TexCoord", "texture_coordinate"), "UV", "vector")
                inputs = {"filename": Path(tex.path), "colorspace": tex.colorspace, "tiles": tuple(tiles)}
                if tex.repeat != (1., 1.) or tex.offset != (0., 0.):
                    values = {**graph._PLACEMENT_DEFAULTS, "repeatUV": tex.repeat, "offset": tex.offset}
                    uv = graph._build_placement(uv, values, False, 1., tiled=True).vector
                    inputs["vector"] = uv
                image = graph.node("Tex", "image_texture", **inputs)
                rgb, alpha = graph.file_defaults(graph.Output(image, "color", "color"),
                                                 graph.Output(image, "alpha", "float"),
                                                 tex.default_color, None, tiles, uv)
                if tex.output == "alpha":
                    output = alpha
                elif tex.output in ("r", "g", "b"):
                    output = graph.Output(graph.node("Sep", "separate_color", color=rgb), tex.output, "float")
                else:
                    output = rgb
                return self.graph_output(tag, output)
        image = self.node(f"Tex_{tag}", "cycles:image_texture")
        self.set(image, "filename", Path(tex.path))
        self.set(image, "colorspace", tex.colorspace)
        if tuple(tex.repeat) != (1.0, 1.0) or tuple(tex.offset) != (0.0, 0.0):
            if self.texcoord is None:
                self.texcoord = self.node("TexCoord", "cycles:texture_coordinate")
            mapping = self.node(f"Map_{tag}", "cycles:mapping")
            self.set(mapping, "mapping_type", "point")
            # Maya place2dTexture: uv' = uv * repeat + offset
            self.set(mapping, "scale", (float(tex.repeat[0]), float(tex.repeat[1]), 1.0))
            self.set(mapping, "location", (float(tex.offset[0]), float(tex.offset[1]), 0.0))
            self.connect(mapping, "vector", self.texcoord, "UV")
            self.connect(image, "vector", mapping, "vector")
        if tex.output in ("r", "g", "b"):
            split = self.node(f"Sep_{tag}", "cycles:separate_color")
            self.connect(split, "color", image, "color")
            return split, tex.output
        return image, tex.output

    def socket_texture(self, tag, texture, *, color):
        if isinstance(texture, TextureInput):
            source, output = self.image(tag, texture)
            rgb = texture.signal.kind == "color" if texture.signal else output == "color"
            source, output = self.scalar_operations(tag, source, output, texture.scalar_operations, rgb=rgb)
            if texture.multiplier is not None:
                multiply = self.node(f"Weight_{tag}", "cycles:mix_color")
                self.set(multiply, "blend_type", "multiply")
                self.set(multiply, "fac", 1.0)
                self.connect(multiply, "a", source, output)
                self.set(multiply, "b", texture.multiplier)
                return multiply, "result"
            return source, output

        def bind(dst, name, value, *, is_color):
            if isinstance(value, (TextureInput, TextureMix)):
                source, output = self.socket_texture(tag, value, color=is_color)
                self.connect(dst, name, source, output)
            else:
                self.set(dst, name, value)

        if color:
            mix = self.node(f"Layer_{tag}", "cycles:mix_color")
            self.set(mix, "blend_type", "mix")
            bind(mix, "fac", texture.factor, is_color=False)
            bind(mix, "a", texture.base, is_color=True)
            bind(mix, "b", texture.top, is_color=True)
            return mix, "result"

        # a + (b - a) * factor, using scalar sockets throughout.
        delta = self.node(f"Delta_{tag}", "cycles:math")
        self.set(delta, "math_type", "subtract")
        bind(delta, "value1", texture.top, is_color=False)
        base = texture.base
        if isinstance(base, (TextureInput, TextureMix)):
            base_signal = self.socket_texture(tag, base, color=False)
            self.connect(delta, "value2", *base_signal)
        else:
            self.set(delta, "value2", base)
        scale = self.node(f"Factor_{tag}", "cycles:math")
        self.set(scale, "math_type", "multiply")
        self.connect(scale, "value1", delta, "value")
        bind(scale, "value2", texture.factor, is_color=False)
        mix = self.node(f"Layer_{tag}", "cycles:math")
        self.set(mix, "math_type", "add")
        self.connect(mix, "value1", scale, "value")
        if isinstance(base, (TextureInput, TextureMix)):
            self.connect(mix, "value2", *base_signal)
        else:
            self.set(mix, "value2", base)
        return mix, "value"

    def scalar_operations(self, tag, source, output, operations, *, rgb=None):
        if rgb is None:
            rgb = output == "color"
        for operation in operations:
            if operation == "mean" and rgb:
                split = self.node(f"Split_{tag}", "cycles:separate_color")
                self.connect(split, "color", source, output)
                first = self.node(f"AddRG_{tag}", "cycles:math")
                self.set(first, "math_type", "add")
                self.connect(first, "value1", split, "r")
                self.connect(first, "value2", split, "g")
                total = self.node(f"AddRGB_{tag}", "cycles:math")
                self.set(total, "math_type", "add")
                self.connect(total, "value1", first, "value")
                self.connect(total, "value2", split, "b")
                mean = self.node(f"Mean_{tag}", "cycles:math")
                self.set(mean, "math_type", "multiply")
                self.connect(mean, "value1", total, "value")
                self.set(mean, "value2", 1.0 / 3.0)
                source, output = mean, "value"
            elif operation == "invert":
                inverse = self.node(f"Invert_{tag}", "cycles:math")
                self.set(inverse, "math_type", "subtract")
                self.set(inverse, "value1", 1.0)
                self.connect(inverse, "value2", source, output)
                source, output = inverse, "value"
            elif operation == "negate":
                negate = self.node(f"Negate_{tag}", "cycles:math")
                self.set(negate, "math_type", "multiply")
                self.connect(negate, "value1", source, output)
                self.set(negate, "value2", -1.0)
                source, output = negate, "value"
        return source, output


def _author_unlit_closure(net: _Network, material: CyclesMaterial, *, tag: str = "", top_level: bool = True):
    """Author an unlit Cycles emission network; returns ``(node, internal_out, terminal_out)``."""
    suffix = f"_{tag}" if tag else ""
    emission = net.node(f"CyclesEmission{suffix}", "cycles:emission")
    if "color" in material.textures:
        src, output = net.socket_texture(f"color{suffix}", material.textures["color"], color=True)
        net.connect(emission, "color", src, output)
    else:
        net.set(emission, "color", tuple(material.params.get("color", (0.0, 0.0, 0.0))))
    net.set(emission, "strength", 1.0)
    alpha = float(material.params.get("alpha", 1.0))
    has_alpha_tex = "alpha" in material.textures
    if has_alpha_tex or alpha < 1.0 - 1e-6:
        transparent = net.node(f"CyclesTransparent{suffix}", "cycles:transparent_bsdf")
        mix = net.node(f"CyclesMix{suffix}", "cycles:mix_closure")
        if has_alpha_tex:
            src, output = net.socket_texture(f"alpha{suffix}", material.textures["alpha"], color=False)
            net.connect(mix, "fac", src, output)
        else:
            net.set(mix, "fac", max(0.0, min(1.0, alpha)))
        net.connect(mix, "closure1", transparent, "BSDF")
        net.connect(mix, "closure2", emission, "emission")
        if top_level:
            net.set(mix, "silica:emission_sampling", "none")
        return mix, "closure", "Closure"
    if top_level:
        net.set(emission, "silica:emission_sampling", "none")
    return emission, "emission", "Emission"


def _author_unlit(net: _Network, prim, material: CyclesMaterial):
    """Author an unlit Cycles emission network (surfaceShader, aiFlat), mixed with a transparent
    BSDF when alpha < 1 or textured. Sets silica:emission_sampling = "none" on the surface terminal
    so hdCycles disables light-tree / MIS emission sampling (matching Arnold)."""
    from pxr import UsdShade

    terminal, _, terminal_out = _author_unlit_closure(net, material, top_level=True)
    # hdCycles looks terminal outputs up by UI name ("Closure" / "Emission"), connections by identifier.
    surface_out = terminal.CreateOutput(terminal_out, _token_type())
    UsdShade.Material(prim).CreateSurfaceOutput("cycles").ConnectToSource(surface_out)
    return terminal


def _author_hair_melanin_remap(net: _Network, hair, material: CyclesMaterial) -> set[str]:
    """Remap textured Arnold standard_hair melanin and/or melaninRedness into Cycles'
    ``Melanin concentration`` sockets using the same formula as ``cycles_hair.standard_hair_melanin_to_cycles``
    (melanin -> 1 - exp(-melanin^2 * k(redness)); Cycles' redness is a constant 0).

    Returns the set of hair BSDF sockets driven by the generated math nodes.
    """
    has_m = "melanin" in material.textures
    has_r = "melanin_redness" in material.textures
    if not has_m and not has_r:
        return set()

    driven: set[str] = set()
    k_eu = cycles_hair.MELANIN_EU_K
    k_pheo = cycles_hair.MELANIN_PHEO_K
    m_raw = float(material.params.get("_melanin_raw", 0.0))
    r_raw = float(material.params.get("_melanin_redness_raw", 0.5))

    k_node = None
    if has_r:
        r_src, r_out = net.socket_texture("melanin_redness", material.textures["melanin_redness"], color=False)
        r_clamp = net.node("MelaninRednessClamp", "cycles:math")
        net.set(r_clamp, "math_type", "multiply")
        net.set(r_clamp, "use_clamp", True)
        net.connect(r_clamp, "value1", r_src, r_out)
        net.set(r_clamp, "value2", 1.0)

        k_node = net.node("MelaninEffK", "cycles:math")
        net.set(k_node, "math_type", "multiply_add")
        net.connect(k_node, "value1", r_clamp, "value")
        net.set(k_node, "value2", k_pheo - k_eu)
        net.set(k_node, "value3", k_eu)

        # Cycles' redness stays 0 (eumelanin only): see cycles_hair.standard_hair_melanin_to_cycles.
        net.set(hair, "melanin_redness", 0.0)
        driven.add("melanin_redness")

    if has_m or (has_r and m_raw > 0.0):
        if has_m:
            m_src, m_out = net.socket_texture("melanin", material.textures["melanin"], color=False)
            m_clamp = net.node("MelaninClamp", "cycles:math")
            net.set(m_clamp, "math_type", "multiply")
            net.set(m_clamp, "use_clamp", True)
            net.connect(m_clamp, "value1", m_src, m_out)
            net.set(m_clamp, "value2", 1.0)

            m_sq = net.node("MelaninSq", "cycles:math")
            net.set(m_sq, "math_type", "multiply")
            net.connect(m_sq, "value1", m_clamp, "value")
            net.connect(m_sq, "value2", m_clamp, "value")
        else:
            m_sq = None

        neg_c = net.node("MelaninNegConc", "cycles:math")
        net.set(neg_c, "math_type", "multiply")
        if k_node is not None:
            conc = net.node("MelaninConc", "cycles:math")
            net.set(conc, "math_type", "multiply")
            if m_sq is not None:
                net.connect(conc, "value1", m_sq, "value")
            else:
                net.set(conc, "value1", m_raw * m_raw)
            net.connect(conc, "value2", k_node, "value")
            net.connect(neg_c, "value1", conc, "value")
            net.set(neg_c, "value2", -1.0)
        else:
            k_const = k_eu * (1.0 - r_raw) + k_pheo * r_raw
            net.connect(neg_c, "value1", m_sq, "value")
            net.set(neg_c, "value2", -k_const)

        exp_c = net.node("MelaninExp", "cycles:math")
        net.set(exp_c, "math_type", "exponent")
        net.connect(exp_c, "value1", neg_c, "value")

        m_cycles = net.node("MelaninCycles", "cycles:math")
        net.set(m_cycles, "math_type", "subtract")
        net.set(m_cycles, "use_clamp", True)
        net.set(m_cycles, "value1", 1.0)
        net.connect(m_cycles, "value2", exp_c, "value")
        net.connect(hair, "melanin", m_cycles, "value")
        driven.add("melanin")

    return driven


def _author_hair_closure(net: _Network, material: CyclesMaterial, *, tag: str = ""):
    """Author a Cycles Principled Hair BSDF closure; returns ``(node, internal_out, terminal_out)``."""
    suffix = f"_{tag}" if tag else ""
    hair = net.node(f"CyclesPrincipledHair{suffix}", "cycles:principled_hair_bsdf")
    aniso = bool(material.params.get("_roughness_anisotropic", False))
    roughness_drives_radial = ("roughness" in material.textures and not aniso
                               and "radial_roughness" not in material.textures)
    melanin_driven = _author_hair_melanin_remap(net, hair, material)
    for name, value in material.params.items():
        if name not in cycles_hair.PRINCIPLED_HAIR_SOCKETS:
            continue
        if (name in material.textures or name in melanin_driven
                or (name == "radial_roughness" and roughness_drives_radial)):
            continue
        net.set(hair, name, value)

    if color_attr := material.params.get("_display_color_attribute"):
        attr_node = net.node(f"HairDisplayColor{suffix}", "cycles:attribute")
        net.set(attr_node, "attribute", str(color_attr))
        net.connect(hair, "color", attr_node, "color")

    for socket, tex in material.textures.items():
        if socket not in cycles_hair.PRINCIPLED_HAIR_SOCKETS or socket in melanin_driven:
            continue
        src, output = net.socket_texture(f"{socket}{suffix}", tex, color=socket in COLOR_SOCKETS)
        if socket == "tint":
            for step, op in enumerate(material.base_chain):
                if op[0] == "multiply":
                    mix = net.node(f"TintBase_{step}{suffix}", "cycles:mix_color")
                    net.set(mix, "blend_type", "multiply")
                    net.set(mix, "fac", 1.0)
                    net.set(mix, "use_clamp_result", True)
                    net.connect(mix, "a", src, output)
                    net.set(mix, "b", tuple(op[1]))
                    src, output = mix, "result"
        elif socket == "offset":
            rad = net.node(f"ShiftRadians{suffix}", "cycles:math")
            net.set(rad, "math_type", "multiply")
            net.connect(rad, "value1", src, output)
            net.set(rad, "value2", -math.pi / 180.0)  # Cycles' offset is the negative of Arnold's shift
            src, output = rad, "value"
        net.connect(hair, socket, src, output)
        if socket == "roughness" and roughness_drives_radial:
            net.connect(hair, "radial_roughness", src, output)

    terminal, internal_out, terminal_out = hair, "BSDF", "BSDF"

    diffuse_w = float(material.params.get("diffuse_weight", 0.0))
    if "diffuse_weight" in material.textures or diffuse_w > 1e-6:
        diff = net.node(f"CyclesHairDiffuse{suffix}", "cycles:diffuse_bsdf")
        if "diffuse_color" in material.textures:
            src, output = net.socket_texture(f"diffuse_color{suffix}", material.textures["diffuse_color"], color=True)
            net.connect(diff, "color", src, output)
        else:
            net.set(diff, "color", tuple(material.params.get("diffuse_color", (1.0, 1.0, 1.0))))
        mix_diff = net.node(f"CyclesHairDiffuseMix{suffix}", "cycles:mix_closure")
        if "diffuse_weight" in material.textures:
            src, output = net.socket_texture(f"diffuse_weight{suffix}", material.textures["diffuse_weight"], color=False)
            net.connect(mix_diff, "fac", src, output)
        else:
            net.set(mix_diff, "fac", max(0.0, min(1.0, diffuse_w)))
        net.connect(mix_diff, "closure1", terminal, internal_out)
        net.connect(mix_diff, "closure2", diff, "BSDF")
        terminal, internal_out, terminal_out = mix_diff, "closure", "Closure"

    emission_s = float(material.params.get("emission_strength", 0.0))
    if "emission_strength" in material.textures or emission_s > 1e-6:
        em = net.node(f"CyclesHairEmission{suffix}", "cycles:emission")
        if "emission_color" in material.textures:
            src, output = net.socket_texture(f"emission_color{suffix}", material.textures["emission_color"], color=True)
            net.connect(em, "color", src, output)
        else:
            net.set(em, "color", tuple(material.params.get("emission_color", (1.0, 1.0, 1.0))))
        if "emission_strength" in material.textures:
            src, output = net.socket_texture(f"emission_strength{suffix}", material.textures["emission_strength"], color=False)
            net.connect(em, "strength", src, output)
        else:
            net.set(em, "strength", emission_s)
        add_em = net.node(f"CyclesHairEmissionAdd{suffix}", "cycles:add_closure")
        net.connect(add_em, "closure1", terminal, internal_out)
        net.connect(add_em, "closure2", em, "emission")
        terminal, internal_out, terminal_out = add_em, "closure", "Closure"

    alpha = float(material.params.get("alpha", 1.0))
    if "alpha" in material.textures or alpha < 1.0 - 1e-6:
        transparent = net.node(f"CyclesHairTransparent{suffix}", "cycles:transparent_bsdf")
        mix_alpha = net.node(f"CyclesHairOpacityMix{suffix}", "cycles:mix_closure")
        if "alpha" in material.textures:
            src, output = net.socket_texture(f"alpha{suffix}", material.textures["alpha"], color=False)
            net.connect(mix_alpha, "fac", src, output)
        else:
            net.set(mix_alpha, "fac", max(0.0, min(1.0, alpha)))
        net.connect(mix_alpha, "closure1", transparent, "BSDF")
        net.connect(mix_alpha, "closure2", terminal, internal_out)
        terminal, internal_out, terminal_out = mix_alpha, "closure", "Closure"

    return terminal, internal_out, terminal_out


def _author_hair(net: _Network, prim, material: CyclesMaterial):
    """Author a Cycles Principled Hair BSDF network (aiStandardHair), with optional diffuse mix,
    emission add, and opacity transparent mix."""
    from pxr import UsdShade

    terminal, _, terminal_out = _author_hair_closure(net, material)
    surface_out = terminal.CreateOutput(terminal_out, _token_type())
    UsdShade.Material(prim).CreateSurfaceOutput("cycles").ConnectToSource(surface_out)
    return terminal


def _author_principled_closure(net: _Network, material: CyclesMaterial, *, tag: str = ""):
    """Author a Cycles Principled BSDF closure; returns ``(node, internal_out, terminal_out)``."""
    suffix = f"_{tag}" if tag else ""
    principled = net.node(f"CyclesPrincipled{suffix}", "cycles:principled_bsdf")
    for name, value in material.params.items():
        if name in material.textures:
            continue
        net.set(principled, name, int(value) if name == "thin_wall" else value)
    for socket, tex in material.textures.items():
        src, output = net.socket_texture(f"{socket}{suffix}", tex, color=socket in COLOR_SOCKETS)
        if socket == "base_color":
            for step, op in enumerate(material.base_chain):
                mix = net.node(f"Base_{step}{suffix}", "cycles:mix_color")
                if op[0] == "multiply":
                    net.set(mix, "blend_type", "multiply")
                    net.set(mix, "fac", 1.0)
                    net.connect(mix, "a", src, output)
                    net.set(mix, "b", tuple(op[1]))
                else:
                    net.set(mix, "blend_type", "mix")
                    net.set(mix, "fac", float(op[1]))
                    net.connect(mix, "a", src, output)
                    net.set(mix, "b", tuple(op[2]))
                src, output = mix, "result"
        net.connect(principled, socket, src, output)
    if material.normal_map is not None:
        src, output = net.image(f"normal{suffix}", material.normal_map)
        if not (material.normal_map.signal and material.normal_map.signal.kind == "vector"):
            normal = net.node(f"NormalMap{suffix}", "cycles:normal_map")
            net.set(normal, "space", "tangent")
            net.set(normal, "strength", float(material.normal_strength))
            net.connect(normal, "color", src, output)
            src, output = normal, "normal"
        net.connect(principled, "normal", src, output)
    if material.coat_normal_map is not None:
        src, output = net.image(f"coat_normal{suffix}", material.coat_normal_map)
        if not (material.coat_normal_map.signal and material.coat_normal_map.signal.kind == "vector"):
            normal = net.node(f"CoatNormalMap{suffix}", "cycles:normal_map")
            net.set(normal, "space", "tangent")
            net.set(normal, "strength", 1.0)
            net.connect(normal, "color", src, output)
            src, output = normal, "normal"
        net.connect(principled, "coat_normal", src, output)
    has_aniso = (
        "anisotropic" in material.textures
        or float(material.params.get("anisotropic", 0.0) or 0.0) > 1e-6
    )
    if has_aniso and "tangent" not in material.textures:
        tangent = net.node(f"Tangent{suffix}", "cycles:tangent")
        net.set(tangent, "direction_type", "uv_map")
        net.connect(principled, "tangent", tangent, "tangent")
    return principled, "BSDF", "BSDF"


def _author_slot_closure(net: _Network, slot_name: str, slot: RaySwitchSlot):
    """Author one aiRaySwitch branch closure and return ``(node, internal_out, terminal_out)``."""
    slot_tag = f"RS_{slot_name}"
    if slot.material is not None:
        return _author_surface_closure(net, slot.material, tag=slot_tag, top_level=False)
    em = net.node(f"{slot_tag}_Emission", "cycles:emission")
    if slot.texture is not None:
        src, out = net.socket_texture(f"{slot_tag}_color", slot.texture, color=True)
        net.connect(em, "color", src, out)
    else:
        net.set(em, "color", tuple(slot.color))
    net.set(em, "strength", 1.0)
    return em, "emission", "Emission"


def _author_ray_switch_closure(net: _Network, ray_switch: RaySwitchInput, *, tag: str = ""):
    """Author cycles:light_path + cycles:mix_closure chain for aiRaySwitch."""
    suffix = f"_{tag}" if tag else ""
    prefix = f"{tag}_" if tag else ""
    slots = ray_switch.slots
    base_slot = slots.get("diffuseReflection") or slots.get("camera") or RaySwitchSlot()
    current, cur_out, cur_term = _author_slot_closure(net, f"{prefix}base", base_slot)
    lp = net.node(f"RaySwitchLightPath{suffix}", "cycles:light_path")

    def _mix_branch(name: str, fac_node, fac_out: str, slot: RaySwitchSlot | None):
        nonlocal current, cur_out, cur_term
        if slot is None:
            return
        branch, br_out, _ = _author_slot_closure(net, f"{prefix}{name}", slot)
        mix = net.node(f"RaySwitchMix_{name}{suffix}", "cycles:mix_closure")
        net.connect(mix, "fac", fac_node, fac_out)
        net.connect(mix, "closure1", current, cur_out)
        net.connect(mix, "closure2", branch, br_out)
        current, cur_out, cur_term = mix, "closure", "Closure"

    for slot_name, lp_out in (
        ("specularReflection", "is_glossy_ray"),
        ("specularTransmission", "is_transmission_ray"),
        ("volume", "is_volume_scatter_ray"),
        ("shadow", "is_shadow_ray"),
        ("camera", "is_camera_ray"),
    ):
        slot = slots.get(slot_name)
        if slot is not None and slot != base_slot:
            _mix_branch(slot_name, lp, lp_out, slot)

    diff_trans = slots.get("diffuseTransmission")
    if diff_trans is not None and diff_trans != base_slot:
        dt_fac = net.node(f"RaySwitchDiffTrans{suffix}", "cycles:math")
        net.set(dt_fac, "math_type", "multiply")
        net.connect(dt_fac, "value1", lp, "is_diffuse_ray")
        net.connect(dt_fac, "value2", lp, "is_transmission_ray")
        _mix_branch("diffuseTransmission", dt_fac, "value", diff_trans)

    return current, cur_out, cur_term


def _author_surface_closure(net: _Network, material: CyclesMaterial | None, *, tag: str = "", top_level: bool = True):
    """Author any CyclesMaterial (Principled, unlit, hair, ray_switch, or recursive closure graph).

    Returns ``(shader, internal_output_identifier, terminal_output_ui_name)``.
    """
    suffix = f"_{tag}" if tag else ""
    if material is None:
        black = net.node(f"EmptyClosure{suffix}", "cycles:diffuse_bsdf")
        net.set(black, "color", (0.0, 0.0, 0.0))
        return black, "BSDF", "BSDF"

    if material.ray_switch is not None:
        return _author_ray_switch_closure(net, material.ray_switch, tag=tag)

    cg = material.closure_graph
    if isinstance(cg, TwoSidedClosure):
        front_tag = f"{tag}_front" if tag else "front"
        back_tag = f"{tag}_back" if tag else "back"
        front_node, front_out, _ = _author_surface_closure(net, cg.front, tag=front_tag, top_level=False)
        back_node, back_out, _ = _author_surface_closure(net, cg.back, tag=back_tag, top_level=False)
        geom = net.node(f"TwoSidedGeom{suffix}", "cycles:geometry")
        mix = net.node(f"TwoSidedMix{suffix}", "cycles:mix_closure")
        net.connect(mix, "fac", geom, "backfacing")
        net.connect(mix, "closure1", front_node, front_out)
        net.connect(mix, "closure2", back_node, back_out)
        return mix, "closure", "Closure"

    if isinstance(cg, LayerShaderClosure):
        if not cg.layers:
            black = net.node(f"EmptyLayer{suffix}", "cycles:diffuse_bsdf")
            net.set(black, "color", (0.0, 0.0, 0.0))
            return black, "BSDF", "BSDF"
        first = cg.layers[0]
        first_tag = f"{tag}_L0" if tag else "L0"
        if first.mix_texture is None and abs(float(first.mix) - 1.0) <= 1e-6:
            cur_node, cur_out, cur_term = _author_surface_closure(net, first.shader, tag=first_tag, top_level=False)
            start_idx = 1
        else:
            cur_node = net.node(f"LayerBase{suffix}", "cycles:diffuse_bsdf")
            net.set(cur_node, "color", (0.0, 0.0, 0.0))
            cur_out, cur_term = "BSDF", "BSDF"
            start_idx = 0
        for idx in range(start_idx, len(cg.layers)):
            entry = cg.layers[idx]
            lay_tag = f"{tag}_L{idx}" if tag else f"L{idx}"
            lay_node, lay_out, _ = _author_surface_closure(net, entry.shader, tag=lay_tag, top_level=False)
            mix = net.node(f"LayerMix{suffix}_{idx}", "cycles:mix_closure")
            if entry.mix_texture is not None:
                src, out = net.socket_texture(f"layer_mix_{lay_tag}", entry.mix_texture, color=False)
                net.connect(mix, "fac", src, out)
            else:
                net.set(mix, "fac", max(0.0, min(1.0, float(entry.mix))))
            net.connect(mix, "closure1", cur_node, cur_out)
            net.connect(mix, "closure2", lay_node, lay_out)
            cur_node, cur_out, cur_term = mix, "closure", "Closure"
        return cur_node, cur_out, cur_term

    if isinstance(cg, MatteClosure):
        holdout = net.node(f"CyclesHoldout{suffix}", "cycles:holdout")
        cur_node, cur_out, cur_term = holdout, "holdout", "Holdout"
        if cg.passthrough is not None:
            pt_tag = f"{tag}_pass" if tag else "pass"
            pt_node, pt_out, _ = _author_surface_closure(net, cg.passthrough, tag=pt_tag, top_level=False)
            lp = net.node(f"MatteLightPath{suffix}", "cycles:light_path")
            mix = net.node(f"MatteCameraMix{suffix}", "cycles:mix_closure")
            net.connect(mix, "fac", lp, "is_camera_ray")
            net.connect(mix, "closure1", pt_node, pt_out)
            net.connect(mix, "closure2", cur_node, cur_out)
            cur_node, cur_out, cur_term = mix, "closure", "Closure"
        if cg.opacity_texture is not None or float(cg.opacity) < 1.0 - 1e-6:
            trans = net.node(f"MatteTransparent{suffix}", "cycles:transparent_bsdf")
            mix = net.node(f"MatteOpacityMix{suffix}", "cycles:mix_closure")
            if cg.opacity_texture is not None:
                src, out = net.socket_texture(f"matte_opacity{suffix}", cg.opacity_texture, color=False)
                net.connect(mix, "fac", src, out)
            else:
                net.set(mix, "fac", max(0.0, min(1.0, float(cg.opacity))))
            net.connect(mix, "closure1", trans, "BSDF")
            net.connect(mix, "closure2", cur_node, cur_out)
            cur_node, cur_out, cur_term = mix, "closure", "Closure"
        return cur_node, cur_out, cur_term

    if isinstance(cg, TransparentClosure):
        trans = net.node(f"CyclesClipTransparent{suffix}", "cycles:transparent_bsdf")
        return trans, "BSDF", "BSDF"

    if material.unlit:
        return _author_unlit_closure(net, material, tag=tag, top_level=top_level)
    if material.hair:
        return _author_hair_closure(net, material, tag=tag)
    return _author_principled_closure(net, material, tag=tag)


def author_networks(stage, materials: dict, prims=None) -> dict:
    """Add Cycles shader networks to the MayaUSD-exported materials (by prim name).

    ``materials`` maps a material prim name to a CyclesMaterial, or to a plain dict of principled
    inputs. ``prims``: only these material prims (default: every one on the stage). Returns
    {prim name: terminal surface shader path}.
    """
    from pxr import UsdShade

    done = {}
    surface_done = set()
    report = isinstance(materials, _SceneMaterials) and prims is None
    usd_materials = {}
    for prim in (prims if prims is not None else stage.Traverse()):
        if not prim.IsA(UsdShade.Material):
            continue
        if report:
            usd_materials[prim.GetName()] = UsdShade.Material(prim)
        material = materials.get(prim.GetName())
        if material is None:
            continue
        if isinstance(material, dict):
            material = CyclesMaterial(params=material)
        net = _Network(stage, prim)
        if not material.has_surface:
            if material.volume is not None:
                vol_terminal = _author_volume(net, prim, material.volume)
                done[prim.GetName()] = str(vol_terminal.GetPath())
            if material.displacement is not None:
                _author_displacement(net, prim, material.displacement)
            continue
        terminal, _, terminal_out = _author_surface_closure(net, material, top_level=True)
        surface_out = terminal.CreateOutput(terminal_out, _token_type())
        UsdShade.Material(prim).CreateSurfaceOutput("cycles").ConnectToSource(surface_out)
        if material.displacement is not None:
            _author_displacement(net, prim, material.displacement)
        if material.volume is not None:
            _author_volume(net, prim, material.volume)
        done[prim.GetName()] = str(terminal.GetPath())
        surface_done.add(prim.GetName())
    if report:
        materials.check_previews(stage, usd_materials, surface_done)
    return done


# Per-mesh displacement values (cycles_render.DISP_HEIGHT_PRIMVAR / DISP_ZERO_PRIMVAR).
_DISP_HEIGHT_ATTRIBUTE, _DISP_ZERO_ATTRIBUTE = "silica_disp_height", "silica_disp_zero"


def height_constants(disp: DisplacementInput) -> tuple[float, float]:
    """(midlevel, scale) of Cycles' (map - midlevel) * scale for a height map with one mesh height
    and zero value: ((map - m) * s - z) * h = (map - (m + z / s)) * (s * h). With a shader scale
    of 0 the map drops out and Arnold displaces by the constant -z * h: _author_displacement
    authors that as a constant height (constant_height)."""
    s, h, z = float(disp.scale), float(disp.shape_height), float(disp.shape_zero)
    if abs(s) < 1e-12:
        return 0.0, 1.0
    return float(disp.midlevel) + z / s, s * h


def constant_height(disp: DisplacementInput) -> float | None:
    """The constant displacement of a height map whose shader scale is 0 (-zero * height), or None."""
    if abs(float(disp.scale)) < 1e-12:
        return -float(disp.shape_zero) * float(disp.shape_height)
    return None


def _author_displacement(net: _Network, prim, disp: DisplacementInput) -> None:
    """A cycles:displacement / cycles:vector_displacement node on the material's "cycles"
    displacement output. silica:displacement_method is Moldavite's own parameter: hdCycles (Moldavite's
    patch) sets the Cycles material's displacement method from it (Cycles' default is bump)."""
    from pxr import UsdShade

    src, output = net.image("displacement", disp.texture)
    if disp.vector:
        node = net.node("CyclesVectorDisplacement", "cycles:vector_displacement")
        net.connect(node, "vector", src, output)
        net.set(node, "midlevel", float(disp.midlevel))
        net.set(node, "scale", float(disp.scale))
    elif disp.per_shape:
        # Each mesh's own height and zero value: ((map - m) * s - zero) * height.
        node = net.node("CyclesDisplacement", "cycles:displacement")
        steps = (("DispOffset", "subtract", float(disp.midlevel)), ("DispScale", "multiply", float(disp.scale)))
        for name, op, value in steps:
            math = net.node(name, "cycles:math")
            net.set(math, "math_type", op)
            net.connect(math, "value1", src, output)
            net.set(math, "value2", value)
            src, output = math, "value"
        zero = net.node("DispZero", "cycles:attribute")
        net.set(zero, "attribute", _DISP_ZERO_ATTRIBUTE)
        less = net.node("DispShapeZero", "cycles:math")
        net.set(less, "math_type", "subtract")
        net.connect(less, "value1", src, output)
        net.connect(less, "value2", zero, "fac")
        height = net.node("DispHeight", "cycles:attribute")
        net.set(height, "attribute", _DISP_HEIGHT_ATTRIBUTE)
        net.connect(node, "height", less, "value")
        net.set(node, "midlevel", 0.0)
        net.connect(node, "scale", height, "fac")
    else:
        node = net.node("CyclesDisplacement", "cycles:displacement")
        constant = constant_height(disp)
        if constant is None:
            net.connect(node, "height", src, output)
        else:
            net.set(node, "height", constant)
        midlevel, scale = height_constants(disp)
        net.set(node, "midlevel", midlevel)
        net.set(node, "scale", scale)
    net.set(node, "space", disp.space)
    net.set(node, "silica:displacement_method", disp.method)
    out = node.CreateOutput("Displacement", _token_type())
    UsdShade.Material(prim).CreateDisplacementOutput("cycles").ConnectToSource(out)


def _author_volume(net: _Network, prim, vol: VolumeInput):
    """Author a cycles:principled_volume shader network on the material's "cycles" volume output."""
    from pxr import UsdShade

    node = net.node("CyclesPrincipledVolume", "cycles:principled_volume")
    emits_channel = (
        vol.emission_mode in ("channel", "density")
        and bool(vol.emission_channel)
        and (vol.emission_mode == "density" or float(vol.params.get("emission_strength", 0.0)) > 0.0)
    )
    for name in PRINCIPLED_VOLUME_SOCKETS:
        if name not in vol.params:
            continue
        if name in vol.textures and not (name == "emission_color" and emits_channel):
            continue
        if name == "emission_color" and emits_channel:
            continue
        net.set(node, name, vol.params[name])

    for socket, tex in vol.textures.items():
        if socket == "emission_color" and emits_channel:
            continue
        src, output = net.socket_texture(f"vol_{socket}", tex, color=socket in VOLUME_COLOR_SOCKETS)
        net.connect(node, socket, src, output)

    if (vol.emission_mode == "blackbody"
            and float(vol.params.get("blackbody_intensity", 0.0)) > 0.0
            and vol.temperature_channel):
        temp_attr = net.node("VolumeTempAttr", "cycles:attribute")
        net.set(temp_attr, "attribute", vol.temperature_channel)
        if abs(float(vol.temperature_scale) - 1.0) > 1e-6:
            temp_mul = net.node("VolumeTempScale", "cycles:math")
            net.set(temp_mul, "math_type", "multiply")
            net.connect(temp_mul, "value1", temp_attr, "fac")
            net.set(temp_mul, "value2", float(vol.temperature_scale))
            net.connect(node, "temperature", temp_mul, "value")
        else:
            net.connect(node, "temperature", temp_attr, "fac")

    if vol.emission_mode == "density" and vol.density_emission_scale > 0.0 and vol.density_channel:
        dens_attr = net.node("VolumeDensityEmitAttr", "cycles:attribute")
        net.set(dens_attr, "attribute", vol.density_channel)
        if abs(float(vol.density_emission_scale) - 1.0) > 1e-6:
            dens_mul = net.node("VolumeDensityEmitScale", "cycles:math")
            net.set(dens_mul, "math_type", "multiply")
            net.connect(dens_mul, "value1", dens_attr, "fac")
            net.set(dens_mul, "value2", float(vol.density_emission_scale))
            net.connect(node, "emission_strength", dens_mul, "value")
        else:
            net.connect(node, "emission_strength", dens_attr, "fac")

    if emits_channel:
        emit_attr = net.node("VolumeEmitAttr", "cycles:attribute")
        net.set(emit_attr, "attribute", vol.emission_channel)
        src, output = emit_attr, "color"
        tint = tuple(vol.params.get("emission_color", (1.0, 1.0, 1.0)))
        if "emission_color" in vol.textures:
            tex_src, tex_out = net.socket_texture("vol_emission_color", vol.textures["emission_color"], color=True)
            mix = net.node("VolumeEmitTint", "cycles:mix_color")
            net.set(mix, "blend_type", "multiply")
            net.set(mix, "fac", 1.0)
            net.connect(mix, "a", src, output)
            net.connect(mix, "b", tex_src, tex_out)
            src, output = mix, "result"
        elif any(abs(c - 1.0) > 1e-6 for c in tint):
            mix = net.node("VolumeEmitTint", "cycles:mix_color")
            net.set(mix, "blend_type", "multiply")
            net.set(mix, "fac", 1.0)
            net.connect(mix, "a", src, output)
            net.set(mix, "b", tint)
            src, output = mix, "result"
        net.connect(node, "emission_color", src, output)

    net.set(node, "silica:volume_interpolation", vol.interpolation)
    out = node.CreateOutput("Volume", _token_type())
    UsdShade.Material(prim).CreateVolumeOutput("cycles").ConnectToSource(out)
    return node


def _token_type():
    from pxr import Sdf

    return Sdf.ValueTypeNames.Token


def author_cycles_networks(usd_path: Path, materials: dict) -> dict:
    """author_networks on a USD file, saved in place."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(usd_path))
    done = author_networks(stage, materials)
    stage.GetRootLayer().Save()
    return done
