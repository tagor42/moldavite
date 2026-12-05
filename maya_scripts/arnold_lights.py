"""What a Maya light means in Arnold (MtoA) for Cycles light translation.

Users light Maya scenes for Arnold, so both renderers reproduce Arnold's result for the same Maya
attributes. ``arnold_light(kind, attrs)`` returns the Arnold node and parameters MtoA writes for a
Maya light, checked against ``arnoldExportAss`` output (MtoA, Maya 2027; MtoA is closed source):

- areaLight / aiAreaLight: a +-1 quad (2x2) times the transform; exposure = aiExposure,
  normalize = aiNormalize (aiAreaLight also answers to the aliases exposure / normalize)
- pointLight / spotLight: radius = aiRadius; the transform scale is ignored (measured)
- spotLight: cone_angle = coneAngle + 2 * max(penumbra, 0), penumbra_angle = |penumbra|,
  cosine_power = dropoff
- directionalLight: angle = aiAngle
- aiSkyDomeLight: a connected texture replaces the colour
- decayRate is ignored (Arnold lights always fall off with inverse square)
- MtoA skips Maya ambientLight and volumeLight. The Cycles exporter maps Moldavite HDRI ambient
  lights through the aiSkyDomeLight translation.

Measured Arnold behaviour the backends reproduce (tests/calibrate_cycles_lights.py):
- colour temperature scales the colour so that its largest channel is 1 (``temperature_color``)
- spot falloff: cos(min(theta * 90 / half_cone, 90 deg))^cosine_power, combined with the
  penumbra smoothstep by minimum; UsdLux focus gets the exponent with the same emitted power
  (``cone_falloff_power``)
- a normalized sphere light stays as bright as the point light of the same intensity
- aiMeshLight: emits from the front of the faces only (along the normals); normalized, its radiance
  is colour * intensity * 2^exposure / world surface area, exactly as a quad light of the same
  size (``mesh_light_strength``); the plugin's silicaMeshLight attributes have this meaning

aiMeshLight (MtoA's createMeshLight): a light shape under the mesh's transform whose inMesh is the
mesh's outMesh; showOriginalMesh drives the mesh's visibility (off: the mesh is hidden). MtoA writes
a mesh_light with the light shape's world matrix around the mesh's object-space points, colour
times the colour temperature, intensity, aiExposure, aiNormalize, aiDiffuse / aiSpecular and the
camera visibility lightVisible (off by default); a visible light shows its radiance on the front
faces. ``arnold_light("aiMeshLight", attrs)`` returns these as a "mesh_light"; the exporters add the
geometry (maya_scene.ai_mesh_light_geometry).

``params`` also carries raw values (diffuse, specular, spread, ...) so that each backend can warn
about what it cannot reproduce.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# Exposure stops for the one-time migration to Arnold light units and for presets authored
# before that change. These values preserve the original brightness and must not change.
LEGACY_EXPOSURE = {
    "areaLight": 9.636216250077132,
    "areaLight_quadratic": 7.984720120604812,
    "aiAreaLight": 9.636216250077132,
    "pointLight": 9.636216250077132,
    "spotLight": 11.636216250077132,
    "directionalLight": 1.6514961294723187,
    "meshLight": 11.636216250077132,
}

SUPPORTED = ("areaLight", "aiAreaLight", "pointLight", "spotLight", "directionalLight", "aiSkyDomeLight")
IGNORED = {
    "ambientLight": "Arnold does not render Maya ambient lights",
    "volumeLight": "Arnold does not render Maya volume lights",
}
# Arnold lights with an emitter mesh instead of a UsdLux shape (exported by both backends' mesh code).
MESH_LIGHTS = ("aiMeshLight",)
NOT_YET = ("aiPhotometricLight", "aiLightPortal")

# Cycles' blackbody fit (src/kernel/tables.h, svm_math_blackbody_color_rec709): linear Rec.709 RGB
# with luminance 1. Arnold uses the same chromaticity but scales the colour so that its largest
# channel is 1 (measured at 3200 K and 10000 K).
_BB_R = ((1.61919106e+03, -2.05010916e-03, 5.02995757e+00), (2.48845471e+03, -1.11330907e-03, 3.22621544e+00),
         (3.34143193e+03, -4.86551192e-04, 1.76486769e+00), (4.09461742e+03, -1.27446582e-04, 7.25731635e-01),
         (4.67028036e+03, 2.91258199e-05, 1.26703442e-01), (4.59509185e+03, 2.87495649e-05, 1.50345020e-01),
         (3.78717450e+03, 9.35907826e-06, 3.99075871e-01))
_BB_G = ((-4.88999748e+02, 6.04330754e-04, -7.55807526e-02), (-7.55994277e+02, 3.16730098e-04, 4.78306139e-01),
         (-1.02363977e+03, 1.20223470e-04, 9.36662319e-01), (-1.26571316e+03, 4.87340896e-06, 1.27054498e+00),
         (-1.42529332e+03, -4.01150431e-05, 1.43972784e+00), (-1.17554822e+03, -2.16378048e-05, 1.30408023e+00),
         (-5.00799571e+02, -4.59832026e-06, 1.09098763e+00))
_BB_B = ((5.96945309e-11, -4.85742887e-08, -9.70622247e-05, -4.07936148e-03),
         (2.40430366e-11, 5.55021075e-08, -1.98503712e-04, 2.89312858e-02),
         (-1.40949732e-11, 1.89878968e-07, -3.56632824e-04, 9.10767778e-02),
         (-3.61460868e-11, 2.84822009e-07, -4.93211319e-04, 1.56723440e-01),
         (-1.97075738e-11, 1.75359352e-07, -2.50542825e-04, -2.22783266e-02),
         (-1.61997957e-13, -1.64216008e-08, 3.86216271e-04, -7.38077418e-01),
         (6.72650283e-13, -2.73078809e-08, 4.24098264e-04, -7.52335691e-01))


# Linear rendering space -> Rec.709 matrices (same Bradford-adapted matrices as cycles_graph._TO_REC709),
# inverted below to convert Cycles' Rec.709 blackbody RGB into the active OCIO rendering space.
_RENDERING_TO_REC709 = {
    "acescg": (
        (1.705050992659, -0.621792120659, -0.083258872003),
        (-0.130256417508, 1.140804736575, -0.010548319067),
        (-0.024003356804, -0.128968976065, 1.152972332870),
    ),
    "aces2065-1": (
        (2.521686186748, -1.134130988243, -0.387555198505),
        (-0.276479914231, 1.372719087669, -0.096239173438),
        (-0.015378064966, -0.152975335867, 1.168353400834),
    ),
    "scene-linear dci-p3 d65": (
        (1.224940176282, -0.224940176282, 0.0),
        (-0.042056954710, 1.042056954710, 0.0),
        (-0.019637554590, -0.078636045550, 1.098273600142),
    ),
    "scene-linear adobergb": (
        (1.398355743963, -0.398355743963, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, -0.042928989294, 1.042928989295),
    ),
    "scene-linear rec.2020": (
        (1.660491002111, -0.587641138791, -0.072849863320),
        (-0.124550474522, 1.132899897126, -0.008349422604),
        (-0.018150763355, -0.100578898008, 1.118729661364),
    ),
}


def _invert_3x3(m: tuple) -> tuple:
    (a, b, c), (d, e, f), (g, h, i) = m
    c00, c01, c02 = e * i - f * h, -(d * i - f * g), d * h - e * g
    c10, c11, c12 = -(b * i - c * h), a * i - c * g, -(a * h - b * g)
    c20, c21, c22 = b * f - c * e, -(a * f - c * d), a * e - b * d
    det = a * c00 + b * c01 + c * c02
    return (
        (c00 / det, c10 / det, c20 / det),
        (c01 / det, c11 / det, c21 / det),
        (c02 / det, c12 / det, c22 / det),
    )


_FROM_REC709 = {name: _invert_3x3(matrix) for name, matrix in _RENDERING_TO_REC709.items()}
for _alias, _space in {
    "lin_ap1_scene": "acescg", "lin_ap1": "acescg", "aces - acescg": "acescg",
    "lin_ap0_scene": "aces2065-1", "lin_ap0": "aces2065-1",
    "lin_p3d65_scene": "scene-linear dci-p3 d65", "lin_displayp3": "scene-linear dci-p3 d65",
    "linear p3-d65": "scene-linear dci-p3 d65",
    "lin_adobergb_scene": "scene-linear adobergb", "lin_adobergb": "scene-linear adobergb",
    "linear adobergb": "scene-linear adobergb",
    "lin_rec2020_scene": "scene-linear rec.2020", "linear rec.2020": "scene-linear rec.2020",
}.items():
    _FROM_REC709[_alias] = _FROM_REC709[_space]


def rec709_to_rendering_space(rgb: tuple, rendering_space: str | None = None) -> tuple:
    """Convert linear Rec.709 RGB to the active linear rendering space (identity for Rec.709 / unknown)."""
    r, g, b = (float(c) for c in rgb)
    key = (rendering_space or "").strip().lower()
    matrix = _FROM_REC709.get(key)
    if matrix is None:
        return (r, g, b)
    return tuple(row[0] * r + row[1] * g + row[2] * b for row in matrix)


def blackbody_rec709(kelvin: float) -> tuple:
    """Cycles' blackbody colour (linear Rec.709, luminance 1)."""
    t = float(kelvin)
    if t >= 12000.0:
        return (0.8262954810464208, 0.9945080501520986, 1.566307710274283)
    if t < 800.0:
        return (5.413294490189271, -0.20319390035873933, -0.0822535242887164)
    i = 6 if t >= 6365 else 5 if t >= 3315 else 4 if t >= 1902 else 3 if t >= 1449 else 2 if t >= 1167 else 1 if t >= 965 else 0
    r, g, b = _BB_R[i], _BB_G[i], _BB_B[i]
    return (r[0] / t + r[1] * t + r[2], g[0] / t + g[1] * t + g[2], ((b[0] * t + b[1]) * t + b[2]) * t + b[3])


def blackbody_in_space(kelvin: float, rendering_space: str | None = None) -> tuple:
    """Cycles' BlackbodyNode output in rendering_space (Rec.709 -> scene_linear, negatives clamped)."""
    rgb = blackbody_rec709(kelvin)
    if not rendering_space:
        return rgb
    key = rendering_space.strip().lower()
    if key not in _FROM_REC709:
        return rgb
    return tuple(max(0.0, c) for c in rec709_to_rendering_space(rgb, key))


def temperature_scale(kelvin: float, rendering_space: str | None = None) -> float:
    """Factor from Cycles' luminance-1 blackbody to Arnold's largest-channel-1 colour in rendering_space."""
    return 1.0 / max(max(blackbody_in_space(kelvin, rendering_space)), 1e-6)


def temperature_color(kelvin: float, rendering_space: str | None = None) -> tuple:
    """Arnold's colour-temperature multiplier in rendering_space (largest channel 1, negatives clipped)."""
    rgb = blackbody_in_space(kelvin, rendering_space)
    scale = 1.0 / max(max(rgb), 1e-6)
    return tuple(max(0.0, c * scale) for c in rgb)


def cone_falloff_power(power: float, half_angle: float) -> float:
    """UsdLux shaping:focus with the same emitted power as Arnold's spot falloff.

    UsdLux focus uses the plain angle, |cos(theta)|^focus, which cannot reproduce Arnold's scaled
    angle exactly; this exponent matches the total power inside the cone.
    """
    if power <= 0.0 or half_angle <= 0.0 or half_angle >= 90.0:
        return power
    h = math.radians(half_angle)
    steps = 400
    target = 0.0
    for k in range(steps):  # midpoint rule, integrand x solid-angle weight sin(theta)
        theta = (k + 0.5) * h / steps  # radians
        scaled = min(math.degrees(theta) * 90.0 / half_angle, 90.0)
        target += math.cos(math.radians(scaled)) ** power * math.sin(theta)
    target *= h / steps

    def emitted(n):  # integral of cos^n(theta) sin(theta) over [0, h]
        return (1.0 - math.cos(h) ** (n + 1.0)) / (n + 1.0)

    lo, hi = 0.0, 1e6
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if emitted(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass
class ArnoldLight:
    node: str                      # quad_light, disk_light, cylinder_light, point_light, ...
    params: dict
    warnings: list = field(default_factory=list)


def _get(attrs: dict, name: str, default):
    value = attrs.get(name, default)
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], tuple):
        value = value[0]
    return default if value is None else value


def _color(attrs: dict, name: str = "color") -> tuple:
    value = _get(attrs, name, (1.0, 1.0, 1.0))
    return tuple(float(c) for c in value)


PHYSICAL_SKY_ATTRS = (
    "turbidity", "groundAlbedo", "elevation", "azimuth", "intensity", "skyTint",
    "enableSun", "sunSize", "sunTint", "useDegrees", "sunDirection", "X", "Y", "Z",
)


def physical_sky_params(attrs: dict) -> dict:
    """Normalized Arnold physical_sky parameters (accepts MtoA camelCase and Arnold snake_case)."""
    albedo = _get(attrs, "groundAlbedo", _get(attrs, "ground_albedo", (0.1, 0.1, 0.1)))
    sky_tint = _get(attrs, "skyTint", _get(attrs, "sky_tint", (1.0, 1.0, 1.0)))
    sun_tint = _get(attrs, "sunTint", _get(attrs, "sun_tint", (1.0, 1.0, 1.0)))
    sun_dir = _get(attrs, "sunDirection", _get(attrs, "sun_direction", (0.0, 1.0, 0.0)))
    x_axis = _get(attrs, "X", _get(attrs, "x_axis", (1.0, 0.0, 0.0)))
    y_axis = _get(attrs, "Y", _get(attrs, "y_axis", (0.0, 1.0, 0.0)))
    z_axis = _get(attrs, "Z", _get(attrs, "z_axis", (0.0, 0.0, 1.0)))
    return {
        "turbidity": min(max(float(_get(attrs, "turbidity", 3.0)), 1.0), 10.0),
        "ground_albedo": tuple(min(max(float(c), 0.0), 1.0) for c in albedo),
        "elevation": float(_get(attrs, "elevation", 45.0)),
        "azimuth": float(_get(attrs, "azimuth", 90.0)),
        "intensity": max(0.0, float(_get(attrs, "intensity", 1.0))),
        "sky_tint": tuple(max(0.0, float(c)) for c in sky_tint),
        "enable_sun": bool(_get(attrs, "enableSun", _get(attrs, "enable_sun", True))),
        "sun_size": max(0.0, float(_get(attrs, "sunSize", _get(attrs, "sun_size", 0.51)))),
        "sun_tint": tuple(max(0.0, float(c)) for c in sun_tint),
        "use_degrees": bool(_get(attrs, "useDegrees", _get(attrs, "use_degrees", True))),
        "sun_direction": tuple(float(c) for c in sun_dir),
        "x_axis": tuple(float(c) for c in x_axis),
        "y_axis": tuple(float(c) for c in y_axis),
        "z_axis": tuple(float(c) for c in z_axis),
    }


def read_physical_sky_attrs(cmds, node: str) -> dict:
    """Values of the physical sky attributes that exist on a Maya aiPhysicalSky node."""
    values = {}
    for name in PHYSICAL_SKY_ATTRS:
        if cmds.attributeQuery(name, node=node, exists=True):
            value = cmds.getAttr(f"{node}.{name}")
            values[name] = value[0] if isinstance(value, list) and value and isinstance(value[0], tuple) else value
    return values


def light_exposure(kind: str, attrs: dict) -> float:
    """aiExposure, plus a custom "exposure" attribute that plugin presets add when MtoA (and so
    aiExposure) is not loaded. On aiAreaLight "exposure" is an alias of aiExposure, not added twice."""
    ai = float(_get(attrs, "aiExposure", 0.0))
    if kind == "aiAreaLight":
        return float(_get(attrs, "aiExposure", _get(attrs, "exposure", 0.0)))
    return ai + float(_get(attrs, "exposure", 0.0))


def set_light_exposure(cmds, shape: str, stops: float) -> str:
    """Set a light's exposure where both Arnold and the plugin read it: aiExposure when MtoA is
    loaded, otherwise a custom "exposure" attribute (added if missing). Returns the attribute."""
    attr = "aiExposure" if cmds.attributeQuery("aiExposure", node=shape, exists=True) else "exposure"
    if not cmds.attributeQuery(attr, node=shape, exists=True):
        cmds.addAttr(shape, longName=attr, attributeType="double", defaultValue=0.0)
    cmds.setAttr(f"{shape}.{attr}", float(stops))
    return attr


def set_total_exposure(cmds, shape: str, total: float) -> None:
    """Make light_exposure() of the shape equal ``total`` (for UI edits): adjusts the attribute
    set_light_exposure would write and keeps the other contribution."""
    kind = cmds.nodeType(shape)
    has_ai = cmds.attributeQuery("aiExposure", node=shape, exists=True)
    if kind == "aiAreaLight" or not has_ai:
        set_light_exposure(cmds, shape, total)
        return
    custom = float(cmds.getAttr(f"{shape}.exposure")) if cmds.attributeQuery("exposure", node=shape, exists=True) else 0.0
    cmds.setAttr(f"{shape}.aiExposure", float(total) - custom)


def mesh_light_strength(intensity: float, exposure: float, normalize: bool, area: float) -> float:
    """Radiance of an Arnold mesh light per unit colour: intensity * 2^exposure, divided by the
    mesh's world surface area when normalized (0 for a mesh without area)."""
    strength = float(intensity) * 2.0 ** float(exposure)
    if not normalize:
        return strength
    return strength / area if area > 0.0 else 0.0


def arnold_light(kind: str, attrs: dict) -> ArnoldLight | None:
    """The Arnold light MtoA writes for a Maya light shape (attrs = its attribute values)."""
    if kind not in SUPPORTED and kind not in MESH_LIGHTS:
        return None
    warnings = list(attrs.get("texture_warnings", ()))
    if attrs.get("color_driver"):
        warnings.append(f"colour is driven by a {attrs['color_driver']} node; its current value is used")
    if attrs.get("linked") is False:
        warnings.append("light linking is not translated: the light illuminates every object")
    if int(_get(attrs, "decayRate", 0)) not in (0, 2) and kind != "aiAreaLight":
        warnings.append("decayRate is ignored, as in Arnold: lights fall off with inverse square")
    common = {
        "color": _color(attrs),
        "intensity": float(_get(attrs, "intensity", 1.0)),
        "cast_shadows": bool(_get(attrs, "aiCastShadows", True)),
        # Raw values for backend warnings.
        "diffuse": float(_get(attrs, "aiDiffuse", 1.0)) * (1.0 if bool(_get(attrs, "emitDiffuse", True)) else 0.0),
        "specular": float(_get(attrs, "aiSpecular", 1.0)) * (1.0 if bool(_get(attrs, "emitSpecular", True)) else 0.0),
        "texture": attrs.get("texture") or None,
    }
    if attrs.get("texture_colorspace"):
        common["texture_colorspace"] = str(attrs["texture_colorspace"])
    if attrs.get("rendering_space"):
        common["rendering_space"] = str(attrs["rendering_space"])
    if bool(_get(attrs, "aiUseColorTemperature", False)):
        common["color_temperature"] = float(_get(attrs, "aiColorTemperature", 6500.0))

    if kind == "aiMeshLight":
        # The geometry (the source mesh and the light's world matrix) is added by the exporter.
        params = {**common, "exposure": light_exposure(kind, attrs),
                  "normalize": bool(_get(attrs, "aiNormalize", True)),
                  "camera": 1.0 if bool(_get(attrs, "lightVisible", False)) else 0.0}
        return ArnoldLight("mesh_light", params, warnings)

    if kind in ("areaLight", "aiAreaLight"):
        exposure = light_exposure(kind, attrs)
        if kind == "areaLight":
            normalize = bool(_get(attrs, "aiNormalize", True))
            shape = "quad"
        else:  # aiAreaLight: long names aiExposure / aiNormalize, aliased as exposure / normalize
            normalize = bool(_get(attrs, "aiNormalize", _get(attrs, "normalize", True)))
            shape = str(_get(attrs, "aiTranslator", "") or "quad")
        node = {"quad": "quad_light", "disk": "disk_light", "cylinder": "cylinder_light"}.get(shape, "quad_light")
        params = {**common, "exposure": exposure, "normalize": normalize,
                  "camera": float(_get(attrs, "aiCamera", 0.0)),
                  "spread": float(_get(attrs, "aiSpread", 1.0)),
                  "soft_edge": float(_get(attrs, "aiSoftEdge", 0.0)),
                  "roundness": float(_get(attrs, "aiRoundness", 0.0))}
        if node == "quad_light":
            params["vertices"] = ((-1.0, -1.0), (1.0, 1.0))  # Maya's 2x2 quad, scaled by the transform
        else:
            params["radius"] = 1.0
        return ArnoldLight(node, params, warnings)

    if kind in ("pointLight", "spotLight"):
        params = {**common, "exposure": light_exposure(kind, attrs),
                  "normalize": bool(_get(attrs, "aiNormalize", True)),
                  # aiRadius; Maya's own lightRadius when MtoA (aiRadius) is not loaded.
                  "radius": float(_get(attrs, "aiRadius", _get(attrs, "lightRadius", 0.0))),
                  "camera": float(_get(attrs, "aiCamera", 0.0))}
        if kind == "pointLight":
            return ArnoldLight("point_light", params, warnings)
        cone = float(_get(attrs, "coneAngle", 40.0))
        penumbra = float(_get(attrs, "penumbraAngle", 0.0))
        params["cone_angle"] = cone + 2.0 * max(penumbra, 0.0)
        params["penumbra_angle"] = abs(penumbra)
        params["cosine_power"] = float(_get(attrs, "dropoff", 0.0))
        params["lens_radius"] = float(_get(attrs, "aiLensRadius", 0.0))
        params["aspect_ratio"] = float(_get(attrs, "aiAspectRatio", 1.0))
        return ArnoldLight("spot_light", params, warnings)

    if kind == "directionalLight":
        params = {**common, "exposure": light_exposure(kind, attrs),
                  "normalize": bool(_get(attrs, "aiNormalize", True)),
                  # aiAngle; Maya's own lightAngle when MtoA (aiAngle) is not loaded.
                  "angle": float(_get(attrs, "aiAngle", _get(attrs, "lightAngle", 0.0)))}
        return ArnoldLight("distant_light", params, warnings)

    # aiSkyDomeLight
    sky = attrs.get("physical_sky")
    if sky:
        sky_norm = physical_sky_params(sky)
        common["intensity"] *= sky_norm["intensity"]
    if common["texture"] or sky:
        common["color"] = (1.0, 1.0, 1.0)  # a connected texture or physical_sky replaces the colour in Arnold
    dome_format = "latlong" if sky else {0: "mirrored_ball", 1: "angular", 2: "latlong"}.get(
        int(_get(attrs, "format", 2)), "latlong"
    )
    params = {**common, "exposure": light_exposure(kind, attrs),
              "normalize": bool(_get(attrs, "aiNormalize", _get(attrs, "normalize", True))),
              "camera": float(_get(attrs, "camera", 1.0)),
              "format": dome_format}
    if params["format"] != "latlong" and params["texture"]:
        warnings.append(f"dome format {params['format']} is not supported; the texture is read as lat-long")
    return ArnoldLight("skydome_light", params, warnings)


LIGHT_ATTRS = ("intensity", "color", "decayRate", "emitDiffuse", "emitSpecular", "aiExposure", "aiNormalize",
               "aiRadius", "aiAngle", "aiCamera", "aiCastShadows", "aiDiffuse", "aiSpecular", "aiSpread",
               "aiSoftEdge", "aiRoundness", "aiUseColorTemperature", "aiColorTemperature", "coneAngle",
               "penumbraAngle", "dropoff", "aiLensRadius", "aiAspectRatio", "exposure", "normalize",
               "aiTranslator", "camera", "format", "lightAngle", "lightRadius", "lightVisible")


def read_light_attrs(cmds, shape: str) -> dict:
    """Values of the light attributes that exist on a Maya light shape (cmds = maya.cmds)."""
    values = {}
    for name in LIGHT_ATTRS:
        if cmds.attributeQuery(name, node=shape, exists=True):
            value = cmds.getAttr(f"{shape}.{name}")
            values[name] = value[0] if isinstance(value, list) and value and isinstance(value[0], tuple) else value
    return values


def light_group_name(cmds, shape: str, transform: str = "") -> str:
    """A light's group for the light-group outputs: the plugin's silicaLightGroup (shape first, then
    transform), otherwise Arnold's light AOV (aiAov, unless "default"), cleaned to [A-Za-z0-9_];
    "" when it has none. Shared by both exporters and the Light Manager."""
    import re

    for node, attr in ((shape, "silicaLightGroup"), (transform, "silicaLightGroup"), (shape, "aiAov")):
        if node and cmds.attributeQuery(attr, node=node, exists=True):
            raw = (cmds.getAttr(f"{node}.{attr}") or "").strip()
            if raw and not (attr == "aiAov" and raw == "default"):
                return re.sub(r"[^A-Za-z0-9_]", "_", raw)
    return ""
