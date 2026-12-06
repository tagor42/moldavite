"""Maya legacy shader parameters as exported by MtoA (Arnold 7.5.4)."""

from dataclasses import dataclass, replace
from math import sqrt


BLACK = (0.0, 0.0, 0.0)
WHITE = (1.0, 1.0, 1.0)
GREY = (0.5, 0.5, 0.5)
STANDARD_TO_OPENPBR = {
    "base": "baseWeight", "metalness": "baseMetalness", "diffuseRoughness": "baseDiffuseRoughness",
    "specular": "specularWeight", "specularAnisotropy": "specularRoughnessAnisotropy",
    "transmission": "transmissionWeight", "subsurface": "subsurfaceWeight",
    "subsurfaceScale": "subsurfaceRadius", "subsurfaceRadius": "subsurfaceRadiusScale", "coat": "coatWeight",
    "sheen": "fuzzWeight", "sheenColor": "fuzzColor", "sheenRoughness": "fuzzRoughness",
    "thinWalled": "geometryThinWalled", "coatNormal": "geometryCoatNormal",
    "opacity": "geometryOpacity", "emission": "emissionLuminance",
}
_DIFFUSE = dict(color=GREY, diffuse=0.8, transparency=BLACK)
_GLOSSY = dict(_DIFFUSE, specularColor=GREY, reflectivity=0.5, reflectedColor=BLACK, incandescence=BLACK)
LEGACY_DEFAULTS = {
    "lambert": _DIFFUSE,
    "phong": dict(_GLOSSY, cosinePower=20.0),
    "phongE": dict(_GLOSSY, roughness=0.5),
    "blinn": dict(_GLOSSY, eccentricity=0.3, specularRollOff=0.7),
    "anisotropic": dict(_GLOSSY, angle=0.0, spreadX=3.0, spreadY=3.0, roughness=0.7, fresnelRefractiveIndex=20.0),
}


@dataclass(frozen=True)
class TextureLink:
    """An unresolved image connection in the Arnold parameter translation."""

    plug: str
    invert: bool = False


def legacy_to_standard(kind: str, attrs: dict) -> dict:
    """Return Arnold lambert or standard_surface parameters, with concrete defaults.

    Attributes contain evaluated floats/RGB values or TextureLink objects on mapped
    image inputs. The latter keep their source connection and any opacity inversion.
    """
    values = LEGACY_DEFAULTS[kind] | attrs
    tr = values["transparency"]
    opacity = replace(tr, invert=True) if isinstance(tr, TextureLink) else tuple(1.0 - c for c in tr)
    if kind == "lambert":
        return dict(Kd=values["diffuse"], Kd_color=values["color"], opacity=opacity)

    anisotropy = 0.0
    rotation = 0.0
    if kind == "phong":
        roughness = 1.0 / sqrt(0.454 * values["cosinePower"] + 3.357)
    elif kind == "blinn":
        roughness = values["eccentricity"]
    elif kind == "anisotropic":
        roughness = max(0.0, min(1.0, float(values["roughness"])))
        sx = max(1e-4, float(values["spreadX"]))
        sy = max(1e-4, float(values["spreadY"]))
        anisotropy = max(-1.0, min(1.0, (sx - sy) / (sx + sy)))
        rotation = (float(values["angle"]) / 360.0) % 1.0
    else:
        roughness = values["roughness"]
    out = dict(
        base=values["diffuse"], base_color=values["color"],
        specular=values["specularRollOff"] if kind == "blinn" else 1.0,
        specular_color=values["specularColor"], specular_roughness=roughness, specular_IOR=3.0,
        coat=values["reflectivity"], coat_color=values["reflectedColor"], coat_roughness=0.0, coat_IOR=3.0,
        emission=1.0, emission_color=values["incandescence"], opacity=opacity,
    )
    if kind == "anisotropic":
        out["specular_anisotropy"] = anisotropy
        out["specular_rotation"] = rotation
    return out


def read_legacy_attrs(cmds, shader: str, kind: str) -> dict:
    """Read evaluated inputs, falling back to the measured Maya defaults for absent plugs."""
    attrs = {}
    for attr in LEGACY_DEFAULTS[kind]:
        plug = f"{shader}.{attr}"
        if cmds.objExists(plug):
            value = cmds.getAttr(plug)
            attrs[attr] = value[0] if isinstance(value, list) else value
    return attrs


def legacy_texture_inputs(kind: str) -> dict:
    """The Maya image inputs and their OpenPBR destinations (normal is handled separately)."""
    common = {"color": "baseColor", "transparency": "geometryOpacity"}
    if kind == "lambert":
        return common
    return dict(common, specularColor="specularColor", reflectedColor="coatColor",
                reflectivity="coatWeight", incandescence="emissionColor")


def file_opacity_source(cmds, source: str | None, *, node_type=None) -> str | None:
    """MtoA wires a file's parent outTransparency to legacy opacity as image alpha."""
    name, _, attr = (source or "").partition(".")
    if attr == "outTransparency" and (node_type or cmds.nodeType)(name) == "file":
        return f"{name}.outAlpha"
    return None


def scalar_texture_operations(cmds, source: str | None, *, invert: bool = False) -> tuple[str, ...]:
    """Reduce RGB through its mean, then apply any transparency-to-opacity inversion."""
    operations = ("mean",) if source and cmds.getAttr(source, type=True) in ("float3", "double3") else ()
    return operations + ("invert",) if invert else operations


def legacy_constant_inputs(kind: str) -> dict:
    """Connected drivers that are sampled as evaluated constants, and their destinations."""
    return {"diffuse": "baseWeight", **{
        "phong": {"cosinePower": "specularRoughness"},
        "phongE": {"roughness": "specularRoughness"},
        "blinn": {"eccentricity": "specularRoughness", "specularRollOff": "specularWeight"},
        "anisotropic": {"roughness": "specularRoughness", "spreadX": "specularRoughnessAnisotropy",
                        "spreadY": "specularRoughnessAnisotropy", "angle": "specularRotation"},
    }.get(kind, {})}


def legacy_standard_values(standard: dict) -> dict:
    """Map evaluated Arnold parameters to Maya Standard Surface values."""
    # Explicit inactive lobe values keep the converted and legacy Cycles sockets identical.
    values = dict(metalness=0.0, diffuseRoughness=0.0,
                  specularAnisotropy=float(standard.get("specular_anisotropy", 0.0)),
                  specularRotation=float(standard.get("specular_rotation", 0.0)),
                  transmission=0.0, subsurface=0.0, subsurfaceScale=1.0, subsurfaceRadius=(1.0, 0.5, 0.25),
                  sheen=0.0, sheenColor=WHITE, sheenRoughness=0.5, thinFilmIOR=1.5, thinWalled=False,
                  opacity=standard["opacity"])
    if "Kd" in standard:
        return dict(values, base=standard["Kd"], baseColor=standard["Kd_color"],
                    specular=0.0, specularColor=WHITE, specularRoughness=0.8, specularIOR=1.5,
                    coat=0.0, coatColor=WHITE, coatRoughness=0.1, coatIOR=1.5, emission=0.0, emissionColor=BLACK)
    return dict(values, base=standard["base"], baseColor=standard["base_color"],
                specular=standard["specular"], specularColor=standard["specular_color"],
                specularRoughness=standard["specular_roughness"], specularIOR=standard["specular_IOR"],
                coat=standard["coat"], coatColor=standard["coat_color"],
                coatRoughness=standard["coat_roughness"], coatIOR=standard["coat_IOR"],
                emission=standard["emission"], emissionColor=standard["emission_color"])


def legacy_openpbr_values(standard: dict) -> dict:
    """Map the same evaluated Arnold parameters to the existing OpenPBR values."""
    values = {STANDARD_TO_OPENPBR.get(attr, attr): value for attr, value in legacy_standard_values(standard).items()}
    # Legacy shaders have no coat darkening (the Standard Surface mapping likewise leaves the coat's extra
    # base colour effect at zero), so the converted OpenPBR keeps the base colour as authored.
    values.update(thinFilmWeight=0.0, coatDarkening=0.0, geometryOpacity=sum(standard["opacity"]) / 3.0)
    return values
