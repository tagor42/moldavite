"""Convert Maya surface shaders to Standard Surface or OpenPBR, with optional loose texture matching."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from legacy_shaders import (LEGACY_DEFAULTS, STANDARD_TO_OPENPBR, file_opacity_source, legacy_constant_inputs, legacy_openpbr_values,
                            legacy_standard_values, legacy_texture_inputs, legacy_to_standard, read_legacy_attrs,
                            scalar_texture_operations)

LEGACY_TYPES = frozenset(LEGACY_DEFAULTS) | {"StingrayPBS", "usdPreviewSurface"}
STANDARD_TYPES = frozenset(("standardSurface", "aiStandardSurface"))
_TARGETS = {"standardSurface": ("Standard Surface", "standard"), "openPBRSurface": ("OpenPBR", "openPBR")}
_OPENPBR_TO_STANDARD = {target: source for source, target in STANDARD_TO_OPENPBR.items()}

# role -> (OpenPBR input, Maya colour space, filename suffixes)
LOOSE_INPUTS = {
    "base colour": ("baseColor", "sRGB", "d diffuse basecolor albedo dif color col alb dx"),
    "normal": ("normalCamera", "Raw", "n normal nrm nm norm"),
    "roughness": ("specularRoughness", "Raw", "r rough roughness rgh"),
    "gloss": ("specularRoughness", "Raw", "g gloss glossiness gl"),
    "metallic": ("baseMetalness", "Raw", "m metal metallic metalness mtl"),
    "specular": ("specularColor", "sRGB", "s spec specular spc"),
    "AO": (None, "Raw", "ao occlusion occ"),
    "mask": (None, "Raw", "msk"),
    "opacity": ("geometryOpacity", "Raw", "a alpha opacity"),
    "emission": ("emissionColor", "sRGB", "e emissive emission emit"),
}
_SUFFIX_ROLES = {suffix: role for role, (_, _, suffixes) in LOOSE_INPUTS.items() for suffix in suffixes.split()}
_IMAGE_EXTENSIONS = frozenset(".png .jpg .jpeg .tif .tiff .tga .exr .hdr .bmp .psd .dds .iff .sgi .rgb .webp".split())
_CACHE_EXTENSIONS = frozenset((".tx", ".tex", ".rat", ".tdl"))
_UDIM_TILE = re.compile(r"[._](1\d{3})$")
_UDIM_PATTERN = re.compile(r"[._]<UDIM>$", re.IGNORECASE)
_NAME_TAILS = frozenset(("mat", "mtl", "material", "shader", "sg", "mesh", "shape", "openpbr"))
_SEPARATORS = re.compile(r"[_\-.\s]+")
_FBX_ESCAPE = re.compile(r"FBXASC(\d{3})", re.IGNORECASE)

_COLOR_INPUTS = {
    "baseColor", "specularColor", "emissionColor", "transmissionColor", "transmissionScatter",
    "subsurfaceColor", "coatColor", "fuzzColor",
}
_STANDARD_DIRECT = (
    "baseColor", "specularColor", "specularRoughness", "specularIOR", "specularRotation",
    "transmissionColor", "transmissionDepth", "transmissionScatter", "transmissionScatterAnisotropy",
    "subsurfaceColor", "coatColor", "coatRoughness", "coatIOR", "coatAnisotropy", "coatRotation",
    "coatAffectColor", "coatAffectRoughness", "thinFilmIOR", "emissionColor", "normalCamera",
)
_UNLAYERED = dict(baseWeight=1.0, baseMetalness=0.0, specularWeight=1.0, specularIOR=1.5,
                  transmissionWeight=0.0, subsurfaceWeight=0.0, coatWeight=0.0, fuzzWeight=0.0)
# MayaUSD omits default-valued Preview Surface plugs. hdCycles then uses the
# Principled socket defaults, including 0.8 diffuse instead of Maya's 0.18.
_PREVIEW_INPUTS = {
    "diffuseColor": ("baseColor", (0.8, 0.8, 0.8)),
    "roughness": ("specularRoughness", 0.5),
    "metallic": ("baseMetalness", 0.0),
    "ior": ("specularIOR", 1.5),
    "opacity": ("geometryOpacity", 1.0),
    "clearcoatRoughness": ("coatRoughness", 0.03),
}

_SCALAR_TAG = "openPBRConversionScalarOperation"
_SCALAR_NODES = {"mean": ("vectorProduct", "input1"), "invert": ("reverse", "inputX")}
_EVALUATE = object()
_ARNOLD_COAT_NOTE = ("Arnold renders a weaker base highlight under the OpenPBR coat than on the original shader "
                     "because OpenPBR uses a coat-relative specular IOR.")


def _target_input(attr, target_kind):
    return _OPENPBR_TO_STANDARD.get(attr, attr) if target_kind == "standardSurface" else attr


@dataclass(frozen=True)
class ImageName:
    role: str
    suffix: str
    prefix: tuple[str, ...]
    tile: int | None = None


def _name_tokens(name: str) -> tuple[str, ...]:
    return tuple(token for token in _SEPARATORS.split(name.casefold()) if token)


def _short_name(name: str) -> str:
    return name.rsplit("|", 1)[-1].rsplit(":", 1)[-1]


def _decode_fbx_name(name: str) -> str:
    return _FBX_ESCAPE.sub(lambda match: chr(int(match[1])) if int(match[1]) < 128 else "_", name)


def material_prefix(name: str, *, keep_digits: bool = False) -> tuple[str, ...]:
    """Return the comparable base of a material, shading group or mesh name."""
    name = _decode_fbx_name(_short_name(name))
    name = re.sub(r"(?<=[a-zA-Z0-9])(Mat|Mtl|Material|Shader|SG|Mesh|Shape|OpenPBR)(?=$|\d|[_\-. ])", r"_\1", name)
    tokens = list(_name_tokens(name))
    while tokens:
        tail = tokens[-1]
        if re.fullmatch(r"[dnesmar]\d+", tail) and len(tokens) == 1:
            break  # Indexed names such as d1 / n1 are a texture family.
        clean = tail.rstrip("0123456789")
        if clean in _NAME_TAILS or (tail.isdecimal() and not keep_digits):
            tokens.pop()
            continue
        if clean != tail and not keep_digits:
            tokens[-1] = clean
            continue
        break
    return tuple(tokens)


def classify_texture(path: str | Path) -> ImageName | None:
    """Parse a loose texture suffix, including indexed pairs such as d1.png / n1.png."""
    path = Path(path)
    extension = path.suffix.casefold()
    if path.name.startswith(".") or extension not in _IMAGE_EXTENSIONS | _CACHE_EXTENSIONS:
        return None
    # An existing file connection may still supply a base-colour alias from a cache.
    if extension in _CACHE_EXTENSIONS and Path(path.stem).suffix.casefold() in _IMAGE_EXTENSIONS:
        path = path.with_suffix("")
    stem = re.sub(r"\s*\(\d+\)$", "", path.stem)
    tile = _UDIM_TILE.search(stem)
    stem = stem[:tile.start()] if tile else _UDIM_PATTERN.sub("", stem)
    tokens = _name_tokens(stem)
    if len(tokens) == 1:
        match = re.fullmatch(r"([dnesmar])(\d+)", tokens[0])
        if match:
            return ImageName(_SUFFIX_ROLES[match[1]], match[1], ("indexed", match[2]), int(tile[1]) if tile else None)
    if len(tokens) < 2:
        return None
    suffix = tokens[-1]
    if suffix not in _SUFFIX_ROLES:
        suffix = suffix.rstrip("0123456789")
    if suffix in _SUFFIX_ROLES:
        return ImageName(_SUFFIX_ROLES[suffix], suffix, tokens[:-1], int(tile[1]) if tile else None)
    return None


def _name_prefix(name: str) -> tuple[str, ...]:
    prefix = _name_tokens(_decode_fbx_name(_short_name(name)))
    if len(prefix) == 1 and (indexed := re.fullmatch(r"[dnesmar](\d+)", prefix[0])):
        return "indexed", indexed[1]
    return prefix


def _match_score(image: ImageName, names: list[tuple[str, str]]) -> tuple[tuple, str] | None:
    best = None
    prefixes = [(image.prefix, "")]
    if image.prefix[:1] == ("t",) and len(image.prefix) > 1:
        prefixes.append((image.prefix[1:], ", T_ texture prefix ignored"))
    for kind, name in names:
        full = _name_prefix(name)
        if image.prefix == full:
            score = (True, sum(map(len, full)), True, kind == "material")
            rule = f"{kind} {name}, exact full name, suffix _{image.suffix}"
            if best is None or score > best[0]:
                best = score, rule
            continue
        for keep_digits in (True, False):
            alias = _name_prefix("_".join(material_prefix(name, keep_digits=keep_digits)))
            if not alias:
                continue
            for prefix, detail in prefixes:
                if prefix[0] != "indexed":
                    prefix = material_prefix("_".join(prefix), keep_digits=keep_digits)
                if not prefix:
                    continue
                size = min(len(prefix), len(alias))
                if prefix[:size] != alias[:size] or (size == 1 and prefix[0] == "indexed"):
                    continue
                matching_base = prefix == alias
                score = (False, sum(map(len, prefix[:size])), matching_base, kind == "material")
                rule = (f"{kind} {name}, {'stripped base fallback' if matching_base else 'shared prefix fallback'}, "
                        f"suffix _{image.suffix}{detail}")
                if best is None or score > best[0]:
                    best = score, rule
    return best


def _project_prefixes(image_sets):
    """Find a folder's common leading token across its multi-token texture families."""
    families = defaultdict(set)
    for path, info, _, _ in image_sets:
        prefix = tuple(token for token in info.prefix if not token.isdecimal())
        if len(prefix) > 1 and prefix[0] != "indexed":
            families[path.parent].add(prefix)
    shared = {}
    for folder, prefixes in families.items():
        leading = {prefix[0] for prefix in prefixes}
        if len(prefixes) > 1 and len(leading) == 1:
            shared[folder] = next(iter(leading))
    return shared


def _plural(token):
    return token + ("es" if token.endswith(("s", "x", "z", "ch", "sh")) else "s")


def _token_match_score(prefix, material):
    missing = prefix - material
    if not missing:
        return True, prefix == material
    # Only pair whole words, and require one distinct counterpart for each inflection.
    available = material - prefix
    counterparts = set()
    for token in missing:
        plural = _plural(token)
        variants = {other for other in available if other == plural or _plural(other) == token}
        if len(variants) != 1:
            return None
        counterparts.update(variants)
    if len(counterparts) == len(missing):
        return False, len(prefix) == len(material)
    return None


def _image_sets(images, existing_owners, issues):
    """Yield single images or a UDIM set represented by its lowest tile."""
    tiled = defaultdict(list)
    for path in sorted(set(map(Path, images))):
        if path.name.startswith("."):
            continue
        if path.suffix.casefold() in _CACHE_EXTENSIONS:
            issues.append(dict(path=str(path), role="cache", status="skipped", reason="skipped generated texture cache"))
            continue
        info = classify_texture(path)
        if info is None:
            if path.suffix.casefold() in _IMAGE_EXTENSIONS and path not in existing_owners:
                issues.append(dict(path=str(path), role="image", reason="no recognized texture suffix"))
        elif info.tile:
            tiled[path.parent, path.stem[:-4], path.suffix].append((info.tile, path, info))
        else:
            yield path, info, (), set(existing_owners.get(path, ()))
    for tiles in tiled.values():
        tiles.sort()
        _, path, info = tiles[0]
        pattern = path.with_name(path.stem[:-4] + "<UDIM>" + path.suffix)
        owners = set(existing_owners.get(pattern, ()))
        owners.update(owner for _, tile, _ in tiles for owner in existing_owners.get(tile, ()))
        yield path, info, tuple(tile for tile, _, _ in tiles), owners


def _numbered_variant(prefix, names):
    return any(
        material_prefix(name) == prefix
        and material_prefix(name, keep_digits=True) != prefix
        for kind, name in names if kind in ("material", "mesh")
    )


def match_loose_textures(
    names_by_material: dict[str, list[tuple[str, str]]],
    images: list[Path],
    *,
    occupied: dict[str, set[str]] | None = None,
    existing_owners: dict[Path, set[str]] | None = None,
    target_kind: str = "openPBRSurface",
) -> tuple[dict[str, list[dict]], list[dict]]:
    """Match by suffix and prefix across the scene. Return per-material records and file issues.

    Each material may supply aliases as (kind, name) pairs, where kind is mesh or shading group.
    occupied holds inputs with an existing connection, and existing_owners reserves paths already in use.
    """
    occupied = occupied or {}
    existing_owners = existing_owners or {}
    bases = {name: material_prefix(name) or (name.casefold(),) for name in names_by_material}
    names = {name: [("material", name), *aliases] for name, aliases in names_by_material.items()}
    candidates = defaultdict(list)
    token_candidates = defaultdict(list)
    issues = []
    generic_normals = []
    image_sets = list(_image_sets(images, existing_owners, issues))
    project_prefixes = _project_prefixes(image_sets)
    # FBX adds ncl<number> and numeric fields to otherwise distinctive material names.
    material_tokens = {
        name: frozenset(token for token in material_prefix(name, keep_digits=True)
                        if not token.isdecimal() and not re.fullmatch(r"ncl\d+", token))
        for name in names
    }

    def owner_bases(owners):
        return {bases.get(owner) or material_prefix(owner) or (owner.casefold(),) for owner in owners}

    def record(path, role, rule, tiles, status="matched", reason=""):
        result = dict(path=str(path), target=_target_input(LOOSE_INPUTS[role][0], target_kind), role=role, rule=rule,
                      status=status, reason=reason)
        if tiles:
            result.update(udim_tiles=list(tiles), uvTilingMode=3)
        return result

    def add_candidate(name, score, path, info, rule, tiles, owners):
        if owner_bases(owners) - {bases[name]}:
            issues.append(dict(path=str(path), role=info.role, material=name,
                               reason="already used by a different material base"))
            return
        target = _target_input(LOOSE_INPUTS[info.role][0], target_kind)
        candidates[name, target or info.role].append((score, path, info.role, rule, tiles))

    for path, info, tiles, owners in image_sets:
        generic = info.role == "normal" and info.prefix == ("gen",)
        ranked = []
        for name, aliases in names.items():
            if generic:
                # A Gen_D alias alone cannot reserve the shared normal.
                aliases = [(kind, alias) for kind, alias in aliases if kind in ("material", "mesh")]
                if _numbered_variant(info.prefix, [("material", name)]):
                    aliases = [(kind, alias) for kind, alias in aliases if _name_prefix(alias) != info.prefix]
            if (match := _match_score(info, aliases)) is not None:
                ranked.append((match[0], name, match[1]))
        best = max((score for score, _, _ in ranked), default=())
        if generic and not (best and best[0]):
            generic_normals.append((path, tiles, owners))
            continue
        if not ranked:
            prefix = tuple(token for token in info.prefix if not token.isdecimal())
            ignored = set()
            if len(prefix) > 1 and prefix[0] in ("t", project_prefixes.get(path.parent)):
                ignored = {prefix[0]}
                prefix = prefix[1:]
            token_scores = {}
            if prefix and info.prefix[0] != "indexed":
                distinctive = set(prefix)
                for name, tokens in material_tokens.items():
                    score = _token_match_score(distinctive, tokens - ignored)
                    if score is not None:
                        token_scores[name] = score
            if not token_scores:
                issues.append(dict(path=str(path), role=info.role, reason="no matching material or mesh base"))
                continue
            best_token_score = max(token_scores.values())
            winners = [name for name, score in token_scores.items() if score == best_token_score]
            if len(winners) > 1:
                issues.append(dict(path=str(path), role=info.role, reason="ambiguous material ownership",
                                   materials=sorted(winners)))
            for name in winners:
                token_candidates[name].append((best_token_score, path, info, tiles, owners, len(winners) > 1))
            continue
        winners = [(score, name, rule) for score, name, rule in ranked if score == best]
        winner_bases = {bases[name] for _, name, _ in winners}
        if len(winner_bases) > 1:
            issues.append(dict(path=str(path), role=info.role, reason="ambiguous material ownership",
                               materials=sorted(name for _, name, _ in winners)))
            continue
        # A canonical texture can fill a missing role on a numbered variant.
        # A texture named for a specific numbered variant stays with that variant.
        if best[0] and material_prefix("_".join(info.prefix)) == info.prefix:
            winners.extend((score, name, rule) for score, name, rule in ranked
                           if not score[0] and bases[name] in winner_bases
                           and _numbered_variant(info.prefix, names[name]))
        for score, name, rule in winners:
            add_candidate(name, score, path, info, rule, tiles, owners)

    token_paths = set()
    # Choose a texture family before resolving roles, including families with disjoint roles.
    for name, options in token_candidates.items():
        best = max(score for score, *_ in options)
        prefixes = {info.prefix for score, _, info, *_ in options if score == best}
        for score, path, info, tiles, owners, ambiguous_owner in options:
            if score != best:
                issues.append(dict(path=str(path), role=info.role, material=name,
                                   reason="stronger material token match takes precedence"))
            elif len(prefixes) > 1:
                issues.append(dict(path=str(path), role=info.role, material=name, reason="ambiguous texture prefixes",
                                   prefixes=sorted("_".join(prefix) for prefix in prefixes)))
            elif not ambiguous_owner:
                detail = "exact token set" if score[1] else "token subset"
                if not score[0]:
                    detail += " with singular/plural"
                rule = f"material {name}, {detail}, suffix _{info.suffix}"
                token_paths.add(str(path))
                # A legacy name match has a positive prefix length and takes precedence.
                add_candidate(name, (False, 0, False, False), path, info, rule, tiles, owners)

    matches = {name: [] for name in names}
    for (name, key), options in sorted(candidates.items()):
        def rank(option):
            score, _, role, _, _ = option
            return score, role != "gloss"

        best = max(map(rank, options))
        winners = [option for option in options if rank(option) == best]
        for option in options:
            _, path, role, rule, tiles = option
            target = _target_input(LOOSE_INPUTS[role][0], target_kind)
            status, reason = "matched", ""
            if target in occupied.get(name, ()):
                status, reason = "skipped", "input already connected"
            elif target is None:
                status = "recorded"
                reason = (f"{_TARGETS[target_kind][0]} has no AO input" if role == "AO" else
                          "ambiguous mask channel layout, confirm its use before wiring")
            elif option not in winners:
                status, reason = "skipped", "an exact match, roughness map, or stronger prefix takes precedence"
            elif len(winners) != 1:
                status, reason = "skipped", "multiple equally ranked images"
            matches[name].append(record(path, role, rule, tiles, status, reason))

    # A generic normal is eligible only next to this material's other image, with one
    # distinct owner and one candidate in its directory. Local normal matches take priority.
    claimed = defaultdict(list)
    numbered_gen = []
    for name, records in matches.items():
        if "normalCamera" in occupied.get(name, ()) or any(
            record["role"] == "normal" for record in records
        ):
            continue
        # Require a legacy match or a file connection to claim Gen_N.
        folders = {Path(record["path"]).parent for record in records
                   if record["status"] == "matched" and record["path"] not in token_paths}
        folders.update(path.parent for path, owners in existing_owners.items() if name in owners)
        local = [path for path, _, _ in generic_normals if path.parent in folders]
        if len(local) == 1:
            claimed[local[0]].append(name)
        elif not folders and _numbered_variant(("gen",), names[name]):
            numbered_gen.append(name)
    for path, tiles, owners in generic_normals:
        eligible = claimed[path]
        if not eligible and len(generic_normals) == 1:
            eligible = numbered_gen
        if eligible and len(owner_bases([*eligible, *owners])) == 1:
            for name in eligible:
                rule = ("stripped base fallback for Gen_N" if _numbered_variant(("gen",), names[name])
                        else "unique Gen_N beside a matching texture")
                matches[name].append(record(path, "normal", rule, tiles))
        else:
            issues.append(dict(path=str(path), role="normal", materials=eligible,
                               reason="Gen_N has no unique eligible material base"))
    return matches, issues


def _node(plug: str) -> str:
    return plug.split(".", 1)[0]


def _source(cmds, plug: str, *, skip_conversion: bool = True) -> str | None:
    # connectionInfo distinguishes a direct parent connection from connections to its components.
    if cmds.connectionInfo(plug, isExactDestination=True):
        source = cmds.connectionInfo(plug, sourceFromDestination=True)
        if skip_conversion and cmds.nodeType(_node(source)) == "unitConversion":
            upstream = _source(cmds, f"{_node(source)}.input")
            return upstream or source
        return source
    return None


def _children(cmds, node: str, attr: str) -> list[str]:
    return cmds.attributeQuery(attr, node=node, listChildren=True) or []


def _exists(cmds, node: str, attr: str) -> bool:
    return cmds.attributeQuery(attr, node=node, exists=True)


def _get(cmds, node: str, attr: str):
    value = cmds.getAttr(f"{node}.{attr}")
    return value[0] if isinstance(value, list) and value else value


def _clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def _mean(value):
    return sum(value) / len(value) if isinstance(value, (tuple, list)) else value


def _emission_luminance(strength):
    strength = max(0.0, strength)
    return strength * 1000.0 if strength > 20.0 else strength


@dataclass
class Binding:
    origin: str
    value: object = None
    source: str | None = None
    components: tuple = ()
    space: str | None = None
    operations: tuple[str, ...] = ()
    tangent: bool = False
    invert_color: bool = False


def _upstream_files(cmds, node: str, *, cache=None) -> set[str]:
    if cache is not None and node in cache:
        return cache[node]
    files, seen, pending = set(), set(), [node]
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        kind = cmds.nodeType(current)
        if kind == "file":
            files.add(current)
        elif kind != "shadingEngine":
            pending.extend(cmds.listConnections(current, source=True, destination=False) or [])
    if cache is not None:
        cache[node] = files
    return files


def _input_sources(cmds, shader, attr):
    sources = (_source(cmds, f"{shader}.{attr}"), *(
        _source(cmds, f"{shader}.{child}") for child in _children(cmds, shader, attr)
    ))
    return tuple(source for source in sources if source)


def _is_attribute_default(cmds, shader, attr, value):
    default = cmds.attributeQuery(attr, node=shader, listDefault=True)
    return bool(default) and tuple(default) == (value if isinstance(value, tuple) else (value,))


def _preview_incompatibility(cmds, shader):
    # hdCycles connects Preview normals directly and reads UsdUVTexture's RGB
    # for r/g/b outputs. The native OpenPBR path decodes tangent normals and
    # selects the individual channel. Keep assignments we cannot reproduce.
    for attr in (*_PREVIEW_INPUTS, "normal"):
        if not _exists(cmds, shader, attr):
            continue
        sources = _input_sources(cmds, shader, attr)
        if sources:
            if attr == "diffuseColor" and len(sources) == 1:
                src = sources[0]
                if (src == _source(cmds, f"{shader}.{attr}") and src.endswith(".outColor")
                        and cmds.nodeType(_node(src)) == "file"):
                    continue
            return f"{shader}.{attr}: cannot preserve the hdCycles Preview Surface connection"
        if attr == "normal":
            normal = _get(cmds, shader, attr)
            if any(normal) and not _is_attribute_default(cmds, shader, attr, normal):
                return f"{shader}.{attr}: cannot preserve the hdCycles Preview Surface normal direction"
    return None


def _plan(cmds, shader: str, kind: str, target_kind="openPBRSurface") -> tuple[dict[str, Binding], set[str], list[str]]:
    standard_target = target_kind == "standardSurface"
    bindings = {}
    if not (standard_target and kind in LEGACY_DEFAULTS):
        bindings = {attr: Binding(f"{_TARGETS[target_kind][0]} baseline", value) for attr, value in _UNLAYERED.items()}
    occupied, consumed, notes = set(), set(), []

    def constant(target, value, rule):
        bindings[target] = Binding(rule, value)

    def copy(attr, target, *, tangent=False, scalar=False, invert=False, value=_EVALUATE):
        if not _exists(cmds, shader, attr):
            return False
        consumed.add(attr)
        plug = f"{shader}.{attr}"
        source = _source(cmds, plug)
        components = tuple(_source(cmds, f"{shader}.{child}") for child in _children(cmds, shader, attr))
        connected = bool(source or any(components))
        if connected:
            occupied.add(target)
        if value is _EVALUATE:
            value = None if tangent else _get(cmds, shader, attr)
            if scalar:
                value = _clamp(_mean(value))
        opacity_source = file_opacity_source(cmds, source) if invert and attr == "transparency" else None
        if opacity_source:
            bindings[target] = Binding(plug, value, opacity_source)
            return connected
        operation = scalar_texture_operations(cmds, source, invert=invert) if scalar else ()
        if scalar and not source and any(components):
            notes.append(f"{plug}: used evaluated value for {target}")
            source, components = None, ()
            operation = ()
        if tangent and not connected:
            return False
        texture_space = "sRGB" if target in _COLOR_INPUTS else "Raw"
        bindings[target] = Binding(plug, value, source, components, texture_space, operation, tangent,
                                   invert_color=invert and not scalar)
        return connected

    if kind in LEGACY_DEFAULTS:
        standard = legacy_to_standard(kind, read_legacy_attrs(cmds, shader, kind))
        if standard_target:
            # MtoA leaves the legacy coat's additional base colour and roughness effects at zero.
            values = dict(legacy_standard_values(standard), thinFilmThickness=0.0,
                          coatAffectColor=0.0, coatAffectRoughness=0.0)
        else:
            values = legacy_openpbr_values(standard)
        for target, value in values.items():
            constant(target, value, f"{kind} MtoA mapping")
        for attr, target in legacy_texture_inputs(kind).items():
            target = _target_input(target, target_kind)
            copy(attr, target, value=values[target], scalar=target in {"geometryOpacity", "coatWeight", "coat"},
                 invert=attr == "transparency")
        copy("normalCamera", "normalCamera", tangent=True)
        for attr, target in legacy_constant_inputs(kind).items():
            target = _target_input(target, target_kind)
            consumed.add(attr)
            plug = f"{shader}.{attr}"
            constant(target, values[target], plug)
            if _source(cmds, plug):
                occupied.add(target)
                notes.append(f"{plug}: {target} uses the evaluated value")
    elif kind == "usdPreviewSurface":
        # cycles_materials leaves Preview Surface to hdCycles. Its current
        # Principled node has no specular, clearcoat or emission input under
        # the names the delegate supplies.
        constant("specularColor", (1.0, 1.0, 1.0), "hdCycles Preview Surface baseline")
        constant("emissionLuminance", 0.0, "hdCycles Preview Surface baseline")
        for attr, (target, fallback) in _PREVIEW_INPUTS.items():
            if not _exists(cmds, shader, attr) or (
                not copy(attr, target) and _is_attribute_default(cmds, shader, attr, bindings[target].value)
            ):
                constant(target, fallback, "hdCycles default for an unauthored Preview Surface input")
        for attr, default in (("clearcoat", 0.0), ("emissiveColor", (0., 0., 0.)), ("useSpecularWorkflow", 0)):
            if _exists(cmds, shader, attr) and (_input_sources(cmds, shader, attr)
                                               or _get(cmds, shader, attr) != default):
                consumed.add(attr)
                notes.append(f"{shader}.{attr}: ignored by hdCycles Preview Surface")
        if _exists(cmds, shader, "specularColor"):
            consumed.add("specularColor")
            notes.append(f"{shader}.specularColor: kept today's white specular (ignored by hdCycles Preview Surface)")
        for attr, default in (("occlusion", 1.0), ("opacityThreshold", 0.0), ("displacement", 0.0)):
            if _exists(cmds, shader, attr) and (_source(cmds, f"{shader}.{attr}") or _get(cmds, shader, attr) != default):
                notes.append(f"{shader}.{attr}: no equivalent {_TARGETS[target_kind][0]} surface input")
                consumed.add(attr)
    elif kind == "StingrayPBS":
        for role, fallback, target in (
            ("color", "base_color", "baseColor"),
            ("normal", None, "normalCamera"),
            ("metallic", "metallic", "baseMetalness"),
            ("roughness", "roughness", "specularRoughness"),
            ("emissive", "emissive", "emissionColor"),
            ("opacity", "opacity", "geometryOpacity"),
        ):
            attr, use = f"TEX_{role}_map", f"use_{role}_map"
            enabled = not _exists(cmds, shader, use) or _get(cmds, shader, use)
            wired = _exists(cmds, shader, attr) and (
                _source(cmds, f"{shader}.{attr}") or any(
                    _source(cmds, f"{shader}.{child}") for child in _children(cmds, shader, attr)
                )
            )
            if enabled and wired:
                copy(attr, target, tangent=role == "normal", scalar=role in {"metallic", "roughness", "opacity"})
            elif fallback:
                copy(fallback, target)
            if wired and not enabled:
                consumed.add(attr)
                notes.append(f"{shader}.{attr}: disabled by {use}")
        if "emissionColor" in bindings:
            strength = _get(cmds, shader, "emissive_intensity") if _exists(cmds, shader, "emissive_intensity") else 1.0
            color = bindings["emissionColor"]
            active = color.source or any(color.components) or any(color.value)
            strength = max(0.0, strength) if standard_target else _emission_luminance(strength)
            constant("emissionLuminance", strength if active else 0.0, f"{shader} emissive intensity")
        if _exists(cmds, shader, "TEX_ao_map") and _source(cmds, f"{shader}.TEX_ao_map"):
            consumed.add("TEX_ao_map")
            source = _source(cmds, f"{shader}.TEX_ao_map")
            paths = sorted(_get(cmds, file_node, "fileTextureName")
                           for file_node in _upstream_files(cmds, _node(source)))
            notes.append(f"{shader}.TEX_ao_map from {', '.join(paths) or source}: "
                         f"recorded AO, {_TARGETS[target_kind][0]} has no AO input")
    else:
        for attr, target in (*STANDARD_TO_OPENPBR.items(), *((attr, attr) for attr in _STANDARD_DIRECT)):
            if attr in ("opacity", "emission"):
                continue
            copy(attr, target, tangent=attr == "normalCamera")
        copy("opacity", "geometryOpacity", scalar=True)
        if _exists(cmds, shader, "emission"):
            constant("emissionLuminance", _emission_luminance(_get(cmds, shader, "emission")), f"{shader}.emission")
            if _source(cmds, f"{shader}.emission"):
                notes.append(f"{shader}.emission: emissionLuminance uses evaluated strength")
            consumed.add("emission")
        if _exists(cmds, shader, "thinFilmThickness"):
            # Standard Surface uses nanometres. OpenPBR uses micrometres and a separate weight.
            thickness = _get(cmds, shader, "thinFilmThickness")
            constant("thinFilmThickness", thickness / 1000.0, f"{shader}.thinFilmThickness in micrometres")
            constant("thinFilmWeight", float(thickness > 0.0), f"{shader}.thinFilmThickness presence")
            if _source(cmds, f"{shader}.thinFilmThickness"):
                notes.append(f"{shader}.thinFilmThickness: used evaluated thickness")

    incoming = cmds.listConnections(shader, source=True, destination=False, plugs=True, connections=True) or []
    for dest, source in zip(incoming[::2], incoming[1::2]):
        attr = dest.split(".", 1)[1]
        parent = cmds.attributeQuery(attr, node=shader, listParent=True) if "[" not in attr and "." not in attr else None
        if attr not in consumed and (not parent or parent[0] not in consumed) and attr not in {
            "message", "hardwareShader", "hardwareColor",
        }:
            notes.append(f"{dest} from {source}: no conversion rule")
    if standard_target and kind not in LEGACY_DEFAULTS:
        opacity = bindings.get("geometryOpacity")
        if opacity and opacity.value is not None:
            bindings["geometryOpacity"] = replace(opacity, value=(_mean(opacity.value),) * 3)
        bindings = {_target_input(attr, target_kind): binding for attr, binding in bindings.items()}
        occupied = {_target_input(attr, target_kind) for attr in occupied}
    if target_kind == "openPBRSurface":
        coat = bindings["coatWeight"]
        if coat.source or any(coat.components) or "coatWeight" in occupied or coat.value > 0:
            notes.append(_ARNOLD_COAT_NOTE)
    return bindings, occupied, notes


def _scene_surfaces(cmds):
    surfaces = defaultdict(dict)
    names = defaultdict(list)
    for group in cmds.ls(type="shadingEngine") or []:
        source = _source(cmds, f"{group}.surfaceShader", skip_conversion=False)
        if not source or group in ("initialShadingGroup", "initialParticleSE"):
            continue
        shader = _node(source)
        members = cmds.sets(group, query=True) or []
        surfaces[shader][group] = (source, members)
        names[shader].append(("shading group", group))
        for member in members:
            node = _node(member)
            names[shader].append(("mesh", node))
            if cmds.nodeType(node) in ("mesh", "nurbsSurface", "subdiv"):
                parents = cmds.listRelatives(node, parent=True, fullPath=True) or []
                names[shader].extend(("mesh", parent) for parent in parents)
    return surfaces, {shader: sorted(set(aliases)) for shader, aliases in names.items()}


def _selected_materials(cmds, surfaces, materials):
    selection = cmds.ls(selection=True, long=True) or []
    selected = set(selection).intersection(materials)
    selected_nodes = {_node(item) for item in selection if "." not in item}
    selected_geometry = set(selected_nodes)
    shape_types = ("mesh", "nurbsSurface", "subdiv")
    for node in sorted(selected_nodes - materials):
        if cmds.nodeType(node) == "transform":
            selected_geometry.update(cmds.listRelatives(node, allDescendents=True, fullPath=True) or [])
    components = [item for item in selection if "." in item]
    selected_components = set(cmds.ls(components, long=True, flatten=True) or []) if components else set()
    component_shapes = {_node(item) for item in selected_components}
    selected_parents = set()
    component_parents = set()
    for nodes, parents in ((selected_nodes - materials, selected_parents), (component_shapes, component_parents)):
        for node in nodes:
            if cmds.nodeType(node) in shape_types:
                parents.update(cmds.listRelatives(node, parent=True, fullPath=True) or [])
    whole_members = selected_geometry | selected_parents | component_parents | component_shapes
    for shader, groups in surfaces.items():
        for group, (_, members) in groups.items():
            if group in selected_nodes:
                selected.add(shader)
                break
            for member in members:
                paths = cmds.ls(_node(member), long=True) or []
                if selected_geometry.intersection(paths) or (
                    "." not in member and whole_members.intersection(paths)
                ) or (
                    component_shapes.intersection(paths)
                    and ("." not in member or selected_components.intersection(
                        cmds.ls(member, long=True, flatten=True) or []
                    ))
                ):
                    selected.add(shader)
                    break
    return selected


def _file_path(cmds, file_node):
    raw = _get(cmds, file_node, "fileTextureName")
    if not raw:
        return None
    path = Path(os.path.expanduser(os.path.expandvars(raw)))
    if not path.is_absolute():
        path = Path(cmds.workspace(expandName=str(path)))
    return path.resolve()


def _loose_images(cmds, folder, report):
    paths = {}
    folders = set()
    for file_node in cmds.ls(type="file") or []:
        path = _file_path(cmds, file_node)
        if path:
            paths[file_node] = path
            folders.add(path.parent)
    scene = cmds.file(query=True, sceneName=True)
    if scene:
        folders.add(Path(scene).resolve().parent)
    if folder:
        folders.add(Path(os.path.expandvars(folder)).expanduser().resolve())

    images = []
    for directory in sorted(folders):
        try:
            images.extend(path.resolve() for path in directory.iterdir()
                          if not path.name.startswith(".")
                          and path.suffix.casefold() in _IMAGE_EXTENSIONS | _CACHE_EXTENSIONS and path.is_file())
            report["searched_folders"].append(str(directory))
        except OSError as exc:
            report["notes"].append(f"Could not search {directory} ({exc})")
    if not folders:
        report["notes"].append("No texture folders found. Save the scene or choose an extra texture folder.")
    return paths, images


def _set(cmds, plug, value):
    if isinstance(value, (tuple, list)):
        cmds.setAttr(plug, *value, type=cmds.getAttr(plug, type=True))
    else:
        cmds.setAttr(plug, value)


def _set_space(cmds, node, space):
    if _exists(cmds, node, "ignoreColorSpaceFileRules"):
        cmds.setAttr(f"{node}.ignoreColorSpaceFileRules", True)
    choices = cmds.colorManagementPrefs(query=True, inputSpaceNames=True) or []
    names = {
        "sRGB": ("sRGB", "sRGB - Texture", "Utility - sRGB - Texture"),
        "Raw": ("Raw", "Utility - Raw", "Non-Color"),
        "linear": ("scene-linear Rec.709-sRGB", "Linear Rec.709 (sRGB)", "Utility - Linear - sRGB",
                   "Linear sRGB", "Scene-linear", "scene_linear", "ACEScg", "ACES - ACEScg",
                   "Raw", "Utility - Raw", "Non-Color"),
    }
    available = {name.casefold(): name for name in choices}
    preferred = next((available[name.casefold()] for name in names[space] if name.casefold() in available),
                     "Raw" if space == "linear" else space)
    cmds.setAttr(f"{node}.colorSpace", preferred, type="string")


def _is_raw(cmds, node):
    current = (_get(cmds, node, "colorSpace") or "").casefold()
    return "raw" in current or "non-color" in current


def _make_node(cmds, created, kind, name):
    node = cmds.createNode(kind, name=name, skipSelect=True)
    created.append(node)
    return node


def _new_file(cmds, created, path, name, space, *, udim=False):
    file_node = cmds.shadingNode("file", asTexture=True, isColorManaged=True, name=f"{name}_file")
    created.append(file_node)
    place = _make_node(cmds, created, "place2dTexture", f"{name}_place2d")
    for attr in ("coverage", "translateFrame", "rotateFrame", "mirrorU", "mirrorV", "stagger",
                 "wrapU", "wrapV", "repeatUV", "offset", "rotateUV", "noiseUV", "vertexUvOne",
                 "vertexUvTwo", "vertexUvThree", "vertexCameraOne"):
        cmds.connectAttr(f"{place}.{attr}", f"{file_node}.{attr}")
    cmds.connectAttr(f"{place}.outUV", f"{file_node}.uvCoord")
    cmds.connectAttr(f"{place}.outUvFilterSize", f"{file_node}.uvFilterSize")
    if udim:
        cmds.setAttr(f"{file_node}.uvTilingMode", 3)
    cmds.setAttr(f"{file_node}.fileTextureName", path, type="string")
    _set_space(cmds, file_node, space)
    return file_node


def _tangent_normal(cmds, created, source, name):
    bump = _make_node(cmds, created, "bump2d", f"{name}_normal")
    cmds.setAttr(f"{bump}.bumpInterp", 1)
    if cmds.nodeType(_node(source)) == "file":
        source = f"{_node(source)}.outAlpha"
    elif cmds.getAttr(source, type=True) in ("float3", "double3"):
        source = f"{_node(source)}.{_children(cmds, _node(source), source.split('.', 1)[1])[0]}"
    cmds.connectAttr(source, f"{bump}.bumpValue")
    return f"{bump}.outNormal"


def _scalar_network(cmds, created, source, name, operations):
    for operation in operations:
        kind, input_attr = _SCALAR_NODES[operation]
        node = _make_node(cmds, created, kind, f"{name}_{operation}")
        cmds.addAttr(node, longName=_SCALAR_TAG, dataType="string")
        cmds.setAttr(f"{node}.{_SCALAR_TAG}", operation, type="string")
        cmds.connectAttr(source, f"{node}.{input_attr}")
        if operation == "mean":
            cmds.setAttr(f"{node}.operation", 1)  # Dot product against uniform weights.
            _set(cmds, f"{node}.input2", (1.0 / 3.0,) * 3)
        source = f"{node}.outputX"
    return source


def scalar_texture_source(cmds, source: str, *, translator=None) -> tuple[str, str, tuple[str, ...]] | None:
    """Find the original input behind the converter's scalar nodes for Cycles graph authoring."""
    operations = []
    node_type = translator.node_type if translator else cmds.nodeType
    while source and source.endswith(".outputX"):
        node = _node(source)
        if not _exists(cmds, node, _SCALAR_TAG):
            break
        operation = _get(cmds, node, _SCALAR_TAG)
        if operation not in _SCALAR_NODES:
            break
        kind, attr = _SCALAR_NODES[operation]
        if node_type(node) != kind:
            break
        operations.append(operation)
        original = node, attr
        plug = f"{node}.{attr}"
        source = translator.incoming(node).get(plug) if translator else _source(cmds, plug)
    if operations and source:
        return (*original, tuple(reversed(operations)))
    return None


def _attach(cmds, created, shader, old, target, binding, notes, data_copies):
    dest = f"{shader}.{target}"
    name = f"{shader}_{target}"

    def prepare(source):
        if binding.space != "Raw":
            return source
        node, attr = source.split(".", 1)
        if node not in data_copies:
            if not any(not _is_raw(cmds, file) for file in _upstream_files(cmds, node)):
                return source
            kind = cmds.nodeType(node)
            # Not returnRootsOnly: Maya returns nothing for a DG node such as a file texture then.
            copy = cmds.duplicate(node, inputConnections=True, name=f"{name}_{kind}")[0]
            created.append(copy)
            data_copies[node] = copy
            if kind == "file":
                # The original shader retains its wiring for undo and reuse.
                _set_space(cmds, copy, "Raw")
                notes.append(f"{target}: used a Raw copy of {node}")
            else:
                incoming = cmds.listConnections(node, source=True, destination=False, plugs=True,
                                                connections=True) or []
                for dest, src in zip(incoming[::2], incoming[1::2]):
                    if cmds.getAttr(src, type=True) != "message":
                        prepared = prepare(src)
                        if prepared != src:
                            cmds.connectAttr(prepared, f"{copy}.{dest.split('.', 1)[1]}", force=True)
        return f"{data_copies[node]}.{attr}"

    def connect_opacity(source, node, attr):
        if cmds.getAttr(source, type=True) in ("float3", "double3"):
            cmds.connectAttr(source, f"{node}.{attr}")
            return {"connection": source}
        connections = dict.fromkeys(_children(cmds, node, attr), source)
        for child in connections:
            cmds.connectAttr(source, f"{node}.{child}")
        return {"connections": connections}

    if binding.invert_color and (binding.source or any(binding.components)):
        reverse = _make_node(cmds, created, "reverse", f"{name}_invert")
        if binding.source:
            connect_opacity(prepare(binding.source), reverse, "input")
        else:
            _set(cmds, f"{reverse}.input", tuple(1.0 - channel for channel in binding.value))
            for child, source in zip(_children(cmds, reverse, "input"), binding.components, strict=True):
                if source:
                    cmds.connectAttr(prepare(source), f"{reverse}.{child}")
        source = f"{reverse}.output"
        cmds.connectAttr(source, dest)
        return {"connection": source}
    if binding.source:
        source = prepare(binding.source)
        if binding.tangent:
            kind = cmds.nodeType(_node(source))
            if kind == "file" or (binding.origin != f"{old}.normalCamera" and kind not in ("bump2d", "aiNormalMap")):
                source = _tangent_normal(cmds, created, source, name)
                notes.append(f"{target}: assumed OpenGL tangent normal")
        if binding.operations:
            source = _scalar_network(cmds, created, source, name, binding.operations)
        if target == "opacity":
            return connect_opacity(source, shader, target)
        cmds.connectAttr(source, dest)
        return {"connection": source}
    if binding.value is not None:
        _set(cmds, dest, binding.value)
    if any(binding.components):
        inputs = _children(cmds, shader, target)
        if len(inputs) != len(binding.components) or binding.tangent:
            notes.append(f"{binding.origin}: component connections have no equivalent on {target}")
        else:
            connections = {}
            for child, source in zip(inputs, binding.components):
                if source:
                    source = prepare(source)
                    cmds.connectAttr(source, f"{shader}.{child}")
                    connections[child] = source
            return {"connections": connections}
    return {"value": binding.value}


def _texture_record(cmds, binding, target):
    nodes = sorted({node for source in (binding.source, *binding.components) if source
                    for node in _upstream_files(cmds, _node(source))})
    return [dict(path=_get(cmds, node, "fileTextureName"), target=target, rule=f"existing {binding.origin}",
                 status="preserved", role="", reason="") for node in nodes]


def _convert_one(cmds, old, groups, bindings, loose, entry, target_kind):
    created, rewired, data_copies = [], [], {}
    notes = entry["notes"]
    try:
        label, suffix = _TARGETS[target_kind]
        shader = cmds.shadingNode(target_kind, asShader=True, name=f"{old}_{suffix}")
        created.append(shader)
        loose_inputs = {match["target"]: match for match in loose if match["status"] == "matched"}
        for target in sorted(set(bindings) | set(loose_inputs)):
            binding = bindings.get(target)
            match = loose_inputs.get(target)
            if not _exists(cmds, shader, target):
                notes.append(f"{target}: unavailable on this version of {label}")
                if match:
                    match.update(status="skipped", reason=f"{label} input unavailable")
                continue
            if match:
                role = match["role"]
                space = LOOSE_INPUTS[role][1]
                if space == "sRGB" and Path(match["path"]).suffix.casefold() in (".exr", ".hdr"):
                    space = "linear"
                file_node = _new_file(cmds, created, match["path"], f"{shader}_{target}", space,
                                      udim=bool(match.get("udim_tiles")))
                match["colorSpace"] = _get(cmds, file_node, "colorSpace")
                output = "outColor" if target in _COLOR_INPUTS else "outColorR"
                if role == "opacity":
                    import cycles_textures

                    tiles = tuple(match.get("udim_tiles") or ())
                    alpha_path = cycles_textures.udim_template(match["path"], 3) if tiles else match["path"]
                    if cycles_textures.file_has_alpha(cmds, file_node, alpha_path, tiles=tiles):
                        output = "outAlpha"
                binding = Binding(match["path"], source=f"{file_node}.{output}", space=space,
                                  operations=("invert",) if role == "gloss" else (), tangent=role == "normal")
                if role == "normal":
                    match["normal_convention"] = "OpenGL"
            result = _attach(cmds, created, shader, old, target, binding, notes, data_copies)
            entry["inputs"][target] = dict(source=binding.origin, **result)
            if binding.operations or (binding.invert_color and "value" not in result):
                entry["inputs"][target]["operations"] = list(binding.operations or ("invert",))
            if not match:
                entry["textures"].extend(_texture_record(cmds, binding, target))

        emission_match = loose_inputs.get("emissionColor")
        emission_attr = _target_input("emissionLuminance", target_kind)
        emission_weight = bindings.get(emission_attr)
        if emission_match and emission_match["status"] == "matched" and not (emission_weight and emission_weight.value):
            cmds.setAttr(f"{shader}.{emission_attr}", 1.0)
            entry["inputs"][emission_attr] = dict(source="enabled by loose emissionColor", value=1.0)

        for group, (source, _) in groups.items():
            dest = f"{group}.surfaceShader"
            if _source(cmds, dest, skip_conversion=False) != source:
                raise RuntimeError(f"{dest} changed during conversion")
            cmds.connectAttr(f"{shader}.outColor", dest, force=True)
            rewired.append((dest, source))
    except (RuntimeError, TypeError, ValueError) as exc:
        for dest, source in reversed(rewired):
            cmds.connectAttr(source, dest, force=True)
        if created:
            cmds.delete(created)
        for match in loose:
            if match["status"] == "matched":
                match.update(status="skipped", reason="material conversion was rolled back")
        entry.update(status="failed", reason=str(exc), inputs={})
    else:
        entry.update(status="converted", new_shader=shader)


def print_report(report: dict) -> None:
    """Print a conversion report in Maya's Script Editor or batch output."""
    prefix = f"[Moldavite {_TARGETS[report.get('target', 'openPBRSurface')][0]}]"
    print(f'{prefix} Converted {report["converted"]} material(s), scope {report["scope"]}')
    for folder in report["searched_folders"]:
        print(f"{prefix} Searched {folder}")
    for note in report["notes"]:
        print(f"{prefix} {note}")
    for material in report["materials"]:
        name, status = material["material"], material["status"]
        detail = material.get("new_shader") or material.get("reason")
        print(f"{prefix} {name} ({material['type']}) {status}: {detail}")
        for target, binding in material["inputs"].items():
            value = binding.get("connection", binding.get("connections", binding.get("value")))
            operation = f" [{', '.join(binding['operations'])}]" if "operations" in binding else ""
            print(f"{prefix}   {binding['source']} -> {target} = {value}{operation}")
        for texture in material["textures"]:
            reason = texture.get("reason") or texture.get("normal_convention") or ""
            target = texture["target"] or texture["role"]
            tiles = texture.get("udim_tiles")
            udim = f" UDIM tiles {', '.join(map(str, tiles))} (uvTilingMode 3)" if tiles else ""
            space = f" [{texture['colorSpace']}]" if "colorSpace" in texture else ""
            print(f"{prefix}   {texture['status']} {texture['path']} -> {target} ({texture['rule']}){udim}{space} {reason}")
        for note in material["notes"]:
            print(f"{prefix}   {note}")
    for issue in report["unmatched_textures"]:
        names = issue.get("materials") or ([issue["material"]] if "material" in issue else [])
        names = [*names, *issue.get("prefixes", ())]
        detail = f" ({', '.join(names)})" if names else ""
        print(f"{prefix}   {issue['path']} ({issue['role']}): {issue['reason']}{detail}")


def convert_legacy_materials(
    target: str = "standardSurface",
    scope: str = "selection",
    *,
    match_loose: bool = False,
    extra_texture_folder: str | Path | None = None,
    include_standard: bool = False,
    cmds=None,
    print_lines: bool = True,
) -> dict:
    """Convert the selected or all surface assignments in one Maya undo chunk.

    Selection accepts material and shading group nodes, transforms, shapes and faces.
    Standard Surface inputs can be included when converting to OpenPBR.
    Supply a Maya cmds-compatible object for tests. The returned report contains per-material
    inputs, textures, notes and status, as well as searched folders and unmatched files.
    """
    if target not in _TARGETS:
        raise ValueError("target must be 'standardSurface' or 'openPBRSurface'")
    if scope not in ("selection", "all"):
        raise ValueError("scope must be 'selection' or 'all'")
    if cmds is None:
        from maya import cmds

    report = dict(target=target, scope=scope, converted=0, materials=[], searched_folders=[],
                  unmatched_textures=[], notes=[])
    surfaces, aliases = _scene_surfaces(cmds)
    materials = (set(cmds.ls(materials=True) or []) | surfaces.keys()) - {"lambert1", "particleCloud1"}
    names = sorted(_selected_materials(cmds, surfaces, materials) if scope == "selection" else materials)
    if not names:
        report["notes"].append("No materials found in the requested scope")
    plans, occupied = {}, {}
    for shader in names:
        kind = cmds.nodeType(shader)
        groups = surfaces.get(shader, {})
        entry = dict(material=shader, type=kind, shading_groups=sorted(groups), status="skipped",
                     inputs={}, textures=[], notes=[])
        report["materials"].append(entry)
        if kind in STANDARD_TYPES and target == "standardSurface":
            entry["reason"] = "already Standard Surface"
        elif kind in STANDARD_TYPES and not include_standard:
            entry["reason"] = "Standard Surface conversion is disabled"
        elif kind == "openPBRSurface":
            entry["reason"] = "already OpenPBR"
        elif kind not in LEGACY_TYPES | STANDARD_TYPES:
            entry["reason"] = "unsupported shader type"
        elif not groups:
            entry["reason"] = "no surface shading group assignment"
        elif cmds.referenceQuery(shader, isNodeReferenced=True):
            entry["reason"] = "referenced shader"
        else:
            try:
                if kind == "usdPreviewSurface" and (reason := _preview_incompatibility(cmds, shader)):
                    entry["reason"] = reason
                    continue
                bindings, occupied[shader], notes = _plan(cmds, shader, kind, target)
            except (RuntimeError, TypeError, ValueError) as exc:
                entry.update(status="failed", reason=str(exc))
                continue
            entry["notes"].extend(notes)
            plans[shader] = (bindings, entry)

    matches = {}
    if match_loose and plans:
        paths, images = _loose_images(cmds, extra_texture_folder, report)
        owners = defaultdict(set)
        cache = {}
        for shader in surfaces:
            for file in _upstream_files(cmds, shader, cache=cache):
                if file in paths:
                    owners[paths[file]].add(shader)
            if shader in plans:
                color = plans[shader][0].get("baseColor")
                if color and color.source:
                    for file in sorted(_upstream_files(cmds, _node(color.source), cache=cache)):
                        path = paths.get(file)
                        info = classify_texture(path) if path else None
                        if info and info.role == "base colour" and info.prefix[0] != "indexed":
                            aliases[shader].append(("existing base colour", "_".join(info.prefix)))
        matches, report["unmatched_textures"] = match_loose_textures(
            aliases, images, occupied=occupied, existing_owners=owners, target_kind=target,
        )
        for shader in matches.keys() - plans.keys():
            for match in matches[shader]:
                if match["status"] == "matched":
                    report["unmatched_textures"].append(dict(path=match["path"], role=match["role"], material=shader,
                                                              reason="matching material is outside the conversion"))
    if plans:
        selection = cmds.ls(selection=True, long=True) or []
        cmds.undoInfo(openChunk=True, chunkName=f"Moldavite Convert to {_TARGETS[target][0]}")
        try:
            for shader, (bindings, entry) in plans.items():
                loose = matches.get(shader, [])
                entry["textures"].extend(loose)
                _convert_one(cmds, shader, surfaces[shader], bindings, loose, entry, target)
        finally:
            try:
                if selection != (cmds.ls(selection=True, long=True) or []):
                    if selection:
                        cmds.select(selection, replace=True, noExpand=True)
                    else:
                        cmds.select(clear=True)
            finally:
                cmds.undoInfo(closeChunk=True)
    report["converted"] = sum(entry["status"] == "converted" for entry in report["materials"])
    if print_lines:
        print_report(report)
    return report


def convert_to_openpbr(
    scope: str = "selection",
    *,
    match_loose: bool = False,
    extra_texture_folder: str | Path | None = None,
    include_standard: bool = False,
    cmds=None,
    print_lines: bool = True,
) -> dict:
    """Convert to OpenPBR with the original scripting signature."""
    return convert_legacy_materials("openPBRSurface", scope, match_loose=match_loose,
                                    extra_texture_folder=extra_texture_folder, include_standard=include_standard,
                                    cmds=cmds, print_lines=print_lines)


def show_options(*_args, default_target="standardSurface"):
    """Open the Maya options dialog for the converter."""
    from maya import cmds

    name = "convertLegacyMaterialsWindow"
    if cmds.window(name, exists=True):
        cmds.deleteUI(name, window=True)
    window = cmds.window(name, title="Convert Legacy Materials", sizeable=False)
    cmds.columnLayout(adjustableColumn=True, rowSpacing=8)

    def selected_target():
        return tuple(_TARGETS)[cmds.radioButtonGrp(target, query=True, select=True) - 1]

    def target_changed(*_):
        cmds.checkBox(standard, edit=True, enable=selected_target() == "openPBRSurface")

    target = cmds.radioButtonGrp(label="Target", numberOfRadioButtons=2, labelArray2=("Standard Surface", "OpenPBR"),
                                select=1 if default_target == "standardSurface" else 2, changeCommand=target_changed)
    scope = cmds.radioButtonGrp(label="Materials", numberOfRadioButtons=2, labelArray2=("Selection", "All"),
                               select=1 if cmds.ls(selection=True) else 2)
    loose = cmds.checkBox(label="Match loose textures", value=True)
    standard = cmds.checkBox(label="Include Standard Surface and Arnold Standard Surface", value=False,
                             enable=default_target == "openPBRSurface")

    def browse(*_):
        directories = cmds.fileDialog2(fileMode=3, dialogStyle=2, caption="Choose Texture Folder")
        if directories:
            cmds.textFieldButtonGrp(folder, edit=True, text=directories[0])

    folder = cmds.textFieldButtonGrp(label="Extra texture folder", buttonLabel="Browse", buttonCommand=browse)

    def convert(*_):
        report = convert_legacy_materials(
            selected_target(),
            "selection" if cmds.radioButtonGrp(scope, query=True, select=True) == 1 else "all",
            match_loose=cmds.checkBox(loose, query=True, value=True),
            extra_texture_folder=cmds.textFieldButtonGrp(folder, query=True, text=True).strip() or None,
            include_standard=cmds.checkBox(standard, query=True, value=True),
        )
        cmds.deleteUI(window, window=True)
        cmds.inViewMessage(amg=f"Converted <hl>{report['converted']}</hl> material(s). See the Script Editor.",
                           pos="midCenterTop", fade=True)

    cmds.button(label="Convert", command=convert)
    cmds.showWindow(window)
    return window
