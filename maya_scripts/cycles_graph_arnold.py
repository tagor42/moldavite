"""Native Cycles graphs for MtoA utility, texture and geometry-query nodes.

cycles_graph imports this module at its end so these handlers join cycles_graph.HANDLERS.
Each handler reads MtoA's Maya attributes (accepting both camelCase Maya names and Arnold's
snake_case parameter names) and builds native Cycles shader graphs. Approximations and
omitted Arnold parameters attach diagnostics via Output.notes so cycles_materials reports them.

Translated nodes:
- aiImage: image texture with filename, <UDIM>, colour space, UV set, uvcoords, sscale/tscale,
  soffset/toffset, sflip/tflip, swapSt, swrap/twrap, multiply/offset, singleChannel, missing colour.
- aiRampRgb / aiRampFloat: ramp types (u, v, diagonal, radial, circular, box, custom), positions,
  per-stop interpolation (none, linear, smooth, spline), offset/offsetScale, wrap, uvset.
- aiTriplanar: 3-axis triplanar projection with input/inputY/inputZ, inputPerAxis, scale/rotate/offset,
  coordSpace (object, world, Pref), normalType (shading, geometric, Nref), blend, flipOnOppositeDirection;
  warns on cell/cellRotate/cellBlend.
- aiUserDataColor / aiUserDataFloat / aiUserDataInt / aiUserDataString: cycles:attribute reading the
  primvar of the same name (warns on non-zero default when attribute is set, and on string data).
- aiFacingRatio: cycles:layer_weight (Facing) with linear, Schlick bias/gain, and invert.
- aiAmbientOcclusion: cycles:ambient_occlusion with samples, farClip, invertNormals, selfOnly, normal,
  black/white; warns on spread, nearClip, falloff, traceSet.
- aiRoundCorners: cycles:bevel with samples, radius, normal; warns on traceSet.
- aiCurvature: AO-based convex/concave/both approximation with radius, threshold, bias, multiply; warns.
- aiWireframe: cycles:wireframe with lineWidth, rasterSpace, fillColor, lineColor; warns on non-triangle edgeType.
"""

from __future__ import annotations

import math
import re
from dataclasses import replace
from pathlib import Path

import cycles_graph as graph
import cycles_graph_utility as util
from cycles_graph import DATA, LINEAR, OCIO_DEFAULT, SRGB, Output, _vector_math, math_node, mix, node, register

_AI_WRAP_BY_INDEX = {0: "periodic", 1: "black", 2: "clamp", 3: "mirror", 4: "file"}
_AI_FILTER_BY_INDEX = {0: "closest", 1: "bilinear", 2: "bicubic", 3: "smart_bicubic"}
_AI_RAMP_TYPE_BY_INDEX = {
    0: "custom", 1: "u", 2: "v", 3: "diagonal", 4: "radial", 5: "circular", 6: "box",
    7: "time", 8: "3d_linear", 9: "3d_spherical", 10: "3d_cylindrical",
}
_AI_RAMP_WRAP_BY_INDEX = {0: "clamp", 1: "periodic", 2: "mirror", 3: "black"}
_AI_COORD_SPACE_BY_INDEX = {0: "world", 1: "object", 2: "pref"}
_AI_NORMAL_TYPE_BY_INDEX = {0: "shading", 1: "geometric", 2: "nref"}
_AI_CURVATURE_OUTPUT_BY_INDEX = {0: "convex", 1: "concave", 2: "both"}
_AI_WIREFRAME_EDGE_BY_INDEX = {0: "triangles", 1: "polygons", 2: "patches"}
_TOKEN_RE = re.compile(r"<([^>]+)>")
_LINEAR_EXTS = (".exr", ".hdr", ".tx")


def _enum(r: util.Inputs, attr: str, default_index: int, by_index: dict[int, str], default_name: str) -> str:
    """Read an MtoA enum attribute by Maya enum label when present, else by Arnold index or string."""
    if not r.exists(attr) and not r.wire(attr):
        return default_name
    raw_val = r.setting(attr, None)
    if raw_val is None:
        return default_name
    if isinstance(raw_val, str):
        cleaned = raw_val.strip().lower().replace(" ", "_")
        return cleaned or default_name
    try:
        name = r.enum_name(attr, int(raw_val))
        if name:
            return name.strip().lower().replace(" ", "_")
    except util.Decline:
        pass
    try:
        return by_index.get(int(raw_val), default_name)
    except (TypeError, ValueError):
        return default_name


def _uv_source(translator, name: str, uvset: str) -> Output:
    """Default UV coordinate, or cycles:uvmap for a non-default Maya UV set."""
    uvset = (uvset or "").strip()
    if not uvset or uvset in ("map1", "st"):
        return translator.uv
    return Output(node(f"{re.sub(r'[^A-Za-z0-9_]', '_', name)}_UVSet", "uvmap", attribute=uvset), "UV", "vector")


def _wrap_axis(prefix: str, axis: str, coord: Output, mode: str, *, tiled: bool) -> tuple[Output, Output | None]:
    """Apply an Arnold image wrap mode (periodic, black, clamp, mirror, file) to one UV axis."""
    if tiled:
        return coord, None
    if mode in ("periodic", "file"):
        return coord, None
    if mode == "clamp":
        clamped = Output(node(f"{prefix}Clamp{axis}", "math", math_type="add", use_clamp=True,
                              value1=coord, value2=0.), "value", "float")
        return clamped, None
    if mode == "mirror":
        odd = graph._odd_tile(f"{prefix}{axis}", coord)
        frac = Output(node(f"{prefix}Frac{axis}", "math", math_type="fraction", value1=coord), "value", "float")
        flipped = util.one_minus(f"{prefix}Flip{axis}", frac)
        return util.lerp(f"{prefix}Mir{axis}", odd, frac, flipped), None
    if mode == "black":
        below = math_node(f"{prefix}Below{axis}", "less_than", coord, 0.)
        above = math_node(f"{prefix}Above{axis}", "greater_than", coord, 1.)
        outside = math_node(f"{prefix}Outside{axis}", "maximum", below, above)
        return coord, outside
    return coord, None


def _read_missing_rgba(r: util.Inputs) -> tuple[tuple[float, float, float], float]:
    attr = r.pick("missingTextureColor", "missing_texture_color")
    alpha_attr = r.pick("missingTextureColorA", "missing_texture_color_a")
    color = r.raw(attr, (0., 0., 0.))
    if isinstance(color, tuple) and len(color) >= 4:
        return tuple(float(c) for c in color[:3]), float(color[3])
    rgb = tuple(float(c) for c in color[:3]) if isinstance(color, tuple) else (0., 0., 0.)
    alpha = float(r.raw(alpha_attr, 0.)) if r.exists(alpha_attr) else 0.
    return rgb, alpha


def _ai_image_missing(name: str, reason: str, rgb: tuple[float, float, float], alpha: float, notes: list):
    note = ((f"{name}.filename", None, f"{reason}. Cycles uses missingTextureColor"), *notes)
    color_out = Output(node("AiImageMissingColor", "color", value=rgb), "color", "color", notes=note)
    alpha_out = Output(node("AiImageMissingAlpha", "value", value=alpha), "value", "float", notes=note)
    return color_out, alpha_out, node("AiImageMissingSep", "separate_color", color=color_out), False


def _build_ai_image(translator, name: str, is_data: bool):
    r = util.Inputs(translator, name, is_data)
    notes: list[tuple[str, str | None, str]] = []

    raw = str(r.setting("filename", "") or "").strip()
    missing_rgb, missing_alpha = _read_missing_rgba(r)
    if not raw:
        return _ai_image_missing(name, "no image (filename is empty)", missing_rgb, missing_alpha, notes)

    # Normalize <udim> -> <UDIM> and warn on other Arnold filename tokens Cycles cannot expand.
    normalized = re.sub(r"<udim>", "<UDIM>", raw, flags=re.IGNORECASE)
    unknown_tokens = [token for token in _TOKEN_RE.findall(normalized) if token != "UDIM"]
    if unknown_tokens:
        for token in sorted(set(unknown_tokens)):
            notes.append((f"{name}.filename", None,
                          f"Cycles does not expand Arnold filename token <{token}>"))
        return _ai_image_missing(name, "unsupported Arnold filename token", missing_rgb, missing_alpha, notes)

    path = translator.resolver._resolve_source(name, normalized)
    if not path:
        return _ai_image_missing(name, "no image or UDIM tiles at this path", missing_rgb, missing_alpha, notes)

    tiles = translator.udim_tiles(path) if "<UDIM>" in path else ()
    tiled = bool(tiles)

    # Color space & alpha handling matching cycles_graph.Translator._file_settings.
    cs_attr = r.pick("colorSpace", "color_space")
    color_space = str(r.setting(cs_attr, "auto") or "").strip()
    if color_space.lower() == "auto":
        color_space = ""
    space_key = color_space.lower()
    ocio_active = translator.ocio_active()
    auto_srgb = Path(path).suffix.lower() not in _LINEAR_EXTS

    rendering_space_mismatch = None
    if ocio_active:
        gamma = None
        acescct_decode = False
        matrix = None
        supported = True
        if graph._FILE_COLOR_SPACES.get(space_key) == DATA:
            space = DATA
        elif color_space:
            space = color_space
        else:
            space = OCIO_DEFAULT if (auto_srgb and not is_data) else (DATA if is_data else LINEAR)
    else:
        space = graph._FILE_COLOR_SPACES.get(space_key)
        gamma = graph._FILE_GAMMA.get(space_key)
        acescct_decode = space_key == "acescct"
        matrix = graph._TO_REC709.get(space_key)
        supported = graph.file_space_supported(space_key)
        if not supported:
            notes.append((f"{name}.{cs_attr}", None,
                          f"Cycles uses its fallback image read for unsupported {name}.{cs_attr}={color_space!r}"))
        if space != DATA:
            rendering_space = translator.rendering_space()
            if rendering_space and rendering_space.lower() not in graph._REC709_RENDERING_SPACES:
                rendering_space_mismatch = rendering_space
                matrix = None
        if space is None:
            space = LINEAR if gamma or space_key in graph._TO_REC709 else (
                SRGB if (auto_srgb and not is_data) else (DATA if is_data else LINEAR))

    alpha_class_fn = getattr(translator.resolver, "image_alpha_class", None)
    has_alpha = (alpha_class_fn(path, tiles=tiles) == "alpha") if alpha_class_fn is not None else False

    ignore_alpha = False
    straight_alpha = False
    tga_suffixes = getattr(translator.resolver, "TGA_SUFFIXES", (".tga", ".targa"))
    if Path(path).suffix.lower() in tga_suffixes:
        modes = {tile: translator.resolver._tga_alpha(path.replace("<UDIM>", str(tile))) for tile in tiles or (None,)}
        ignore_alpha = graph._alpha_selection(modes, "ignore")
        if has_alpha:
            straight_alpha = graph._alpha_selection(modes, "straight")
    elif has_alpha:
        modes = {tile: translator.resolver._has_straight_alpha(path.replace("<UDIM>", str(tile)))
                 for tile in tiles or (None,)}
        straight_alpha = graph._alpha_selection(modes, True)

    watch_source = gamma is not None or bool(straight_alpha)
    revisions: list = []
    image_path = path
    if gamma:
        prepared = translator.resolver._prepare_gamma(path, tiles, gamma, straight_alpha, revisions=revisions)
        if prepared:
            image_path, gamma, straight_alpha = prepared, None, False
            space = DATA
    if straight_alpha:
        prepared = translator.resolver._prepare_associated(path, tiles, straight_alpha, revisions=revisions)
        if prepared:
            image_path, straight_alpha = prepared, False
    texture_source = (graph.TextureSource(path, tuple(revisions) or graph.texture_revisions(path, tiles))
                      if watch_source else None)

    has_alpha = has_alpha or bool(ignore_alpha)
    if ocio_active:
        data_read = False
        srgb_decode = False
        separate_alpha = False
    else:
        data_read = bool(straight_alpha) or (supported and (
            has_alpha or gamma is not None or acescct_decode or matrix is not None))
        srgb_decode = data_read and space == SRGB
        separate_alpha = has_alpha and not data_read
    read_space = DATA if data_read else space

    # UV source: uvcoords if connected, else uvset (or default UV).
    uvset = str(r.setting(r.pick("uvset", "uvSet"), "") or "").strip()
    uv_wire = r.wire("uvcoords")
    if uv_wire:
        uv_sig = r._signal("uvcoords", uv_wire)
        uv = uv_sig if isinstance(uv_sig, Output) else _uv_source(translator, name, uvset)
    else:
        uv = _uv_source(translator, name, uvset)

    sscale = float(r.setting("sscale", 1.))
    tscale = float(r.setting("tscale", 1.))
    soffset = float(r.setting("soffset", 0.))
    toffset = float(r.setting("toffset", 0.))
    sflip = bool(r.setting("sflip", False))
    tflip = bool(r.setting("tflip", False))
    swap_st = bool(r.setting(r.pick("swapSt", "swap_st"), False))
    swrap = _enum(r, "swrap", 0, _AI_WRAP_BY_INDEX, "periodic")
    twrap = _enum(r, "twrap", 0, _AI_WRAP_BY_INDEX, "periodic")

    filt = _enum(r, "filter", 3, _AI_FILTER_BY_INDEX, "smart_bicubic")
    mipmap_bias = int(r.setting(r.pick("mipmapBias", "mipmap_bias"), 0))
    if mipmap_bias != 0:
        notes.append((f"{name}.mipmapBias", None, "Cycles image_texture ignores mipmap_bias"))

    prefix = r.tag("AiImg")
    outside = None
    vector = uv
    tile_uv = uv

    needs_uv_split = (swap_st or sflip or tflip
                      or swrap not in ("periodic", "file") or twrap not in ("periodic", "file"))
    has_scale_offset = (abs(sscale - 1.) > 1e-6 or abs(tscale - 1.) > 1e-6
                        or abs(soffset) > 1e-6 or abs(toffset) > 1e-6)

    # Arnold image UV transform order (arnold_image.glsl / ai_texture.h):
    # offset first -> swap_st -> sflip/tflip (1 - coord) -> sscale/tscale -> wrap.
    if needs_uv_split:
        xy = node(f"{prefix}UVSplit", "separate_xyz", vector=vector)
        s = Output(xy, "x", "float")
        t = Output(xy, "y", "float")
        if abs(soffset) > 1e-6:
            s = math_node(f"{prefix}SOff", "add", s, soffset)
        if abs(toffset) > 1e-6:
            t = math_node(f"{prefix}TOff", "add", t, toffset)
        if swap_st:
            s, t = t, s
        if sflip:
            s = math_node(f"{prefix}SFlip", "subtract", 1., s)
        if tflip:
            t = math_node(f"{prefix}TFlip", "subtract", 1., t)
        if abs(sscale - 1.) > 1e-6:
            s = math_node(f"{prefix}SScale", "multiply", s, sscale)
        if abs(tscale - 1.) > 1e-6:
            t = math_node(f"{prefix}TScale", "multiply", t, tscale)
        s, out_s = _wrap_axis(prefix, "S", s, swrap, tiled=tiled)
        t, out_t = _wrap_axis(prefix, "T", t, twrap, tiled=tiled)
        if out_s and out_t:
            outside = math_node(f"{prefix}Outside", "maximum", out_s, out_t)
        else:
            outside = out_s or out_t
        vector = Output(node(f"{prefix}UVJoin", "combine_xyz", x=s, y=t), "vector", "vector")
        tile_uv = vector
    elif has_scale_offset:
        # mapping computes scale * uv + location == scale * (uv + offset) when location = scale * offset.
        vector = graph._mapping(f"{prefix}Map", vector, scale=(sscale, tscale, 1.),
                                location=(sscale * soffset, tscale * toffset, 0.))
        tile_uv = vector

    img_inputs: dict = {"filename": Path(image_path), "colorspace": read_space}
    if filt == "closest":
        img_inputs["interpolation"] = "closest"
    elif filt == "bilinear":
        img_inputs["interpolation"] = "linear"
    elif filt == "bicubic":
        img_inputs["interpolation"] = "cubic"
    elif filt == "smart_bicubic":
        img_inputs["interpolation"] = "smart"
    channel_packed = (ignore_alpha is True) or (ocio_active and has_alpha and read_space != DATA)
    if channel_packed:
        img_inputs["alpha_type"] = "channel_packed"
    if tiles:
        img_inputs["tiles"] = tiles
    if vector is not translator.uv:
        img_inputs["vector"] = vector
    metadata = {"filtered_source": texture_source, "rendering_space_mismatch": rendering_space_mismatch}
    image = replace(node(f"{prefix}Tex", "image_texture", **img_inputs), **metadata)
    rgb = Output(image, "color", "color")
    alpha_image = image
    if separate_alpha:
        alpha_image = replace(node(f"{prefix}TexAlpha", "image_texture", **{**img_inputs, "colorspace": DATA}),
                              **metadata)
    alpha = Output(alpha_image, "alpha", "float")

    if isinstance(ignore_alpha, tuple) and not channel_packed:
        packed = replace(node(f"{prefix}TexPacked", "image_texture", **{**img_inputs, "alpha_type": "channel_packed"}),
                         **metadata)
        standard_tile = graph._missing_udim(tile_uv, ignore_alpha)
        rgb = mix(f"{prefix}PackedTiles", "color", standard_tile, Output(packed, "color", "color"), rgb)
        alpha = mix(f"{prefix}PackedAlpha", "float", standard_tile, Output(packed, "alpha", "float"), alpha)
    if straight_alpha:
        associated = _vector_math(f"{prefix}AssocRGB", "multiply", rgb, alpha, kind="color")
        rgb = (mix(f"{prefix}StraightTiles", "color", graph._missing_udim(tile_uv, straight_alpha), associated, rgb)
               if isinstance(straight_alpha, tuple) else associated)
    if srgb_decode:
        rgb = graph._decode_srgb(rgb)
    if gamma:
        rgb = graph._decode_gamma(rgb, gamma)
    if acescct_decode:
        rgb = graph._decode_acescct(rgb)
    if matrix:
        rgb = graph._convert_primaries(rgb, matrix)

    # Arnold swrap/twrap == "black" masks out-of-range coordinates to black (0, 0, 0, 0).
    if outside is not None:
        rgb = mix(f"{prefix}BlackRGB", "color", outside, rgb, (0., 0., 0.))
        alpha = mix(f"{prefix}BlackAlpha", "float", outside, alpha, 0.)

    # Missing UDIM tiles fall back to missingTextureColor / missingTextureColorA.
    if tiles:
        missing_tile = graph._missing_udim(tile_uv, tiles)
        rgb = mix(f"{prefix}MissingTileRGB", "color", missing_tile, rgb, missing_rgb)
        alpha = mix(f"{prefix}MissingTileAlpha", "float", missing_tile, alpha, missing_alpha)

    # Single-channel extraction (start_channel: 0=R, 1=G, 2=B, 3=A).
    if bool(r.setting(r.pick("singleChannel", "single_channel"), False)):
        ch_idx = int(r.setting(r.pick("startChannel", "start_channel"), 0))
        if ch_idx == 3:
            ch = alpha
        elif ch_idx in (0, 1, 2):
            ch = Output(node(f"{prefix}SingleSep", "separate_color", color=rgb), "rgb"[ch_idx], "float")
        else:
            notes.append((f"{name}.startChannel", None,
                          f"Cycles reads RGB/A channels 0..3 only (startChannel={ch_idx} falls back to R)"))
            ch = Output(node(f"{prefix}SingleSep", "separate_color", color=rgb), "r", "float")
        rgb = Output(node(f"{prefix}SingleRGB", "combine_color", r=ch, g=ch, b=ch), "color", "color")

    # Post-sample multiply and offset (can be constant or connected).
    mult = r.color("multiply", (1., 1., 1.))
    if not util._identity(mult, (1., 1., 1.)):
        rgb = util.as_output(f"{prefix}Mul", util.op(f"{prefix}Mul", "multiply", rgb, mult))
    off = r.color("offset", (0., 0., 0.))
    if not util._identity(off, (0., 0., 0.)):
        rgb = util.as_output(f"{prefix}Off", util.op(f"{prefix}Off", "add", rgb, off))

    if notes:
        rgb = replace(rgb, notes=(*rgb.notes, *notes))
        alpha = replace(alpha, notes=(*alpha.notes, *notes))
    return rgb, alpha, node(f"{prefix}Sep", "separate_color", color=rgb), r.animated


_AI_IMAGE_OUTPUTS = {
    "outColor": "color", "outColorR": "r", "outColorG": "g", "outColorB": "b", "outAlpha": "alpha",
}


@register("aiImage")
def _ai_image(translator, name, attr, is_data):
    channel = _AI_IMAGE_OUTPUTS.get(attr)
    if channel is None:
        return None
    def _build():
        try:
            return _build_ai_image(translator, name, is_data)
        except util.Decline as error:
            util._note(translator, f"{name}.{attr}", error.args[0] if error.args else None)
            return None
    signals = util._memo(translator, ("aiImage", name, is_data), _build)
    if signals is None:
        return None
    rgb, alpha, split, animated = signals
    if channel == "color":
        signal = rgb
    elif channel == "alpha":
        signal = alpha
    else:
        signal = Output(split, channel, "float", notes=rgb.notes)
    return replace(signal, animated=signal.animated or animated)


# --- aiRampRgb / aiRampFloat ---------------------------------------------------------------------

def _ai_ramp_coord(r: util.Inputs, kind: str, prefix: str):
    """Compute the scalar ramp coordinate t for aiRampRgb / aiRampFloat."""
    if kind == "custom":
        return r.scalar("input", 0.)
    uvset = str(r.setting(r.pick("uvset", "uvSet"), "") or "").strip()
    uv = _uv_source(r.t, r.name, uvset)
    if bool(r.setting(r.pick("wrapUvs", "wrap_uvs"), False)):
        uv = Output(node(f"{prefix}WrapUV", "vector_math", math_type="fraction", vector1=uv), "vector", "vector")
    xy = node(f"{prefix}UV", "separate_xyz", vector=uv)
    u, v = Output(xy, "x", "float"), Output(xy, "y", "float")
    if kind == "u":
        return u
    if kind == "v":
        return v
    if kind == "diagonal":
        return math_node(f"{prefix}Diag", "multiply", math_node(f"{prefix}UPlusV", "add", u, v), .5)
    du = math_node(f"{prefix}DU", "subtract", u, .5)
    dv = math_node(f"{prefix}DV", "subtract", v, .5)
    if kind == "radial":
        angle = math_node(f"{prefix}Angle", "arctan2", du, dv)
        return math_node(f"{prefix}Radial", "multiply_add", angle, 1. / (2. * math.pi), .5)
    if kind == "circular":
        sq = math_node(f"{prefix}R2", "add", math_node(f"{prefix}DU2", "multiply", du, du),
                       math_node(f"{prefix}DV2", "multiply", dv, dv))
        return math_node(f"{prefix}Circ", "multiply", math_node(f"{prefix}Radius", "sqrt", sq), math.sqrt(2.))
    if kind == "box":
        edge = math_node(f"{prefix}BoxMax", "maximum", math_node(f"{prefix}BoxU", "absolute", du),
                         math_node(f"{prefix}BoxV", "absolute", dv))
        return math_node(f"{prefix}Box", "multiply", edge, 2.)
    r.notes = (*r.notes, (f"{r.name}.type", None,
                          f"aiRamp type {kind!r} is approximated as U in Cycles"))
    return u


def _ai_ramp_points(r: util.Inputs, kind: str):
    """Read MtoA's MRampAttribute 'ramp' entries (ramp[i].ramp_Position/ramp_Color/ramp_FloatValue/ramp_Interp)."""
    if r.indices("ramp"):
        return r.ramp("ramp", kind)
    # Fallback default 2-point ramp (black/0 -> white/1) if no multi-indices are set.
    return [(0., 0. if kind == "float" else (0., 0., 0.), 1),
            (1., 1. if kind == "float" else (1., 1., 1.), 1)]


def _build_ai_ramp(r: util.Inputs, kind: str):
    prefix = r.tag("AiRamp")
    ramp_type = _enum(r, "type", 0, _AI_RAMP_TYPE_BY_INDEX, "custom")
    t = _ai_ramp_coord(r, ramp_type, prefix)

    offset = r.scalar("offset", 0.)
    offset_scale = r.scalar(r.pick("offsetScale", "offset_scale"), 1.)
    if not util._identity(offset, 0.):
        scaled_off = offset if util._identity(offset_scale, 1.) else util.op(f"{prefix}OffScale", "multiply",
                                                                             offset, offset_scale)
        t = util.op(f"{prefix}Off", "add", t, scaled_off)

    wrap = _enum(r, "wrap", 0, _AI_RAMP_WRAP_BY_INDEX, "clamp")
    outside = None
    if wrap == "periodic":
        t = util.unary(f"{prefix}Periodic", "fraction", t)
    elif wrap == "mirror":
        if isinstance(t, Output):
            odd = graph._odd_tile(f"{prefix}T", t)
            frac = Output(node(f"{prefix}TFrac", "math", math_type="fraction", value1=t), "value", "float")
            t = util.lerp(f"{prefix}TMir", odd, frac, util.one_minus(f"{prefix}TFlip", frac))
        else:
            ft = float(t)
            period = ft - 2. * math.floor(ft / 2.)
            t = (2. - period) if period >= 1. else period
    elif wrap == "black":
        if isinstance(t, Output):
            below = math_node(f"{prefix}Below", "less_than", t, 0.)
            above = math_node(f"{prefix}Above", "greater_than", t, 1.)
            outside = math_node(f"{prefix}Outside", "maximum", below, above)
        elif float(t) < 0. or float(t) > 1.:
            return 0. if kind == "float" else (0., 0., 0.)

    use_impl = r.pick("useImplicitUvs", "use_implicit_uvs")
    if r.exists(use_impl):
        impl_val = r.setting(use_impl, 0)
        if impl_val not in (0, False, "off", "Off"):
            r.notes = (*r.notes, (f"{r.name}.{use_impl}", None,
                                  "Cycles evaluates ramps from explicit UV coordinates (useImplicitUvs is ignored)"))

    points = _ai_ramp_points(r, kind)
    result = util.ramp_value(prefix, t, points)
    if outside is not None:
        zero = 0. if kind == "float" else (0., 0., 0.)
        result = util.lerp(f"{prefix}Black", outside, result, zero)
    return result


@util.handler("aiRampRgb", outputs=util._outputs("outColor"))
def _ai_ramp_rgb(r, output):
    return _build_ai_ramp(r, "color")


@util.handler("aiRampFloat", outputs={"outValue": ("outValue", None)})
def _ai_ramp_float(r, output):
    return _build_ai_ramp(r, "float")


# --- aiTriplanar ---------------------------------------------------------------------------------

def _substitute_uv(signal: Output, uv_vec: Output, suffix: str) -> Output:
    """Clone nodes in `signal` that depend on TexCoord.UV, replacing UV with `uv_vec`."""
    memo: dict[int, graph.Node] = {}

    def clone_node(n: graph.Node) -> graph.Node:
        key = id(n)
        if key in memo:
            return memo[key]
        changed = False
        new_inputs = []
        for k, v in n.inputs:
            if isinstance(v, Output):
                if v.node.id == "cycles:texture_coordinate" and v.socket == "UV":
                    new_inputs.append((k, uv_vec))
                    changed = True
                else:
                    cloned_child = clone_node(v.node)
                    if cloned_child is not v.node:
                        new_inputs.append((k, replace(v, node=cloned_child)))
                        changed = True
                    else:
                        new_inputs.append((k, v))
            else:
                new_inputs.append((k, v))
        if not changed and n.id == "cycles:image_texture" and "vector" not in dict(n.inputs):
            new_inputs.append(("vector", uv_vec))
            changed = True
        if changed:
            cloned = replace(n, name=f"{n.name}_{suffix}", inputs=tuple(new_inputs))
        else:
            cloned = n
        memo[key] = cloned
        return cloned

    new_root = clone_node(signal.node)
    return replace(signal, node=new_root) if new_root is not signal.node else signal


def _triplanar_axis_sample(value, uv_vec: Output, suffix: str):
    if not isinstance(value, Output):
        return value
    return _substitute_uv(value, uv_vec, suffix)


@util.handler("aiTriplanar", outputs=util._outputs("outColor"))
def _ai_triplanar(r, output):
    prefix = r.tag("Tri")

    coord_space = _enum(r, r.pick("coordSpace", "coord_space"), 1, _AI_COORD_SPACE_BY_INDEX, "object")
    normal_type = _enum(r, r.pick("normalType", "normal_type"), 0, _AI_NORMAL_TYPE_BY_INDEX, "shading")
    flip = bool(r.setting(r.pick("flipOnOppositeDirection", "flip_on_opposite_direction"), True))
    per_axis = bool(r.setting(r.pick("inputPerAxis", "input_per_axis"), False))
    cell = bool(r.setting("cell", False))
    if cell:
        r.notes = (*r.notes, (f"{r.name}.cell", None,
                              "Cycles triplanar approximation omits Voronoi cell randomization (cell/cellRotate/cellBlend)"))

    # Position P in the selected coordinate space.
    if coord_space == "world":
        pos = Output(node(f"{prefix}GeomP", "geometry"), "position", "vector")
    elif coord_space == "pref":
        pref = str(r.setting(r.pick("prefName", "pref_name"), "Pref") or "Pref")
        pos = Output(node(f"{prefix}Pref", "attribute", attribute=pref), "vector", "vector")
    else:
        pos = Output(node("TexCoord", "texture_coordinate"), "object", "vector")

    # Normal N in the same coordinate space.
    if normal_type == "nref":
        nref = str(r.setting(r.pick("nrefName", "nref_name"), "Nref") or "Nref")
        nrm = Output(node(f"{prefix}Nref", "attribute", attribute=nref), "vector", "vector")
    elif coord_space == "world":
        sock = "true_normal" if normal_type == "geometric" else "normal"
        nrm = Output(node(f"{prefix}GeomN", "geometry"), sock, "vector")
    elif normal_type == "geometric":
        geom_n = Output(node(f"{prefix}GeomN", "geometry"), "true_normal", "vector")
        nrm = Output(node(f"{prefix}ObjN", "vector_transform", transform_type="normal",
                          convert_from="world", convert_to="object", vector=geom_n), "vector", "vector")
    else:
        nrm = Output(node("TexCoord", "texture_coordinate"), "normal", "vector")

    # Transform P by scale, rotate (degrees -> radians), offset.
    scale_sig = r.color("scale", (1., 1., 1.))
    rotate_deg = r.raw("rotate", (0., 0., 0.))
    offset_sig = r.color("offset", (0., 0., 0.))
    if any(abs(v) > 1e-6 for v in rotate_deg) or not util._identity(scale_sig, (1., 1., 1.)) or not util._identity(offset_sig, (0., 0., 0.)):
        rot_rad = tuple(math.radians(float(a)) for a in rotate_deg)
        pos = Output(node(f"{prefix}Map", "mapping", mapping_type="point", vector=pos,
                          location=offset_sig, rotation=rot_rad, scale=scale_sig), "vector", "vector")

    p_xyz = node(f"{prefix}P", "separate_xyz", vector=pos)
    px, py, pz = Output(p_xyz, "x", "float"), Output(p_xyz, "y", "float"), Output(p_xyz, "z", "float")
    n_xyz = node(f"{prefix}N", "separate_xyz", vector=nrm)
    nx, ny, nz = Output(n_xyz, "x", "float"), Output(n_xyz, "y", "float"), Output(n_xyz, "z", "float")

    # Project 2D UVs per axis (Y-up Maya/Arnold convention), with optional opposite-face flip.
    # Arnold centers the [0, 1] texture on P = (0, 0, 0) via a +0.5 UV offset per axis.
    if flip:
        neg_x = math_node(f"{prefix}NegX", "less_than", nx, 0.)
        neg_y = math_node(f"{prefix}NegY", "less_than", ny, 0.)
        neg_z = math_node(f"{prefix}NegZ", "less_than", nz, 0.)
        ux = mix(f"{prefix}UX", "float", neg_x, math_node(f"{prefix}MinZ", "multiply", pz, -1.), pz)
        vy = mix(f"{prefix}VY", "float", neg_y, math_node(f"{prefix}MinZY", "multiply", pz, -1.), pz)
        uz = mix(f"{prefix}UZ", "float", neg_z, px, math_node(f"{prefix}MinX", "multiply", px, -1.))
    else:
        ux, vy, uz = pz, pz, px

    ux_c = math_node(f"{prefix}UXCenter", "add", ux, .5)
    py_c = math_node(f"{prefix}PYCenter", "add", py, .5)
    px_c = math_node(f"{prefix}PXCenter", "add", px, .5)
    vy_c = math_node(f"{prefix}VYCenter", "add", vy, .5)
    uz_c = math_node(f"{prefix}UZCenter", "add", uz, .5)

    uv_x = Output(node(f"{prefix}UVX", "combine_xyz", x=ux_c, y=py_c), "vector", "vector")
    uv_y = Output(node(f"{prefix}UVY", "combine_xyz", x=px_c, y=vy_c), "vector", "vector")
    uv_z = Output(node(f"{prefix}UVZ", "combine_xyz", x=uz_c, y=py_c), "vector", "vector")

    in_x = r.color("input", (1., 1., 1.))
    if per_axis:
        in_y = r.color(r.pick("inputY", "input_Y"), (1., 1., 1.))
        in_z = r.color(r.pick("inputZ", "input_Z"), (1., 1., 1.))
    else:
        in_y = in_x
        in_z = in_x

    col_x = _triplanar_axis_sample(in_x, uv_x, "TriX")
    col_y = _triplanar_axis_sample(in_y, uv_y, "TriY")
    col_z = _triplanar_axis_sample(in_z, uv_z, "TriZ")

    # Axis blend weights from |N| and `blend` in [0, 1].
    ax = math_node(f"{prefix}AbsX", "absolute", nx)
    ay = math_node(f"{prefix}AbsY", "absolute", ny)
    az = math_node(f"{prefix}AbsZ", "absolute", nz)
    blend = r.scalar("blend", 0.)

    if util._identity(blend, 0.):
        # Hard dominant-axis selection (no seam blur).
        x_ge_y = math_node(f"{prefix}XgeY", "greater_than", ax, ay)
        pick_xy = util.lerp(f"{prefix}PickXY", x_ge_y, col_y, col_x)
        max_xy = math_node(f"{prefix}MaxXY", "maximum", ax, ay)
        z_wins = math_node(f"{prefix}ZWin", "greater_than", az, max_xy)
        return util.lerp(f"{prefix}PickXYZ", z_wins, pick_xy, col_z)

    # Smooth blend: w_i = max(0, |n_i| / max(|N|) - (1 - blend)), normalized.
    m = math_node(f"{prefix}MaxN", "maximum", math_node(f"{prefix}MaxXY", "maximum", ax, ay), az)
    m_safe = math_node(f"{prefix}MaxSafe", "maximum", m, 1e-6)
    cutoff = util.op(f"{prefix}Cutoff", "subtract", 1., util.clamp(f"{prefix}BlendClamp", blend, 1e-4, 1.))
    wx = math_node(f"{prefix}WX", "maximum",
                   util.op(f"{prefix}RX", "subtract", math_node(f"{prefix}NXNorm", "divide", ax, m_safe), cutoff), 0.)
    wy = math_node(f"{prefix}WY", "maximum",
                   util.op(f"{prefix}RY", "subtract", math_node(f"{prefix}NYNorm", "divide", ay, m_safe), cutoff), 0.)
    wz = math_node(f"{prefix}WZ", "maximum",
                   util.op(f"{prefix}RZ", "subtract", math_node(f"{prefix}NZNorm", "divide", az, m_safe), cutoff), 0.)
    wsum = math_node(f"{prefix}WSum", "maximum",
                     math_node(f"{prefix}WXY", "add", math_node(f"{prefix}WAddXY", "add", wx, wy), wz), 1e-6)
    nx_w = math_node(f"{prefix}WNX", "divide", wx, wsum)
    ny_w = math_node(f"{prefix}WNY", "divide", wy, wsum)
    nz_w = math_node(f"{prefix}WNZ", "divide", wz, wsum)
    tx = util.op(f"{prefix}MulX", "multiply", col_x, nx_w)
    ty = util.op(f"{prefix}MulY", "multiply", col_y, ny_w)
    tz = util.op(f"{prefix}MulZ", "multiply", col_z, nz_w)
    return util.op(f"{prefix}Sum", "add", util.op(f"{prefix}SumXY", "add", tx, ty), tz)


# --- aiUserDataColor / Float / Int / String ------------------------------------------------------

def _user_data_attr(r: util.Inputs, *candidates: str) -> str:
    attr = r.pick(*candidates)
    return str(r.setting(attr, "") or "").strip()


@util.handler("aiUserDataColor", outputs=util._outputs("outColor", alpha="outAlpha"))
def _ai_user_data_color(r, output):
    primvar = _user_data_attr(r, "attribute", "colorAttrName")
    default_attr = r.pick("default", "defaultValue")
    default_val = r.color(default_attr, (0., 0., 0.))
    if not primvar:
        return 1. if output == "outAlpha" else default_val
    if not util._identity(default_val, (0., 0., 0.)):
        r.notes = (*r.notes, (f"{r.name}.{default_attr}", None,
                              f"Cycles attribute node returns 0 when primvar {primvar!r} is absent "
                              "(non-zero default is ignored)"))
    attr_node = node(r.tag("Attr"), "attribute", attribute=primvar)
    if output == "outAlpha":
        return Output(attr_node, "alpha", "float")
    return Output(attr_node, "color", "color")


@util.handler("aiUserDataFloat", outputs={"outValue": ("outValue", None)})
def _ai_user_data_float(r, output):
    primvar = _user_data_attr(r, "attribute", "floatAttrName")
    default_attr = r.pick("default", "defaultValue")
    default_val = r.scalar(default_attr, 0.)
    if not primvar:
        return default_val
    if not util._identity(default_val, 0.):
        r.notes = (*r.notes, (f"{r.name}.{default_attr}", None,
                              f"Cycles attribute node returns 0 when primvar {primvar!r} is absent "
                              "(non-zero default is ignored)"))
    return Output(node(r.tag("Attr"), "attribute", attribute=primvar), "fac", "float")


@util.handler("aiUserDataInt", outputs={"outValue": ("outValue", None)})
def _ai_user_data_int(r, output):
    primvar = _user_data_attr(r, "attribute", "intAttrName")
    default_attr = r.pick("default", "defaultValue")
    default_val = float(r.setting(default_attr, 0))
    if not primvar:
        return default_val
    if abs(default_val) > 1e-6:
        r.notes = (*r.notes, (f"{r.name}.{default_attr}", None,
                              f"Cycles attribute node returns 0 when primvar {primvar!r} is absent "
                              "(non-zero default is ignored)"))
    return Output(node(r.tag("Attr"), "attribute", attribute=primvar), "fac", "float")


@util.handler("aiUserDataString", outputs={"outValue": ("outValue", None)})
def _ai_user_data_string(r, output):
    primvar = _user_data_attr(r, "attribute", "stringAttrName")
    raise util.Decline(
        f"aiUserDataString ({primvar or 'unset'}) is not supported in Cycles shader graphs "
        "(Cycles has no string-typed shader attribute sockets)"
    )


# --- aiFacingRatio -------------------------------------------------------------------------------

@util.handler("aiFacingRatio", outputs={"outValue": ("outValue", None)})
def _ai_facing_ratio(r, output):
    prefix = r.tag("Facing")
    bias = float(r.setting("bias", .5))
    gain = float(r.setting("gain", .5))
    linear = bool(r.setting("linear", False))
    invert = bool(r.setting("invert", False))

    lw = node(f"{prefix}LW", "layer_weight", blend=.5)
    # Cycles Layer Weight Facing at blend=0.5 equals 1 - |dot(N, I)| (0 facing camera, 1 grazing).
    facing = Output(lw, "facing", "float")
    if invert and not linear and abs(bias - .5) < 1e-6 and abs(gain - .5) < 1e-6:
        return facing

    val = util.one_minus(f"{prefix}NdotV", facing)
    if linear:
        clamped = util.clamp(f"{prefix}Clamp", val, 0., 1.)
        angle = Output(node(f"{prefix}Acos", "math", math_type="arccosine", value1=clamped), "value", "float")
        val = util.madd(f"{prefix}Linear", angle, -2. / math.pi, 1.)
    val = util._schlick_bias(f"{prefix}Bias", val, bias)
    # Arnold facing_ratio gain uses ARNOLD_NG_gain_float directly (gain < 0.5 increases contrast,
    # gain > 0.5 flattens mid-range), which is the complement of aiRange's _schlick_gain parameter.
    val = util._schlick_gain(f"{prefix}Gain", val, 1. - gain)
    if invert:
        val = util.one_minus(f"{prefix}Invert", val)
    return val


# --- aiAmbientOcclusion --------------------------------------------------------------------------

@util.handler("aiAmbientOcclusion", outputs=util._outputs("outColor"))
def _ai_ambient_occlusion(r, output):
    prefix = r.tag("AO")
    # Arnold samples is N (casts N*N hemisphere rays); Cycles samples is total rays per evaluation [1, 128].
    arnold_samples = max(1, int(r.setting("samples", 3)))
    cycles_samples = max(1, min(128, arnold_samples * arnold_samples))
    far_clip = r.scalar(r.pick("farClip", "far_clip"), 100.)
    invert_normals = bool(r.setting(r.pick("invertNormals", "invert_normals"), False))
    self_only = bool(r.setting(r.pick("selfOnly", "self_only"), False))
    black = r.color("black", (0., 0., 0.))
    white = r.color("white", (1., 1., 1.))

    # Warn on Arnold AO controls that Cycles' ambient_occlusion node does not provide.
    spread_attr = "spread"
    if r.wire(spread_attr) or abs(float(r.raw(spread_attr, 1.)) - 1.) > 1e-6:
        r.notes = (*r.notes, (f"{r.name}.{spread_attr}", None,
                              "Cycles ambient_occlusion samples the full hemisphere (spread is ignored)"))
    near_attr = r.pick("nearClip", "near_clip")
    if r.wire(near_attr) or float(r.raw(near_attr, 0.)) > 1e-6:
        r.notes = (*r.notes, (f"{r.name}.{near_attr}", None,
                              "Cycles ambient_occlusion ignores nearClip"))
    falloff_attr = "falloff"
    if r.wire(falloff_attr) or float(r.raw(falloff_attr, 0.)) > 1e-6:
        r.notes = (*r.notes, (f"{r.name}.{falloff_attr}", None,
                              "Cycles ambient_occlusion has no exponential falloff"))
    trace_attr = r.pick("traceSet", "trace_set")
    if str(r.raw(trace_attr, "") or "").strip():
        r.notes = (*r.notes, (f"{r.name}.{trace_attr}", None,
                              "Cycles ambient_occlusion ignores traceSet"))

    ao_inputs: dict = {
        "samples": cycles_samples,
        "inside": invert_normals,
        "only_local": self_only,
        "distance": far_clip,
    }
    normal_wire = r.wire("normal")
    if normal_wire:
        import cycles_graph_procedural as procedural

        normal_sig = procedural.normal_signal(r.t, normal_wire) or r.t.translate_input(f"{r.name}.normal",
                                                                                        normal_wire, is_data=True)
        if normal_sig is not None and normal_sig.kind == "vector":
            ao_inputs["normal"] = normal_sig
            r.animated |= normal_sig.animated

    if util._identity(black, (0., 0., 0.)):
        if not util._identity(white, (1., 1., 1.)):
            ao_inputs["color"] = white
        return Output(node(prefix, "ambient_occlusion", **ao_inputs), "color", "color")

    ao_fac = Output(node(prefix, "ambient_occlusion", **ao_inputs), "ao", "float")
    return util.lerp(f"{prefix}Color", ao_fac, black, white)


# --- aiRoundCorners ------------------------------------------------------------------------------

@register("aiRoundCorners")
def _ai_round_corners(translator, name, attr, is_data):
    if attr not in ("outValue", "outValueX", "outValueY", "outValueZ"):
        return None
    r = util.Inputs(translator, name, True)
    prefix = r.tag("Bevel")
    try:
        samples = max(2, min(16, int(r.setting("samples", 6))))
        radius = r.scalar("radius", 0.01)
    except util.Decline as error:
        util._note(translator, f"{name}.{attr}", error.args[0] if error.args else None)
        return None

    notes: list[tuple[str, str | None, str]] = []
    trace_attr = r.pick("traceSet", "trace_set")
    if str(r.raw(trace_attr, "") or "").strip():
        notes.append((f"{name}.{trace_attr}", None, "Cycles bevel ignores traceSet"))

    bevel_inputs: dict = {"samples": samples, "radius": radius}
    normal_wire = r.wire("normal")
    if normal_wire:
        import cycles_graph_procedural as procedural

        normal_sig = procedural.normal_signal(translator, normal_wire) or translator.translate_input(
            f"{name}.normal", normal_wire, is_data=True)
        if normal_sig is not None and normal_sig.kind == "vector":
            bevel_inputs["normal"] = normal_sig
            r.animated |= normal_sig.animated

    bevel = Output(node(prefix, "bevel", **bevel_inputs), "bevel", "vector",
                   animated=r.animated, notes=tuple(notes))
    if attr == "outValue":
        return bevel
    axis = "xyz"["XYZ".index(attr[-1])]
    return Output(node(f"{prefix}Sep", "separate_xyz", vector=bevel), axis, "float",
                  animated=bevel.animated, notes=bevel.notes)


# --- aiCurvature ---------------------------------------------------------------------------------

@util.handler("aiCurvature", outputs=util._outputs("outColor"))
def _ai_curvature(r, output):
    prefix = r.tag("Curv")
    mode = _enum(r, "output", 0, _AI_CURVATURE_OUTPUT_BY_INDEX, "convex")
    arnold_samples = max(1, int(r.setting("samples", 3)))
    cycles_samples = max(1, min(64, arnold_samples * arnold_samples))
    radius = r.scalar("radius", 0.1)
    threshold = r.scalar("threshold", 0.0)
    bias = r.scalar("bias", 0.5)
    multiply = r.scalar("multiply", 1.0)
    self_only = bool(r.setting(r.pick("selfOnly", "self_only"), False))

    r.notes = (*r.notes, (r.name, None,
                          "aiCurvature is approximated in Cycles using Ambient Occlusion "
                          "(exact Arnold ray-sampled curvature is not available in Cycles)"))

    def _ao_curv(label: str, *, inside: bool):
        ao = Output(node(label, "ambient_occlusion", samples=cycles_samples, inside=inside,
                         only_local=self_only, distance=radius), "ao", "float")
        return util.one_minus(f"{label}Inv", ao)

    if mode == "convex":
        val = _ao_curv(f"{prefix}Convex", inside=True)
    elif mode == "concave":
        val = _ao_curv(f"{prefix}Concave", inside=False)
    else:
        convex = _ao_curv(f"{prefix}Convex", inside=True)
        concave = _ao_curv(f"{prefix}Concave", inside=False)
        val = util.op(f"{prefix}Both", "maximum", convex, concave)

    if not util._identity(threshold, 0.):
        shifted = util.op(f"{prefix}ThreshSub", "subtract", val, threshold)
        denom = util.op(f"{prefix}ThreshDen", "maximum", util.one_minus(f"{prefix}ThreshSpan", threshold), 1e-6)
        val = util.clamp(f"{prefix}Thresh", util.op(f"{prefix}ThreshDiv", "divide", shifted, denom), 0., 1.)

    val = util._schlick_bias(f"{prefix}Bias", util.clamp(f"{prefix}BiasIn", val, 0., 1.), bias)
    if not util._identity(multiply, 1.):
        val = util.op(f"{prefix}Mul", "multiply", val, multiply)
    return util.combine(f"{prefix}RGB", [val, val, val])


# --- aiWireframe ---------------------------------------------------------------------------------

@util.handler("aiWireframe", outputs=util._outputs("outColor"))
def _ai_wireframe(r, output):
    prefix = r.tag("Wire")
    line_width = r.scalar(r.pick("lineWidth", "line_width"), 1.0)
    raster_space = bool(r.setting(r.pick("rasterSpace", "raster_space"), True))
    fill_color = r.color(r.pick("fillColor", "fill_color"), (1., 1., 1.))
    line_color = r.color(r.pick("lineColor", "line_color"), (0., 0., 0.))
    edge_type = _enum(r, r.pick("edgeType", "edge_type"), 0, _AI_WIREFRAME_EDGE_BY_INDEX, "triangles")
    if edge_type != "triangles":
        r.notes = (*r.notes, (f"{r.name}.edgeType", None,
                              f"Cycles wireframe renders triangulated edges only "
                              f"(edgeType={edge_type!r} is approximated as triangles)"))
    wf = Output(node(prefix, "wireframe", use_pixel_size=raster_space, size=line_width), "fac", "float")
    return util.lerp(f"{prefix}Mix", wf, fill_color, line_color)
