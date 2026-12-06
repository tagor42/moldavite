"""Native Cycles nodes for Maya ramp, checker and grid, and for bump2d, aiBump2d and aiNormalMap.

cycles_graph imports this module at its end, so the handlers below join cycles_graph.HANDLERS.
A handler returns None to decline; the socket then keeps the legacy resolver (a bake for 2D
procedurals). Pattern formulas follow Maya's own Viewport 2.0 shade fragments (libOGSRender,
Maya 2027: mayaRampInternal, mayaChecker, mayaGrid), with these exceptions:

- Colour balance follows what MtoA 5.6 exports, measured with kick (27 Nov 2026): a ramp or checker gets one
  Arnold color_correct, whose order is invert first, then colorGain and colorOffset (ramp_balance: Arnold
  B = (1 - 0.1) * 0.25); MtoA's MayaGrid does the same (MayaColorBalance). Only file differs (gain and offset in
  the image node, invert after). Luminance uses Rec.709 weights.
- A ramp's outAlpha without alpha settings is its colour's R: MtoA links the ramp_rgb colour into the float
  input and Arnold takes the first channel (ramp_alpha: 0.6 where R = 0.6).
- Outside the placement frame: defaultColor and alpha 0, as for the file node.
- The pattern filters (checker/grid edge smoothing) are not reproduced; patch centres are exact.

Heights (bump2d bumpInterp 0, aiBump2d) become a Cycles bump node with distance = bumpDepth
(bump_height), strength 1 and use_object_space on. Arnold's bump2d displaces the shading point by
height * bump_height along the normal and takes the normal of that surface; Cycles' bump node does the
same (kernel/svm/displace.h, svm_node_set_bump). Arnold measures the height in object units: the bump
of a ramp tilts the normal by the same angle at object scale 0.1, 1 and 10 (kick, 6 Dec 2026), so the
node works in object space (use_object_space), where Cycles' default world units would scale it with
the object. Lambert shading of the perturbed normal matches to 0.3 % for a constant slope; Arnold
limits the light-facing tilt (ratio to the flat shading <= 2 - cos(theta), theta the light's angle
from the normal), which Cycles does not.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

from cycles_graph import DATA, LUMINANCE_WEIGHTS, Output, _vector_math, math_node, mix, node, register

_OUTPUTS = {"outColor": "color", "outColorR": "r", "outColorG": "g", "outColorB": "b", "outAlpha": "alpha"}
# Maya Texture2d colour balance. defaultColor is the colour outside the placement frame.
_BALANCE = {"colorGain": (1., 1., 1.), "colorOffset": (0., 0., 0.), "alphaGain": 1., "alphaOffset": 0.,
            "invert": False, "alphaIsLuminance": False, "defaultColor": (.5, .5, .5)}
# Ramp type: 0 V, 1 U, 2 diagonal, 3 radial, 4 circular, 5 box (6 UV, 7 four corner and 8 tartan bake).
_RAMP_TYPES = range(6)
# Ramp interpolation: 0 none, 1 linear, 4 smooth. Exponential up/down (2, 3), bump (5) and spike (6) bake.
_RAMP_INTERPOLATIONS = (0, 1, 4)
_RAMP_NOISE = ("uWave", "vWave", "noise", "hueNoise", "satNoise", "valNoise")
_RAMP_UNSUPPORTED_OPTIONS = {"useImplicitUvs": True, "uvset": "", "input": 0.0}
_RAMP_DEFAULTS = {"type": 0, "interpolation": 1, **dict.fromkeys(_RAMP_NOISE, 0.), **_BALANCE}
_CHECKER_DEFAULTS = {"color1": (1., 1., 1.), "color2": (0., 0., 0.), "contrast": 1., **_BALANCE}
_GRID_DEFAULTS = {"fillerColor": (0., 0., 0.), "lineColor": (1., 1., 1.), "contrast": 1., "uWidth": .1,
                  "vWidth": .1, **_BALANCE}
_AI_NORMAL_DEFAULTS = {"strength": 1., "invertX": False, "invertY": False, "invertZ": False,
                       "colorToSigned": True, "tangentSpace": True, "order": 0}
BUMP_NORMAL_OPTIONS = dict.fromkeys(("aiFlipR", "aiFlipG", "aiSwapTangents"), False)
AI_NORMAL_OPTIONS = {attr: value for attr, value in _AI_NORMAL_DEFAULTS.items() if attr != "strength"}
TANGENT_DEPTH_WARNING = "follows MtoA's export: bumpDepth is ignored for tangent-space normals"
# Maya 3D textures and Arnold's 3D noises: a UV-space bake only approximates them.
TEXTURES_3D = {"brownian", "cloud", "crater", "granite", "leather", "marble", "rock", "snow", "solidFractal",
               "stucco", "volumeNoise", "wood", "mandelbrot3D", "aiNoise", "aiCellNoise"}


def strength_affine(strength, scale=(1., 1., 1.), offset=(0., 0., 0.)):
    """The affine map ``colour * scale + offset`` of an encoded normal map that applies a normal strength above 1.

    Arnold's normal_map strength s blends the unperturbed normal (0, 0, 1) and the map's n linearly, also past 1:
    n' = normalize(s n + (1 - s) (0, 0, 1)); kick measured it exactly (6 Dec 2026: a 26.6 degree slope at strength
    2 and 4 tilted 48.6 and 72.1 degrees, as the blend does, where scaling only x and y would give 45 and 63).
    Cycles blends linearly only up to 1 (below that Moldavite passes the strength on), above it scales x and y and
    keeps z (svm_node_normal_map), a weaker tilt. The map is applied to the colour first, in encoded form
    (c = (n + 1) / 2): x, y: s c + (1 - s) / 2, z: s c + (1 - s). ``scale`` and ``offset`` are an affine map
    the colour already goes through (the invert and colour-to-signed settings); the result contains it."""
    s = float(strength)
    out_scale = [s * v for v in scale]
    out_offset = [s * v + extra for v, extra in zip(offset, ((1. - s) / 2., (1. - s) / 2., 1. - s))]
    return out_scale, out_offset


def bake_message(cmds, plug, pixels, *, node_type=None):
    """The warning for a procedural that Moldavite samples into an image."""
    kind = (node_type or cmds.nodeType)(plug.split(".", 1)[0])
    classified = getattr(cmds, "getClassification", None)
    three_d = kind in TEXTURES_3D
    if not three_d and classified:
        try:
            three_d = any("texture/3d" in entry for entry in classified(kind) or ())
        except (RuntimeError, TypeError):
            pass
    message = f"baked, {int(pixels)} px"
    return message + ", approximate (3D texture sampled in UV space)" if three_d else message


def _memo(translator, key, build):
    memo = translator.__dict__.setdefault("_procedural_memo", {})
    if key not in memo:
        memo[key] = build()
    return memo[key]


def _clamped(name, operation, a, b=None, c=None):
    inputs = {key: value for key, value in zip(("value1", "value2", "value3"), (a, b, c)) if value is not None}
    return Output(node(name, "math", math_type=operation, use_clamp=True, **inputs), "value", "float")


def _color(name, value):
    if isinstance(value, Output):
        return value
    r, g, b = (float(c) for c in value)
    return Output(node(name, "combine_color", r=r, g=g, b=b), "color", "color")


def _read(translator, name, defaults, *, linkable=(), is_data=False, declined=None, held=(), held_notes=None):
    """Settings at the current time plus translated connections to the linkable attributes.

    None declines: another DG connection drives a setting and is not animation. A ``held`` attribute whose driver
    Cycles cannot translate keeps its evaluated value instead (one note per driver in ``held_notes``)."""
    animated, linked = False, {}
    for dst, src in translator.incoming(name).items():
        attr = dst.split(".", 1)[1]
        if translator.parent(name, attr) not in defaults:
            continue
        if attr in linkable:
            signal = translator.translate_input(dst, src, is_data=is_data)
            if signal is not None and signal.kind != "vector":
                linked[attr] = signal
                animated |= signal.animated
                continue
        if attr in held and held_notes is not None and not translator.animation_driver(src):
            held_notes.append((dst, src, "Cycles uses the evaluated Maya value as a constant"))
            continue
        if not translator.animation_driver(src):
            if declined is not None:
                declined.append(dst)
            return None
        animated = True
    values = {attr: translator.value(name, attr, default) for attr, default in defaults.items()}
    return values, animated, linked


def _tile_uv(translator, name, prefix):
    """Wrapped (u, v) of a 2D texture after its place2dTexture, and the placement."""
    placers = {src.split(".", 1)[0] for src in translator.incoming(name).values()
               if translator.node_type(src.split(".", 1)[0]) == "place2dTexture"}
    if len(placers) > 1:
        return None
    placer = next(iter(placers), None)
    placement = translator.placement(name, placer=placer)
    if placement is None:
        return None
    # The VP2 fragments take frac(uv) (repeat tiles the pattern); outside the frame is masked below.
    tiled = Output(node(f"{prefix}TileUV", "vector_math", math_type="fraction",
                        vector1=placement.vector or translator.uv), "vector", "vector")
    xy = node(f"{prefix}UV", "separate_xyz", vector=tiled)
    return Output(xy, "x", "float"), Output(xy, "y", "float"), placement, translator.uv_noise(name, placer)


def _balance(prefix, rgb, alpha, values, placement):
    """Arnold color_correct's order as MtoA exports a 2D texture's colour balance: luminance of the input (when
    alphaIsLuminance), invert (rgb and alpha), then colorGain and colorOffset, then alpha gain/offset."""
    if values["alphaIsLuminance"]:
        alpha = _luminance(f"{prefix}AlphaLuminance", rgb)
    if values["invert"]:
        rgb = _vector_math(f"{prefix}InvertRGB", "subtract", (1., 1., 1.), rgb, kind="color")
        alpha = math_node(f"{prefix}InvertAlpha", "subtract", 1., alpha)
    gain = tuple(float(g) for g in values["colorGain"])
    if gain != (1., 1., 1.):
        rgb = _vector_math(f"{prefix}Gain", "multiply", rgb, gain, kind="color")
    offset = tuple(float(v) for v in values["colorOffset"])
    if offset != (0., 0., 0.):
        rgb = _vector_math(f"{prefix}Offset", "add", rgb, offset, kind="color")
    if values["alphaGain"] != 1.:
        alpha = math_node(f"{prefix}AlphaGain", "multiply", alpha, float(values["alphaGain"]))
    if values["alphaOffset"] != 0.:
        alpha = math_node(f"{prefix}AlphaOffset", "add", alpha, float(values["alphaOffset"]))
    if placement.outside:
        rgb = mix(f"{prefix}DefaultColor", "color", placement.outside, rgb,
                  tuple(float(c) for c in values["defaultColor"]))
        alpha = mix(f"{prefix}DefaultAlpha", "float", placement.outside, alpha, 0.)
    return rgb, alpha


def _luminance(name, rgb):
    return _vector_math(name, "dot_product", rgb, LUMINANCE_WEIGHTS, kind="float", socket="value")


def _select(prefix, attr, signals):
    rgb, alpha, animated, notes = signals
    channel = _OUTPUTS[attr]
    if channel == "color":
        signal = rgb
    elif channel == "alpha":
        signal = alpha
    else:
        signal = Output(node(f"{prefix}Sep", "separate_color", color=rgb), channel, "float")
    return replace(signal, animated=signal.animated or animated, notes=(*signal.notes, *notes))


def _texture(maya_type, prefix, build):
    @register(maya_type)
    def handler(translator, name, attr, is_data):
        if attr not in _OUTPUTS:
            return None
        signals = _memo(translator, (maya_type, name, is_data), lambda: build(translator, name, is_data))
        return None if signals is None else _select(prefix, attr, signals)
    return handler


# --- ramp ---------------------------------------------------------------------------------------

def _ramp_entries(translator, name, is_data):
    """Sorted (position, colour) pairs; colours may be translated textures. None declines."""
    cmds = translator.cmds
    if not cmds.attributeQuery("colorEntryList", node=name, exists=True):
        return None
    try:
        indices = cmds.getAttr(f"{name}.colorEntryList", multiIndices=True) or []
    except (KeyError, RuntimeError, TypeError):
        return None
    incoming = translator.incoming(name)
    entries, animated = [], False
    for index in indices:
        base = f"{name}.colorEntryList[{index}]"
        color = None
        for dst, src in incoming.items():
            if not dst.startswith(f"{base}."):
                continue
            if dst == f"{base}.color":
                signal = translator.translate_input(dst, src, is_data=is_data)
                if signal is not None and signal.kind != "vector":
                    color, animated = signal, animated or signal.animated
                    continue
            if not translator.animation_driver(src):
                return None
            animated = True
        try:
            position = float(cmds.getAttr(f"{base}.position"))
            if color is None:
                value = cmds.getAttr(f"{base}.color")
                color = tuple(float(c) for c in (value[0] if isinstance(value, list) else value))
        except (KeyError, RuntimeError, TypeError, ValueError, IndexError):
            return None
        entries.append((position, index, color))
    if not entries:
        return None
    entries.sort(key=lambda entry: entry[:2])
    return [(position, color) for position, _, color in entries], animated


def _ramp_position(kind, u, v):
    """mayaRampInternal: the ramp coordinate from the wrapped UV."""
    if kind == 0:
        return v
    if kind == 1:
        return u
    if kind == 2:
        return math_node("RampDiagonal", "multiply", math_node("RampUPlusV", "add", u, v), .5)
    du = math_node("RampDU", "subtract", u, .5)
    dv = math_node("RampDV", "subtract", v, .5)
    if kind == 3:
        # atan2(u - 0.5, v - 0.5) / 2pi + 0.5: 0.5 straight up (+v), the seam straight down.
        angle = math_node("RampAngle", "arctan2", du, dv)
        return math_node("RampRadial", "multiply_add", angle, 1. / (2. * math.pi), .5)
    if kind == 4:
        # 1 at the corners: sqrt(2) times the distance from the centre.
        squared = math_node("RampRadius2", "add", math_node("RampDU2", "multiply", du, du),
                            math_node("RampDV2", "multiply", dv, dv))
        return math_node("RampCircular", "multiply", math_node("RampRadius", "sqrt", squared), math.sqrt(2.))
    # Box: 1 on the frame edges.
    edge = math_node("RampBoxMax", "maximum", math_node("RampBoxU", "absolute", du),
                     math_node("RampBoxV", "absolute", dv))
    return math_node("RampBox", "multiply", edge, 2.)


def _ramp_curve(entries, t, interpolation):
    """The first colour below the first entry, the last above the last, interpolated between."""
    color = entries[0][1]
    for (start, _), (end, upper) in zip(entries, entries[1:]):
        width = end - start
        if interpolation == 0 or width <= 1e-6:
            factor = math_node("RampStep", "greater_than", t, end)  # entry i holds until entry i + 1
        else:
            factor = _clamped("RampFactor", "multiply_add", t, 1. / width, -start / width)
            if interpolation == 4:  # smooth: 3f^2 - 2f^3
                square = math_node("RampSmoothSquare", "multiply", factor, factor)
                slope = math_node("RampSmoothSlope", "multiply_add", factor, -2., 3.)
                factor = math_node("RampSmooth", "multiply", square, slope)
        color = mix("RampMix", "color", factor, color, upper)
    return _color("RampColor", color)


def _ramp(translator, name, is_data):
    settings = _read(translator, name, _RAMP_DEFAULTS)
    if settings is None:
        return None
    values, animated, _ = settings
    kind, interpolation = int(values["type"]), int(values["interpolation"])
    if kind not in _RAMP_TYPES or interpolation not in _RAMP_INTERPOLATIONS:
        return None
    if any(float(values[attr]) != 0. for attr in _RAMP_NOISE):
        return None  # the wave and noise distortions bake
    entries = _ramp_entries(translator, name, is_data)
    tiled = _tile_uv(translator, name, "Ramp")
    if entries is None or tiled is None:
        return None
    (entries, entries_animated), (u, v, placement, noise) = entries, tiled
    rgb = _ramp_curve(entries, _ramp_position(kind, u, v), interpolation)
    # MtoA's ramp_rgb has no alpha: with no alpha settings Arnold reads the colour's R into a float input, with a
    # color_correct (any balance setting) the corrected alpha of an opaque input.
    balance = any(values[attr] != default for attr, default in _BALANCE.items() if attr != "defaultColor")
    base_alpha = (math_node("RampAlphaOpaque", "add", 1., 0.) if balance
                  else Output(node("RampAlphaR", "separate_color", color=rgb), "r", "float"))
    rgb, alpha = _balance("Ramp", rgb, base_alpha, values, placement)
    return rgb, alpha, animated or entries_animated or placement.animated, ((name, None, noise),) if noise else ()


# --- checker and grid ---------------------------------------------------------------------------

def _checker(translator, name, is_data):
    if not translator.cmds.attributeQuery("color1", node=name, exists=True):
        return None
    settings = _read(translator, name, _CHECKER_DEFAULTS, linkable=("color1", "color2"), is_data=is_data)
    tiled = _tile_uv(translator, name, "Checker")
    if settings is None or tiled is None:
        return None
    (values, animated, linked), (u, v, placement, noise) = settings, tiled
    # mayaChecker: odd = (floor(2u) + floor(2v)) mod 2; weight of color1 = 0.5 + 0.5c (even), 0.5 - 0.5c (odd).
    cell_u = math_node("CheckerCellU", "floor", math_node("CheckerU2", "multiply", u, 2.))
    cell_v = math_node("CheckerCellV", "floor", math_node("CheckerV2", "multiply", v, 2.))
    odd = math_node("CheckerOdd", "floored_modulo", math_node("CheckerCells", "add", cell_u, cell_v), 2.)
    contrast = float(values["contrast"])
    weight = math_node("CheckerWeight", "multiply_add", odd, -contrast, .5 + .5 * contrast)
    color1 = linked.get("color1") or tuple(values["color1"])
    color2 = linked.get("color2") or tuple(values["color2"])
    rgb = mix("CheckerColor", "color", weight, color2, color1)
    rgb, alpha = _balance("Checker", rgb, weight, values, placement)
    return rgb, alpha, animated or placement.animated, ((name, None, noise),) if noise else ()


def _grid(translator, name, is_data):
    if not translator.cmds.attributeQuery("fillerColor", node=name, exists=True):
        return None
    settings = _read(translator, name, _GRID_DEFAULTS, linkable=("fillerColor", "lineColor"), is_data=is_data)
    tiled = _tile_uv(translator, name, "Grid")
    if settings is None or tiled is None:
        return None
    (values, animated, linked), (u, v, placement, noise) = settings, tiled

    def inside(label, coord, width):
        # mayaGridComputeContrast: filler between width/2 and 1 - width/2, lines centred on the tile edges.
        half = .5 * float(width)
        return math_node(f"GridInside{label}", "multiply", math_node(f"GridAbove{label}", "greater_than", coord, half),
                         math_node(f"GridBelow{label}", "less_than", coord, 1. - half))

    filler = math_node("GridFiller", "multiply", inside("U", u, values["uWidth"]), inside("V", v, values["vWidth"]))
    contrast = float(values["contrast"])
    # grid = 0.5 - contrast * (filler - 0.5); colour = lerp(fillerColor, lineColor, grid); alpha = saturate(grid).
    weight = _clamped("GridWeight", "multiply_add", filler, -contrast, .5 + .5 * contrast)
    line = linked.get("lineColor") or tuple(values["lineColor"])
    fill = linked.get("fillerColor") or tuple(values["fillerColor"])
    rgb = mix("GridColor", "color", weight, fill, line)
    rgb, alpha = _balance("Grid", rgb, weight, values, placement)
    return rgb, alpha, animated or placement.animated, ((name, None, noise),) if noise else ()


_texture("ramp", "Ramp", _ramp)
_texture("checker", "Checker", _checker)
_texture("grid", "Grid", _grid)


# --- normals ------------------------------------------------------------------------------------

def _baked_height(translator, name, attr, source):
    """Sample an untranslatable procedural height into a data image (not a file: that declines)."""
    resolver, cmds = translator.resolver, translator.cmds
    source_node, output = source.split(".", 1)
    if translator.node_type(source_node) == "file":
        return None
    path = resolver._bake_procedural_plug(source, f"{name}.{attr}")
    if not path:
        return None
    pixels = getattr(resolver, "_BAKE_SIZES", {}).get(path, getattr(resolver, "_PROCEDURAL_BAKE_RES", 512))
    notes = ((f"{name}.{attr}", source, bake_message(cmds, source, pixels, node_type=translator.node_type)),)
    channel = _OUTPUTS.get(output, "r")
    if channel not in ("r", "g", "b"):
        channel = "r"  # Scalar bakes store the same value in each RGB channel.
    image = node("BumpHeightBake", "image_texture", filename=Path(path), colorspace=DATA)
    return Output(node(f"BumpHeightBake{channel.upper()}", "separate_color", color=Output(image, "color", "color")),
                  channel, "float", notes=notes)


def _height_bump(translator, name, *, height_attr, depth_attr, normal_attr, prefix):
    # A connected depth (a texture, a utility) is a Bump distance input like any other; a driver Cycles cannot
    # translate keeps the evaluated depth. Declining would send the file to the Sobel normal-map fallback, which
    # ignores the depth (an 11x weaker bump than Arnold's in the 6 Dec 2026 measurement).
    depth_notes = []
    settings = _read(translator, name, {depth_attr: 1.}, linkable=(depth_attr,), held=(depth_attr,),
                     held_notes=depth_notes)
    if settings is None:
        return None
    values, animated, linked = settings
    incoming = translator.incoming(name)
    source = incoming.get(f"{name}.{height_attr}")
    if not source:
        return None
    height = translator.translate_input(f"{name}.{height_attr}", source, is_data=True)
    if height is None:
        height = _baked_height(translator, name, height_attr, source)
    if height is None or height.kind == "vector":
        return None
    # Arnold's bump displaces along the normal in object space: the depth scales with the object (a constant-slope
    # ramp read the same effective slope, 0.103, at object scale 1, 0.1 and 10; Cycles' world-space bump read 0.100,
    # 0.577 and 0.010. tests/verify_cycles_bump.py).
    depth = linked.get(depth_attr)
    inputs = {"height": height, "distance": depth if depth is not None else float(values[depth_attr]),
              "strength": 1., "use_object_space": True}
    animated |= bool(depth is not None and depth.animated)
    notes = list(depth_notes)
    for dst, src in incoming.items():
        attr = dst.split(".", 1)[1]
        if attr != normal_attr and translator.parent(name, attr) != normal_attr:
            continue
        declined = []
        upstream = normal_signal(translator, src, declined=declined) if attr == normal_attr else None
        if upstream is None:
            detail = f" (unsupported normal-map settings: {', '.join(declined)})" if declined else ""
            notes.append((dst, src, f"Cycles bumps the surface normal without this upstream normal{detail}"))
        else:
            inputs["normal"] = upstream
            animated |= upstream.animated
    return Output(node(prefix, "bump", **inputs), "normal", "vector", animated or height.animated, notes=tuple(notes))


_ORDERS = ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX")


def _normal_colour(color, *, invert, signed, order, strength):
    """The encoded colour ``(n + 1) / 2`` and the node strength Cycles' normal_map needs for an Arnold normal_map's
    settings: the channel order, the per-axis inversion, the colour-to-signed switch and the strength."""
    if order != "XYZ":
        split = node("AiNormalMapSplit", "separate_color", color=color)
        # Output axis i reads the file channel named order[i] (the cyclic orders YZX and ZXY tell the two readings
        # apart; kick, 6 Dec 2026).
        axis = {letter: Output(split, "rgb"["XYZ".index(order["XYZ".index(letter)])], "float") for letter in "XYZ"}
        color = Output(node("AiNormalMapOrder", "combine_color", r=axis["X"], g=axis["Y"], b=axis["Z"]),
                       "color", "color")
    scale, offset = [], []
    for flip in invert:
        # Cycles expects an encoded colour: invert in signed space, then encode (n + 1) / 2.
        if signed:
            scale.append(-1. if flip else 1.)
            offset.append(1. if flip else 0.)
        else:
            scale.append(-.5 if flip else .5)
            offset.append(.5)
    if strength > 1.:
        scale, offset = strength_affine(strength, scale, offset)
        strength = 1.
    if (scale, offset) != ([1.] * 3, [0.] * 3):
        color = Output(node("AiNormalMapEncode", "vector_math", math_type="multiply_add", vector1=color,
                            vector2=tuple(scale), vector3=tuple(offset)), "vector", "color")
    return color, strength


def _tangent_bump(translator, name):
    """bump2d in a bump chain, or with flip settings. MtoA reads file RGB at full tangent-normal strength.

    aiFlipR and aiFlipG are the normal_map's invert_x and invert_y, aiSwapTangents its order YXZ (kick, 6 Dec 2026)."""
    settings = _read(translator, name, {"bumpInterp": 1, **BUMP_NORMAL_OPTIONS})
    if settings is None:
        return None
    values, animated, _ = settings
    incoming = translator.incoming(name)
    if any(dst.split(".", 1)[1].startswith("normalCamera") for dst in incoming):
        return None  # Cycles' normal map has no base-normal input
    source = incoming.get(f"{name}.bumpValue")
    if not source:
        return None
    image = source.split(".", 1)[0]
    actual = f"{image}.outColor" if translator.node_type(image) == "file" else source
    color = translator.translate_input(f"{name}.bumpValue", source, is_data=True, actual_source=actual)
    if color is None or color.kind != "color":
        return None
    # bumpInterp 2 (object space) is exported as normal_map(tangent_space off, color_to_signed off): the colour is
    # the object-space normal itself, not (n + 1) / 2 (kick, 6 Dec 2026: the same render for any UV rotation, a
    # constant slope map shaded as the unsigned vector).
    object_space = int(values["bumpInterp"]) == 2
    color = _normal_colour(color, invert=(bool(values["aiFlipR"]), bool(values["aiFlipG"]), False),
                           signed=not object_space, order="YXZ" if values["aiSwapTangents"] else "XYZ",
                           strength=1.)[0]
    notes = ((name, None, TANGENT_DEPTH_WARNING),) if translator.value(name, "bumpDepth", 1.) != 1. else ()
    return Output(node("BumpNormalMap", "normal_map", space="object" if object_space else "tangent", strength=1.,
                       color=color), "normal", "vector", animated or color.animated, notes=notes)


def _ai_normal_map(translator, name, *, force, declined=None):
    settings = _read(translator, name, _AI_NORMAL_DEFAULTS, declined=declined)
    if settings is None:
        return None
    values, animated, _ = settings
    options = {attr: values[attr] for attr in AI_NORMAL_OPTIONS}
    incoming = translator.incoming(name)
    if not force and options == AI_NORMAL_OPTIONS:
        return None  # the legacy normal-map path (measured against kick) handles plain normal maps
    order = _ORDERS[int(values["order"])] if 0 <= int(values["order"]) < len(_ORDERS) else None
    if order is None:
        if declined is not None:
            declined.append(f"{name}.order")
        return None
    for dst in incoming:
        if translator.parent(name, dst.split(".", 1)[1]) in ("normal", "tangent"):
            if declined is not None:
                declined.append(dst)
            return None  # Cycles' normal map uses the shading normal and tangent
    source = incoming.get(f"{name}.input")
    color = translator.translate_input(f"{name}.input", source, is_data=True) if source else None
    if color is None or color.kind != "color":
        return None
    invert = [bool(values[f"invert{axis}"]) for axis in "XYZ"]
    space = "tangent" if values["tangentSpace"] else "object"
    if invert[2] and space == "tangent":
        # A tangent normal turned below the surface: Arnold shades it as the normal facing the viewer, which is
        # the map with x and y inverted (kick: the inverted-z render correlated -0.79 with the plain map's).
        # Cycles would shade it black.
        invert = [not invert[0], not invert[1], False]
    color, strength = _normal_colour(color, invert=tuple(invert), signed=bool(values["colorToSigned"]),
                                     order=order, strength=abs(float(values["strength"])))
    signal = Output(node("AiNormalMap", "normal_map", space=space, strength=strength, color=color),
                    "normal", "vector")
    return replace(signal, animated=True) if animated or color.animated else signal


def normal_signal(translator, source, *, declined=None):
    """A Cycles normal (vector) for a normal-node output feeding another bump, or None."""
    name, attr = source.split(".", 1)
    kind = translator.node_type(name)
    if kind == "bump2d" and attr == "outNormal":
        mode = int(translator.value(name, "bumpInterp", 0))
        if mode == 0:
            return translator.translate(source, is_data=True)
        if mode in (1, 2):
            return _memo(translator, ("tangentBump", name), lambda: _tangent_bump(translator, name))
        return None
    if kind == "aiBump2d" and attr == "outValue":
        return translator.translate(source, is_data=True)
    if kind == "aiRoundCorners" and attr == "outValue":
        return translator.translate(source, is_data=True)
    if kind == "aiNormalMap" and attr == "outValue":
        def build():
            settings = []
            return _ai_normal_map(translator, name, force=True, declined=settings), settings

        signal, settings = _memo(translator, ("aiNormalMapChain", name), build)
        if declined is not None:
            declined.extend(settings)
        return signal
    return None


@register("bump2d")
def bump2d(translator, name, attr, is_data):
    # A plain tangent map (bumpInterp 1) keeps the legacy path (it matches kick). A tangent map with flip settings
    # and an object-space map (bumpInterp 2) need colour processing the legacy path lacks: they are authored here.
    if attr != "outNormal":
        return None
    mode = int(translator.value(name, "bumpInterp", 0))
    if mode == 2 or (mode == 1 and any(translator.value(name, option, False) for option in BUMP_NORMAL_OPTIONS)):
        return _memo(translator, ("tangentBump", name), lambda: _tangent_bump(translator, name))
    if mode != 0:
        return None
    return _memo(translator, ("bump2d", name), lambda: _height_bump(
        translator, name, height_attr="bumpValue", depth_attr="bumpDepth", normal_attr="normalCamera",
        prefix="Bump"))


@register("aiBump2d")
def ai_bump2d(translator, name, attr, is_data):
    if attr != "outValue":
        return None
    return _memo(translator, ("aiBump2d", name), lambda: _height_bump(
        translator, name, height_attr="bumpMap", depth_attr="bumpHeight", normal_attr="normal", prefix="AiBump"))


@register("aiNormalMap")
def ai_normal_map(translator, name, attr, is_data):
    if attr != "outValue":
        return None
    return _memo(translator, ("aiNormalMap", name), lambda: _ai_normal_map(translator, name, force=False))
